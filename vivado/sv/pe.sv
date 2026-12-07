// ============================================================================
// DAWG: Standalone FINN-Style Single DoReFa-Net (W1A4) Processing Element
// ============================================================================
// Computes 1 output channel at a time with SIMD input-channel parallelism:
//   - Input  : SIMD x 4-bit unsigned activations (act_vec, [0..15])
//              SIMD x 1-bit binary weights       (w_vec, 1 => +1, 0 => -1)
//   - Math   : 0-DSP bit-plane identity:
//                dot = 2 * sum_{j=0..3} (popcount(w_vec & a_plane[j]) << j)
//                      - sum_{i=0..SIMD-1} a_i
//   - Accum  : Signed 16-bit output-stationary accumulator across SF kernel taps
//              (acc_clear=1 on tap 0, acc_last=1 on tap SF-1)
//   - Act    : 0-DSP folded BatchNorm + ReLU + 4-bit quantizer (15 thresholds)
//   - Stream : Stallable FINN-style valid/ready handshake (pipe_en)
// ============================================================================
`timescale 1ns / 1ps

module pe #(
    parameter int SIMD       = 16,
    parameter int ACT_BITS   = 4,
    parameter int USE_THRESH = 1
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Upstream FINN-style input handshake + data
    input  logic                        s_axis_tvalid,
    output logic                        s_axis_tready,
    input  logic [SIMD*ACT_BITS-1:0]    act_vec,        // lane c = act_vec[4*c +: 4]
    input  logic [SIMD-1:0]             w_vec,          // bit c: 1 => +1, 0 => -1

    // Kernel fold control (aligned with s_axis_tvalid beat)
    input  logic                        acc_clear,      // 1 on first tap (sf == 0)
    input  logic                        acc_last,       // 1 on final tap (sf == SF-1)

    // Folded BN + ReLU + Q4 thresholds for current output channel
    // (sampled on acc_last beat)
    input  logic [15*16-1:0]            thresh_packed,  // 15 x signed 16-bit sorted thresholds
    input  logic                        bn_neg_sign,    // 1 if BN gamma < 0

    // Downstream FINN-style output handshake + results
    output logic                        m_axis_tvalid,
    input  logic                        m_axis_tready,
    output logic signed [9:0]           dot_out,        // Stage-1 dot product [-240..+240] (debug)
    output logic signed [15:0]          acc_out,        // Exact signed 16-bit accumulated sum
    output logic [3:0]                  q4_out          // Quantized 4-bit unsigned output [0..15]
);

    // ------------------------------------------------------------------------
    // Backpressure / Stall Control
    // Freeze the entire PE pipeline whenever output holds an unaccepted beat.
    // ------------------------------------------------------------------------
    logic pipe_en;
    assign pipe_en       = !m_axis_tvalid || m_axis_tready;
    assign s_axis_tready = pipe_en;

    // ------------------------------------------------------------------------
    // Stage 1 (Comb): Bit-Plane Split + Shared sum_a + 4x(AND + Popcount)
    //                 -> Exact Signed 10-bit Dot Product (0 DSPs)
    // ------------------------------------------------------------------------
    logic [SIMD-1:0]    a_p0, a_p1, a_p2, a_p3;
    logic [SIMD-1:0]    m0, m1, m2, m3;
    logic [4:0]         pop_a0, pop_a1, pop_a2, pop_a3;
    logic [4:0]         pop_m0, pop_m1, pop_m2, pop_m3;
    logic [8:0]         sum_a;      // max 16 * 15 = 240
    logic [8:0]         pos_sum;    // max 16 * 15 = 240
    logic signed [10:0] dot_wide;
    logic signed [9:0]  dot_comb;

    always_comb begin
        // 1) Split 16 x 4-bit activations into 4 x 16-bit bit-planes
        for (int c = 0; c < SIMD; c++) begin
            a_p0[c] = act_vec[c*ACT_BITS + 0];
            a_p1[c] = act_vec[c*ACT_BITS + 1];
            a_p2[c] = act_vec[c*ACT_BITS + 2];
            a_p3[c] = act_vec[c*ACT_BITS + 3];
        end

        // 2) Bitwise AND with 1-bit weights
        m0 = w_vec & a_p0;
        m1 = w_vec & a_p1;
        m2 = w_vec & a_p2;
        m3 = w_vec & a_p3;

        // 3) Popcount each bit-plane
        pop_a0 = 5'd0; pop_a1 = 5'd0; pop_a2 = 5'd0; pop_a3 = 5'd0;
        pop_m0 = 5'd0; pop_m1 = 5'd0; pop_m2 = 5'd0; pop_m3 = 5'd0;
        for (int c = 0; c < SIMD; c++) begin
            pop_a0 = pop_a0 + {4'd0, a_p0[c]};
            pop_a1 = pop_a1 + {4'd0, a_p1[c]};
            pop_a2 = pop_a2 + {4'd0, a_p2[c]};
            pop_a3 = pop_a3 + {4'd0, a_p3[c]};

            pop_m0 = pop_m0 + {4'd0, m0[c]};
            pop_m1 = pop_m1 + {4'd0, m1[c]};
            pop_m2 = pop_m2 + {4'd0, m2[c]};
            pop_m3 = pop_m3 + {4'd0, m3[c]};
        end

        // 4) Weighted shift-add (free wire shifts)
        sum_a   = ({1'b0, pop_a3, 3'b000})
                + ({2'b00, pop_a2, 2'b00})
                + ({3'b000, pop_a1, 1'b0})
                + ({4'b0000, pop_a0});

        pos_sum = ({1'b0, pop_m3, 3'b000})
                + ({2'b00, pop_m2, 2'b00})
                + ({3'b000, pop_m1, 1'b0})
                + ({4'b0000, pop_m0});

        // 5) Exact signed dot product: 2 * pos_sum - sum_a in [-240, +240]
        dot_wide = $signed({1'b0, pos_sum, 1'b0}) - $signed({2'b00, sum_a});
        dot_comb = dot_wide[9:0];
    end

    // Stage-1 pipeline registers
    logic               s1_valid;
    logic signed [9:0]  s1_dot;
    logic               s1_clear;
    logic               s1_last;
    logic [15*16-1:0]   s1_thresh;
    logic               s1_neg;

    assign dot_out = s1_dot;

    // ------------------------------------------------------------------------
    // Stage 2 (Comb): Signed 16-bit Accumulator + 15-Threshold Q4 Quantizer
    // ------------------------------------------------------------------------
    logic signed [15:0] acc_reg;
    logic signed [15:0] dot_sext;
    logic signed [15:0] next_acc;
    logic signed [15:0] eff_val;
    logic signed [15:0] th_val;
    logic [3:0]         q4_comb;

    always_comb begin
        dot_sext = {{6{s1_dot[9]}}, s1_dot};
        next_acc = s1_clear ? dot_sext : (acc_reg + dot_sext);

        // Folded BatchNorm + ReLU + 4-bit uniform quantization (0 DSPs)
        eff_val = s1_neg ? -next_acc : next_acc;
        q4_comb = 4'd0;
        for (int k = 0; k < 15; k++) begin
            th_val = $signed(s1_thresh[k*16 +: 16]);
            if (eff_val >= th_val) begin
                q4_comb = q4_comb + 4'd1;
            end
        end
    end

    // ------------------------------------------------------------------------
    // Sequential Pipeline Registers (gated by pipe_en for lossless stalling)
    // ------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid      <= 1'b0;
            s1_dot        <= 10'sd0;
            s1_clear      <= 1'b0;
            s1_last       <= 1'b0;
            s1_thresh     <= '0;
            s1_neg        <= 1'b0;

            acc_reg       <= 16'sd0;
            m_axis_tvalid <= 1'b0;
            acc_out       <= 16'sd0;
            q4_out        <= 4'd0;
        end else if (pipe_en) begin
            // Stage 1 capture
            s1_valid <= s_axis_tvalid;
            if (s_axis_tvalid) begin
                s1_dot    <= dot_comb;
                s1_clear  <= acc_clear;
                s1_last   <= acc_last;
                s1_thresh <= thresh_packed;
                s1_neg    <= bn_neg_sign;
            end

            // Stage 2 accumulate & emit on acc_last
            if (s1_valid) begin
                acc_reg <= next_acc;
            end

            m_axis_tvalid <= s1_valid && s1_last;
            if (s1_valid && s1_last) begin
                acc_out <= next_acc;
                q4_out  <= (USE_THRESH != 0) ? q4_comb : 4'd0;
            end
        end
    end

endmodule

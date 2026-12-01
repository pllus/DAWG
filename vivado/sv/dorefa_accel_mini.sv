// ============================================================================
// DAWG: Mini DoReFa-Net (W1A4) FPGA Accelerator Prototype (1 Layer: layers.0.conv0)
// ============================================================================
// Implements the specialized DoReFa W1A4 dataflow for rapid board bring-up:
//   - Unified runtime-writable Weight RAM (16-bit SIMD-16 packed 1-bit weights)
//   - Runtime-writable Activation RAM (64-bit = 16ch x 4-bit unsigned)
//   - Shared Activation-Sum unit (dorefa_act_sum) + Bit-Plane PE (dorefa_pe)
//   - Exact 16-bit integer 3x3 accumulator with hardware zero-padding (pad=1)
//   - DSP-free 15-threshold Folded BN + ReLU + 4-bit Quantizer (dorefa_thresh_q4)
//   - Output RAM storing both exact INT16 sums and Q4 outputs for host readback
//
// Latency: 1 tap/cycle fully pipelined (IMG_H * IMG_W * C_OUT * 9 + 4 cycles).
// ============================================================================
`timescale 1ns / 1ps

module dorefa_accel_mini #(
    parameter int    IMG_H            = 8,
    parameter int    IMG_W            = 8,
    parameter int    C_OUT            = 16,
    parameter int    SIMD             = 16,
    parameter int    ACT_BITS         = 4,
    parameter string WEIGHT_INIT_FILE = "",
    parameter string ACT_INIT_FILE    = "",
    parameter string THRESH_INIT_FILE = "",
    parameter int    W_DEPTH          = C_OUT * 9,
    parameter int    A_DEPTH          = IMG_H * IMG_W,
    parameter int    O_DEPTH          = IMG_H * IMG_W * C_OUT,
    parameter int    W_ADDR_W         = $clog2(W_DEPTH),
    parameter int    A_ADDR_W         = $clog2(A_DEPTH),
    parameter int    O_ADDR_W         = $clog2(O_DEPTH),
    parameter int    TH_ADDR_W        = $clog2(C_OUT * 15)
) (
    input  logic                       clk,
    input  logic                       rst_n,

    // Control
    input  logic                       start,
    output logic                       busy,
    output logic                       done,

    // Host write port: Weight RAM (16-bit packed binary weights)
    input  logic                       w_we,
    input  logic [W_ADDR_W-1:0]        w_waddr,
    input  logic [SIMD-1:0]            w_wdata,

    // Host write port: Input Activation RAM (64-bit = 16ch x 4-bit)
    input  logic                       a_we,
    input  logic [A_ADDR_W-1:0]        a_waddr,
    input  logic [SIMD*ACT_BITS-1:0]   a_wdata,

    // Host write port: Threshold table (C_OUT * 15 signed 16-bit entries)
    input  logic                       th_we,
    input  logic [TH_ADDR_W-1:0]       th_waddr,
    input  logic signed [15:0]         th_wdata,
    input  logic [C_OUT-1:0]           bn_neg_sign,

    // Streaming output monitor (asserted once per output pixel & channel)
    output logic                       out_valid,
    output logic [$clog2(IMG_H)-1:0]   out_y,
    output logic [$clog2(IMG_W)-1:0]   out_x,
    output logic [$clog2(C_OUT)-1:0]   out_oc,
    output logic signed [15:0]         out_int16,
    output logic [3:0]                 out_q4,

    // Host readback port: Output RAM (indexed by (y*IMG_W + x)*C_OUT + oc)
    input  logic                       out_re,
    input  logic [O_ADDR_W-1:0]        out_raddr,
    output logic signed [15:0]         out_ram_int16,
    output logic [3:0]                 out_ram_q4
);
    localparam int YW = $clog2(IMG_H);
    localparam int XW = $clog2(IMG_W);
    localparam int CW = $clog2(C_OUT);

    // ------------------------------------------------------------------------
    // FSM & Coordinate Counters (Stage 0: Issue BRAM reads)
    // ------------------------------------------------------------------------
    typedef enum logic [1:0] {
        S_IDLE  = 2'd0,
        S_RUN   = 2'd1,
        S_DRAIN = 2'd2
    } state_t;

    state_t state;
    logic [YW-1:0] y_cnt;
    logic [XW-1:0] x_cnt;
    logic [CW-1:0] oc_cnt;
    logic [3:0]    tap_cnt;       // 0..8 for 3x3 kernel
    logic [2:0]    drain_cnt;

    // 3x3 offsets from tap_cnt
    logic [1:0] ky, kx;
    logic signed [YW+1:0] iy_s;
    logic signed [XW+1:0] ix_s;
    logic in_bounds;

    always_comb begin
        case (tap_cnt)
            4'd0: begin ky = 2'd0; kx = 2'd0; end
            4'd1: begin ky = 2'd0; kx = 2'd1; end
            4'd2: begin ky = 2'd0; kx = 2'd2; end
            4'd3: begin ky = 2'd1; kx = 2'd0; end
            4'd4: begin ky = 2'd1; kx = 2'd1; end
            4'd5: begin ky = 2'd1; kx = 2'd2; end
            4'd6: begin ky = 2'd2; kx = 2'd0; end
            4'd7: begin ky = 2'd2; kx = 2'd1; end
            default: begin ky = 2'd2; kx = 2'd2; end
        endcase
        iy_s = $signed({2'b00, y_cnt}) + $signed({{(YW){1'b0}}, ky}) - $signed({{(YW+1){1'b0}}, 1'b1});
        ix_s = $signed({2'b00, x_cnt}) + $signed({{(XW){1'b0}}, kx}) - $signed({{(XW+1){1'b0}}, 1'b1});
        in_bounds = (iy_s >= 0) && (iy_s < IMG_H) && (ix_s >= 0) && (ix_s < IMG_W);
    end

    logic                issue_valid;
    logic [W_ADDR_W-1:0] w_raddr;
    logic [A_ADDR_W-1:0] a_raddr;

    assign issue_valid = (state == S_RUN);
    assign w_raddr     = oc_cnt * 9 + tap_cnt;
    assign a_raddr     = in_bounds ? (iy_s[YW-1:0] * IMG_W + ix_s[XW-1:0]) : '0;

    // ------------------------------------------------------------------------
    // On-Chip BRAMs (Weight RAM + Input Activation RAM + Threshold Table)
    // ------------------------------------------------------------------------
    logic [SIMD-1:0]          w_rdata;
    logic [SIMD*ACT_BITS-1:0] a_rdata;

    weight_ram #(
        .DATA_W    (SIMD),
        .DEPTH     (W_DEPTH),
        .INIT_FILE (WEIGHT_INIT_FILE)
    ) u_weight_ram (
        .clk   (clk),
        .we    (w_we),
        .waddr (w_waddr),
        .wdata (w_wdata),
        .re    (issue_valid),
        .raddr (w_raddr),
        .rdata (w_rdata)
    );

    weight_ram #(
        .DATA_W    (SIMD * ACT_BITS),
        .DEPTH     (A_DEPTH),
        .INIT_FILE (ACT_INIT_FILE)
    ) u_act_ram (
        .clk   (clk),
        .we    (a_we),
        .waddr (a_waddr),
        .wdata (a_wdata),
        .re    (issue_valid),
        .raddr (a_raddr),
        .rdata (a_rdata)
    );

    // Threshold bank (small LUTRAM: 16 channels x 15 thresholds x 16 bits)
    logic signed [15:0] thresh_flat [0:C_OUT*15-1];
    initial begin
        if (THRESH_INIT_FILE != "") begin
            $readmemh(THRESH_INIT_FILE, thresh_flat);
        end
    end
    always_ff @(posedge clk) begin
        if (th_we) begin
            thresh_flat[th_waddr] <= th_wdata;
        end
    end

    // ------------------------------------------------------------------------
    // Pipeline Stage 1: BRAM output valid -> feed dorefa_act_sum + dorefa_pe
    // ------------------------------------------------------------------------
    logic          s1_valid, s1_in_bounds, s1_first, s1_last;
    logic [YW-1:0] s1_y;
    logic [XW-1:0] s1_x;
    logic [CW-1:0] s1_oc;

    logic [SIMD*ACT_BITS-1:0] pe_act_gated;
    logic [SIMD-1:0]          a_p0, a_p1, a_p2, a_p3;
    logic [8:0]               sum_a;
    logic signed [9:0]        pe_dot;
    logic                     pe_valid_out;

    assign pe_act_gated = s1_in_bounds ? a_rdata : '0;

    dorefa_act_sum #(
        .SIMD     (SIMD),
        .ACT_BITS (ACT_BITS)
    ) u_act_sum (
        .act_vec  (pe_act_gated),
        .a_plane0 (a_p0),
        .a_plane1 (a_p1),
        .a_plane2 (a_p2),
        .a_plane3 (a_p3),
        .sum_a    (sum_a)
    );

    dorefa_pe #(
        .SIMD (SIMD)
    ) u_pe (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_in  (s1_valid),
        .w_vec     (w_rdata),
        .a_plane0  (a_p0),
        .a_plane1  (a_p1),
        .a_plane2  (a_p2),
        .a_plane3  (a_p3),
        .sum_a     (sum_a),
        .dot_out   (pe_dot),
        .valid_out (pe_valid_out)
    );

    // ------------------------------------------------------------------------
    // Pipeline Stage 2: Exact Integer 3x3 Accumulator
    // ------------------------------------------------------------------------
    logic          s2_valid, s2_first, s2_last;
    logic [YW-1:0] s2_y;
    logic [XW-1:0] s2_x;
    logic [CW-1:0] s2_oc;

    logic signed [15:0] acc_reg;
    logic signed [15:0] dot_sext;
    logic signed [15:0] next_acc;

    assign dot_sext = {{6{pe_dot[9]}}, pe_dot};
    assign next_acc = s2_first ? dot_sext : (acc_reg + dot_sext);

    // ------------------------------------------------------------------------
    // Pipeline Stage 3: Folded Threshold Q4 + Output RAM Write
    // ------------------------------------------------------------------------
    logic               s3_valid;
    logic [YW-1:0]      s3_y;
    logic [XW-1:0]      s3_x;
    logic [CW-1:0]      s3_oc;
    logic signed [15:0] s3_acc;

    logic [15*16-1:0]   s3_thresh_packed;
    logic [3:0]         s3_q4;
    logic [O_ADDR_W-1:0] s3_oaddr;

    always_comb begin
        for (int k = 0; k < 15; k++) begin
            s3_thresh_packed[k*16 +: 16] = thresh_flat[s3_oc * 15 + k];
        end
        s3_oaddr = (s3_y * IMG_W + s3_x) * C_OUT + s3_oc;
    end

    dorefa_thresh_q4 u_thresh_q4 (
        .acc_in        (s3_acc),
        .neg_sign      (bn_neg_sign[s3_oc]),
        .thresh_packed (s3_thresh_packed),
        .q4_out        (s3_q4)
    );

    // Output BRAMs (exact INT16 + quantized Q4)
    logic [19:0] out_ram_rdata;
    weight_ram #(
        .DATA_W (20),
        .DEPTH  (O_DEPTH)
    ) u_out_ram (
        .clk   (clk),
        .we    (s3_valid),
        .waddr (s3_oaddr),
        .wdata ({s3_q4, s3_acc}),
        .re    (out_re),
        .raddr (out_raddr),
        .rdata (out_ram_rdata)
    );

    assign out_ram_int16 = $signed(out_ram_rdata[15:0]);
    assign out_ram_q4    = out_ram_rdata[19:16];

    // ------------------------------------------------------------------------
    // Sequential Control & Pipeline Registers
    // ------------------------------------------------------------------------
    assign busy = (state != S_IDLE);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            y_cnt       <= '0;
            x_cnt       <= '0;
            oc_cnt      <= '0;
            tap_cnt     <= '0;
            drain_cnt   <= '0;
            done        <= 1'b0;

            s1_valid     <= 1'b0;
            s1_in_bounds <= 1'b0;
            s1_first     <= 1'b0;
            s1_last      <= 1'b0;
            s1_y         <= '0;
            s1_x         <= '0;
            s1_oc        <= '0;

            s2_valid     <= 1'b0;
            s2_first     <= 1'b0;
            s2_last      <= 1'b0;
            s2_y         <= '0;
            s2_x         <= '0;
            s2_oc        <= '0;
            acc_reg      <= 16'sd0;

            s3_valid     <= 1'b0;
            s3_y         <= '0;
            s3_x         <= '0;
            s3_oc        <= '0;
            s3_acc       <= 16'sd0;

            out_valid    <= 1'b0;
            out_y        <= '0;
            out_x        <= '0;
            out_oc       <= '0;
            out_int16    <= 16'sd0;
            out_q4       <= 4'd0;
        end else begin
            done <= 1'b0;

            // --- Stage 0 FSM ---
            case (state)
                S_IDLE: begin
                    if (start) begin
                        state   <= S_RUN;
                        y_cnt   <= '0;
                        x_cnt   <= '0;
                        oc_cnt  <= '0;
                        tap_cnt <= '0;
                    end
                end

                S_RUN: begin
                    if (tap_cnt == 4'd8) begin
                        tap_cnt <= 4'd0;
                        if (oc_cnt == C_OUT - 1) begin
                            oc_cnt <= '0;
                            if (x_cnt == IMG_W - 1) begin
                                x_cnt <= '0;
                                if (y_cnt == IMG_H - 1) begin
                                    y_cnt     <= '0;
                                    state     <= S_DRAIN;
                                    drain_cnt <= 3'd4;
                                end else begin
                                    y_cnt <= y_cnt + 1'b1;
                                end
                            end else begin
                                x_cnt <= x_cnt + 1'b1;
                            end
                        end else begin
                            oc_cnt <= oc_cnt + 1'b1;
                        end
                    end else begin
                        tap_cnt <= tap_cnt + 4'd1;
                    end
                end

                S_DRAIN: begin
                    if (drain_cnt == 3'd1) begin
                        state <= S_IDLE;
                        done  <= 1'b1;
                    end else begin
                        drain_cnt <= drain_cnt - 3'd1;
                    end
                end

                default: state <= S_IDLE;
            endcase

            // --- Stage 0 -> Stage 1 ---
            s1_valid     <= issue_valid;
            s1_in_bounds <= in_bounds;
            s1_first     <= (tap_cnt == 4'd0);
            s1_last      <= (tap_cnt == 4'd8);
            s1_y         <= y_cnt;
            s1_x         <= x_cnt;
            s1_oc        <= oc_cnt;

            // --- Stage 1 -> Stage 2 ---
            s2_valid <= s1_valid;
            s2_first <= s1_first;
            s2_last  <= s1_last;
            s2_y     <= s1_y;
            s2_x     <= s1_x;
            s2_oc    <= s1_oc;

            // --- Stage 2 -> Stage 3 ---
            if (s2_valid && pe_valid_out) begin
                acc_reg <= next_acc;
            end
            s3_valid <= (s2_valid && pe_valid_out && s2_last);
            s3_y     <= s2_y;
            s3_x     <= s2_x;
            s3_oc    <= s2_oc;
            s3_acc   <= next_acc;

            // --- Stage 3 -> Output Monitor ---
            out_valid <= s3_valid;
            out_y     <= s3_y;
            out_x     <= s3_x;
            out_oc    <= s3_oc;
            out_int16 <= s3_acc;
            out_q4    <= s3_q4;
        end
    end
endmodule

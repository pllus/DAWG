// ============================================================================
// DAWG: DoReFa-Net (W1A4) Specialized Bit-Plane Processing Element
// ============================================================================
// Computes the exact SIMD-16 dot product between:
//   - 16 x 1-bit weights  w_vec[15:0]  (bit 1 => +1, bit 0 => -1)
//   - 16 x 4-bit unsigned activations  act_vec[63:0] (lane c = act_vec[4*c +: 4])
//
// Exploits the DoReFa-Net bit-plane decomposition identity:
//   sum_{i=0..15} W_i * a_i
//     = 2 * sum_{j=0..3} (popcount(w_vec & a_plane[j]) << j) - sum_{i=0..15} a_i
//
// Hardware benefits:
//   - Zero DSP multipliers (pure LUT6 AND + popcount + shift-add)
//   - sum_a (the activation sum) is weight-independent and computed ONCE
//     by dorefa_act_sum and broadcast to all parallel output-channel PEs.
// ============================================================================
`timescale 1ns / 1ps

module dorefa_act_sum #(
    parameter int SIMD     = 16,
    parameter int ACT_BITS = 4
) (
    input  logic [SIMD*ACT_BITS-1:0] act_vec,
    output logic [SIMD-1:0]          a_plane0,
    output logic [SIMD-1:0]          a_plane1,
    output logic [SIMD-1:0]          a_plane2,
    output logic [SIMD-1:0]          a_plane3,
    output logic [8:0]               sum_a      // max 16 * 15 = 240
);
    logic [4:0] pop_a0, pop_a1, pop_a2, pop_a3;

    always_comb begin
        for (int c = 0; c < SIMD; c++) begin
            a_plane0[c] = act_vec[c*ACT_BITS + 0];
            a_plane1[c] = act_vec[c*ACT_BITS + 1];
            a_plane2[c] = act_vec[c*ACT_BITS + 2];
            a_plane3[c] = act_vec[c*ACT_BITS + 3];
        end

        pop_a0 = 5'd0;
        pop_a1 = 5'd0;
        pop_a2 = 5'd0;
        pop_a3 = 5'd0;
        for (int c = 0; c < SIMD; c++) begin
            pop_a0 = pop_a0 + {4'd0, a_plane0[c]};
            pop_a1 = pop_a1 + {4'd0, a_plane1[c]};
            pop_a2 = pop_a2 + {4'd0, a_plane2[c]};
            pop_a3 = pop_a3 + {4'd0, a_plane3[c]};
        end

        sum_a = ({1'b0, pop_a3, 3'b000})
              + ({2'b00, pop_a2, 2'b00})
              + ({3'b000, pop_a1, 1'b0})
              + ({4'b0000, pop_a0});
    end
endmodule


module dorefa_pe #(
    parameter int SIMD = 16
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               valid_in,
    input  logic [SIMD-1:0]    w_vec,      // 1-bit weights: 1 => +1, 0 => -1
    input  logic [SIMD-1:0]    a_plane0,   // LSB bit-plane (x1)
    input  logic [SIMD-1:0]    a_plane1,   // bit-plane 1   (x2)
    input  logic [SIMD-1:0]    a_plane2,   // bit-plane 2   (x4)
    input  logic [SIMD-1:0]    a_plane3,   // MSB bit-plane (x8)
    input  logic [8:0]         sum_a,      // shared sum(a) from dorefa_act_sum
    output logic signed [9:0]  dot_out,    // signed result in [-240, +240]
    output logic               valid_out
);
    logic [SIMD-1:0] m0, m1, m2, m3;
    logic [4:0]      pop0, pop1, pop2, pop3;
    logic [8:0]         pos_sum;
    logic signed [10:0] dot_wide;
    logic signed [9:0]  dot_comb;

    always_comb begin
        // Bitwise AND per bit-plane
        m0 = w_vec & a_plane0;
        m1 = w_vec & a_plane1;
        m2 = w_vec & a_plane2;
        m3 = w_vec & a_plane3;

        // Popcount across SIMD lanes
        pop0 = 5'd0;
        pop1 = 5'd0;
        pop2 = 5'd0;
        pop3 = 5'd0;
        for (int c = 0; c < SIMD; c++) begin
            pop0 = pop0 + {4'd0, m0[c]};
            pop1 = pop1 + {4'd0, m1[c]};
            pop2 = pop2 + {4'd0, m2[c]};
            pop3 = pop3 + {4'd0, m3[c]};
        end

        // Weighted shift-add: sum_{j=0..3} (pop_j << j), max 240
        pos_sum = ({1'b0, pop3, 3'b000})
                + ({2'b00, pop2, 2'b00})
                + ({3'b000, pop1, 1'b0})
                + ({4'b0000, pop0});

        // 2 * pos_sum - sum_a in signed 11-bit arithmetic, result fits in [-240, +240]
        dot_wide = $signed({1'b0, pos_sum, 1'b0}) - $signed({2'b00, sum_a});
        dot_comb = dot_wide[9:0];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dot_out   <= 10'sd0;
            valid_out <= 1'b0;
        end else begin
            valid_out <= valid_in;
            if (valid_in) begin
                dot_out <= dot_comb;
            end
        end
    end
endmodule

// ============================================================================
// DAWG: DSP-Free Folded BatchNorm + ReLU + 4-Bit Uniform Quantizer
// ============================================================================
// Replaces floating/fixed-point (acc * E/15 -> BN -> ReLU -> round(clamp*15))
// with 15 sorted integer thresholds per output channel.
// ============================================================================
`timescale 1ns / 1ps

module dorefa_thresh_q4 (
    input  logic signed [15:0] acc_in,
    input  logic               neg_sign,          // 1 if BN gamma < 0
    input  logic [15*16-1:0]   thresh_packed,     // 15 x signed 16-bit thresholds
    output logic [3:0]         q4_out             // quantized 4-bit unsigned [0..15]
);
    logic signed [15:0] eff_val;
    logic signed [15:0] th;
    logic [3:0]         count;

    always_comb begin
        eff_val = neg_sign ? -acc_in : acc_in;
        count   = 4'd0;
        for (int k = 0; k < 15; k++) begin
            th = $signed(thresh_packed[k*16 +: 16]);
            if (eff_val >= th) begin
                count = count + 4'd1;
            end
        end
        q4_out = count;
    end
endmodule

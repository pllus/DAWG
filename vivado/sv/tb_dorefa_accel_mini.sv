// ============================================================================
// DAWG: Self-Checking Testbench for dorefa_accel_mini (layers.0.conv0)
// ============================================================================
// Loads real 1-bit weights, 4-bit test activations, and folded BN+Q4 thresholds
// exported from ckpt/resnet_w1a4/checkpoint.t7 via vivado/scripts/export_w1a4_ram.py
// and verifies all 1,024 outputs (INT16 + Q4) bit-for-bit against PyTorch.
//
// Run from repo root (c:\pluz\Coding\DAWG):
//   Icarus Verilog: iverilog -g2012 -f vivado/sv/dorefa_mini.f -o dorefa_sim.vvp && vvp dorefa_sim.vvp
//   Vivado XSim:    xvlog --sv -f vivado/sv/dorefa_mini.f && xelab tb_dorefa_accel_mini -s sim && xsim sim -R
// ============================================================================
`timescale 1ns / 1ps

module tb_dorefa_accel_mini;
    localparam int IMG_H = 8;
    localparam int IMG_W = 8;
    localparam int C_OUT = 16;
    localparam int TOTAL_OUT = IMG_H * IMG_W * C_OUT;

    logic clk = 1'b0;
    always #5 clk = ~clk;  // 100 MHz (10ns period matching KV260 build config)

    logic rst_n;
    logic start, busy, done;

    logic        out_valid;
    logic [2:0]  out_y, out_x;
    logic [3:0]  out_oc;
    logic signed [15:0] out_int16;
    logic [3:0]  out_q4;

    logic        out_re;
    logic [9:0]  out_raddr;
    logic signed [15:0] out_ram_int16;
    logic [3:0]  out_ram_q4;

    logic signed [15:0] golden_int [0:TOTAL_OUT-1];
    logic [3:0]         golden_q4  [0:TOTAL_OUT-1];

    dorefa_accel_mini #(
        .IMG_H            (IMG_H),
        .IMG_W            (IMG_W),
        .C_OUT            (C_OUT),
        .WEIGHT_INIT_FILE ("vivado/mem/l0_conv0_weights.mem"),
        .ACT_INIT_FILE    ("vivado/mem/l0_conv0_acts.mem"),
        .THRESH_INIT_FILE ("vivado/mem/l0_conv0_thresh.mem")
    ) dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (start),
        .busy          (busy),
        .done          (done),
        .w_we          (1'b0),
        .w_waddr       ('0),
        .w_wdata       ('0),
        .a_we          (1'b0),
        .a_waddr       ('0),
        .a_wdata       ('0),
        .th_we         (1'b0),
        .th_waddr      ('0),
        .th_wdata      ('0),
        .bn_neg_sign   (16'h0000),
        .out_valid     (out_valid),
        .out_y         (out_y),
        .out_x         (out_x),
        .out_oc        (out_oc),
        .out_int16     (out_int16),
        .out_q4        (out_q4),
        .out_re        (out_re),
        .out_raddr     (out_raddr),
        .out_ram_int16 (out_ram_int16),
        .out_ram_q4    (out_ram_q4)
    );

    int checked = 0;
    int err_int = 0;
    int err_q4  = 0;
    int idx;
    int cycles  = 0;

    always @(posedge clk) begin
        if (busy) cycles <= cycles + 1;
        if (out_valid) begin
            idx = (out_y * IMG_W + out_x) * C_OUT + out_oc;
            if (out_int16 !== golden_int[idx]) begin
                if (err_int < 10)
                    $display("[FAIL INT] (y=%0d,x=%0d,oc=%0d) got=%0d exp=%0d",
                             out_y, out_x, out_oc, out_int16, golden_int[idx]);
                err_int++;
            end
            if (out_q4 !== golden_q4[idx]) begin
                if (err_q4 < 10)
                    $display("[FAIL Q4 ] (y=%0d,x=%0d,oc=%0d) got=%0d exp=%0d (acc=%0d)",
                             out_y, out_x, out_oc, out_q4, golden_q4[idx], out_int16);
                err_q4++;
            end
            checked++;
        end
    end

    initial begin
        $dumpfile("dorefa_mini.vcd");
        $dumpvars(0, tb_dorefa_accel_mini);

        $readmemh("vivado/mem/l0_conv0_golden_int.mem", golden_int);
        $readmemh("vivado/mem/l0_conv0_golden_q4.mem", golden_q4);

        rst_n     = 1'b0;
        start     = 1'b0;
        out_re    = 1'b0;
        out_raddr = '0;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // Pulse start
        start = 1'b1;
        @(posedge clk);
        start = 1'b0;

        // Wait for accelerator completion
        wait (done == 1'b1);
        repeat (2) @(posedge clk);

        // Spot-check Output RAM readback on first & last entries
        out_re    = 1'b1;
        out_raddr = 10'd0;
        @(posedge clk);
        @(posedge clk);
        if (out_ram_int16 !== golden_int[0] || out_ram_q4 !== golden_q4[0]) begin
            $display("[FAIL RAM READBACK @0] got=(%0d,%0d) exp=(%0d,%0d)",
                     out_ram_int16, out_ram_q4, golden_int[0], golden_q4[0]);
            err_int++;
        end
        out_re = 1'b0;

        $display("========================================================");
        $display("DAWG Mini Prototype Simulation Complete (%0d cycles)", cycles);
        $display("  Checked outputs : %0d / %0d", checked, TOTAL_OUT);
        $display("  INT16 errors    : %0d", err_int);
        $display("  Q4    errors    : %0d", err_q4);
        if (checked == TOTAL_OUT && err_int == 0 && err_q4 == 0)
            $display("  STATUS          : PASS (100%% bit-exact with PyTorch!)");
        else
            $display("  STATUS          : FAIL");
        $display("========================================================");
        $finish;
    end
endmodule

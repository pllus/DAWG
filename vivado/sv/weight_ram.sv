// ============================================================================
// DAWG: Parameterized Simple Dual-Port BRAM (RAM, not ROM)
// ============================================================================
// - Runtime-writable via Port A (host / AXI-Lite / DMA weight & feature load)
// - Synchronous 1-cycle read via Port B (accelerator datapath)
// - Optional INIT_FILE for $readmemh initialization in simulation & synthesis
// ============================================================================
`timescale 1ns / 1ps

module weight_ram #(
    parameter int    DATA_W    = 16,
    parameter int    DEPTH     = 144,
    parameter int    ADDR_W    = $clog2(DEPTH),
    parameter string INIT_FILE = ""
) (
    input  logic              clk,
    // Port A: Write port (Host / AXI load)
    input  logic              we,
    input  logic [ADDR_W-1:0] waddr,
    input  logic [DATA_W-1:0] wdata,
    // Port B: Synchronous Read port (1-cycle latency)
    input  logic              re,
    input  logic [ADDR_W-1:0] raddr,
    output logic [DATA_W-1:0] rdata
);
    (* ram_style = "block" *)
    logic [DATA_W-1:0] mem [0:DEPTH-1];

    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, mem);
        end
    end

    always_ff @(posedge clk) begin
        if (we) begin
            mem[waddr] <= wdata;
        end
        if (re) begin
            rdata <= mem[raddr];
        end
    end
endmodule

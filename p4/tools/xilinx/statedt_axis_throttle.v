`timescale 1ns/1ps

// Enforces the traffic contract required by the serialized PacketDT extern.
module statedt_axis_throttle #(
  parameter integer STREAM_WIDTH = 512,
  parameter integer INIT_CYCLES = 32768,
  parameter integer GAP_CYCLES = 16
) (
  input  wire                         clk,
  input  wire                         rst_n,
  input  wire [STREAM_WIDTH-1:0]      s_axis_tdata,
  input  wire [(STREAM_WIDTH/8)-1:0]  s_axis_tkeep,
  input  wire                         s_axis_tlast,
  input  wire                         s_axis_tvalid,
  output wire                         s_axis_tready,
  output wire [STREAM_WIDTH-1:0]      m_axis_tdata,
  output wire [(STREAM_WIDTH/8)-1:0]  m_axis_tkeep,
  output wire                         m_axis_tlast,
  output wire                         m_axis_tvalid,
  input  wire                         m_axis_tready
);
  localparam integer INIT_WIDTH = $clog2(INIT_CYCLES + 1);
  localparam integer GAP_WIDTH = $clog2(GAP_CYCLES + 1);

  reg [INIT_WIDTH-1:0] init_count;
  reg [GAP_WIDTH-1:0] gap_count;
  reg init_done;
  reg in_packet;

  wire allow_beat = init_done && (in_packet || (gap_count == 0));
  wire transfer = s_axis_tvalid && s_axis_tready;

  assign m_axis_tdata = s_axis_tdata;
  assign m_axis_tkeep = s_axis_tkeep;
  assign m_axis_tlast = s_axis_tlast;
  assign m_axis_tvalid = s_axis_tvalid && allow_beat;
  assign s_axis_tready = m_axis_tready && allow_beat;

  always @(posedge clk) begin
    if (!rst_n) begin
      init_count <= 0;
      gap_count <= 0;
      init_done <= 1'b0;
      in_packet <= 1'b0;
    end else begin
      if (!init_done) begin
        if (init_count == INIT_CYCLES - 1)
          init_done <= 1'b1;
        else
          init_count <= init_count + 1'b1;
      end

      if (gap_count != 0)
        gap_count <= gap_count - 1'b1;

      if (transfer) begin
        if (s_axis_tlast) begin
          in_packet <= 1'b0;
          gap_count <= GAP_CYCLES;
        end else begin
          in_packet <= 1'b1;
        end
      end
    end
  end
endmodule

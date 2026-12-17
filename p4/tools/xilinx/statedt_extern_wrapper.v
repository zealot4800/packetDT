`timescale 1ns/1ps

// Fixed-latency adapter for the Vitis Networking P4 2024.2 UserExtern port.
// The ingress AXI gate guarantees that the serialized core is ready whenever
// request_valid is asserted. Two output registers align the response to the
// five-cycle latency declared in the P4 program.
module statedt_extern_wrapper (
  input  wire          clk,
  input  wire          rst_n,
  input  wire [121:0]  request_data,
  input  wire          request_valid,
  output wire [10:0]   result_data,
  output wire          result_valid
);
  wire request_ready_unused;
  wire [10:0] core_result_data;
  wire core_result_valid;
  reg [10:0] result_data_d0;
  reg [10:0] result_data_d1;
  reg result_valid_d0;
  reg result_valid_d1;

  statedt_extern core (
    .clk(clk),
    .rst_n(rst_n),
    .measurement_start(1'b0),
    .measurement_packet_limit(32'b0),
    .request_data(request_data),
    .request_valid(request_valid),
    .request_ready(request_ready_unused),
    .result_data(core_result_data),
    .result_valid(core_result_valid),
    .result_ready(1'b1)
  );

  always @(posedge clk) begin
    if (!rst_n) begin
      result_data_d0 <= 11'b0;
      result_data_d1 <= 11'b0;
      result_valid_d0 <= 1'b0;
      result_valid_d1 <= 1'b0;
    end else begin
      result_data_d0 <= core_result_data;
      result_data_d1 <= result_data_d0;
      result_valid_d0 <= core_result_valid;
      result_valid_d1 <= result_valid_d0;
    end
  end

  assign result_data = result_data_d1;
  assign result_valid = result_valid_d1;
endmodule

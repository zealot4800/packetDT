`timescale 1ns/1ps

// Single-lane pipelined PacketDT classifier. The two-cycle UltraRAM lookup,
// state update, decision-tree inference, and result delivery overlap. A short
// forwarding history preserves sequential semantics for dependent flows.
module statedt_extern #(
  parameter integer FLOW_INDEX_BITS = 15,
  parameter integer RESULT_FIFO_DEPTH = 64
) (
  input logic clk, input logic rst_n,
  input logic measurement_start,
  input logic [31:0] measurement_packet_limit,
  input logic [121:0] request_data, input logic request_valid,
  output logic request_ready,
  output logic [10:0] result_data, output logic result_valid,
  input logic result_ready,
  output logic [31:0] accepted_count, output logic [31:0] completed_count,
  output logic [31:0] input_stall_count,
  output logic [31:0] input_starve_count,
  output logic [31:0] output_stall_count,
  output logic [31:0] measurement_cycle_count,
  output logic [31:0] first_result_latency,
  output logic [31:0] last_accept_cycle,
  output logic [31:0] last_complete_cycle,
  output logic [31:0] class0_count, output logic [31:0] class1_count,
  output logic [31:0] class2_count, output logic [31:0] class3_count,
  output logic [31:0] class4_count, output logic [31:0] class5_count,
  output logic [31:0] class6_count, output logic [31:0] class7_count,
  output logic [31:0] class8_count, output logic [31:0] class9_count,
  output logic [31:0] allocation_count,
  output logic [31:0] fingerprint_mismatch_count,
  output logic [31:0] collision_count, output logic [31:0] fallback_count,
  output logic measurement_done
);
  localparam integer FLOW_BANK_SIZE = 1 << FLOW_INDEX_BITS;
  localparam integer RESULT_PTR_BITS = $clog2(RESULT_FIFO_DEPTH);
  localparam integer RESULT_COUNT_BITS = $clog2(RESULT_FIFO_DEPTH + 1);
  localparam logic [1:0] STATUS_MATCH = 2'd0;
  localparam logic [1:0] STATUS_ALLOCATED = 2'd1;
  localparam logic [1:0] STATUS_FALLBACK_COLLISION = 2'd2;

  typedef struct packed {
    logic valid;
    logic initial_direction;
    logic [15:0] fingerprint;
    logic [8:0] total_bwd_packets;
    logic [2:0] fwd_packet_length_max;
    logic fin_flag_count;
    logic [9:0] total_fwd_length;
    logic [7:0] psh_flag_count;
    logic [2:0] packet_length_max;
  } flow_entry_t;
  localparam integer FLOW_ENTRY_BITS = $bits(flow_entry_t);
  initial begin
    if (FLOW_ENTRY_BITS != 52)
      $error("PacketDT FPGA flow entry must match the 52-bit CIC-IDS-2018 model");
  end
`include "packetdt_model.svh"

  typedef struct packed {
    logic [FLOW_INDEX_BITS-1:0] index0;
    logic [FLOW_INDEX_BITS-1:0] index1;
    logic [15:0] fingerprint;
    logic direction;
    logic [15:0] packet_length;
    logic [15:0] lower_endpoint_port;
    logic psh;
    logic fin;
  } request_meta_t;

  logic [FLOW_ENTRY_BITS-1:0] bank0_read_vector, bank1_read_vector;
  flow_entry_t bank0_read_data, bank1_read_data;
  logic normal_bank0_write_enable, normal_bank1_write_enable;
  logic [FLOW_INDEX_BITS-1:0] normal_bank0_write_address;
  logic [FLOW_INDEX_BITS-1:0] normal_bank1_write_address;
  logic [FLOW_ENTRY_BITS-1:0] normal_bank0_write_data;
  logic [FLOW_ENTRY_BITS-1:0] normal_bank1_write_data;

  logic memory_init_active;
  logic [FLOW_INDEX_BITS-1:0] memory_init_address;
  logic measurement_active, measurement_armed, measurement_start_d;
  request_meta_t pipe_meta0, pipe_meta1;
  logic pipe_valid0, pipe_valid1;
  flow_entry_t infer_entry;
  logic [15:0] infer_lower_endpoint_port;
  logic infer_valid;
  logic infer_state_valid;
  logic [1:0] infer_status;

  logic history_valid [0:2];
  logic history_bank [0:2];
  logic [FLOW_INDEX_BITS-1:0] history_address [0:2];
  flow_entry_t history_data [0:2];

  logic [10:0] result_fifo [0:RESULT_FIFO_DEPTH-1];
  logic [RESULT_PTR_BITS-1:0] result_write_ptr, result_read_ptr;
  logic [RESULT_COUNT_BITS-1:0] result_fifo_count;

  logic [31:0] canonical_low_addr, canonical_high_addr;
  logic [15:0] canonical_low_port, canonical_high_port;
  logic canonical_direction;
  logic [31:0] request_mix0, request_mix1;
  logic [FLOW_INDEX_BITS-1:0] calculated_index0, calculated_index1;
  logic [15:0] calculated_fingerprint;

  wire [31:0] incoming_src_addr = request_data[121:90];
  wire [31:0] incoming_dst_addr = request_data[89:58];
  wire [7:0] incoming_protocol = request_data[57:50];
  wire [15:0] incoming_src_port = request_data[49:34];
  wire [15:0] incoming_dst_port = request_data[33:18];
  wire request_fire = request_valid && request_ready;
  wire result_fire = result_valid && result_ready;
  wire pipeline_push = infer_valid;

  assign bank0_read_data = bank0_read_vector;
  assign bank1_read_data = bank1_read_vector;
  assign request_ready = !memory_init_active &&
                         (result_fifo_count <= RESULT_FIFO_DEPTH - 4);
  assign result_valid = (result_fifo_count != 0);
  assign result_data = result_fifo[result_read_ptr];

  initial begin
    if (RESULT_FIFO_DEPTH < 8 ||
        ((RESULT_FIFO_DEPTH & (RESULT_FIFO_DEPTH - 1)) != 0))
      $error("RESULT_FIFO_DEPTH must be a power of two of at least eight");
  end

  xpm_memory_sdpram #(
    .ADDR_WIDTH_A(FLOW_INDEX_BITS), .ADDR_WIDTH_B(FLOW_INDEX_BITS),
    .AUTO_SLEEP_TIME(0), .BYTE_WRITE_WIDTH_A(FLOW_ENTRY_BITS),
    .CLOCKING_MODE("common_clock"), .ECC_MODE("no_ecc"),
    .MEMORY_INIT_FILE("none"), .MEMORY_INIT_PARAM("0"),
    .MEMORY_OPTIMIZATION("true"), .MEMORY_PRIMITIVE("ultra"),
    .MEMORY_SIZE(FLOW_BANK_SIZE * FLOW_ENTRY_BITS), .MESSAGE_CONTROL(0),
    .READ_DATA_WIDTH_B(FLOW_ENTRY_BITS), .READ_LATENCY_B(2),
    .READ_RESET_VALUE_B("0"), .RST_MODE_B("SYNC"), .SIM_ASSERT_CHK(0),
    .USE_EMBEDDED_CONSTRAINT(0), .USE_MEM_INIT(0),
    .WAKEUP_TIME("disable_sleep"), .WRITE_DATA_WIDTH_A(FLOW_ENTRY_BITS),
    .WRITE_MODE_B("read_first")
  ) flow_bank0 (
    .clka(clk), .ena(1'b1),
    .wea(memory_init_active || normal_bank0_write_enable),
    .addra(memory_init_active ? memory_init_address : normal_bank0_write_address),
    .dina(memory_init_active ? {FLOW_ENTRY_BITS{1'b0}} : normal_bank0_write_data),
    .clkb(clk), .enb(request_fire), .addrb(calculated_index0),
    .doutb(bank0_read_vector), .rstb(1'b0), .regceb(1'b1), .sleep(1'b0),
    .injectdbiterra(1'b0), .injectsbiterra(1'b0), .dbiterrb(), .sbiterrb()
  );

  xpm_memory_sdpram #(
    .ADDR_WIDTH_A(FLOW_INDEX_BITS), .ADDR_WIDTH_B(FLOW_INDEX_BITS),
    .AUTO_SLEEP_TIME(0), .BYTE_WRITE_WIDTH_A(FLOW_ENTRY_BITS),
    .CLOCKING_MODE("common_clock"), .ECC_MODE("no_ecc"),
    .MEMORY_INIT_FILE("none"), .MEMORY_INIT_PARAM("0"),
    .MEMORY_OPTIMIZATION("true"), .MEMORY_PRIMITIVE("ultra"),
    .MEMORY_SIZE(FLOW_BANK_SIZE * FLOW_ENTRY_BITS), .MESSAGE_CONTROL(0),
    .READ_DATA_WIDTH_B(FLOW_ENTRY_BITS), .READ_LATENCY_B(2),
    .READ_RESET_VALUE_B("0"), .RST_MODE_B("SYNC"), .SIM_ASSERT_CHK(0),
    .USE_EMBEDDED_CONSTRAINT(0), .USE_MEM_INIT(0),
    .WAKEUP_TIME("disable_sleep"), .WRITE_DATA_WIDTH_A(FLOW_ENTRY_BITS),
    .WRITE_MODE_B("read_first")
  ) flow_bank1 (
    .clka(clk), .ena(1'b1),
    .wea(memory_init_active || normal_bank1_write_enable),
    .addra(memory_init_active ? memory_init_address : normal_bank1_write_address),
    .dina(memory_init_active ? {FLOW_ENTRY_BITS{1'b0}} : normal_bank1_write_data),
    .clkb(clk), .enb(request_fire), .addrb(calculated_index1),
    .doutb(bank1_read_vector), .rstb(1'b0), .regceb(1'b1), .sleep(1'b0),
    .injectdbiterra(1'b0), .injectsbiterra(1'b0), .dbiterrb(), .sbiterrb()
  );

  function automatic logic [7:0] increment_psh(input logic [7:0] value);
    increment_psh = (value >= CAP_PSH_FLAG_COUNT) ? value : value + 1'b1;
  endfunction
  function automatic logic increment_fin(input logic value);
    increment_fin = (value >= CAP_FIN_FLAG_COUNT) ? value : value + 1'b1;
  endfunction
  function automatic logic [8:0] increment_bwd(input logic [8:0] value);
    increment_bwd = (value >= CAP_TOTAL_BWD_PACKETS) ? value : value + 1'b1;
  endfunction
  function automatic logic [9:0] add_fwd_length(
    input logic [9:0] left, input logic [15:0] right
  );
    logic [16:0] sum;
    begin
      sum = {1'b0, left} + {1'b0, right};
      add_fwd_length = (sum > CAP_TOTAL_FWD_LENGTH)
                       ? CAP_TOTAL_FWD_LENGTH : sum[9:0];
    end
  endfunction

  always_comb begin
    if ((incoming_src_addr < incoming_dst_addr) ||
        ((incoming_src_addr == incoming_dst_addr) &&
         (incoming_src_port <= incoming_dst_port))) begin
      canonical_low_addr = incoming_src_addr;
      canonical_high_addr = incoming_dst_addr;
      canonical_low_port = incoming_src_port;
      canonical_high_port = incoming_dst_port;
      canonical_direction = 1'b1;
    end else begin
      canonical_low_addr = incoming_dst_addr;
      canonical_high_addr = incoming_src_addr;
      canonical_low_port = incoming_dst_port;
      canonical_high_port = incoming_src_port;
      canonical_direction = 1'b0;
    end
    request_mix0 = canonical_low_addr ^ (canonical_high_addr << 7) ^
                   ({16'b0, canonical_low_port} << 16) ^
                   {16'b0, canonical_high_port} ^ {24'b0, incoming_protocol};
    request_mix1 = canonical_high_addr ^ (canonical_low_addr << 11) ^
                   ({16'b0, canonical_high_port} << 16) ^
                   {16'b0, canonical_low_port} ^ ({24'b0, incoming_protocol} << 24);
    calculated_index0 = request_mix0[14:0] ^ request_mix0[29:15];
    calculated_index1 = request_mix1[14:0] ^ request_mix1[29:15];
    calculated_fingerprint = request_mix0[31:16] ^ request_mix1[15:0];
  end

  always_ff @(posedge clk) begin : packetdt_pipeline
    flow_entry_t effective0, effective1, selected_entry, updated_entry;
    logic selected_bank, selected_valid, allocation, forward_packet;
    logic [1:0] response_status;
    logic [10:0] next_result;
    integer h;

    if (!rst_n) begin
      memory_init_active <= 1'b1;
      memory_init_address <= '0;
      measurement_active <= 1'b0;
      measurement_armed <= 1'b0;
      measurement_start_d <= 1'b0;
      measurement_done <= 1'b0;
      pipe_valid0 <= 1'b0;
      pipe_valid1 <= 1'b0;
      infer_valid <= 1'b0;
      normal_bank0_write_enable <= 1'b0;
      normal_bank1_write_enable <= 1'b0;
      result_write_ptr <= '0;
      result_read_ptr <= '0;
      result_fifo_count <= '0;
      accepted_count <= '0;
      completed_count <= '0;
      input_stall_count <= '0;
      input_starve_count <= '0;
      output_stall_count <= '0;
      measurement_cycle_count <= '0;
      first_result_latency <= '0;
      last_accept_cycle <= '0;
      last_complete_cycle <= '0;
      class0_count <= '0; class1_count <= '0; class2_count <= '0;
      class3_count <= '0; class4_count <= '0; class5_count <= '0;
      class6_count <= '0; class7_count <= '0; class8_count <= '0;
      class9_count <= '0;
      allocation_count <= '0;
      fingerprint_mismatch_count <= '0;
      collision_count <= '0;
      fallback_count <= '0;
      for (h = 0; h < 3; h = h + 1) history_valid[h] <= 1'b0;
    end else begin
      measurement_start_d <= measurement_start;
      normal_bank0_write_enable <= 1'b0;
      normal_bank1_write_enable <= 1'b0;

      if (memory_init_active) begin
        pipe_valid0 <= 1'b0;
        pipe_valid1 <= 1'b0;
        infer_valid <= 1'b0;
        for (h = 0; h < 3; h = h + 1) history_valid[h] <= 1'b0;
        if (memory_init_address == FLOW_BANK_SIZE - 1) begin
          memory_init_active <= 1'b0;
          memory_init_address <= '0;
        end else begin
          memory_init_address <= memory_init_address + 1'b1;
        end
      end else begin
        pipe_valid1 <= pipe_valid0;
        pipe_valid0 <= request_fire;
        infer_valid <= pipe_valid1;
        if (request_fire) begin
          pipe_meta0.index0 <= calculated_index0;
          pipe_meta0.index1 <= calculated_index1;
          pipe_meta0.fingerprint <= calculated_fingerprint;
          pipe_meta0.direction <= canonical_direction;
          pipe_meta0.packet_length <= request_data[17:2];
          pipe_meta0.lower_endpoint_port <=
              (incoming_src_port < incoming_dst_port) ?
              incoming_src_port : incoming_dst_port;
          pipe_meta0.psh <= request_data[1];
          pipe_meta0.fin <= request_data[0];
        end
        if (pipe_valid0) pipe_meta1 <= pipe_meta0;

        history_valid[2] <= history_valid[1];
        history_bank[2] <= history_bank[1];
        history_address[2] <= history_address[1];
        history_data[2] <= history_data[1];
        history_valid[1] <= history_valid[0];
        history_bank[1] <= history_bank[0];
        history_address[1] <= history_address[0];
        history_data[1] <= history_data[0];
        history_valid[0] <= 1'b0;

        if (pipe_valid1) begin
          infer_lower_endpoint_port <= pipe_meta1.lower_endpoint_port;
          effective0 = bank0_read_data;
          effective1 = bank1_read_data;
          // Oldest to newest leaves the newest matching forwarded state.
          for (h = 2; h >= 0; h = h - 1) begin
            if (history_valid[h] && !history_bank[h] &&
                history_address[h] == pipe_meta1.index0)
              effective0 = history_data[h];
            if (history_valid[h] && history_bank[h] &&
                history_address[h] == pipe_meta1.index1)
              effective1 = history_data[h];
          end

          selected_entry = '0;
          selected_bank = 1'b0;
          selected_valid = 1'b0;
          allocation = 1'b0;
          response_status = STATUS_FALLBACK_COLLISION;
          if (!effective0.valid) begin
            selected_bank = 1'b0; selected_valid = 1'b1; allocation = 1'b1;
          end else if (effective0.fingerprint == pipe_meta1.fingerprint) begin
            selected_entry = effective0; selected_bank = 1'b0; selected_valid = 1'b1;
          end else if (!effective1.valid) begin
            fingerprint_mismatch_count <= fingerprint_mismatch_count + 1'b1;
            selected_bank = 1'b1; selected_valid = 1'b1; allocation = 1'b1;
          end else if (effective1.fingerprint == pipe_meta1.fingerprint) begin
            fingerprint_mismatch_count <= fingerprint_mismatch_count + 1'b1;
            selected_entry = effective1; selected_bank = 1'b1; selected_valid = 1'b1;
          end
          if (effective0.valid && effective0.fingerprint != pipe_meta1.fingerprint &&
              effective1.valid && effective1.fingerprint != pipe_meta1.fingerprint)
            fingerprint_mismatch_count <= fingerprint_mismatch_count + 2'd2;

          if (selected_valid) begin
            updated_entry = selected_entry;
            if (allocation) begin
              updated_entry.valid = 1'b1;
              updated_entry.fingerprint = pipe_meta1.fingerprint;
              updated_entry.initial_direction = pipe_meta1.direction;
              forward_packet = 1'b1;
              response_status = STATUS_ALLOCATED;
              allocation_count <= allocation_count + 1'b1;
            end else begin
              forward_packet =
                  (selected_entry.initial_direction == pipe_meta1.direction);
              response_status = STATUS_MATCH;
            end
            if (packet_length_region(pipe_meta1.packet_length) >
                updated_entry.packet_length_max)
              updated_entry.packet_length_max =
                  packet_length_region(pipe_meta1.packet_length);
            if (pipe_meta1.psh)
              updated_entry.psh_flag_count = increment_psh(updated_entry.psh_flag_count);
            if (pipe_meta1.fin)
              updated_entry.fin_flag_count = increment_fin(updated_entry.fin_flag_count);
            if (forward_packet) begin
              updated_entry.total_fwd_length = add_fwd_length(
                  updated_entry.total_fwd_length, pipe_meta1.packet_length);
              if (fwd_packet_length_region(pipe_meta1.packet_length) >
                  updated_entry.fwd_packet_length_max)
                updated_entry.fwd_packet_length_max =
                    fwd_packet_length_region(pipe_meta1.packet_length);
            end else begin
              updated_entry.total_bwd_packets =
                  increment_bwd(updated_entry.total_bwd_packets);
            end
            history_valid[0] <= 1'b1;
            history_bank[0] <= selected_bank;
            history_address[0] <= selected_bank ? pipe_meta1.index1 : pipe_meta1.index0;
            history_data[0] <= updated_entry;
            if (selected_bank) begin
              normal_bank1_write_enable <= 1'b1;
              normal_bank1_write_address <= pipe_meta1.index1;
              normal_bank1_write_data <= updated_entry;
            end else begin
              normal_bank0_write_enable <= 1'b1;
              normal_bank0_write_address <= pipe_meta1.index0;
              normal_bank0_write_data <= updated_entry;
            end
            infer_entry <= updated_entry;
            infer_state_valid <= 1'b1;
            infer_status <= response_status;
          end else begin
            collision_count <= collision_count + 1'b1;
            fallback_count <= fallback_count + 1'b1;
            infer_entry <= '0;
            infer_state_valid <= 1'b0;
            infer_status <= STATUS_FALLBACK_COLLISION;
          end
        end

        if (infer_valid) begin
          next_result = {
            infer_state_valid ? classify(infer_entry, infer_lower_endpoint_port) : CLASS_BENIGN,
            infer_state_valid,
            infer_status
          };
          result_fifo[result_write_ptr] <= next_result;
          result_write_ptr <= result_write_ptr + 1'b1;
        end

        if (result_fire) result_read_ptr <= result_read_ptr + 1'b1;
        case ({pipeline_push, result_fire})
          2'b10: result_fifo_count <= result_fifo_count + 1'b1;
          2'b01: result_fifo_count <= result_fifo_count - 1'b1;
          default: begin end
        endcase
      end

      if (measurement_start && !measurement_start_d) begin
        memory_init_active <= 1'b1;
        memory_init_address <= '0;
        measurement_active <= 1'b0;
        measurement_armed <= 1'b1;
        measurement_done <= 1'b0;
        result_write_ptr <= '0;
        result_read_ptr <= '0;
        result_fifo_count <= '0;
        accepted_count <= '0;
        completed_count <= '0;
        input_stall_count <= '0;
        input_starve_count <= '0;
        output_stall_count <= '0;
        measurement_cycle_count <= '0;
        first_result_latency <= '0;
        last_accept_cycle <= '0;
        last_complete_cycle <= '0;
        class0_count <= '0; class1_count <= '0; class2_count <= '0;
        class3_count <= '0; class4_count <= '0; class5_count <= '0;
        class6_count <= '0; class7_count <= '0; class8_count <= '0;
        class9_count <= '0;
        allocation_count <= '0;
        fingerprint_mismatch_count <= '0;
        collision_count <= '0;
        fallback_count <= '0;
      end else if (measurement_armed && request_fire) begin
        measurement_armed <= 1'b0;
        measurement_active <= 1'b1;
        accepted_count <= 1;
        last_accept_cycle <= 0;
      end else if (measurement_active) begin
        measurement_cycle_count <= measurement_cycle_count + 1'b1;
        if (request_fire) begin
          accepted_count <= accepted_count + 1'b1;
          last_accept_cycle <= measurement_cycle_count + 1'b1;
        end
        if (request_valid && !request_ready)
          input_stall_count <= input_stall_count + 1'b1;
        if (request_ready && !request_valid)
          input_starve_count <= input_starve_count + 1'b1;
        if (result_valid && !result_ready)
          output_stall_count <= output_stall_count + 1'b1;
        if (result_fire) begin
          completed_count <= completed_count + 1'b1;
          last_complete_cycle <= measurement_cycle_count + 1'b1;
          if (completed_count == 0)
            first_result_latency <= measurement_cycle_count + 1'b1;
          case (result_data[10:3])
            CLASS_BENIGN: class0_count <= class0_count + 1'b1;
            CLASS_BOT: class1_count <= class1_count + 1'b1;
            CLASS_BRUTEFORCE_WEB: class2_count <= class2_count + 1'b1;
            CLASS_BRUTEFORCE_XSS: class3_count <= class3_count + 1'b1;
            CLASS_DDOS_LOIC_UDP: class4_count <= class4_count + 1'b1;
            CLASS_DOS_GOLDENEYE: class5_count <= class5_count + 1'b1;
            CLASS_DOS_SLOWLORIS: class6_count <= class6_count + 1'b1;
            CLASS_INFILTRATION: class7_count <= class7_count + 1'b1;
            CLASS_SQL_INJECTION: class8_count <= class8_count + 1'b1;
            CLASS_SSH_BRUTEFORCE: class9_count <= class9_count + 1'b1;
            default: begin end
          endcase
          if (completed_count + 1'b1 >= measurement_packet_limit) begin
            measurement_done <= 1'b1;
            measurement_active <= 1'b0;
          end
        end
      end
    end
  end
endmodule

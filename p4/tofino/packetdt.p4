#include <core.p4>
#include <tna.p4>
#include "../common/packetdt_headers.p4"
#include "../common/packetdt_model.p4inc"
#include "../common/packetdt_layout.p4inc"
#include "../common/packetdt_tofino_features.p4inc"

@pragma pa_auto_init_metadata

const bit<32> FLOW_BANK_SIZE = 32w32768;
const bit<32> FLOW_STATE_SIZE = 32w65536;
const bit<32> CLASS_COUNTER_SIZE = 32w256;

// Carries the classification to egress. Tofino 1 places classify in the last
// ingress stage, so the class policy runs in egress.
header packetdt_bridge_t {
    bit<8> class_id;
    bit<1> classified;
    bit<1> state_valid;
    bit<2> state_status;
    bit<1> flooded;
    bit<3> reserved0;
    bit<7> reserved1;
    PortId_t ingress_port;
}

struct ingress_headers_t {
    packetdt_bridge_t bridge;
    ethernet_t ethernet;
    packetdt_result_t result;
    ipv4_t ipv4;
    tcp_t tcp;
    udp_t udp;
}

struct egress_headers_t {
    packetdt_bridge_t bridge;
    ethernet_t ethernet;
    packetdt_result_t result;
}

@pa_container_size("ingress", "ig_md.owner_word", 32)
@pa_container_size("ingress", "ig_md.owner_candidate", 32)
struct metadata_t {
    bool ipv4_checksum_err;
    bool update_ipv4_checksum;
    bit<1> routed;
    bit<32> low_addr;
    bit<32> high_addr;
    bit<16> low_port;
    bit<16> high_port;
    bit<15> index0;
    bit<15> index1;
    bit<16> selected_index;
    bit<16> fingerprint;
    bit<32> owner_word;
    bit<32> owner_candidate;
    bit<16> packet_src_port;
    bit<1> initiator_addr_match;
    bit<1> initiator_port_match;
    bit<1> state_valid;
    bit<2> state_status;
    bit<1> packet_psh;
    bit<1> packet_fin;
    bit<16> packet_length;
    bit<16> packet_length_region;
    bit<16> fwd_packet_length_region;
    bit<8> class_id;
    bit<2> mismatch_increment;
    bit<32> counter_value;
    tofino_flow_features_t features;
}

struct egress_metadata_t { }

parser SwitchIngressParser(
        packet_in pkt,
        out ingress_headers_t hdr,
        out metadata_t ig_md,
        out ingress_intrinsic_metadata_t ig_intr_md) {
    Checksum() ipv4_checksum;

    state start {
        pkt.extract(ig_intr_md);
        transition select(ig_intr_md.resubmit_flag) {
            0: parse_port_metadata;
            default: reject;
        }
    }
    state parse_port_metadata {
        pkt.advance(PORT_METADATA_SIZE);
        transition parse_ethernet;
    }
    state parse_ethernet {
        pkt.extract(hdr.ethernet);
        transition select(hdr.ethernet.ether_type) {
            ETHERTYPE_IPV4: parse_ipv4;
            ETHERTYPE_PACKETDT: parse_result;
            default: accept;
        }
    }
    // A result shim added by an upstream PacketDT switch.
    state parse_result {
        pkt.extract(hdr.result);
        transition select(hdr.result.original_ether_type) {
            ETHERTYPE_IPV4: parse_ipv4;
            default: accept;
        }
    }
    state parse_ipv4 {
        pkt.extract(hdr.ipv4);
        ipv4_checksum.add(hdr.ipv4);
        ig_md.ipv4_checksum_err = ipv4_checksum.verify();
        transition select(hdr.ipv4.ihl, hdr.ipv4.fragment_offset, hdr.ipv4.protocol) {
            (4w5, 13w0, IP_PROTOCOL_TCP): parse_tcp;
            (4w5, 13w0, IP_PROTOCOL_UDP): parse_udp;
            default: accept;
        }
    }
    state parse_tcp { pkt.extract(hdr.tcp); transition accept; }
    state parse_udp { pkt.extract(hdr.udp); transition accept; }
}

control SwitchIngress(
        inout ingress_headers_t hdr,
        inout metadata_t meta,
        in ingress_intrinsic_metadata_t ig_intr_md,
        in ingress_intrinsic_metadata_from_parser_t ig_prsr_md,
        inout ingress_intrinsic_metadata_for_deparser_t ig_dprsr_md,
        inout ingress_intrinsic_metadata_for_tm_t ig_tm_md) {
    Hash<bit<15>>(HashAlgorithm_t.CRC16) index_hash0;
    Hash<bit<15>>(HashAlgorithm_t.CRC16) index_hash1;
    Hash<bit<16>>(HashAlgorithm_t.CRC16) fingerprint_hash;

    // Tofino 1 stateful ALUs return one 8/16/32-bit lane. Ownership uses two
    // probe banks; feature state uses a shared address with a bank-select bit.
    Register<bit<32>, bit<15>>(FLOW_BANK_SIZE, 32w0) owner_bank0;
    Register<bit<32>, bit<15>>(FLOW_BANK_SIZE, 32w0) owner_bank1;
    Register<bit<8>, bit<16>>(FLOW_STATE_SIZE, 8w0) packet_length_max_state;
    Register<bit<8>, bit<16>>(FLOW_STATE_SIZE, 8w0) psh_flag_count_state;
    Register<bit<16>, bit<16>>(FLOW_STATE_SIZE, 16w0) total_fwd_length_state;
    Register<bit<16>, bit<16>>(FLOW_STATE_SIZE, 16w0) fin_flag_count_state;
    Register<bit<8>, bit<16>>(FLOW_STATE_SIZE, 8w0) fwd_packet_length_max_state;
    Register<bit<16>, bit<16>>(FLOW_STATE_SIZE, 16w0) total_bwd_packets_state;
    Register<bit<32>, bit<16>>(FLOW_STATE_SIZE, 32w0) initiator_addr_state;
    Register<bit<16>, bit<16>>(FLOW_STATE_SIZE, 16w0) initiator_port_state;

    Register<bit<32>, bit<1>>(1, 32w0) packetdt_allocations;
    Register<bit<32>, bit<1>>(1, 32w0) packetdt_fingerprint_mismatches;
    Register<bit<32>, bit<1>>(1, 32w0) packetdt_collisions;
    Register<bit<32>, bit<1>>(1, 32w0) packetdt_fallbacks;

    RegisterAction<bit<32>, bit<1>, bit<32>>(packetdt_allocations) count_allocation = {
        void apply(inout bit<32> value, out bit<32> result) {
            value = value + 1; result = value;
        }
    };
    RegisterAction<bit<32>, bit<1>, bit<32>>(packetdt_fingerprint_mismatches) count_mismatch = {
        void apply(inout bit<32> value, out bit<32> result) {
            value = value + (bit<32>) meta.mismatch_increment; result = value;
        }
    };
    RegisterAction<bit<32>, bit<1>, bit<32>>(packetdt_collisions) count_collision = {
        void apply(inout bit<32> value, out bit<32> result) {
            value = value + 1; result = value;
        }
    };
    RegisterAction<bit<32>, bit<1>, bit<32>>(packetdt_fallbacks) count_fallback = {
        void apply(inout bit<32> value, out bit<32> result) {
            value = value + 1; result = value;
        }
    };

    RegisterAction<bit<32>, bit<15>, bit<32>>(owner_bank0) access_owner_bank0 = {
        void apply(inout bit<32> value, out bit<32> result) {
            result = value;
            if (value == 0) {
                value = meta.owner_candidate;
            }
        }
    };

    RegisterAction<bit<32>, bit<15>, bit<32>>(owner_bank1) access_owner_bank1 = {
        void apply(inout bit<32> value, out bit<32> result) {
            result = value;
            if (value == 0) {
                value = meta.owner_candidate;
            }
        }
    };
    RegisterAction<bit<32>, bit<16>, bit<1>>(initiator_addr_state) write_initiator_addr = {
        void apply(inout bit<32> value, out bit<1> result) {
            value = hdr.ipv4.src_addr;
            result = 1;
        }
    };
    RegisterAction<bit<32>, bit<16>, bit<1>>(initiator_addr_state) match_initiator_addr = {
        void apply(inout bit<32> value, out bit<1> result) {
            if (value == hdr.ipv4.src_addr) { result = 1; } else { result = 0; }
        }
    };
    RegisterAction<bit<16>, bit<16>, bit<1>>(initiator_port_state) write_initiator_port = {
        void apply(inout bit<16> value, out bit<1> result) {
            value = meta.packet_src_port;
            result = 1;
        }
    };
    RegisterAction<bit<16>, bit<16>, bit<1>>(initiator_port_state) match_initiator_port = {
        void apply(inout bit<16> value, out bit<1> result) {
            if (value == meta.packet_src_port) { result = 1; } else { result = 0; }
        }
    };


    RegisterAction<bit<8>, bit<16>, bit<8>>(packet_length_max_state) update_packet_length_max = {
        void apply(inout bit<8> value, out bit<8> result) {
            if (value < (bit<8>) meta.packet_length_region) {
                value = (bit<8>) meta.packet_length_region;
            }
            result = value;
        }
    };
    RegisterAction<bit<8>, bit<16>, bit<8>>(psh_flag_count_state) update_psh_flag_count = {
        void apply(inout bit<8> value, out bit<8> result) {
            if (meta.packet_psh == 1 && value < (bit<8>) CAP_PSH_FLAG_COUNT) {
                value = value + 1;
            }
            result = value;
        }
    };
    RegisterAction<bit<16>, bit<16>, bit<16>>(total_fwd_length_state) update_total_fwd_length = {
        void apply(inout bit<16> value, out bit<16> result) {
            if (meta.packet_length >= CAP_TOTAL_FWD_LENGTH) {
                value = CAP_TOTAL_FWD_LENGTH;
            } else if (value >= CAP_TOTAL_FWD_LENGTH - meta.packet_length) {
                value = CAP_TOTAL_FWD_LENGTH;
            } else {
                value = value + meta.packet_length;
            }
            result = value;
        }
    };
    RegisterAction<bit<16>, bit<16>, bit<16>>(total_fwd_length_state) read_total_fwd_length = {
        void apply(inout bit<16> value, out bit<16> result) { result = value; }
    };
    RegisterAction<bit<16>, bit<16>, bit<16>>(fin_flag_count_state) update_fin_flag_count = {
        void apply(inout bit<16> value, out bit<16> result) {
            if (meta.packet_fin == 1 && value < CAP_FIN_FLAG_COUNT) {
                value = value + 1;
            }
            result = value;
        }
    };
    RegisterAction<bit<8>, bit<16>, bit<8>>(fwd_packet_length_max_state) update_fwd_packet_length_max = {
        void apply(inout bit<8> value, out bit<8> result) {
            if (value < (bit<8>) meta.fwd_packet_length_region) {
                value = (bit<8>) meta.fwd_packet_length_region;
            }
            result = value;
        }
    };
    RegisterAction<bit<8>, bit<16>, bit<8>>(fwd_packet_length_max_state) read_fwd_packet_length_max = {
        void apply(inout bit<8> value, out bit<8> result) { result = value; }
    };
    RegisterAction<bit<16>, bit<16>, bit<16>>(total_bwd_packets_state) update_total_bwd_packets = {
        void apply(inout bit<16> value, out bit<16> result) {
            if (value < CAP_TOTAL_BWD_PACKETS) { value = value + 1; }
            result = value;
        }
    };
    RegisterAction<bit<16>, bit<16>, bit<16>>(total_bwd_packets_state) read_total_bwd_packets = {
        void apply(inout bit<16> value, out bit<16> result) { result = value; }
    };

    action set_class(bit<8> class_id) { meta.class_id = class_id; }

    action drop() { ig_dprsr_md.drop_ctl = 1; }

    // Frames addressed to one of the switch's router MACs are routed;
    // all others are bridged.
    action set_routed() { meta.routed = 1; }

    table rmac {
        key = { hdr.ethernet.dst_addr : exact; }
        actions = { set_routed; NoAction; }
        size = 64;
        default_action = NoAction();
    }

    action ipv4_forward(bit<48> src_mac, bit<48> next_hop_mac, PortId_t port) {
        ig_tm_md.ucast_egress_port = port;
        hdr.ethernet.src_addr = src_mac;
        hdr.ethernet.dst_addr = next_hop_mac;
        hdr.ipv4.ttl = hdr.ipv4.ttl - 1;
        meta.update_ipv4_checksum = true;
    }

    table ipv4_lpm {
        key = { hdr.ipv4.dst_addr : lpm; }
        actions = { ipv4_forward; drop; }
        size = 1024;
        default_action = drop();
    }

    action l2_forward(PortId_t port) { ig_tm_md.ucast_egress_port = port; }

    // Replicates to a multicast group; egress removes the copy to the ingress port.
    action flood(MulticastGroupId_t group) {
        ig_tm_md.mcast_grp_a = group;
        hdr.bridge.flooded = 1;
    }

    table l2_dmac {
        key = { hdr.ethernet.dst_addr : exact; }
        actions = { l2_forward; flood; drop; }
        size = 1024;
        default_action = drop();
    }


    action tcp_payload_40() { meta.packet_length = hdr.ipv4.total_len - 40; }
    action tcp_payload_44() { meta.packet_length = hdr.ipv4.total_len - 44; }
    action tcp_payload_48() { meta.packet_length = hdr.ipv4.total_len - 48; }
    action tcp_payload_52() { meta.packet_length = hdr.ipv4.total_len - 52; }
    action tcp_payload_56() { meta.packet_length = hdr.ipv4.total_len - 56; }
    action tcp_payload_60() { meta.packet_length = hdr.ipv4.total_len - 60; }
    action tcp_payload_64() { meta.packet_length = hdr.ipv4.total_len - 64; }
    action tcp_payload_68() { meta.packet_length = hdr.ipv4.total_len - 68; }
    action tcp_payload_72() { meta.packet_length = hdr.ipv4.total_len - 72; }
    action tcp_payload_76() { meta.packet_length = hdr.ipv4.total_len - 76; }
    action tcp_payload_80() { meta.packet_length = hdr.ipv4.total_len - 80; }

    table tcp_payload_length {
        key = { hdr.tcp.data_offset : exact; }
        actions = {
            tcp_payload_40; tcp_payload_44; tcp_payload_48; tcp_payload_52;
            tcp_payload_56; tcp_payload_60; tcp_payload_64; tcp_payload_68;
            tcp_payload_72; tcp_payload_76; tcp_payload_80;
        }
        size = 11;
        default_action = tcp_payload_40();
        const entries = {
            4w5: tcp_payload_40(); 4w6: tcp_payload_44();
            4w7: tcp_payload_48(); 4w8: tcp_payload_52();
            4w9: tcp_payload_56(); 4w10: tcp_payload_60();
            4w11: tcp_payload_64(); 4w12: tcp_payload_68();
            4w13: tcp_payload_72(); 4w14: tcp_payload_76();
            4w15: tcp_payload_80();
        }
    }

    action set_packet_length_region(bit<16> region) {
        meta.packet_length_region = region;
    }
    action set_fwd_packet_length_region(bit<16> region) {
        meta.fwd_packet_length_region = region;
    }

    table encode_packet_length_max {
        key = { meta.packet_length : range; }
        actions = { set_packet_length_region; }
        size = PACKETDT_PACKET_MAX_REGION_COUNT;
        default_action = set_packet_length_region(16w0);
        const entries = {
#include "../common/packetdt_packet_max_entries.p4inc"
        }
    }

    table encode_fwd_packet_length_max {
        key = { meta.packet_length : range; }
        actions = { set_fwd_packet_length_region; }
        size = PACKETDT_FWD_PACKET_MAX_REGION_COUNT;
        default_action = set_fwd_packet_length_region(16w0);
        const entries = {
#include "../common/packetdt_fwd_packet_max_entries.p4inc"
        }
    }

    action update_forward_total_length() {
        meta.features.total_fwd_length =
            (bit<PACKETDT_WIDTH_TOTAL_FWD_LENGTH>) update_total_fwd_length.execute(meta.selected_index);
    }
    action read_forward_total_length() {
        meta.features.total_fwd_length =
            (bit<PACKETDT_WIDTH_TOTAL_FWD_LENGTH>) read_total_fwd_length.execute(meta.selected_index);
    }
    action update_forward_packet_max() {
        meta.features.fwd_packet_length_max =
            (bit<PACKETDT_WIDTH_FWD_PACKET_LENGTH_MAX>) update_fwd_packet_length_max.execute(meta.selected_index);
    }
    action read_forward_packet_max() {
        meta.features.fwd_packet_length_max =
            (bit<PACKETDT_WIDTH_FWD_PACKET_LENGTH_MAX>) read_fwd_packet_length_max.execute(meta.selected_index);
    }
    action read_backward_packet_count() {
        meta.features.total_bwd_packets =
            (bit<PACKETDT_WIDTH_TOTAL_BWD_PACKETS>) read_total_bwd_packets.execute(meta.selected_index);
    }
    action update_backward_packet_count() {
        meta.features.total_bwd_packets =
            (bit<PACKETDT_WIDTH_TOTAL_BWD_PACKETS>) update_total_bwd_packets.execute(meta.selected_index);
    }

    table select_total_fwd_length_update {
        key = {
            meta.initiator_addr_match : exact;
            meta.initiator_port_match : exact;
        }
        actions = { update_forward_total_length; read_forward_total_length; NoAction; }
        size = 4;
        const default_action = NoAction;
        const entries = {
            (1w0, 1w0) : read_forward_total_length();
            (1w0, 1w1) : read_forward_total_length();
            (1w1, 1w0) : read_forward_total_length();
            (1w1, 1w1) : update_forward_total_length();
        }
    }

    table select_fwd_packet_max_update {
        key = {
            meta.initiator_addr_match : exact;
            meta.initiator_port_match : exact;
        }
        actions = { update_forward_packet_max; read_forward_packet_max; NoAction; }
        size = 4;
        const default_action = NoAction;
        const entries = {
            (1w0, 1w0) : read_forward_packet_max();
            (1w0, 1w1) : read_forward_packet_max();
            (1w1, 1w0) : read_forward_packet_max();
            (1w1, 1w1) : update_forward_packet_max();
        }
    }

    table select_bwd_packet_count_update {
        key = {
            meta.initiator_addr_match : exact;
            meta.initiator_port_match : exact;
        }
        actions = { read_backward_packet_count; update_backward_packet_count; NoAction; }
        size = 4;
        const default_action = NoAction;
        const entries = {
            (1w0, 1w0) : update_backward_packet_count();
            (1w0, 1w1) : update_backward_packet_count();
            (1w1, 1w0) : update_backward_packet_count();
            (1w1, 1w1) : read_backward_packet_count();
        }
    }

    table classify {
        key = {
            meta.features.packet_length_max : range;
            meta.features.psh_flag_count : range;
            meta.features.total_fwd_length : range;
            meta.features.fin_flag_count : range;
            meta.features.fwd_packet_length_max : range;
            meta.features.total_bwd_packets : range;
        }
        actions = { set_class; }
        // Range expansion needs more TCAM slots than the logical leaf count.
        size = 512;
        default_action = set_class(CLASS_BENIGN);
        const entries = {
#include "../common/packetdt_tofino_entries.p4inc"
        }
    }

    apply {
        meta.class_id = CLASS_BENIGN;
        meta.state_valid = 0;
        meta.mismatch_increment = 0;
        meta.state_status = PACKETDT_STATUS_NOT_PROCESSED;

        hdr.bridge.setValid();
        hdr.bridge.class_id = CLASS_BENIGN;
        hdr.bridge.classified = 0;
        hdr.bridge.state_valid = 0;
        hdr.bridge.state_status = PACKETDT_STATUS_NOT_PROCESSED;
        hdr.bridge.flooded = 0;
        hdr.bridge.reserved0 = 0;
        hdr.bridge.reserved1 = 0;
        hdr.bridge.ingress_port = ig_intr_md.ingress_port;

        // An upstream result shim is removed; the egress class policy may add
        // a new one.
        if (hdr.result.isValid()) {
            hdr.ethernet.ether_type = hdr.result.original_ether_type;
            hdr.result.setInvalid();
        }

        // Forwarding: route IPv4 frames sent to a router MAC, bridge the rest.
        // Routed packets need a valid checksum and a TTL above one. Options
        // (IHL above 5) have no slow path here, so such routed packets drop.
        rmac.apply();
        if (meta.routed == 1 && hdr.ipv4.isValid()) {
            if (meta.ipv4_checksum_err || hdr.ipv4.ihl != 5 || hdr.ipv4.ttl <= 1) {
                drop();
            } else {
                ipv4_lpm.apply();
            }
        } else {
            l2_dmac.apply();
        }

        if (hdr.ipv4.isValid() && (hdr.tcp.isValid() || hdr.udp.isValid())) {
            meta.packet_psh = 0;
            meta.packet_fin = 0;
            if (hdr.tcp.isValid()) {
                tcp_payload_length.apply();
                meta.packet_psh = hdr.tcp.psh;
                meta.packet_fin = hdr.tcp.fin;
            } else {
                meta.packet_length = hdr.udp.length - 8;
            }
            encode_packet_length_max.apply();
            encode_fwd_packet_length_max.apply();

            meta.low_addr = hdr.ipv4.src_addr ^ hdr.ipv4.dst_addr;
            meta.high_addr = hdr.ipv4.src_addr + hdr.ipv4.dst_addr;
            if (hdr.tcp.isValid()) {
                meta.low_port = hdr.tcp.src_port ^ hdr.tcp.dst_port;
                meta.high_port = hdr.tcp.src_port + hdr.tcp.dst_port;
                meta.packet_src_port = hdr.tcp.src_port;
            } else {
                meta.low_port = hdr.udp.src_port ^ hdr.udp.dst_port;
                meta.high_port = hdr.udp.src_port + hdr.udp.dst_port;
                meta.packet_src_port = hdr.udp.src_port;
            }
            meta.index0 = index_hash0.get({ meta.low_addr, meta.high_addr,
                hdr.ipv4.protocol, meta.low_port, meta.high_port, 8w0x31 });
            meta.index1 = index_hash1.get({ meta.low_addr, meta.high_addr,
                hdr.ipv4.protocol, meta.low_port, meta.high_port, 8w0xa7 });
            meta.fingerprint = fingerprint_hash.get({ meta.low_addr, meta.high_addr,
                hdr.ipv4.protocol, meta.low_port, meta.high_port });

            meta.owner_candidate = 0;
            meta.owner_candidate[16:16] = 1;
            meta.owner_candidate[15:0] = meta.fingerprint;
            meta.owner_word = access_owner_bank0.execute(meta.index0);
            if (meta.owner_word == 0) {
                meta.selected_index = (bit<16>) meta.index0;
                meta.state_valid = 1;
                meta.state_status = PACKETDT_STATUS_ALLOCATED;
            } else if ((bit<16>) meta.owner_word == meta.fingerprint) {
                meta.selected_index = (bit<16>) meta.index0;
                meta.state_valid = 1;
                meta.state_status = PACKETDT_STATUS_MATCH;
            } else {
                meta.mismatch_increment = 1;
                meta.owner_word = access_owner_bank1.execute(meta.index1);
                if (meta.owner_word == 0) {
                    meta.selected_index = (bit<16>) meta.index1 | 16w0x8000;
                    meta.state_valid = 1;
                    meta.state_status = PACKETDT_STATUS_ALLOCATED;
                } else if ((bit<16>) meta.owner_word == meta.fingerprint) {
                    meta.selected_index = (bit<16>) meta.index1 | 16w0x8000;
                    meta.state_valid = 1;
                    meta.state_status = PACKETDT_STATUS_MATCH;
                } else {
                    meta.mismatch_increment = 2;
                    meta.counter_value = count_collision.execute(1w0);
                    meta.counter_value = count_fallback.execute(1w0);
                    meta.state_status = PACKETDT_STATUS_FALLBACK_COLLISION;
                }
            }

            if (meta.mismatch_increment != 0) {
                meta.counter_value = count_mismatch.execute(1w0);
            }
            if (meta.state_valid == 1) {
                if (meta.state_status == PACKETDT_STATUS_ALLOCATED) {
                    meta.counter_value = count_allocation.execute(1w0);
                    meta.initiator_addr_match =
                        write_initiator_addr.execute(meta.selected_index);
                    meta.initiator_port_match =
                        write_initiator_port.execute(meta.selected_index);
                } else {
                    meta.initiator_addr_match =
                        match_initiator_addr.execute(meta.selected_index);
                    meta.initiator_port_match =
                        match_initiator_port.execute(meta.selected_index);
                }

                meta.features.packet_length_max =
                    (bit<PACKETDT_WIDTH_PACKET_LENGTH_MAX>) update_packet_length_max.execute(meta.selected_index);
                meta.features.psh_flag_count =
                    (bit<PACKETDT_WIDTH_PSH_FLAG_COUNT>) update_psh_flag_count.execute(meta.selected_index);
                meta.features.fin_flag_count =
                    (bit<PACKETDT_WIDTH_FIN_FLAG_COUNT>) update_fin_flag_count.execute(meta.selected_index);
                select_total_fwd_length_update.apply();
                select_fwd_packet_max_update.apply();
                select_bwd_packet_count_update.apply();
                classify.apply();
            }

            hdr.bridge.classified = 1;
            hdr.bridge.class_id = meta.class_id;
            hdr.bridge.state_valid = meta.state_valid;
            hdr.bridge.state_status = meta.state_status;
        }
    }
}

control SwitchIngressDeparser(
        packet_out packet,
        inout ingress_headers_t hdr,
        in metadata_t meta,
        in ingress_intrinsic_metadata_for_deparser_t ig_dprsr_md) {
    Checksum() ipv4_checksum;

    apply {
        if (meta.update_ipv4_checksum) {
            hdr.ipv4.hdr_checksum = ipv4_checksum.update({
                hdr.ipv4.version, hdr.ipv4.ihl, hdr.ipv4.diffserv, hdr.ipv4.total_len,
                hdr.ipv4.identification, hdr.ipv4.flags, hdr.ipv4.fragment_offset,
                hdr.ipv4.ttl, hdr.ipv4.protocol, hdr.ipv4.src_addr, hdr.ipv4.dst_addr });
        }
        packet.emit(hdr.bridge);
        packet.emit(hdr.ethernet);
        packet.emit(hdr.result);
        packet.emit(hdr.ipv4);
        packet.emit(hdr.tcp);
        packet.emit(hdr.udp);
    }
}

parser SwitchEgressParser(
        packet_in pkt,
        out egress_headers_t hdr,
        out egress_metadata_t meta,
        out egress_intrinsic_metadata_t eg_intr_md) {
    state start {
        pkt.extract(eg_intr_md);
        pkt.extract(hdr.bridge);
        pkt.extract(hdr.ethernet);
        transition accept;
    }
}

control SwitchEgress(
        inout egress_headers_t hdr,
        inout egress_metadata_t meta,
        in egress_intrinsic_metadata_t eg_intr_md,
        in egress_intrinsic_metadata_from_parser_t eg_prsr_md,
        inout egress_intrinsic_metadata_for_deparser_t eg_dprsr_md,
        inout egress_intrinsic_metadata_for_output_port_t eg_oport_md) {
    Counter<bit<64>, bit<8>>(CLASS_COUNTER_SIZE, CounterType_t.PACKETS_AND_BYTES) class_packets;

    // The classification decides only whether the packet leaves untagged,
    // with the PacketDT result shim, or not at all.
    action forward_untagged() { }

    action forward_tagged() {
        hdr.result.setValid();
        hdr.result.original_ether_type = hdr.ethernet.ether_type;
        hdr.result.class_id = hdr.bridge.class_id;
        hdr.result.state_valid = hdr.bridge.state_valid;
        hdr.result.state_status = hdr.bridge.state_status;
        hdr.result.reserved = 0;
        hdr.ethernet.ether_type = ETHERTYPE_PACKETDT;
    }

    action drop_class() { eg_dprsr_md.drop_ctl = 1; }

    table class_policy {
        key = {
            hdr.bridge.class_id : exact;
            hdr.bridge.state_valid : exact;
        }
        actions = { forward_untagged; forward_tagged; drop_class; }
        size = 512;
        default_action = forward_untagged();
    }

    apply {
        // A flooded frame is never sent back out of the port it arrived on.
        if (hdr.bridge.flooded == 1 && eg_intr_md.egress_port == hdr.bridge.ingress_port) {
            eg_dprsr_md.drop_ctl = 1;
        } else if (hdr.bridge.classified == 1) {
            class_packets.count(hdr.bridge.class_id);
            class_policy.apply();
        }
    }
}

control SwitchEgressDeparser(
        packet_out pkt,
        inout egress_headers_t hdr,
        in egress_metadata_t meta,
        in egress_intrinsic_metadata_for_deparser_t eg_dprsr_md) {
    // The bridged header is not emitted, so it leaves the packet here.
    apply {
        pkt.emit(hdr.ethernet);
        pkt.emit(hdr.result);
    }
}

Pipeline(
    SwitchIngressParser(),
    SwitchIngress(),
    SwitchIngressDeparser(),
    SwitchEgressParser(),
    SwitchEgress(),
    SwitchEgressDeparser()
) pipe;

Switch(pipe) main;

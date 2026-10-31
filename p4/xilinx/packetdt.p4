#include <core.p4>
#include <xsa.p4>

// PacketDT split: P4 parses/deparses packets and calculates payload length.
// The RTL UserExtern owns canonical flow lookup, state updates, and decision-
// tree inference so each packet is one atomic stateful transaction.

const bit<16> ETHERTYPE_IPV4 = 0x0800;
const bit<16> ETHERTYPE_PACKETDT = 0x88b5;
const bit<8> IP_PROTOCOL_TCP = 6;
const bit<8> IP_PROTOCOL_UDP = 17;

header ethernet_t {
    bit<48> dst_addr;
    bit<48> src_addr;
    bit<16> ether_type;
}

header packetdt_result_t {
    bit<16> original_ether_type;
    bit<8> class_id;
    bit<1> state_valid;
    bit<2> state_status;
    bit<5> reserved;
}

header ipv4_t {
    bit<4> version;
    bit<4> ihl;
    bit<8> diffserv;
    bit<16> total_len;
    bit<16> identification;
    bit<3> flags;
    bit<13> fragment_offset;
    bit<8> ttl;
    bit<8> protocol;
    bit<16> hdr_checksum;
    bit<32> src_addr;
    bit<32> dst_addr;
}

header tcp_t {
    bit<16> src_port;
    bit<16> dst_port;
    bit<32> seq_no;
    bit<32> ack_no;
    bit<4> data_offset;
    bit<3> reserved;
    bit<1> ns;
    bit<1> cwr;
    bit<1> ece;
    bit<1> urg;
    bit<1> ack;
    bit<1> psh;
    bit<1> rst;
    bit<1> syn;
    bit<1> fin;
    bit<16> window;
    bit<16> checksum;
    bit<16> urgent_pointer;
}

header udp_t {
    bit<16> src_port;
    bit<16> dst_port;
    bit<16> length;
    bit<16> checksum;
}

struct headers_t {
    ethernet_t ethernet;
    packetdt_result_t result;
    ipv4_t ipv4;
    tcp_t tcp;
    udp_t udp;
}

struct metadata_t {
    bit<16> src_port;
    bit<16> dst_port;
    bit<16> packet_length;
    bit<1> psh;
    bit<1> fin;
    bit<11> prediction;
}

parser PacketDTParser(
    packet_in packet,
    out headers_t hdr,
    inout metadata_t meta,
    inout standard_metadata_t standard_metadata)
{
    state start {
        standard_metadata.drop = 0;
        packet.extract(hdr.ethernet);
        transition select(hdr.ethernet.ether_type) {
            ETHERTYPE_IPV4: parse_ipv4;
            default: accept;
        }
    }

    state parse_ipv4 {
        packet.extract(hdr.ipv4);
        transition select(hdr.ipv4.ihl, hdr.ipv4.fragment_offset, hdr.ipv4.protocol) {
            (4w5, 13w0, IP_PROTOCOL_TCP): parse_tcp;
            (4w5, 13w0, IP_PROTOCOL_UDP): parse_udp;
            default: accept;
        }
    }

    state parse_tcp { packet.extract(hdr.tcp); transition accept; }
    state parse_udp { packet.extract(hdr.udp); transition accept; }
}

control PacketDTProcessing(
    inout headers_t hdr,
    inout metadata_t meta,
    inout standard_metadata_t standard_metadata)
{
    // Request: src/dst IP, protocol, src/dst port, payload length, PSH, FIN.
    // Result: class_id[10:3], state_valid[2], state_status[1:0].
    UserExtern<bit<122>, bit<11>>(5) packetdt;
    bit<122> request;

    action classify_flow() {
        request = hdr.ipv4.src_addr ++ hdr.ipv4.dst_addr ++
            hdr.ipv4.protocol ++ meta.src_port ++ meta.dst_port ++
            meta.packet_length ++ meta.psh ++ meta.fin;
        packetdt.apply(request, meta.prediction);

        hdr.result.setValid();
        hdr.result.original_ether_type = ETHERTYPE_IPV4;
        hdr.result.class_id = meta.prediction[10:3];
        hdr.result.state_valid = meta.prediction[2:2];
        hdr.result.state_status = meta.prediction[1:0];
        hdr.result.reserved = 0;
        hdr.ethernet.ether_type = ETHERTYPE_PACKETDT;
    }

    apply {
        meta.src_port = 0;
        meta.dst_port = 0;
        meta.packet_length = 0;
        meta.psh = 0;
        meta.fin = 0;
        meta.prediction = 0;

        if (hdr.ipv4.isValid() && hdr.tcp.isValid()) {
            meta.src_port = hdr.tcp.src_port;
            meta.dst_port = hdr.tcp.dst_port;
            meta.packet_length = hdr.ipv4.total_len -
                ((bit<16>) hdr.ipv4.ihl << 2) -
                ((bit<16>) hdr.tcp.data_offset << 2);
            meta.psh = hdr.tcp.psh;
            meta.fin = hdr.tcp.fin;
            classify_flow();
        } else if (hdr.ipv4.isValid() && hdr.udp.isValid()) {
            meta.src_port = hdr.udp.src_port;
            meta.dst_port = hdr.udp.dst_port;
            meta.packet_length = hdr.udp.length - 8;
            classify_flow();
        }
    }
}

control PacketDTDeparser(
    packet_out packet,
    in headers_t hdr,
    inout metadata_t meta,
    inout standard_metadata_t standard_metadata)
{
    apply {
        packet.emit(hdr.ethernet);
        packet.emit(hdr.result);
        packet.emit(hdr.ipv4);
        packet.emit(hdr.tcp);
        packet.emit(hdr.udp);
    }
}

XilinxPipeline(PacketDTParser(), PacketDTProcessing(), PacketDTDeparser()) main;

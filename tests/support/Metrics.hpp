#pragma once
// Shared by the tests: the system vocabulary and the index of each of its four
// metrics. Tests that care about the vocabulary being data build their own.
#include <tbon/data/Packet.hpp>
#include <tbon/metrics/Vocabulary.hpp>

#include <cstddef>
#include <string>

namespace tsup {

inline const tbon::Vocabulary& sys() {
    static const tbon::Vocabulary kVocab = tbon::Vocabulary::system_default();
    return kVocab;
}

inline constexpr std::size_t CPU = 0;
inline constexpr std::size_t MEM = 1;
inline constexpr std::size_t RX  = 2;
inline constexpr std::size_t TX  = 3;

inline tbon::LeafPacket leaf(const std::string& node_id, double cpu, double mem,
                             double rx = 0.1, double tx = 0.1) {
    tbon::LeafPacket p;
    p.node_id      = node_id;
    p.timestamp_ms = 1755600000000LL;
    p.values       = {cpu, mem, rx, tx};
    return p;
}

// A summary that parses: the combined value inside [min, max] for every metric.
inline tbon::SummaryPacket summary(const std::string& node_id, double cpu = 0.4,
                                   double mem = 0.5) {
    tbon::SummaryPacket p;
    p.node_id         = node_id;
    p.timestamp_ms    = 1755600002000LL;
    p.window_start_ms = 1755600000000LL;
    p.window_end_ms   = 1755600002000LL;
    p.child_count     = 2;
    p.population      = 2;
    p.resize(4);
    p.values    = {cpu, mem, 0.3, 0.2};
    p.maxima    = {0.9, 0.9, 0.7, 0.4};
    p.minima    = {0.05, 0.05, 0.0, 0.1};
    p.variances = {0.02, 0.01, 0.0, 0.0};
    return p;
}

} // namespace tsup

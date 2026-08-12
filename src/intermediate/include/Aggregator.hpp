#pragma once
#include <tbon/data/Packet.hpp>
#include <tbon/util/Config.hpp>
#include <chrono>
#include <vector>
#include <optional>

namespace tbon {


class Aggregator {
public:
    explicit Aggregator(const Config& cfg);

    std::optional<SummaryPacket> add(const LeafPacket& pkt);

    SummaryPacket flush(const std::string& self_node_id);

    bool is_window_open() const;

private:
    SummaryPacket compute(const std::string& self_node_id) const;

    int            expected_children_;
    std::chrono::milliseconds window_timeout_;
    std::vector<LeafPacket>   buffer_;
    std::chrono::steady_clock::time_point window_start_;
};

} // namespace tbon

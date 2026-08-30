#pragma once
#include <tbon/data/Packet.hpp>
#include <tbon/metrics/Vocabulary.hpp>
#include <tbon/util/Config.hpp>

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace tbon {


class Aggregator {
public:
    Aggregator(const Config& cfg, const Vocabulary& vocab);

    void add(const LeafPacket& pkt);

    void add_local(const LeafPacket& pkt);

    std::size_t contributors() const;
    std::size_t samples() const;
    bool        has_local() const;
    bool        empty() const;

    bool all_reported(std::size_t active_children) const;

    SummaryPacket close(const std::string& self_node_id,
                        long long          window_start_ms,
                        long long          window_end_ms);

    void reset();

private:

    struct Accumulator {
        std::vector<double> sums;
        std::size_t         count = 0;

        void add(const LeafPacket& pkt, std::size_t metrics);
        bool mean(std::vector<double>& out) const;
    };

    const Vocabulary*                  vocab_;
    std::map<std::string, Accumulator> children_;
    Accumulator                        local_;
    std::size_t                        samples_ = 0;

    std::vector<double>              node_mean_;
    std::vector<std::vector<double>> columns_;
};

} // namespace tbon

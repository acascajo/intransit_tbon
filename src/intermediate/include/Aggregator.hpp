#pragma once
#include <tbon/data/Packet.hpp>
#include <tbon/util/Config.hpp>

#include <cstddef>
#include <map>
#include <string>

namespace tbon {

class Aggregator {
public:
    explicit Aggregator(const Config& cfg);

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
        double cpu = 0.0, mem = 0.0, net_rx = 0.0, net_tx = 0.0;
        std::size_t count = 0;

        void add(const LeafPacket& pkt);
        bool mean(double& cpu_out, double& mem_out,
                  double& rx_out, double& tx_out) const;
    };

    std::map<std::string, Accumulator> children_;
    Accumulator                        local_;
    std::size_t                        samples_ = 0;
};

} // namespace tbon

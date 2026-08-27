#include "Aggregator.hpp"

#include <algorithm>
#include <vector>

namespace tbon {
namespace {

struct Stats {
    double mean = 0.0;
    double max  = 0.0;
    double min  = 0.0;
    double var  = 0.0;
};

Stats summarise(const std::vector<double>& values) {
    Stats out;
    if (values.empty()) return out;

    double sum = 0.0;
    out.max = values.front();
    out.min = values.front();
    for (const double v : values) {
        sum += v;
        out.max = std::max(out.max, v);
        out.min = std::min(out.min, v);
    }
    out.mean = sum / static_cast<double>(values.size());

    double squared = 0.0;
    for (const double v : values) {
        const double delta = v - out.mean;
        squared += delta * delta;
    }
    out.var = squared / static_cast<double>(values.size());
    if (out.var < 0.0) out.var = 0.0;   

    return out;
}

} // namespace


void Aggregator::Accumulator::add(const LeafPacket& pkt) {
    cpu    += pkt.cpu;
    mem    += pkt.mem;
    net_rx += pkt.net_rx;
    net_tx += pkt.net_tx;
    ++count;
}

bool Aggregator::Accumulator::mean(double& cpu_out, double& mem_out,
                                   double& rx_out, double& tx_out) const {
    if (count == 0) return false;
    const double n = static_cast<double>(count);
    cpu_out = cpu / n;
    mem_out = mem / n;
    rx_out  = net_rx / n;
    tx_out  = net_tx / n;
    return true;
}


Aggregator::Aggregator(const Config&) {}

void Aggregator::add(const LeafPacket& pkt) {
    children_[pkt.node_id].add(pkt);
    ++samples_;
}

void Aggregator::add_local(const LeafPacket& pkt) {
    local_.add(pkt);
    ++samples_;
}

std::size_t Aggregator::contributors() const {
    return children_.size();
}

std::size_t Aggregator::samples() const {
    return samples_;
}

bool Aggregator::has_local() const {
    return local_.count > 0;
}

bool Aggregator::empty() const {
    return samples_ == 0;
}

bool Aggregator::all_reported(std::size_t active_children) const {
    if (active_children == 0) return false;
    return children_.size() >= active_children;
}

SummaryPacket Aggregator::close(const std::string& self_node_id,
                                long long          window_start_ms,
                                long long          window_end_ms) {
    std::vector<double> cpu, mem, rx, tx;
    const std::size_t   population = children_.size() + (has_local() ? 1 : 0);
    cpu.reserve(population);
    mem.reserve(population);
    rx.reserve(population);
    tx.reserve(population);

    double c = 0.0, m = 0.0, r = 0.0, t = 0.0;
    for (const auto& entry : children_) {
        if (!entry.second.mean(c, m, r, t)) continue;
        cpu.push_back(c);
        mem.push_back(m);
        rx.push_back(r);
        tx.push_back(t);
    }
    if (local_.mean(c, m, r, t)) {
        cpu.push_back(c);
        mem.push_back(m);
        rx.push_back(r);
        tx.push_back(t);
    }

    const Stats cpu_stats = summarise(cpu);
    const Stats mem_stats = summarise(mem);
    const Stats rx_stats  = summarise(rx);
    const Stats tx_stats  = summarise(tx);

    SummaryPacket out;
    out.node_id         = self_node_id;
    out.timestamp_ms    = window_end_ms;
    out.window_start_ms = window_start_ms;
    out.window_end_ms   = window_end_ms;
    out.child_count     = static_cast<int>(children_.size());

    out.cpu_mean = cpu_stats.mean; out.cpu_max = cpu_stats.max; out.cpu_min = cpu_stats.min;
    out.mem_mean = mem_stats.mean; out.mem_max = mem_stats.max; out.mem_min = mem_stats.min;
    out.net_rx_mean = rx_stats.mean; out.net_rx_max = rx_stats.max; out.net_rx_min = rx_stats.min;
    out.net_tx_mean = tx_stats.mean; out.net_tx_max = tx_stats.max; out.net_tx_min = tx_stats.min;

    out.cpu_var = cpu_stats.var;
    out.mem_var = mem_stats.var;

    out.anomaly_score  = -1.0;
    out.classification = tbon::classification::kNormal;
    out.aggregation    = tbon::aggregation::kWindow;

    reset();
    return out;
}

void Aggregator::reset() {
    children_.clear();
    local_ = Accumulator{};
    samples_ = 0;
}

} // namespace tbon

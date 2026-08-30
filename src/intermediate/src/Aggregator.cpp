#include "Aggregator.hpp"

#include <algorithm>

namespace tbon {

void Aggregator::Accumulator::add(const LeafPacket& pkt, std::size_t metrics) {
    if (sums.size() != metrics) sums.assign(metrics, 0.0);
    const std::size_t n = std::min(metrics, pkt.values.size());
    for (std::size_t i = 0; i < n; ++i) sums[i] += pkt.values[i];
    ++count;
}

bool Aggregator::Accumulator::mean(std::vector<double>& out) const {
    if (count == 0) return false;
    const double n = static_cast<double>(count);
    out.assign(sums.size(), 0.0);
    for (std::size_t i = 0; i < sums.size(); ++i) out[i] = sums[i] / n;
    return true;
}


Aggregator::Aggregator(const Config&, const Vocabulary& vocab) : vocab_(&vocab) {
    node_mean_.reserve(vocab.size());
    columns_.resize(vocab.size());
}

void Aggregator::add(const LeafPacket& pkt) {
    children_[pkt.node_id].add(pkt, vocab_->size());
    ++samples_;
}

void Aggregator::add_local(const LeafPacket& pkt) {
    local_.add(pkt, vocab_->size());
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
    const std::size_t metrics = vocab_->size();
    for (auto& column : columns_) column.clear();

    for (const auto& entry : children_) {
        if (!entry.second.mean(node_mean_)) continue;
        for (std::size_t i = 0; i < metrics && i < node_mean_.size(); ++i) {
            columns_[i].push_back(node_mean_[i]);
        }
    }
    if (local_.mean(node_mean_)) {
        for (std::size_t i = 0; i < metrics && i < node_mean_.size(); ++i) {
            columns_[i].push_back(node_mean_[i]);
        }
    }

    SummaryPacket out;
    out.node_id         = self_node_id;
    out.timestamp_ms    = window_end_ms;
    out.window_start_ms = window_start_ms;
    out.window_end_ms   = window_end_ms;
    out.child_count     = static_cast<int>(children_.size());
    out.population      = static_cast<int>(children_.size() + (has_local() ? 1 : 0));
    out.resize(metrics);

    for (std::size_t i = 0; i < metrics; ++i) {
        const auto& values = columns_[i];
        if (values.empty()) continue;

        double sum = 0.0;
        double mx  = values.front();
        double mn  = values.front();
        for (const double v : values) {
            sum += v;
            mx = std::max(mx, v);
            mn = std::min(mn, v);
        }
        const double mean = sum / static_cast<double>(values.size());

       
        out.values[i] = mean;
        out.maxima[i] = mx;
        out.minima[i] = mn;


        if (vocab_->metrics()[i].variance) {
            double squared = 0.0;
            for (const double v : values) {
                const double delta = v - mean;
                squared += delta * delta;
            }
            out.variances[i] = squared / static_cast<double>(values.size());
            if (out.variances[i] < 0.0) out.variances[i] = 0.0;
        }
    }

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

#include "InferencePipeline.hpp"

#include <tbon/util/Logger.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

namespace tbon {
namespace {

const char* unavailable_reason() {
#ifdef TBON_WITH_ONNX
    // TODO(next task): build the Ort::Session here and drop this branch.
    return "ONNX session loading is not implemented yet: staying in passive mode";
#else
    return "built without ONNX Runtime: staying in passive mode";
#endif
}

double clamp01(double value) {
    if (value < 0.0) return 0.0;
    if (value > 1.0) return 1.0;
    return value;
}

bool finite_stats(const SummaryPacket& s) {
    return std::isfinite(s.cpu_mean) && std::isfinite(s.cpu_max) && std::isfinite(s.cpu_min) &&
           std::isfinite(s.mem_mean) && std::isfinite(s.mem_max) && std::isfinite(s.mem_min) &&
           std::isfinite(s.net_rx_mean) && std::isfinite(s.net_rx_max) &&
           std::isfinite(s.net_rx_min) && std::isfinite(s.net_tx_mean) &&
           std::isfinite(s.net_tx_max) && std::isfinite(s.net_tx_min) &&
           std::isfinite(s.cpu_var) && std::isfinite(s.mem_var);
}

void clamp_stats(SummaryPacket& s) {
    s.cpu_mean = clamp01(s.cpu_mean); s.cpu_max = clamp01(s.cpu_max); s.cpu_min = clamp01(s.cpu_min);
    s.mem_mean = clamp01(s.mem_mean); s.mem_max = clamp01(s.mem_max); s.mem_min = clamp01(s.mem_min);
    s.net_rx_mean = clamp01(s.net_rx_mean);
    s.net_rx_max  = clamp01(s.net_rx_max);
    s.net_rx_min  = clamp01(s.net_rx_min);
    s.net_tx_mean = clamp01(s.net_tx_mean);
    s.net_tx_max  = clamp01(s.net_tx_max);
    s.net_tx_min  = clamp01(s.net_tx_min);
    s.cpu_var = clamp01(s.cpu_var);
    s.mem_var = clamp01(s.mem_var);
}

} // namespace


const std::array<const char*, features::kCount>& features::names() {
    static const std::array<const char*, features::kCount> kNames{
        "cpu_mean", "cpu_max", "cpu_min",
        "mem_mean", "mem_max", "mem_min",
        "net_rx_mean", "net_tx_mean",
        "cpu_change_rate", "mem_change_rate",
        "cpu_var", "mem_var",
        "cpu_mem_ratio",
    };
    return kNames;
}

std::array<double, features::kCount> features::extract(const SummaryPacket& s,
                                                       const Previous&      prev) {

    const double cpu_change = prev.valid ? s.cpu_mean - prev.cpu_mean : 0.0;
    const double mem_change = prev.valid ? s.mem_mean - prev.mem_mean : 0.0;


    return std::array<double, features::kCount>{
        s.cpu_mean, s.cpu_max, s.cpu_min,
        s.mem_mean, s.mem_max, s.mem_min,
        s.net_rx_mean, s.net_tx_mean,
        cpu_change, mem_change,
        s.cpu_var, s.mem_var,
        s.cpu_mean / std::max(s.mem_mean, kRatioEpsilon),
    };
}


InferencePipeline::InferencePipeline(const Config& cfg)
    : theta_warning_(cfg.theta_warning), theta_alert_(cfg.theta_alert) {}

bool InferencePipeline::preprocess(SummaryPacket& summary, std::string* reason) {
    if (reason) reason->clear();

    if (summary.node_id.empty()) {
        if (reason) *reason = "summary without a node_id";
        return false;
    }
    if (!finite_stats(summary)) {
        if (reason) *reason = "summary carries a non-finite statistic";
        return false;
    }
    if (summary.window_end_ms < summary.window_start_ms) {
        if (reason) *reason = "aggregation window ends before it starts";
        return false;
    }
    if (summary.child_count < 0) {
        if (reason) *reason = "negative child_count";
        return false;
    }


    clamp_stats(summary);
    return true;
}

std::array<double, features::kCount>
InferencePipeline::build_features(const SummaryPacket& summary) const {
    features::Previous prev;
    const auto it = history_.find(summary.node_id);
    if (it != history_.end()) prev = it->second;
    return features::extract(summary, prev);
}

void InferencePipeline::remember(const SummaryPacket& summary) {
    features::Previous prev;
    prev.valid    = true;
    prev.cpu_mean = summary.cpu_mean;
    prev.mem_mean = summary.mem_mean;
    history_[summary.node_id] = prev;
}

void InferencePipeline::forget() {
    history_.clear();
}

classification::Label InferencePipeline::classify(double score) const {
    if (score >= theta_alert_)   return classification::Label::ALERT;
    if (score >= theta_warning_) return classification::Label::WARNING;
    return classification::Label::NORMAL;
}

bool InferencePipeline::is_active() const {
#ifdef TBON_WITH_ONNX
    return model_loaded_;
#else
    return false;
#endif
}

std::optional<InferenceResult> InferencePipeline::run(const SummaryPacket& summary) {
    SummaryPacket staged = summary;
    std::string   reason;
    if (!preprocess(staged, &reason)) {
        TBON_LOG_WARN("inference skipped: " << reason);
        return std::nullopt;
    }

    if (!is_active()) {
        remember(staged);
        return std::nullopt;
    }


    const auto vector = build_features(staged);
    remember(staged);

    // TODO(next task): feed `vector` to the ONNX session and score it.
    (void)vector;
    return std::nullopt;
}


bool InferencePipeline::load_model(const std::string& onnx_path, std::string* error) {
    (void)onnx_path;
    if (error) *error = unavailable_reason();
    return false;
}

bool InferencePipeline::load_model(const std::vector<uint8_t>& onnx_bytes, std::string* error) {
    (void)onnx_bytes;
    if (error) *error = unavailable_reason();
    return false;
}

} // namespace tbon

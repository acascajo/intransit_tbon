#include "PlantMetricsSource.hpp"

#include <chrono>
#include <functional>

namespace plant {
namespace {

long long wall_clock_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

} // namespace


PlantMetricsSource::PlantMetricsSource(const tbon::Vocabulary& vocab,
                                      const std::string& node_id)
    : state_(std::hash<std::string>{}(node_id) * 6364136223846793005ULL +
             1442695040888963407ULL) {
    metrics_ = vocab.size();

    const auto inlet    = vocab.index_of("temp_inlet");
    const auto core     = vocab.index_of("temp_core");
    const auto outlet   = vocab.index_of("temp_outlet");
    const auto flow     = vocab.index_of("flow_rate");
    const auto pressure = vocab.index_of("pressure");

    usable_ = inlet && core && outlet && flow && pressure;
    if (!usable_) {
        last_error_ = "vocabulary '" + vocab.name() + "' does not declare the five metrics "
                      "this source produces (temp_inlet, temp_core, temp_outlet, "
                      "flow_rate, pressure)";
        return;
    }
    i_inlet_    = *inlet;
    i_core_     = *core;
    i_outlet_   = *outlet;
    i_flow_     = *flow;
    i_pressure_ = *pressure;

    const double offset = static_cast<double>((state_ >> 40) & 0xFF) / 255.0 - 0.5;
    inlet_    += offset * 7.0;
    core_     += offset * 11.0;
    outlet_   += offset * 9.0;
    flow_     += offset * 34.0;
    pressure_ += offset * 0.9;
}

double PlantMetricsSource::next(double current, double drift, double low, double high) {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    const double unit  = static_cast<double>((state_ >> 33) & 0xFFFFFF) / 16777215.0;
    const double moved = current + (unit - 0.5) * 2.0 * drift;
    if (moved < low) return low;
    if (moved > high) return high;
    return moved;
}

bool PlantMetricsSource::read(tbon::MetricSample& out) {
    out.prepare(metrics_);
    out.timestamp_ms = wall_clock_ms();
    if (!usable_) return false;

    if (upset_) {
        core_     = next(core_, 3.0, 96.0, 128.0);
        outlet_   = next(outlet_, 2.0, 88.0, 115.0);
        inlet_    = next(inlet_, 1.0, 38.0, 46.0);
        flow_     = next(flow_, 6.0, 8.0, 26.0);
        pressure_ = next(pressure_, 0.4, 0.6, 1.6);
    } else {
        inlet_    = next(inlet_, 0.6, 36.0, 46.0);
        core_     = next(core_, 1.2, 55.0, 74.0);
        outlet_   = next(outlet_, 0.9, 46.0, 61.0);
        flow_     = next(flow_, 4.0, 96.0, 148.0);
        pressure_ = next(pressure_, 0.15, 3.6, 4.9);
    }

    out.values[i_inlet_]    = inlet_;
    out.values[i_core_]     = core_;
    out.values[i_outlet_]   = outlet_;
    out.values[i_flow_]     = flow_;
    out.values[i_pressure_] = pressure_;
    return true;
}

} // namespace plant

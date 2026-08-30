#pragma once
#include <tbon/metrics/IMetricsSource.hpp>
#include <tbon/metrics/Vocabulary.hpp>

#include <cstdint>
#include <string>

namespace plant {


class PlantMetricsSource final : public tbon::IMetricsSource {
public:

    PlantMetricsSource(const tbon::Vocabulary& vocab, const std::string& node_id);

    bool        read(tbon::MetricSample& out) override;
    std::string name() const override { return "plant"; }

    bool               usable() const { return usable_; }
    const std::string& last_error() const { return last_error_; }

    void set_upset(bool upset) { upset_ = upset; }

private:
    double next(double current, double drift, double low, double high);

    bool        usable_ = false;
    std::string last_error_;
    std::size_t metrics_ = 0;
    std::size_t i_inlet_ = 0, i_core_ = 0, i_outlet_ = 0, i_flow_ = 0, i_pressure_ = 0;

    uint64_t state_;
    bool     upset_ = false;

    double inlet_    = 41.0;  
    double core_     = 63.0;   
    double outlet_   = 52.0;   
    double flow_     = 120.0;  
    double pressure_ = 4.2;    
};

} // namespace plant

#pragma once
#include "IMetricsSource.hpp"
#include <functional>
#include <string>
#include <string_view>

namespace tbon {


struct CpuTimes {
    long long idle  = 0;   
    long long total = 0;   
};

struct NetCounters {
    long long rx_bytes = 0;
    long long tx_bytes = 0;
};


namespace proc_parse {

bool cpu_times(std::string_view proc_stat, CpuTimes& out);

bool mem_usage(std::string_view proc_meminfo, double& fraction);

bool net_counters(std::string_view proc_net_dev, std::string_view iface, NetCounters& out);

} // namespace proc_parse


class ProcMetricsSource final : public IMetricsSource {
public:

    explicit ProcMetricsSource(std::string net_iface = "eth0",
                               std::string proc_root = "/proc");

    bool read(MetricSample& out) override;
    std::string name() const override { return "proc"; }

    const std::string& last_error() const noexcept { return last_error_; }

    bool primed() const noexcept { return have_prev_cpu_ && have_prev_net_; }

    void reset() noexcept;

    using ClockFn = std::function<long long()>;
    void set_clock(ClockFn clock);

private:
    std::string iface_;
    std::string stat_path_;
    std::string meminfo_path_;
    std::string netdev_path_;

    long long prev_idle_   = 0;
    long long prev_total_  = 0;
    long long prev_rx_bytes_ = 0;
    long long prev_tx_bytes_ = 0;
    long long prev_ts_ms_    = 0;
    bool      have_prev_cpu_ = false;
    bool      have_prev_net_ = false;

    ClockFn     clock_;
    std::string buf_;        
    std::string last_error_;
    bool        error_is_priming_ = false;

    bool read_cpu(double& cpu_fraction);
    bool read_mem(double& mem_fraction);
    bool read_net(double& rx_bps, double& tx_bps);

    bool slurp(const std::string& path);

    bool fail(std::string msg);

    bool note_priming(std::string msg);
};

} // namespace tbon
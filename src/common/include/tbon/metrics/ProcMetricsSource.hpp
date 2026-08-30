#pragma once
#include "IMetricsSource.hpp"
#include "Vocabulary.hpp"
#include <functional>
#include <optional>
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

std::optional<long long> parse_link_speed_mbps(std::string_view text);

std::optional<std::string> link_speed_advice(double ceiling_bytes_per_s,
                                             long long link_speed_mbps);

} // namespace proc_parse


class ProcMetricsSource final : public IMetricsSource {
public:


    explicit ProcMetricsSource(const Vocabulary& vocab,
                               std::string       net_iface = "",
                               std::string       proc_root = "/proc",
                               std::string       sys_root  = "/sys");

    bool usable() const noexcept { return usable_; }

    bool read(MetricSample& out) override;
    std::string name() const override { return "proc"; }

    const std::string& last_error() const noexcept { return last_error_; }

    bool primed() const noexcept { return have_prev_cpu_ && have_prev_net_; }

    void reset() noexcept;

    using ClockFn = std::function<long long()>;
    void set_clock(ClockFn clock);

private:
    bool        usable_  = false;
    std::size_t metrics_ = 0;
    std::size_t i_cpu_ = 0, i_mem_ = 0, i_rx_ = 0, i_tx_ = 0;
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

    void advise_on_link_speed(const Vocabulary& vocab, const std::string& sys_root);

    bool read_cpu(double& cpu_fraction);
    bool read_mem(double& mem_fraction);
    bool read_net(double& rx_bps, double& tx_bps);

    bool slurp(const std::string& path);

    bool fail(std::string msg);

    bool note_priming(std::string msg);
};

} // namespace tbon
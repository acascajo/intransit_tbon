#pragma once
#include <tbon/data/Packet.hpp>
#include <tbon/metrics/IMetricsSource.hpp>
#include <tbon/net/TcpClient.hpp>
#include <tbon/util/Config.hpp>
#include <boost/asio.hpp>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace tbon {

namespace leaf {


double normalise_rate(double bytes_per_second, long long max_bits_per_second);

std::optional<long long> parse_link_speed_mbps(std::string_view text);


std::optional<std::string> link_speed_advice(long long configured_bps,
                                             long long link_speed_mbps);

} // namespace leaf


class LeafNode {
public:
    struct Stats {
        uint64_t samples_read      = 0;
        uint64_t samples_discarded = 0;
        uint64_t packets_queued    = 0;
        uint64_t packets_refused   = 0;
    };

    LeafNode(const Config& cfg, std::unique_ptr<IMetricsSource> source);
    ~LeafNode();

    LeafNode(const LeafNode&)            = delete;
    LeafNode& operator=(const LeafNode&) = delete;


    void run();
    void stop();


    std::optional<LeafPacket> build_sample();


    void check_link_speed();

    void  set_sys_root(std::string root);
    Stats stats() const;

private:
    void schedule_sample();
    void on_sample(const boost::system::error_code& ec);

    Config                          cfg_;
    std::unique_ptr<IMetricsSource> source_;
    boost::asio::io_context         ioc_;
    boost::asio::steady_timer       timer_;
    boost::asio::signal_set         signals_;
    TcpClient                       parent_;
    std::atomic<bool>               running_{false};
    std::string                     sys_root_ = "/sys";
    std::chrono::steady_clock::time_point next_tick_;

    std::atomic<uint64_t> samples_read_{0};
    std::atomic<uint64_t> samples_discarded_{0};
    std::atomic<uint64_t> packets_queued_{0};
    std::atomic<uint64_t> packets_refused_{0};
};

} // namespace tbon

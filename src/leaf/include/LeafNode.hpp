#pragma once
#include <tbon/data/Packet.hpp>
#include <tbon/metrics/IMetricsSource.hpp>
#include <tbon/metrics/Vocabulary.hpp>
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


double normalise(double value, double ceiling);

} // namespace leaf


class LeafNode {
public:
    struct Stats {
        uint64_t samples_read      = 0;
        uint64_t samples_discarded = 0;
        uint64_t packets_queued    = 0;
        uint64_t packets_refused   = 0;
    };

    LeafNode(const Config& cfg, Vocabulary vocab, std::unique_ptr<IMetricsSource> source);
    ~LeafNode();

    LeafNode(const LeafNode&)            = delete;
    LeafNode& operator=(const LeafNode&) = delete;


    void run();
    void stop();


    std::optional<LeafPacket> build_sample();


    Stats             stats() const;
    const Vocabulary& vocabulary() const { return vocab_; }

private:
    void schedule_sample();
    void on_sample(const boost::system::error_code& ec);

    Config                          cfg_;
    Vocabulary                      vocab_;
    std::unique_ptr<IMetricsSource> source_;
    MetricSample                    sample_;   // reused, so values allocates once
    boost::asio::io_context         ioc_;
    boost::asio::steady_timer       timer_;
    boost::asio::signal_set         signals_;
    TcpClient                       parent_;
    std::atomic<bool>               running_{false};
    std::chrono::steady_clock::time_point next_tick_;

    std::atomic<uint64_t> samples_read_{0};
    std::atomic<uint64_t> samples_discarded_{0};
    std::atomic<uint64_t> packets_queued_{0};
    std::atomic<uint64_t> packets_refused_{0};
};

} // namespace tbon

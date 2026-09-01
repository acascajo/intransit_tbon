#pragma once
#include "Aggregator.hpp"
#include <tbon/metrics/Vocabulary.hpp>
#include "InferencePipeline.hpp"

#include <tbon/metrics/IMetricsSource.hpp>
#include <tbon/net/TcpClient.hpp>
#include <tbon/net/TcpServer.hpp>
#include <tbon/util/Config.hpp>

#include <boost/asio.hpp>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace tbon {

namespace report {

SummaryPacket consolidate(const Vocabulary&                 vocab,
                          const std::vector<SummaryPacket>& windows,
                          const std::string&                self_node_id);

} // namespace report


class IntermediateNode {
public:
    struct Stats {
        uint64_t child_samples      = 0;
        uint64_t child_summaries    = 0;
        uint64_t rejected           = 0;   
        uint64_t unexpected         = 0;   
        uint64_t windows_closed     = 0;
        uint64_t windows_early      = 0;   
        uint64_t windows_empty      = 0;   
        uint64_t windows_childless  = 0;   
        uint64_t windows_narrow     = 0;   
        uint64_t windows_wide       = 0;  
        uint64_t local_discarded    = 0;
        uint64_t alerts_forwarded   = 0;   
        uint64_t reports_sent       = 0;
        uint64_t models_applied     = 0;
        uint64_t models_relayed     = 0;
        uint64_t model_requests     = 0;   
    };

    IntermediateNode(const Config& cfg, Vocabulary vocab,
                     std::unique_ptr<IMetricsSource> source);
    ~IntermediateNode();

    IntermediateNode(const IntermediateNode&)            = delete;
    IntermediateNode& operator=(const IntermediateNode&) = delete;

    bool start(std::string* error = nullptr);
    void run();
    void stop();

 
    void handle_child_message(const std::string& child_id, MsgType type,
                              const std::string& payload);


    std::optional<SummaryPacket> close_window(bool early = false);

    std::optional<SummaryPacket> flush_report();

    bool apply_model(const std::string& model_payload);

    uint16_t           listen_port() const;
    Stats              stats() const;
    const Vocabulary&  vocabulary() const { return vocab_; }
    Aggregator&        aggregator() { return aggregator_; }
    InferencePipeline& pipeline()   { return pipeline_; }
    std::size_t        buffered_reports() const;

private:
    void schedule_window();
    void on_window_timer(const boost::system::error_code& ec);
    void schedule_report();
    void on_report_timer(const boost::system::error_code& ec);
    void await_signals();

    void on_parent_message(MsgType type, const std::string& payload);
    void on_parent_connected();

    void dispatch(SummaryPacket summary);
    void buffer_or_send(SummaryPacket summary);
    void raise_child_verdict(const SummaryPacket& child);
    void send_up(const SummaryPacket& summary, MsgType type, TcpClient::Priority priority);
    std::optional<LeafPacket> sample_local();
    void maybe_close_early();
    long long now_ms() const;

    Config                          cfg_;
    Vocabulary                      vocab_;
    std::unique_ptr<IMetricsSource> source_;
    MetricSample                    sample_;   // reused, so values allocates once
    boost::asio::io_context         ioc_;
    boost::asio::steady_timer       window_timer_;
    boost::asio::steady_timer       report_timer_;
    boost::asio::signal_set         signals_;
    TcpServer                       server_;
    TcpClient                       parent_;
    Aggregator                      aggregator_;
    InferencePipeline               pipeline_;

    mutable std::mutex         mutex_;
    long long                  window_start_ms_ = 0;
    std::vector<SummaryPacket> report_buffer_;
    std::string                model_payload_;


    tbon::classification::Label child_verdict_ = tbon::classification::Label::NORMAL;
    double                      child_score_   = -1.0;

    std::atomic<bool> running_{false};
    std::atomic<bool> started_{false};
    std::atomic<bool> childless_{false};
    std::atomic<bool> narrow_{false};
    std::atomic<bool> wide_{false};

    std::atomic<uint64_t> child_samples_{0};
    std::atomic<uint64_t> child_summaries_{0};
    std::atomic<uint64_t> rejected_{0};
    std::atomic<uint64_t> unexpected_{0};
    std::atomic<uint64_t> windows_closed_{0};
    std::atomic<uint64_t> windows_early_{0};
    std::atomic<uint64_t> windows_empty_{0};
    std::atomic<uint64_t> windows_childless_{0};
    std::atomic<uint64_t> windows_narrow_{0};
    std::atomic<uint64_t> windows_wide_{0};
    std::atomic<uint64_t> local_discarded_{0};
    std::atomic<uint64_t> alerts_forwarded_{0};
    std::atomic<uint64_t> reports_sent_{0};
    std::atomic<uint64_t> models_applied_{0};
    std::atomic<uint64_t> models_relayed_{0};
    std::atomic<uint64_t> model_requests_{0};
};

} // namespace tbon

#pragma once
#include "AlertStore.hpp"
#include <tbon/metrics/Vocabulary.hpp>

#include <tbon/net/TcpServer.hpp>
#include <tbon/util/Config.hpp>

#include <boost/asio.hpp>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>

namespace tbon {


class RootNode {
public:
    struct Stats {
        uint64_t alerts_recorded    = 0;
        uint64_t summaries_recorded = 0;
        uint64_t rejected           = 0;  
        uint64_t unexpected         = 0;   
        uint64_t persist_failures   = 0;
        uint64_t models_published   = 0;
        uint64_t model_requests     = 0;   
    };

    RootNode(const Config& cfg, Vocabulary vocab);
    ~RootNode();

    RootNode(const RootNode&)            = delete;
    RootNode& operator=(const RootNode&) = delete;

    bool start(std::string* error = nullptr);

    void run();
    void stop();

    std::optional<std::size_t> publish_model(const std::string& onnx_path,
                                             std::string*       error = nullptr);

    void handle_message(const std::string& child_id, MsgType type,
                        const std::string& payload);

    uint16_t    listen_port() const;
    Stats       stats() const;
    AlertStore&       store() { return store_; }
    const Vocabulary& vocabulary() const { return vocab_; }

private:
    void route(const std::string& child_id, const SummaryPacket& pkt, MsgType type);
    void await_signals();
    void await_hangup();

    Config                  cfg_;
    Vocabulary              vocab_;
    boost::asio::io_context ioc_;
    boost::asio::signal_set signals_;
    boost::asio::signal_set hangup_;
    TcpServer               server_;
    AlertStore              store_;
    mutable std::mutex model_mutex_;
    std::string        model_payload_;

    std::atomic<bool>       running_{false};
    std::atomic<bool>       started_{false};

    std::atomic<uint64_t> alerts_recorded_{0};
    std::atomic<uint64_t> summaries_recorded_{0};
    std::atomic<uint64_t> rejected_{0};
    std::atomic<uint64_t> unexpected_{0};
    std::atomic<uint64_t> persist_failures_{0};
    std::atomic<uint64_t> models_published_{0};
    std::atomic<uint64_t> model_requests_{0};
};

} // namespace tbon
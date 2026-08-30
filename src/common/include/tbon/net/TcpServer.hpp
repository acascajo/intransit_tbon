#pragma once
#include <tbon/net/Framing.hpp>

#include <boost/asio.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tbon {

namespace net {

std::string hello_payload(const std::string& node_id, const std::string& vocabulary);
void        split_hello(const std::string& payload, std::string& node_id,
                        std::string& vocabulary);

} // namespace net


struct ServerOptions {
    uint16_t port = 9000;

    uint32_t max_message_bytes = framing::kDefaultMaxMessageBytes;

    std::chrono::milliseconds child_timeout{5000};

    std::size_t max_queued_per_child = 32;

    // 0 -> sin límite.
    std::size_t max_connections = 0;

    std::string vocabulary;
};


class TcpServer {
public:
    using MessageHandler = std::function<void(const std::string& child_id,
                                              MsgType type,
                                              const std::string& payload)>;
    using ErrorHandler = std::function<void(const std::string& reason)>;


    using Clock = std::function<long long()>;

    struct ChildInfo {
        std::string child_id;
        std::string remote_endpoint;
        long long   last_seen_ms = 0;
        bool        connected    = false;
        bool        active       = false;   
    };

    TcpServer(boost::asio::io_context& ioc, ServerOptions opts, MessageHandler handler);
    ~TcpServer();

    TcpServer(const TcpServer&)            = delete;
    TcpServer& operator=(const TcpServer&) = delete;

    void set_error_handler(ErrorHandler handler);
    void set_clock(Clock clock);

    bool start();
    void stop();

    uint16_t local_port() const;

    std::vector<std::string> active_children() const;
    std::size_t              active_child_count() const;

    std::vector<ChildInfo> children() const;
    std::size_t            connection_count() const;

    bool        send_to(const std::string& child_id, MsgType type, const std::string& payload);
    std::size_t broadcast(MsgType type, const std::string& payload);

    std::string last_error() const;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace tbon

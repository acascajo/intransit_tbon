#pragma once
#include <tbon/net/Framing.hpp>

#include <boost/asio.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace tbon {

struct ClientOptions {
    std::string node_id;

    std::string vocabulary;

    std::string host;
    uint16_t    port = 9000;

    uint32_t max_message_bytes = framing::kDefaultMaxMessageBytes;

    std::chrono::milliseconds backoff_initial{500};
    std::chrono::milliseconds backoff_max{30000};

    int max_send_attempts = 3;

    std::size_t max_queued_messages = 64;
};

class TcpClient {
public:
    enum class Priority { Normal, Immediate };

    using MessageHandler = std::function<void(MsgType, const std::string& payload)>;
    using ErrorHandler   = std::function<void(const std::string& reason)>;
    using ConnectHandler = std::function<void()>;

    struct Stats {
        uint64_t    sent       = 0;
        uint64_t    received   = 0;
        uint64_t    dropped    = 0;  
        uint64_t    reconnects = 0;   
        std::size_t queued     = 0;
    };

    TcpClient(boost::asio::io_context& ioc, ClientOptions opts);
    ~TcpClient();

    TcpClient(const TcpClient&)            = delete;
    TcpClient& operator=(const TcpClient&) = delete;

    void set_message_handler(MessageHandler handler);
    void set_error_handler(ErrorHandler handler);
    void set_connect_handler(ConnectHandler handler);

    void connect();
    void disconnect();

    bool send(MsgType type, std::string payload, Priority priority = Priority::Normal);

    bool        is_connected() const;
    std::string last_error() const;
    Stats       stats() const;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace tbon

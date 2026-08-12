#pragma once
#include <boost/asio.hpp>
#include <functional>
#include <string>
#include <memory>

namespace tbon {


class TcpServer {
public:
    using MessageHandler = std::function<void(const std::string& peer_id,
                                              const std::string& json_payload)>;

    TcpServer(boost::asio::io_context& ioc, uint16_t port, MessageHandler handler);

    void start();
    void stop();

private:
    void accept_next();

    boost::asio::ip::tcp::acceptor acceptor_;
    MessageHandler handler_;
};

} // namespace tbon

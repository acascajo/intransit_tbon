#pragma once
#include <boost/asio.hpp>
#include <string>

namespace tbon {


class TcpClient {
public:
    TcpClient(boost::asio::io_context& ioc,
              std::string host,
              uint16_t    port);

    void send(const std::string& json_payload);

    void connect();
    void disconnect();
    bool is_connected() const;

private:
    void do_connect();
    void do_write();

    boost::asio::ip::tcp::socket  socket_;
    boost::asio::ip::tcp::resolver resolver_;
    std::string host_;
    uint16_t    port_;

    std::string  write_buffer_;
    bool         connected_ = false;
};

} // namespace tbon

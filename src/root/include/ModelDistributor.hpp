#pragma once
#include <tbon/net/TcpClient.hpp>
#include <tbon/data/Packet.hpp>
#include <boost/asio.hpp>
#include <string>
#include <vector>
#include <map>

namespace tbon {

class ModelDistributor {
public:
    ModelDistributor(boost::asio::io_context& ioc);

    void register_peer(const std::string& node_id, const std::string& host, uint16_t port);
    void distribute(const std::string& onnx_path);

private:
    boost::asio::io_context& ioc_;

    struct Peer { std::string host; uint16_t port; };
    std::map<std::string, Peer> peers_;
};

} // namespace tbon

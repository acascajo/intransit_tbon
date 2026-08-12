#pragma once
#include "AlertStore.hpp"
#include "ModelDistributor.hpp"
#include <tbon/net/TcpServer.hpp>
#include <tbon/util/Config.hpp>
#include <boost/asio.hpp>

namespace tbon {

class RootNode {
public:
    explicit RootNode(const Config& cfg);

    void run();
    void stop();

private:
    void on_message(const std::string& peer_id, const std::string& json);
    void handle_alert  (const SummaryPacket& pkt);
    void handle_summary(const SummaryPacket& pkt);
    void handle_model_request(const std::string& peer_id,
                              const std::string& host, uint16_t port);

    Config              cfg_;
    boost::asio::io_context ioc_;
    TcpServer           server_;
    AlertStore          store_;
    ModelDistributor    distributor_;
};

} // namespace tbon

#pragma once
#include "Aggregator.hpp"
#include "InferencePipeline.hpp"
#include <tbon/metrics/IMetricsSource.hpp>
#include <tbon/net/TcpServer.hpp>
#include <tbon/net/TcpClient.hpp>
#include <tbon/util/Config.hpp>
#include <boost/asio.hpp>
#include <memory>
#include <vector>

namespace tbon {

class IntermediateNode {
public:
    IntermediateNode(const Config& cfg, std::unique_ptr<IMetricsSource> source);

    void run();
    void stop();

    void update_model(const std::vector<uint8_t>& onnx_bytes);

private:
    void on_child_message(const std::string& peer_id, const std::string& json);
    void on_window_timeout(const boost::system::error_code& ec);
    void on_local_sample(const boost::system::error_code& ec);
    void dispatch_summary(SummaryPacket summary);

    Config                          cfg_;
    std::unique_ptr<IMetricsSource> source_;
    boost::asio::io_context         ioc_;
    boost::asio::steady_timer       window_timer_;
    boost::asio::steady_timer       sample_timer_;
    boost::asio::steady_timer       report_timer_;
    TcpServer                       server_;
    TcpClient                       parent_;
    Aggregator                      aggregator_;
    InferencePipeline               pipeline_;

    std::vector<SummaryPacket>      periodic_buffer_;
};

} // namespace tbon

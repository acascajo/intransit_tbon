#pragma once
#include <tbon/metrics/IMetricsSource.hpp>
#include <tbon/net/TcpClient.hpp>
#include <tbon/util/Config.hpp>
#include <boost/asio.hpp>
#include <memory>

namespace tbon {

class LeafNode {
public:
    LeafNode(const Config& cfg, std::unique_ptr<IMetricsSource> source);

    void run();   
    void stop();

private:
    void schedule_sample();
    void on_sample(const boost::system::error_code& ec);

    Config                         cfg_;
    std::unique_ptr<IMetricsSource> source_;
    boost::asio::io_context        ioc_;
    boost::asio::steady_timer      timer_;
    TcpClient                      parent_;
    bool                           running_ = false;
};

} // namespace tbon

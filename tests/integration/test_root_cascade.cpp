#include <gtest/gtest.h>

#include "support/Metrics.hpp"

#include <RootNode.hpp>
#include <tbon/net/TcpClient.hpp>
#include <tbon/util/Logger.hpp>

#include <boost/asio.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace tbon;
using namespace std::chrono_literals;
using nlohmann::json;

namespace asio = boost::asio;

namespace {

constexpr long long kSomeTimestamp = 1755600000000LL;

template <typename Predicate>
bool wait_for(Predicate predicate, std::chrono::milliseconds budget = 5000ms) {
    const auto deadline = std::chrono::steady_clock::now() + budget;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return predicate();
}

SummaryPacket make_summary(const std::string& node_id,
                           const char*        label,
                           double             score) {
    SummaryPacket p;
    p.resize(tsup::sys().size());
    p.node_id         = node_id;
    p.timestamp_ms    = kSomeTimestamp;
    p.window_start_ms = kSomeTimestamp - 2000;
    p.window_end_ms   = kSomeTimestamp;
    p.child_count     = 2;
    p.population      = 2;
    p.values[tsup::CPU] = 0.4; p.maxima[tsup::CPU] = 0.9; p.minima[tsup::CPU] = 0.1;
    p.values[tsup::MEM] = 0.5; p.maxima[tsup::MEM] = 0.6; p.minima[tsup::MEM] = 0.2;
    p.values[tsup::RX] = 0.3; p.maxima[tsup::RX] = 0.7; p.minima[tsup::RX] = 0.0;
    p.values[tsup::TX] = 0.2; p.maxima[tsup::TX] = 0.4; p.minima[tsup::TX] = 0.1;
    p.anomaly_score  = score;
    p.classification = label;
    return p;
}

std::vector<json> read_records(const std::string& path) {
    std::vector<json> records;
    std::ifstream in(path, std::ios::binary);
    for (std::string line; std::getline(in, line); ) {
        if (line.empty()) continue;
        json parsed = json::parse(line, nullptr, false);
        EXPECT_FALSE(parsed.is_discarded()) << "unparseable line: [" << line << "]";
        if (!parsed.is_discarded()) records.push_back(std::move(parsed));
    }
    return records;
}

ClientOptions child_options(const std::string& node_id, uint16_t port) {
    ClientOptions opts;
    opts.node_id         = node_id;
    opts.host            = "127.0.0.1";
    opts.port            = port;
    opts.backoff_initial = 20ms;
    opts.backoff_max     = 80ms;
    opts.vocabulary      = tsup::sys().id();
    return opts;
}

class RootCascadeTest : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        path_  = ::testing::TempDir() + "tbon_cascade_" + info->name() + ".jsonl";
        model_ = ::testing::TempDir() + "tbon_cascade_" + info->name() + ".onnx";
        std::remove(path_.c_str());
        std::remove(model_.c_str());
        Logger::set_level(LogLevel::OFF);
    }

    void TearDown() override {
        Logger::set_level(LogLevel::INFO);
        std::remove(path_.c_str());
        std::remove(model_.c_str());
    }

    Config root_config() const {
        Config cfg;
        cfg.node_id              = "root";
        cfg.listen_port          = 0;        
        cfg.alert_log_path       = path_;
        cfg.alert_log_warn_bytes = 0;
        cfg.child_timeout        = 2000ms;
        return cfg;
    }

    std::string path_;
    std::string model_;
};

} // namespace


TEST_F(RootCascadeTest, PersistsBothNaturesArrivingOverASocket) {
    RootNode node(root_config(), tsup::sys());
    std::string error;
    ASSERT_TRUE(node.start(&error)) << error;

    const uint16_t port = node.listen_port();
    ASSERT_NE(port, 0);

    std::thread runner([&node] { node.run(); });

    asio::io_context ioc;
    auto             guard = asio::make_work_guard(ioc);
    TcpClient        child(ioc, child_options("intermediate-01", port));
    std::thread      io([&ioc] { ioc.run(); });

    child.connect();
    ASSERT_TRUE(wait_for([&child] { return child.is_connected(); }));

    const auto summary = make_summary("intermediate-01", classification::kNormal, -1.0);
    const auto alert   = make_summary("intermediate-01", classification::kAlert, 0.97);

    ASSERT_TRUE(child.send(MsgType::SUMMARY, summary.to_string(tsup::sys())));
    ASSERT_TRUE(child.send(MsgType::ALERT, alert.to_string(tsup::sys()), TcpClient::Priority::Immediate));

    ASSERT_TRUE(wait_for([&node] {
        const auto s = node.stats();
        return s.summaries_recorded == 1 && s.alerts_recorded == 1;
    })) << "the root did not persist both packets";

    child.disconnect();
    node.stop();
    runner.join();
    guard.reset();
    ioc.stop();
    io.join();

    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), 2u);

    std::size_t alerts = 0, summaries = 0;
    for (const auto& r : records) {
        EXPECT_EQ(r["schema"], alert_store::kSchemaVersion);
        if (r["kind"] == alert_store::kAlertKind)   ++alerts;
        if (r["kind"] == alert_store::kSummaryKind) ++summaries;
    }
    EXPECT_EQ(alerts, 1u);
    EXPECT_EQ(summaries, 1u);
}

TEST_F(RootCascadeTest, BroadcastsTheModelToItsChildren) {
    const std::string payload(4096, '\x17');
    {
        std::ofstream out(model_, std::ios::binary);
        out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }

    RootNode node(root_config(), tsup::sys());
    std::string error;
    ASSERT_TRUE(node.start(&error)) << error;

    std::thread runner([&node] { node.run(); });

    asio::io_context ioc;
    auto             guard = asio::make_work_guard(ioc);
    TcpClient        child(ioc, child_options("intermediate-01", node.listen_port()));

    std::mutex               mu;
    std::vector<std::string> models;
    child.set_message_handler([&](MsgType type, const std::string& body) {
        if (type != MsgType::MODEL_UPDATE) return;
        std::lock_guard<std::mutex> lock(mu);
        models.push_back(body);
    });

    std::thread io([&ioc] { ioc.run(); });

    child.connect();
    ASSERT_TRUE(wait_for([&child] { return child.is_connected(); }));

    const auto hello = make_summary("intermediate-01", classification::kNormal, -1.0);
    ASSERT_TRUE(child.send(MsgType::SUMMARY, hello.to_string(tsup::sys())));
    ASSERT_TRUE(wait_for([&node] { return node.stats().summaries_recorded == 1; }));

    const auto reached = node.publish_model(model_, &error);
    ASSERT_TRUE(reached.has_value()) << error;
    EXPECT_EQ(*reached, 1u);
    EXPECT_EQ(node.stats().models_published, 1u);

    ASSERT_TRUE(wait_for([&] {
        std::lock_guard<std::mutex> lock(mu);
        return !models.empty();
    })) << "the child never received a MODEL_UPDATE";

    child.disconnect();
    node.stop();
    runner.join();
    guard.reset();
    ioc.stop();
    io.join();

    std::lock_guard<std::mutex> lock(mu);
    ASSERT_FALSE(models.empty());

    const auto pkt = ModelPacket::from_string(models.front(), &error);
    ASSERT_TRUE(pkt.has_value()) << error;
    EXPECT_TRUE(pkt->verify()) << "the model arrived corrupted";
    ASSERT_EQ(pkt->onnx_bytes.size(), payload.size());
    EXPECT_EQ(std::string(pkt->onnx_bytes.begin(), pkt->onnx_bytes.end()), payload);
    EXPECT_FALSE(pkt->version.empty());
}
#include <gtest/gtest.h>

#include "support/Metrics.hpp"

#include <IntermediateNode.hpp>
#include <RootNode.hpp>
#include <tbon/net/TcpClient.hpp>
#include <tbon/util/Logger.hpp>

#include <boost/asio.hpp>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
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
constexpr long long kGigabit       = 1000000000LL;

template <typename Predicate>
bool wait_for(Predicate predicate, std::chrono::milliseconds budget = 5000ms) {
    const auto deadline = std::chrono::steady_clock::now() + budget;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return predicate();
}


class RunningNode {
public:
    template <typename Node>
    explicit RunningNode(Node& node)
        : stop_([&node] { node.stop(); }), thread_([&node] { node.run(); }) {}

    ~RunningNode() { stop_and_join(); }

    void stop_and_join() {
        if (!thread_.joinable()) return;
        stop_();
        thread_.join();
    }

    RunningNode(const RunningNode&)            = delete;
    RunningNode& operator=(const RunningNode&) = delete;

private:
    std::function<void()> stop_;
    std::thread           thread_;
};

class RunningLoop {
public:
    explicit RunningLoop(asio::io_context& ioc)
        : ioc_(ioc), guard_(asio::make_work_guard(ioc)), thread_([&ioc] { ioc.run(); }) {}

    ~RunningLoop() { stop_and_join(); }

    void stop_and_join() {
        if (!thread_.joinable()) return;
        guard_.reset();
        ioc_.stop();
        thread_.join();
    }

    RunningLoop(const RunningLoop&)            = delete;
    RunningLoop& operator=(const RunningLoop&) = delete;

private:
    asio::io_context&                                          ioc_;
    asio::executor_work_guard<asio::io_context::executor_type>  guard_;
    std::thread                                                thread_;
};

class SteadySource : public IMetricsSource {
public:
    SteadySource(double cpu, double mem) : cpu_(cpu), mem_(mem) {}

    bool read(MetricSample& out) override {
        out.prepare(tsup::sys().size());
        out.values[tsup::CPU]          = cpu_;
        out.values[tsup::MEM]          = mem_;
        out.values[tsup::RX] = 0.0;
        out.values[tsup::TX] = 0.0;
        out.timestamp_ms       = kSomeTimestamp;
        return true;
    }

    std::string name() const override { return "steady"; }

private:
    double cpu_;
    double mem_;
};

LeafPacket leaf_sample(const std::string& node_id, double cpu, double mem) {
    LeafPacket p;
    p.values.assign(tsup::sys().size(), 0.0);
    p.node_id      = node_id;
    p.timestamp_ms = kSomeTimestamp;
    p.values[tsup::CPU]          = cpu;
    p.values[tsup::MEM]          = mem;
    p.values[tsup::RX]       = 0.2;
    p.values[tsup::TX]       = 0.1;
    return p;
}

ClientOptions leaf_options(const std::string& node_id, uint16_t port) {
    ClientOptions opts;
    opts.node_id         = node_id;
    opts.host            = "127.0.0.1";
    opts.port            = port;
    opts.backoff_initial = 20ms;
    opts.backoff_max     = 80ms;
    opts.vocabulary      = tsup::sys().id();
    return opts;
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

class PipelineTest : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        alerts_ = ::testing::TempDir() + "tbon_pipe_" + info->name() + ".jsonl";
        model_  = ::testing::TempDir() + "tbon_pipe_" + info->name() + ".onnx";
        std::remove(alerts_.c_str());
        std::remove(model_.c_str());
        Logger::set_level(LogLevel::OFF);
    }

    void TearDown() override {
        Logger::set_level(LogLevel::INFO);
        std::remove(alerts_.c_str());
        std::remove(model_.c_str());
    }

    Config root_config() const {
        Config cfg;
        cfg.node_id              = "root";
        cfg.listen_port          = 0;
        cfg.alert_log_path       = alerts_;
        cfg.alert_log_warn_bytes = 0;
        cfg.child_timeout        = 2000ms;
        return cfg;
    }

    Config intermediate_config(uint16_t root_port) const {
        Config cfg;
        cfg.node_id                   = "intermediate-01";
        cfg.parent_host               = "127.0.0.1";
        cfg.parent_port               = root_port;
        cfg.listen_port               = 0;
        cfg.expected_children         = 2;
        cfg.window_timeout            = 100ms;
        cfg.report_interval           = std::chrono::seconds{1};
        cfg.child_timeout             = 2000ms;
        cfg.reconnect_backoff_initial = 20ms;
        cfg.reconnect_backoff_max     = 80ms;
        return cfg;
    }

    void write_model(const std::string& bytes) const {
        std::ofstream out(model_, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    std::string alerts_;
    std::string model_;
};

} // namespace



TEST_F(PipelineTest, LeafSamplesReachTheRootAsWindowRowsWhilePassive) {
    RootNode root(root_config(), tsup::sys());
    std::string error;
    ASSERT_TRUE(root.start(&error)) << error;
    RunningNode root_runner(root);

    IntermediateNode mid(intermediate_config(root.listen_port()), tsup::sys(),
                         std::make_unique<SteadySource>(0.5, 0.5));
    ASSERT_TRUE(mid.start(&error)) << error;
    RunningNode mid_runner(mid);
    ASSERT_NE(mid.listen_port(), 0);

    asio::io_context ioc;
    TcpClient        leaf_a(ioc, leaf_options("leaf-01", mid.listen_port()));
    TcpClient        leaf_b(ioc, leaf_options("leaf-02", mid.listen_port()));
    RunningLoop      loop(ioc);

    leaf_a.connect();
    leaf_b.connect();
    ASSERT_TRUE(wait_for([&] { return leaf_a.is_connected() && leaf_b.is_connected(); }));


    ASSERT_TRUE(wait_for([&] {
        leaf_a.send(MsgType::LEAF_SAMPLE, leaf_sample("leaf-01", 0.2, 0.4).to_string(tsup::sys()));
        leaf_b.send(MsgType::LEAF_SAMPLE, leaf_sample("leaf-02", 0.8, 0.6).to_string(tsup::sys()));
        std::this_thread::sleep_for(20ms);
        return root.stats().summaries_recorded >= 1;
    }, 8000ms)) << "no summary reached the root";

    leaf_a.disconnect();
    leaf_b.disconnect();
    loop.stop_and_join();
    mid_runner.stop_and_join();
    root_runner.stop_and_join();

    EXPECT_GT(mid.stats().child_samples, 0u);
    EXPECT_GT(mid.stats().windows_closed, 0u);
    EXPECT_EQ(mid.stats().reports_sent, 0u)
        << "warm-up does not consolidate: the corpus has to have the shape that "
           "will later be scored";

    const auto records = read_records(alerts_);
    ASSERT_FALSE(records.empty()) << "the corpus is empty";

    const json& r = records.front();
    EXPECT_EQ(r["kind"], alert_store::kSummaryKind);
    EXPECT_EQ(r["schema"], alert_store::kSchemaVersion);
    EXPECT_EQ(r["node_id"], "intermediate-01");
    EXPECT_EQ(r["classification"], std::string(classification::kNormal))
        << "a passive intermediate classifies nothing during warm-up";
    EXPECT_LT(r["anomaly_score"].get<double>(), 0.0);
    EXPECT_EQ(r["aggregation"], std::string(aggregation::kWindow))
        << "the corpus a passive node writes is made of windows, one row each";

    for (const json& record : records) {
        EXPECT_EQ(record["aggregation"], std::string(aggregation::kWindow))
            << "one shape per corpus, or the trainer will refuse it";
    }

    for (const char* field : {"cpu_mean", "cpu_max", "cpu_min", "mem_mean",
                              "net_rx_mean", "net_tx_mean", "cpu_var", "mem_var"}) {
        ASSERT_TRUE(r.contains(field)) << "missing trainer input: " << field;
    }
    EXPECT_LE(r["cpu_min"].get<double>(), r["cpu_mean"].get<double>());
    EXPECT_LE(r["cpu_mean"].get<double>(), r["cpu_max"].get<double>());
    EXPECT_GE(r["cpu_var"].get<double>(), 0.0);
    EXPECT_GE(r["child_count"].get<int>(), 1) << "at least one leaf contributed";
}


TEST_F(PipelineTest, TheWindowClosesEarlyWhenEveryActiveChildHasReported) {
    RootNode root(root_config(), tsup::sys());
    std::string error;
    ASSERT_TRUE(root.start(&error)) << error;
    RunningNode root_runner(root);

    Config cfg = intermediate_config(root.listen_port());
    cfg.window_timeout = 30000ms;
    IntermediateNode mid(cfg, tsup::sys(), std::make_unique<SteadySource>(0.5, 0.5));
    ASSERT_TRUE(mid.start(&error)) << error;
    RunningNode mid_runner(mid);

    asio::io_context ioc;
    TcpClient        leaf_a(ioc, leaf_options("leaf-01", mid.listen_port()));
    TcpClient        leaf_b(ioc, leaf_options("leaf-02", mid.listen_port()));
    RunningLoop      loop(ioc);

    leaf_a.connect();
    leaf_b.connect();
    ASSERT_TRUE(wait_for([&] { return leaf_a.is_connected() && leaf_b.is_connected(); }));


    ASSERT_TRUE(wait_for([&] {
        leaf_a.send(MsgType::LEAF_SAMPLE, leaf_sample("leaf-01", 0.2, 0.4).to_string(tsup::sys()));
        leaf_b.send(MsgType::LEAF_SAMPLE, leaf_sample("leaf-02", 0.8, 0.6).to_string(tsup::sys()));
        std::this_thread::sleep_for(20ms);
        return mid.stats().windows_early >= 1;
    }, 8000ms)) << "the window sat waiting for a 30 s timeout that had not expired";

    leaf_a.disconnect();
    leaf_b.disconnect();
    loop.stop_and_join();
    mid_runner.stop_and_join();
    root_runner.stop_and_join();

    EXPECT_EQ(mid.stats().windows_closed, mid.stats().windows_early)
        << "with a 30 s timeout every window closed here was closed early";
}


TEST_F(PipelineTest, TheModelCascadesFromTheRootThroughTheIntermediate) {
    const std::string payload(2048, '\x2a');
    write_model(payload);

    RootNode root(root_config(), tsup::sys());
    std::string error;
    ASSERT_TRUE(root.start(&error)) << error;
    RunningNode root_runner(root);

    IntermediateNode mid(intermediate_config(root.listen_port()), tsup::sys(),
                         std::make_unique<SteadySource>(0.5, 0.5));
    ASSERT_TRUE(mid.start(&error)) << error;
    RunningNode mid_runner(mid);

    asio::io_context ioc;
    TcpClient        leaf(ioc, leaf_options("leaf-01", mid.listen_port()));

    std::mutex               mu;
    std::vector<std::string> received;
    leaf.set_message_handler([&](MsgType type, const std::string& body) {
        if (type != MsgType::MODEL_UPDATE) return;
        std::lock_guard<std::mutex> lock(mu);
        received.push_back(body);
    });

    RunningLoop loop(ioc);
    leaf.connect();
    ASSERT_TRUE(wait_for([&leaf] { return leaf.is_connected(); }));


    ASSERT_TRUE(wait_for([&] {
        leaf.send(MsgType::LEAF_SAMPLE, leaf_sample("leaf-01", 0.3, 0.3).to_string(tsup::sys()));
        const auto reached = root.publish_model(model_, &error);
        std::this_thread::sleep_for(30ms);
        std::lock_guard<std::mutex> lock(mu);
        return reached && *reached >= 1 && !received.empty();
    }, 8000ms)) << "the model never reached the grandchild: " << error;

    EXPECT_GT(mid.stats().models_relayed, 0u);

    leaf.disconnect();
    loop.stop_and_join();
    mid_runner.stop_and_join();
    root_runner.stop_and_join();

    std::lock_guard<std::mutex> lock(mu);
    ASSERT_FALSE(received.empty());

    const auto pkt = ModelPacket::from_string(received.front(), &error);
    ASSERT_TRUE(pkt.has_value()) << error;
    EXPECT_TRUE(pkt->verify()) << "the model was corrupted on the way down";
    EXPECT_EQ(std::string(pkt->onnx_bytes.begin(), pkt->onnx_bytes.end()), payload);
}


TEST_F(PipelineTest, AnIntermediateAsksForTheModelWhenItConnects) {
    const std::string payload(1024, '\x5b');
    write_model(payload);

    RootNode root(root_config(), tsup::sys());
    std::string error;
    ASSERT_TRUE(root.start(&error)) << error;
    RunningNode root_runner(root);


    const auto reached = root.publish_model(model_, &error);
    EXPECT_TRUE(reached.has_value()) << error;
    EXPECT_EQ(reached.value_or(99u), 0u) << "no children yet, so it went nowhere";

    IntermediateNode mid(intermediate_config(root.listen_port()), tsup::sys(),
                         std::make_unique<SteadySource>(0.5, 0.5));
    ASSERT_TRUE(mid.start(&error)) << error;
    RunningNode mid_runner(mid);

    ASSERT_TRUE(wait_for([&] { return root.stats().model_requests >= 1; }, 8000ms))
        << "the intermediate never asked for the model on connecting";

   
    ASSERT_TRUE(wait_for([&] { return mid.stats().rejected > 0 ||
                                      mid.buffered_reports() > 0 ||
                                      mid.stats().windows_closed > 0; }, 4000ms));

    mid_runner.stop_and_join();
    root_runner.stop_and_join();

    EXPECT_EQ(root.stats().unexpected, 0u)
        << "MODEL_REQUEST is a message the root expects, not a stray one";
    EXPECT_EQ(mid.stats().rejected, 0u)
        << "the model the root served had to arrive intact";
}

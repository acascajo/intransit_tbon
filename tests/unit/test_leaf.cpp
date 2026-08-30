#include <gtest/gtest.h>

#include "support/Metrics.hpp"

#include <tbon/metrics/ProcMetricsSource.hpp>

#include <LeafNode.hpp>
#include <tbon/util/Logger.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <thread>

using namespace tbon;
using namespace std::chrono_literals;

namespace {

constexpr double kGigabitBytes = 125000000.0;   // a gigabit link, in bytes/s
constexpr long long kSomeTimestamp = 1755600000000LL;

class FakeSource : public IMetricsSource {
public:
    using Behaviour = std::function<bool(MetricSample&, int call)>;

    explicit FakeSource(Behaviour behaviour) : behaviour_(std::move(behaviour)) {}

    bool read(MetricSample& out) override {
        out.prepare(tsup::sys().size());
        const int call = calls_.fetch_add(1);
        return behaviour_(out, call);
    }

    std::string name() const override { return "fake"; }

    int calls() const { return calls_.load(); }

private:
    Behaviour        behaviour_;
    std::atomic<int> calls_{0};
};

MetricSample usable_sample() {
    MetricSample s{};
    s.prepare(tsup::sys().size());
    s.values[tsup::CPU]    = 0.25;
    s.values[tsup::MEM]    = 0.50;
    s.values[tsup::RX]   = 0.0;
    s.values[tsup::TX]   = 0.0;
    s.timestamp_ms = kSomeTimestamp;
    return s;
}

Config leaf_config() {
    Config cfg;
    cfg.node_id                   = "leaf-01";
    cfg.parent_host               = "127.0.0.1";
    cfg.parent_port               = 9; 
    cfg.sample_interval           = 10ms;
    cfg.reconnect_backoff_initial = 50ms;
    cfg.reconnect_backoff_max     = 200ms;
    return cfg;
}

std::unique_ptr<FakeSource> always_good() {
    return std::make_unique<FakeSource>([](MetricSample& out, int) {
        out = usable_sample();
        return true;
    });
}

template <typename Predicate>
bool wait_for(Predicate predicate, std::chrono::milliseconds budget = 5000ms) {
    const auto deadline = std::chrono::steady_clock::now() + budget;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return predicate();
}

class LeafTest : public ::testing::Test {
protected:
    void SetUp() override    { Logger::set_level(LogLevel::OFF); }
    void TearDown() override { Logger::set_level(LogLevel::INFO); }
};

} // namespace


// normalisation (pure) 

TEST(LeafNormalise, ScalesTrafficAgainstTheConfiguredCeiling) {
    EXPECT_DOUBLE_EQ(leaf::normalise(12500000.0, kGigabitBytes), 0.1);
    EXPECT_DOUBLE_EQ(leaf::normalise(62500000.0, kGigabitBytes), 0.5);
}


// The ceiling is in the units the source produces, so there is no conversion to
// get wrong: a gigabit link is declared as the bytes per second it carries.
TEST(LeafNormalise, DividesByTheDeclaredCeiling) {
    EXPECT_DOUBLE_EQ(leaf::normalise(kGigabitBytes, kGigabitBytes), 1.0);
    EXPECT_DOUBLE_EQ(leaf::normalise(kGigabitBytes / 4.0, kGigabitBytes), 0.25);
    EXPECT_DOUBLE_EQ(leaf::normalise(0.5, 1.0), 0.5);
    EXPECT_DOUBLE_EQ(leaf::normalise(75.0, 150.0), 0.5);
}

TEST(LeafNormalise, SaturatesInsteadOfExceedingOne) {
    EXPECT_DOUBLE_EQ(leaf::normalise(2 * kGigabitBytes, kGigabitBytes), 1.0);
    EXPECT_DOUBLE_EQ(leaf::normalise(1e18, kGigabitBytes), 1.0);
}

TEST(LeafNormalise, TreatsUnusableInputAsNothing) {
    EXPECT_DOUBLE_EQ(leaf::normalise(-1.0, kGigabitBytes), 0.0);
    EXPECT_DOUBLE_EQ(leaf::normalise(std::nan(""), kGigabitBytes), 0.0);
    EXPECT_DOUBLE_EQ(leaf::normalise(1000.0, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(leaf::normalise(1000.0, -5.0), 0.0);
}


// one sampling cycle 


TEST_F(LeafTest, DiscardsTheFirstReading) {
    LeafNode node(leaf_config(), tsup::sys(), std::make_unique<FakeSource>([](MetricSample& out, int call) {
        if (call == 0) return false;
        out = usable_sample();
        return true;
    }));

    EXPECT_FALSE(node.build_sample().has_value());
    EXPECT_TRUE(node.build_sample().has_value());

    const auto stats = node.stats();
    EXPECT_EQ(stats.samples_read, 2u);
    EXPECT_EQ(stats.samples_discarded, 1u);
}

TEST_F(LeafTest, RecoversAfterAnInvalidReadingInTheMiddle) {
    LeafNode node(leaf_config(), tsup::sys(), std::make_unique<FakeSource>([](MetricSample& out, int call) {
        if (call == 1) return false;
        out = usable_sample();
        return true;
    }));

    EXPECT_TRUE (node.build_sample().has_value());
    EXPECT_FALSE(node.build_sample().has_value());
    EXPECT_TRUE (node.build_sample().has_value());

    EXPECT_EQ(node.stats().samples_discarded, 1u);
}

TEST_F(LeafTest, CarriesTheNodeIdAndTheTimestampOfTheSample) {
    LeafNode node(leaf_config(), tsup::sys(), always_good());

    const auto packet = node.build_sample();
    ASSERT_TRUE(packet.has_value());
    EXPECT_EQ(packet->node_id, "leaf-01");
    EXPECT_EQ(packet->timestamp_ms, kSomeTimestamp);
}

TEST_F(LeafTest, NormalisesEveryMetricIntoTheUnitInterval) {
    LeafNode node(leaf_config(), tsup::sys(), std::make_unique<FakeSource>([](MetricSample& out, int) {
        out = usable_sample();
        out.values[tsup::RX] = 12500000.0;    // 100 Mbit/s 
        out.values[tsup::TX] = 250000000.0;   // 2 Gbit/s
        return true;
    }));

    const auto packet = node.build_sample();
    ASSERT_TRUE(packet.has_value());
    EXPECT_DOUBLE_EQ(packet->values[tsup::CPU], 0.25);
    EXPECT_DOUBLE_EQ(packet->values[tsup::MEM], 0.50);
    EXPECT_DOUBLE_EQ(packet->values[tsup::RX], 0.1);
    EXPECT_DOUBLE_EQ(packet->values[tsup::TX], 1.0);
}


TEST_F(LeafTest, ClampsMetricsThatFallJustOutsideTheUnitInterval) {
    LeafNode node(leaf_config(), tsup::sys(), std::make_unique<FakeSource>([](MetricSample& out, int) {
        out = usable_sample();
        out.values[tsup::CPU] = 1.02;
        out.values[tsup::MEM] = -0.01;
        return true;
    }));

    const auto packet = node.build_sample();
    ASSERT_TRUE(packet.has_value());
    EXPECT_DOUBLE_EQ(packet->values[tsup::CPU], 1.0);
    EXPECT_DOUBLE_EQ(packet->values[tsup::MEM], 0.0);
}

TEST_F(LeafTest, DiscardsAReadingWithANonFiniteValue) {
    LeafNode node(leaf_config(), tsup::sys(), std::make_unique<FakeSource>([](MetricSample& out, int) {
        out = usable_sample();
        out.values[tsup::CPU] = std::nan("");
        return true;
    }));

    EXPECT_FALSE(node.build_sample().has_value());
    EXPECT_EQ(node.stats().samples_discarded, 1u);
}

TEST_F(LeafTest, DiscardsAReadingWithoutATimestamp) {
    LeafNode node(leaf_config(), tsup::sys(), std::make_unique<FakeSource>([](MetricSample& out, int call) {
        out = usable_sample();
        out.timestamp_ms = (call == 0) ? 0 : -1;
        return true;
    }));

    EXPECT_FALSE(node.build_sample().has_value());
    EXPECT_FALSE(node.build_sample().has_value());
    EXPECT_EQ(node.stats().samples_discarded, 2u);
}

TEST_F(LeafTest, SurvivesASourceThatIsNotThere) {
    LeafNode node(leaf_config(), tsup::sys(), nullptr);
    EXPECT_FALSE(node.build_sample().has_value());
    EXPECT_EQ(node.stats().samples_discarded, 1u);
}


// the loop 

TEST_F(LeafTest, SamplesPeriodicallyAndStopsCleanly) {
    auto source = std::make_unique<FakeSource>([](MetricSample& out, int) {
        out = usable_sample();
        return true;
    });
    FakeSource* probe = source.get();

    LeafNode node(leaf_config(), tsup::sys(), std::move(source));

    std::atomic<bool> returned{false};
    std::thread runner([&] {
        node.run();
        returned = true;
    });

    EXPECT_TRUE(wait_for([&] { return probe->calls() >= 3; }));
    node.stop();
    EXPECT_TRUE(wait_for([&] { return returned.load(); }));
    runner.join();

    const auto stats = node.stats();
    EXPECT_GE(stats.samples_read, 3u);
    EXPECT_GE(stats.packets_queued, 2u);
    EXPECT_EQ(stats.packets_refused, 0u);
}

TEST_F(LeafTest, KeepsSamplingAfterAnUnusableReading) {
    auto source = std::make_unique<FakeSource>([](MetricSample& out, int call) {
        if (call % 2 == 0) return false;
        out = usable_sample();
        return true;
    });
    FakeSource* probe = source.get();

    LeafNode node(leaf_config(), tsup::sys(), std::move(source));

    std::thread runner([&] { node.run(); });
    EXPECT_TRUE(wait_for([&] { return probe->calls() >= 6; }));
    node.stop();
    runner.join();

    const auto stats = node.stats();
    EXPECT_GE(stats.samples_discarded, 3u);
    EXPECT_GE(stats.packets_queued, 2u);
}

TEST_F(LeafTest, HonoursAStopThatArrivesBeforeItStarts) {
    LeafNode node(leaf_config(), tsup::sys(), always_good());
    node.stop();

    std::atomic<bool> returned{false};
    std::thread runner([&] {
        node.run();
        returned = true;
    });

    const bool finished = wait_for([&] { return returned.load(); });
    if (!finished) node.stop();   
    runner.join();
    EXPECT_TRUE(finished);
}


// link speed advisory, through the filesystem

namespace {

class LeafLinkSpeedFileTest : public ::testing::Test {
protected:
    void SetUp() override {
        root_ = std::filesystem::path(::testing::TempDir()) / "tbon_sys";
        log_  = (std::filesystem::path(::testing::TempDir()) / "tbon_leaf_advice.log").string();
        std::filesystem::remove_all(root_);
        std::remove(log_.c_str());

        Logger::set_console(false);
        Logger::set_level(LogLevel::DEBUG);
        ASSERT_TRUE(Logger::set_file(log_, 0));
    }

    void TearDown() override {
        Logger::close_file();
        Logger::set_level(LogLevel::INFO);
        Logger::set_console(true);
        std::filesystem::remove_all(root_);
        std::remove(log_.c_str());
    }

    void write_speed(const std::string& iface, const std::string& contents) {
        const auto dir = root_ / "class" / "net" / iface;
        std::filesystem::create_directories(dir);
        std::ofstream out(dir / "speed", std::ios::binary | std::ios::trunc);
        out << contents;
    }

    std::string log_contents() const {
        std::ifstream in(log_, std::ios::binary);
        return std::string{std::istreambuf_iterator<char>(in),
                           std::istreambuf_iterator<char>()};
    }

    std::filesystem::path root_;
    std::string           log_;
};

} // namespace

// The advice lives in ProcMetricsSource now: it is the only thing here that
// knows an interface exists. It emits it when it binds to the vocabulary.
TEST_F(LeafLinkSpeedFileTest, TheSourceWarnsWhenTheCeilingContradictsTheInterface) {
    write_speed("eth0", "1000\n");

    auto narrow = tbon::Vocabulary::from_json(nlohmann::json::parse(R"({
        "vocabulary": "narrow-net",
        "metrics": [
            {"name": "cpu",    "ceiling": 1, "aggregate": "mean"},
            {"name": "mem",    "ceiling": 1, "aggregate": "mean"},
            {"name": "net_rx", "ceiling": 12500000, "aggregate": "mean"},
            {"name": "net_tx", "ceiling": 12500000, "aggregate": "mean"}
        ]
    })"));
    ASSERT_TRUE(narrow.has_value());

    ProcMetricsSource source(*narrow, "eth0", "/proc", root_.string());
    EXPECT_TRUE(source.usable());

    const std::string log = log_contents();
    EXPECT_NE(log.find("[WARN "), std::string::npos) << log;
    EXPECT_NE(log.find("ceiling"), std::string::npos) << log;
}

TEST_F(LeafLinkSpeedFileTest, TheSourceStaysQuietWhenTheInterfaceExposesNoSpeed) {
    ProcMetricsSource source(tsup::sys(), "veth123", "/proc", root_.string());
    EXPECT_EQ(log_contents().find("[WARN "), std::string::npos) << log_contents();
}

TEST_F(LeafLinkSpeedFileTest, TheSourceStaysQuietWhenTheInterfaceIsVirtual) {
    write_speed("wlan0", "-1\n");
    ProcMetricsSource source(tsup::sys(), "wlan0", "/proc", root_.string());
    EXPECT_EQ(log_contents().find("[WARN "), std::string::npos) << log_contents();
}

TEST_F(LeafLinkSpeedFileTest, TheSourceSkipsTheCheckWhenNoInterfaceIsNamed) {
    ProcMetricsSource source(tsup::sys(), "", "/proc", root_.string());
    EXPECT_EQ(log_contents().find("[WARN "), std::string::npos) << log_contents();
}

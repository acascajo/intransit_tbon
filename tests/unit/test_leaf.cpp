#include <gtest/gtest.h>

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

constexpr long long kGigabit = 1000000000LL;   // bit/s
constexpr long long kSomeTimestamp = 1755600000000LL;

class FakeSource : public IMetricsSource {
public:
    using Behaviour = std::function<bool(MetricSample&, int call)>;

    explicit FakeSource(Behaviour behaviour) : behaviour_(std::move(behaviour)) {}

    bool read(MetricSample& out) override {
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
    s.cpu_usage    = 0.25;
    s.mem_usage    = 0.50;
    s.net_rx_bps   = 0.0;
    s.net_tx_bps   = 0.0;
    s.timestamp_ms = kSomeTimestamp;
    return s;
}

Config leaf_config() {
    Config cfg;
    cfg.node_id                   = "leaf-01";
    cfg.parent_host               = "127.0.0.1";
    cfg.parent_port               = 9;     // nothing listens there, on purpose
    cfg.net_max_bps               = kGigabit;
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
    EXPECT_DOUBLE_EQ(leaf::normalise_rate(12500000.0, kGigabit), 0.1);
    EXPECT_DOUBLE_EQ(leaf::normalise_rate(62500000.0, kGigabit), 0.5);
}


TEST(LeafNormalise, ReadsTheCeilingAsBitsAndTheSampleAsBytes) {
    EXPECT_DOUBLE_EQ(leaf::normalise_rate(125000000.0, kGigabit), 1.0);
    EXPECT_DOUBLE_EQ(leaf::normalise_rate(1000000000.0 / 8.0, kGigabit), 1.0);
}

TEST(LeafNormalise, SaturatesInsteadOfExceedingOne) {
    EXPECT_DOUBLE_EQ(leaf::normalise_rate(250000000.0, kGigabit), 1.0);
    EXPECT_DOUBLE_EQ(leaf::normalise_rate(1e18, kGigabit), 1.0);
}

TEST(LeafNormalise, TreatsUnusableInputAsNoTraffic) {
    EXPECT_DOUBLE_EQ(leaf::normalise_rate(-1.0, kGigabit), 0.0);
    EXPECT_DOUBLE_EQ(leaf::normalise_rate(std::nan(""), kGigabit), 0.0);
    EXPECT_DOUBLE_EQ(leaf::normalise_rate(1000.0, 0), 0.0);
    EXPECT_DOUBLE_EQ(leaf::normalise_rate(1000.0, -5), 0.0);
}


// link speed advisory (pure) 

TEST(LeafLinkSpeed, ParsesWhatTheInterfaceReports) {
    EXPECT_EQ(leaf::parse_link_speed_mbps("1000\n"), 1000);
    EXPECT_EQ(leaf::parse_link_speed_mbps("  40  "), 40);
    EXPECT_EQ(leaf::parse_link_speed_mbps("-1\n"), -1);
}

TEST(LeafLinkSpeed, RejectsWhatIsNotANumber) {
    EXPECT_FALSE(leaf::parse_link_speed_mbps("").has_value());
    EXPECT_FALSE(leaf::parse_link_speed_mbps("   ").has_value());
    EXPECT_FALSE(leaf::parse_link_speed_mbps("abc").has_value());
    EXPECT_FALSE(leaf::parse_link_speed_mbps("12x").has_value());
    EXPECT_FALSE(leaf::parse_link_speed_mbps("-").has_value());
}


TEST(LeafLinkSpeed, SaysNothingWhenTheInterfaceReportsNoSpeed) {
    EXPECT_FALSE(leaf::link_speed_advice(kGigabit, -1).has_value());
    EXPECT_FALSE(leaf::link_speed_advice(kGigabit, 0).has_value());
    EXPECT_FALSE(leaf::link_speed_advice(kGigabit, 99999999999LL).has_value());
}

TEST(LeafLinkSpeed, SaysNothingWhenTheCeilingIsPlausible) {
    EXPECT_FALSE(leaf::link_speed_advice(kGigabit, 1000).has_value());
    EXPECT_FALSE(leaf::link_speed_advice(kGigabit / 2, 1000).has_value());
}

TEST(LeafLinkSpeed, AdvisesWhenTheCeilingIsAboveTheLink) {
    const auto advice = leaf::link_speed_advice(2 * kGigabit, 1000);
    ASSERT_TRUE(advice.has_value());
    EXPECT_NE(advice->find("net_max_bps"), std::string::npos);
    EXPECT_NE(advice->find("1000000000"), std::string::npos);
}

TEST(LeafLinkSpeed, AdvisesWhenTheCeilingIsFarBelowTheLink) {
    const auto advice = leaf::link_speed_advice(kGigabit / 10, 1000);
    ASSERT_TRUE(advice.has_value());
    EXPECT_NE(advice->find("far below"), std::string::npos);
}


// one sampling cycle 


TEST_F(LeafTest, DiscardsTheFirstReading) {
    LeafNode node(leaf_config(), std::make_unique<FakeSource>([](MetricSample& out, int call) {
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
    LeafNode node(leaf_config(), std::make_unique<FakeSource>([](MetricSample& out, int call) {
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
    LeafNode node(leaf_config(), always_good());

    const auto packet = node.build_sample();
    ASSERT_TRUE(packet.has_value());
    EXPECT_EQ(packet->node_id, "leaf-01");
    EXPECT_EQ(packet->timestamp_ms, kSomeTimestamp);
}

TEST_F(LeafTest, NormalisesEveryMetricIntoTheUnitInterval) {
    LeafNode node(leaf_config(), std::make_unique<FakeSource>([](MetricSample& out, int) {
        out = usable_sample();
        out.net_rx_bps = 12500000.0;    // 100 Mbit/s 
        out.net_tx_bps = 250000000.0;   // 2 Gbit/s
        return true;
    }));

    const auto packet = node.build_sample();
    ASSERT_TRUE(packet.has_value());
    EXPECT_DOUBLE_EQ(packet->cpu, 0.25);
    EXPECT_DOUBLE_EQ(packet->mem, 0.50);
    EXPECT_DOUBLE_EQ(packet->net_rx, 0.1);
    EXPECT_DOUBLE_EQ(packet->net_tx, 1.0);
}


TEST_F(LeafTest, ClampsMetricsThatFallJustOutsideTheUnitInterval) {
    LeafNode node(leaf_config(), std::make_unique<FakeSource>([](MetricSample& out, int) {
        out = usable_sample();
        out.cpu_usage = 1.02;
        out.mem_usage = -0.01;
        return true;
    }));

    const auto packet = node.build_sample();
    ASSERT_TRUE(packet.has_value());
    EXPECT_DOUBLE_EQ(packet->cpu, 1.0);
    EXPECT_DOUBLE_EQ(packet->mem, 0.0);
}

TEST_F(LeafTest, DiscardsAReadingWithANonFiniteValue) {
    LeafNode node(leaf_config(), std::make_unique<FakeSource>([](MetricSample& out, int) {
        out = usable_sample();
        out.cpu_usage = std::nan("");
        return true;
    }));

    EXPECT_FALSE(node.build_sample().has_value());
    EXPECT_EQ(node.stats().samples_discarded, 1u);
}

TEST_F(LeafTest, DiscardsAReadingWithoutATimestamp) {
    LeafNode node(leaf_config(), std::make_unique<FakeSource>([](MetricSample& out, int call) {
        out = usable_sample();
        out.timestamp_ms = (call == 0) ? 0 : -1;
        return true;
    }));

    EXPECT_FALSE(node.build_sample().has_value());
    EXPECT_FALSE(node.build_sample().has_value());
    EXPECT_EQ(node.stats().samples_discarded, 2u);
}

TEST_F(LeafTest, SurvivesASourceThatIsNotThere) {
    LeafNode node(leaf_config(), nullptr);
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

    LeafNode node(leaf_config(), std::move(source));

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

    LeafNode node(leaf_config(), std::move(source));

    std::thread runner([&] { node.run(); });
    EXPECT_TRUE(wait_for([&] { return probe->calls() >= 6; }));
    node.stop();
    runner.join();

    const auto stats = node.stats();
    EXPECT_GE(stats.samples_discarded, 3u);
    EXPECT_GE(stats.packets_queued, 2u);
}

TEST_F(LeafTest, HonoursAStopThatArrivesBeforeItStarts) {
    LeafNode node(leaf_config(), always_good());
    node.stop();

    std::atomic<bool> returned{false};
    std::thread runner([&] {
        node.run();
        returned = true;
    });

    const bool finished = wait_for([&] { return returned.load(); });
    if (!finished) node.stop();   // do not hang the suite on a regression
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

TEST_F(LeafLinkSpeedFileTest, WarnsWhenTheCeilingContradictsTheInterface) {
    write_speed("eth0", "1000\n");

    Config cfg = leaf_config();
    cfg.net_iface   = "eth0";
    cfg.net_max_bps = kGigabit / 10;

    LeafNode node(cfg, always_good());
    node.set_sys_root(root_.string());
    node.check_link_speed();

    const std::string log = log_contents();
    EXPECT_NE(log.find("[WARN "), std::string::npos) << log;
    EXPECT_NE(log.find("net_max_bps"), std::string::npos) << log;
}

TEST_F(LeafLinkSpeedFileTest, StaysQuietWhenTheInterfaceExposesNoSpeed) {
    Config cfg = leaf_config();
    cfg.net_iface = "veth123";   // no speed file at all

    LeafNode node(cfg, always_good());
    node.set_sys_root(root_.string());
    node.check_link_speed();

    EXPECT_EQ(log_contents().find("[WARN "), std::string::npos) << log_contents();
}

TEST_F(LeafLinkSpeedFileTest, StaysQuietWhenTheInterfaceIsVirtual) {
    write_speed("wlan0", "-1\n");

    Config cfg = leaf_config();
    cfg.net_iface = "wlan0";

    LeafNode node(cfg, always_good());
    node.set_sys_root(root_.string());
    node.check_link_speed();

    EXPECT_EQ(log_contents().find("[WARN "), std::string::npos) << log_contents();
}

TEST_F(LeafLinkSpeedFileTest, SkipsTheCheckWhenNoInterfaceIsNamed) {
    Config cfg = leaf_config();
    cfg.net_iface = "";

    LeafNode node(cfg, always_good());
    node.set_sys_root(root_.string());
    node.check_link_speed();

    EXPECT_EQ(log_contents().find("[WARN "), std::string::npos) << log_contents();
}

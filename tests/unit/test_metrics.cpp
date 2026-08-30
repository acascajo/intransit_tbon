#include <gtest/gtest.h>

#include "support/Metrics.hpp"
#include <tbon/metrics/IMetricsSource.hpp>
#include <tbon/metrics/ProcMetricsSource.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

using namespace tbon;

namespace {

std::string make_stat(long long user, long long nice, long long system,
                      long long idle, long long iowait) {
    return "cpu  " + std::to_string(user) + " " + std::to_string(nice) + " " +
           std::to_string(system) + " " + std::to_string(idle) + " " +
           std::to_string(iowait) + " 0 0 0 0 0\n"
           "cpu0 1 1 1 1 1 0 0 0 0 0\n"
           "intr 12345\n"
           "ctxt 67890\n";
}

std::string make_meminfo(long long total_kb, long long available_kb) {
    return "MemTotal:       " + std::to_string(total_kb) + " kB\n"
           "MemFree:         1000000 kB\n"
           "MemAvailable:   " + std::to_string(available_kb) + " kB\n"
           "Buffers:          200000 kB\n"
           "Cached:          3000000 kB\n";
}

std::string net_row(const std::string& name, long long rx, long long tx) {
    return "  " + name + ": " + std::to_string(rx) + " 10 0 0 0 0 0 0 " +
           std::to_string(tx) + " 20 0 0 0 0 0 0\n";
}

std::string make_netdev(long long eth_rx, long long eth_tx,
                        long long wlan_rx, long long wlan_tx,
                        long long lo_bytes = 999999999) {
    return "Inter-|   Receive                                                |  Transmit\n"
           " face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n" +
           net_row("lo", lo_bytes, lo_bytes) +
           net_row("eth0", eth_rx, eth_tx) +
           net_row("wlan0", wlan_rx, wlan_tx);
}


class ProcMetricsSourceTest : public ::testing::Test {
protected:
    void SetUp() override {
        char tmpl[] = "/tmp/tbon_proc_XXXXXX";
        ASSERT_NE(::mkdtemp(tmpl), nullptr) << "cannot create temp dir";
        root_ = tmpl;
        std::filesystem::create_directories(root_ + "/net");
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
    }

    void write_file(const std::string& rel, const std::string& content) const {
        std::ofstream f(root_ + "/" + rel, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(f.good()) << "cannot write " << rel;
        f << content;
    }

    void remove_file(const std::string& rel) const {
        std::error_code ec;
        std::filesystem::remove(root_ + "/" + rel, ec);
    }

    std::unique_ptr<ProcMetricsSource> make_source(const std::string& iface = "") {
        auto src = std::make_unique<ProcMetricsSource>(tsup::sys(), iface, root_);
        src->set_clock([this] { return now_ms_; });
        return src;
    }

    std::string root_;
    long long   now_ms_ = 1'000'000;
};

} // namespace

// Parsers: CPU 

TEST(ProcParseCpu, ParsesAggregateLine) {
    CpuTimes t;
    ASSERT_TRUE(proc_parse::cpu_times(make_stat(100, 0, 100, 800, 0), t));
    EXPECT_EQ(t.total, 1000);
    EXPECT_EQ(t.idle, 800);
}

TEST(ProcParseCpu, IdleIncludesIowait) {
    CpuTimes t;
    ASSERT_TRUE(proc_parse::cpu_times(make_stat(100, 0, 100, 700, 100), t));
    EXPECT_EQ(t.total, 1000);
    EXPECT_EQ(t.idle, 800);
}

TEST(ProcParseCpu, AcceptsLegacyFourFieldLine) {
    CpuTimes t;
    ASSERT_TRUE(proc_parse::cpu_times("cpu  10 0 10 80\n", t));
    EXPECT_EQ(t.total, 100);
    EXPECT_EQ(t.idle, 80);
}

TEST(ProcParseCpu, GuestFieldsAreNotDoubleCounted) {
    CpuTimes t;
    ASSERT_TRUE(proc_parse::cpu_times("cpu  100 0 100 800 0 0 0 0 500 500\n", t));
    EXPECT_EQ(t.total, 1000) << "guest/guest_nice are already inside user/nice";
}

TEST(ProcParseCpu, RejectsPerCoreLineAsFirstLine) {
    CpuTimes t;
    EXPECT_FALSE(proc_parse::cpu_times("cpu0 100 0 100 800 0\n", t));
}

TEST(ProcParseCpu, RejectsMalformedInput) {
    CpuTimes t;
    EXPECT_FALSE(proc_parse::cpu_times("", t));
    EXPECT_FALSE(proc_parse::cpu_times("garbage\n", t));
    EXPECT_FALSE(proc_parse::cpu_times("cpu  10 20\n", t))    << "too few fields";
    EXPECT_FALSE(proc_parse::cpu_times("cpu  0 0 0 0 0\n", t)) << "zero total";
}

//  Parsers: memory 

TEST(ProcParseMem, UsesMemTotalAndMemAvailable) {
    double f = -1.0;
    ASSERT_TRUE(proc_parse::mem_usage(make_meminfo(1000000, 250000), f));
    EXPECT_DOUBLE_EQ(f, 0.75);
}

TEST(ProcParseMem, IgnoresMemFreeWhenMemAvailableIsPresent) {
    double f = -1.0;
    ASSERT_TRUE(proc_parse::mem_usage(make_meminfo(1000000, 400000), f));
    EXPECT_DOUBLE_EQ(f, 0.6);
}

TEST(ProcParseMem, FallsBackWhenMemAvailableIsMissing) {
    const std::string old_kernel =
        "MemTotal:       1000000 kB\n"
        "MemFree:         100000 kB\n"
        "Buffers:         100000 kB\n"
        "Cached:          200000 kB\n";
    double f = -1.0;
    ASSERT_TRUE(proc_parse::mem_usage(old_kernel, f));
    EXPECT_DOUBLE_EQ(f, 0.6);   
}

TEST(ProcParseMem, RejectsMissingOrZeroTotal) {
    double f = -1.0;
    EXPECT_FALSE(proc_parse::mem_usage("", f));
    EXPECT_FALSE(proc_parse::mem_usage("MemAvailable: 100 kB\n", f));
    EXPECT_FALSE(proc_parse::mem_usage("MemTotal: 0 kB\nMemAvailable: 0 kB\n", f));
}

TEST(ProcParseMem, ClampsAvailableAboveTotal) {
    double f = -1.0;
    ASSERT_TRUE(proc_parse::mem_usage("MemTotal: 100 kB\nMemAvailable: 500 kB\n", f));
    EXPECT_DOUBLE_EQ(f, 0.0);
}

//  Parsers: network 

TEST(ProcParseNet, AggregatesAllInterfacesExceptLoopback) {
    NetCounters c;
    ASSERT_TRUE(proc_parse::net_counters(make_netdev(1000, 2000, 500, 100), "", c));
    EXPECT_EQ(c.rx_bytes, 1500) << "lo must be excluded";
    EXPECT_EQ(c.tx_bytes, 2100);
}

TEST(ProcParseNet, AggregateAliasesBehaveTheSame) {
    NetCounters any, star;
    ASSERT_TRUE(proc_parse::net_counters(make_netdev(1000, 2000, 500, 100), "any", any));
    ASSERT_TRUE(proc_parse::net_counters(make_netdev(1000, 2000, 500, 100), "*", star));
    EXPECT_EQ(any.rx_bytes, 1500);
    EXPECT_EQ(star.rx_bytes, 1500);
}

TEST(ProcParseNet, SelectsASingleNamedInterface) {
    NetCounters c;
    ASSERT_TRUE(proc_parse::net_counters(make_netdev(1000, 2000, 500, 100), "eth0", c));
    EXPECT_EQ(c.rx_bytes, 1000);
    EXPECT_EQ(c.tx_bytes, 2000);
}

TEST(ProcParseNet, LoopbackIsReadableWhenExplicitlyRequested) {
    NetCounters c;
    ASSERT_TRUE(proc_parse::net_counters(make_netdev(1, 1, 1, 1, 4242), "lo", c));
    EXPECT_EQ(c.rx_bytes, 4242);
}

TEST(ProcParseNet, ReportsUnknownInterface) {
    NetCounters c;
    EXPECT_FALSE(proc_parse::net_counters(make_netdev(1000, 2000, 500, 100), "eth9", c));
}

TEST(ProcParseNet, SkipsHeadersAndMalformedRows) {
    const std::string content =
        "Inter-|   Receive                                                |  Transmit\n"
        " face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n"
        "  eth0: 1 2 3\n"                                  // truncated row
        + net_row("eth1", 700, 800);
    NetCounters c;
    ASSERT_TRUE(proc_parse::net_counters(content, "", c));
    EXPECT_EQ(c.rx_bytes, 700);
    EXPECT_EQ(c.tx_bytes, 800);
}

TEST(ProcParseNet, HandlesValueGluedToColon) {
    const std::string content = "eth0:12345678901 10 0 0 0 0 0 0 999 20 0 0 0 0 0 0\n";
    NetCounters c;
    ASSERT_TRUE(proc_parse::net_counters(content, "eth0", c));
    EXPECT_EQ(c.rx_bytes, 12345678901LL);
    EXPECT_EQ(c.tx_bytes, 999);
}

TEST(ProcParseNet, RejectsEmptyInput) {
    NetCounters c;
    EXPECT_FALSE(proc_parse::net_counters("", "", c));
}

//  Source: priming and delta computation 

TEST_F(ProcMetricsSourceTest, FirstReadPrimesAndIsRejected) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(1000, 2000, 500, 100));

    auto src = make_source();
    EXPECT_FALSE(src->primed());

    MetricSample s{};

    s.prepare(tsup::sys().size());
    EXPECT_FALSE(src->read(s)) << "no previous reading exists yet";
    EXPECT_NE(src->last_error().find("first reading"), std::string::npos)
        << "actual: " << src->last_error();
    EXPECT_TRUE(src->primed());
}

TEST_F(ProcMetricsSourceTest, SecondReadComputesExactRates) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));       // total 1000, idle 800
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(1000, 2000, 500, 100)); // rx 1500, tx 2100

    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    ASSERT_FALSE(src->read(s));

    write_file("stat", make_stat(200, 0, 200, 1600, 0));      // Δtotal 1000, Δidle 800
    write_file("net/dev", make_netdev(3000, 5000, 500, 100)); // Δrx 2000, Δtx 3000
    now_ms_ += 500;

    ASSERT_TRUE(src->read(s)) << src->last_error();
    EXPECT_TRUE(src->last_error().empty());
    EXPECT_DOUBLE_EQ(s.values[tsup::CPU], 0.2);      // 200 busy jiffies out of 1000
    EXPECT_DOUBLE_EQ(s.values[tsup::MEM], 0.75);
    EXPECT_DOUBLE_EQ(s.values[tsup::RX], 4000.0);  // 2000 B / 0.5 s
    EXPECT_DOUBLE_EQ(s.values[tsup::TX], 6000.0);  // 3000 B / 0.5 s
    EXPECT_GT(s.timestamp_ms, 0);
}

TEST_F(ProcMetricsSourceTest, IdleSystemReportsZeroCpu) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(1000, 2000, 500, 100));

    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    ASSERT_FALSE(src->read(s));

    write_file("stat", make_stat(100, 0, 100, 1800, 0));   // only idle advanced
    now_ms_ += 1000;

    ASSERT_TRUE(src->read(s)) << src->last_error();
    EXPECT_DOUBLE_EQ(s.values[tsup::CPU], 0.0);
    EXPECT_DOUBLE_EQ(s.values[tsup::RX], 0.0) << "no traffic between samples";
}

TEST_F(ProcMetricsSourceTest, FullyBusySystemReportsOne) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(1000, 2000, 500, 100));

    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    ASSERT_FALSE(src->read(s));

    write_file("stat", make_stat(600, 0, 600, 800, 0));   // idle frozen
    now_ms_ += 1000;

    ASSERT_TRUE(src->read(s)) << src->last_error();
    EXPECT_DOUBLE_EQ(s.values[tsup::CPU], 1.0);
}

TEST_F(ProcMetricsSourceTest, RatesAreIndependentOfTheInterval) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(0, 0, 0, 0));

    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    ASSERT_FALSE(src->read(s));

    write_file("stat", make_stat(200, 0, 200, 1600, 0));
    write_file("net/dev", make_netdev(2000, 0, 0, 0));   // 2000 B in 2 s
    now_ms_ += 2000;

    ASSERT_TRUE(src->read(s)) << src->last_error();
    EXPECT_DOUBLE_EQ(s.values[tsup::RX], 1000.0);
}

TEST_F(ProcMetricsSourceTest, StaleCountersAreRejected) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(1000, 2000, 500, 100));

    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    ASSERT_FALSE(src->read(s));

    now_ms_ += 500;   
    EXPECT_FALSE(src->read(s));
    EXPECT_NE(src->last_error().find("did not advance"), std::string::npos)
        << "actual: " << src->last_error();
}

TEST_F(ProcMetricsSourceTest, CounterResetIsRejected) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(5000, 5000, 0, 0));

    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    ASSERT_FALSE(src->read(s));

    write_file("stat", make_stat(200, 0, 200, 1600, 0));
    write_file("net/dev", make_netdev(10, 10, 0, 0));   // interface counters reset
    now_ms_ += 500;

    EXPECT_FALSE(src->read(s));
    EXPECT_NE(src->last_error().find("backwards"), std::string::npos)
        << "actual: " << src->last_error();
}

TEST_F(ProcMetricsSourceTest, RecoversAfterATransientFailure) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(1000, 2000, 0, 0));

    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    ASSERT_FALSE(src->read(s));

    remove_file("meminfo");
    write_file("stat", make_stat(200, 0, 200, 1600, 0));
    write_file("net/dev", make_netdev(2000, 3000, 0, 0));
    now_ms_ += 500;
    EXPECT_FALSE(src->read(s));

    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("stat", make_stat(300, 0, 300, 2400, 0));   // Δtotal 1000, Δidle 800
    write_file("net/dev", make_netdev(3000, 4000, 0, 0));  // Δrx 1000, Δtx 1000
    now_ms_ += 500;

    ASSERT_TRUE(src->read(s)) << src->last_error();
    EXPECT_DOUBLE_EQ(s.values[tsup::CPU], 0.2) << "delta must span one interval, not two";
    EXPECT_DOUBLE_EQ(s.values[tsup::RX], 2000.0);
}

TEST_F(ProcMetricsSourceTest, ResetForcesRepriming) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(1000, 2000, 0, 0));

    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    ASSERT_FALSE(src->read(s));

    write_file("stat", make_stat(200, 0, 200, 1600, 0));
    now_ms_ += 500;
    ASSERT_TRUE(src->read(s));

    src->reset();
    EXPECT_FALSE(src->primed());
    now_ms_ += 500;
    EXPECT_FALSE(src->read(s)) << "state was dropped, must prime again";
}

//  Source: error handling 

TEST_F(ProcMetricsSourceTest, MissingProcTreeFailsWithoutThrowing) {
    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    EXPECT_NO_THROW({ EXPECT_FALSE(src->read(s)); });
    EXPECT_FALSE(src->last_error().empty());
    EXPECT_NE(src->last_error().find("cannot open"), std::string::npos)
        << "actual: " << src->last_error();
}

TEST_F(ProcMetricsSourceTest, MissingSingleFileIsReportedWithItsPath) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("net/dev", make_netdev(1000, 2000, 0, 0));

    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    EXPECT_FALSE(src->read(s));
    EXPECT_NE(src->last_error().find("meminfo"), std::string::npos)
        << "actual: " << src->last_error();
}

TEST_F(ProcMetricsSourceTest, CorruptFileIsReportedNotParsedAsZero) {
    write_file("stat", "this is not /proc/stat\n");
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(1000, 2000, 0, 0));

    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    EXPECT_FALSE(src->read(s));
    EXPECT_NE(src->last_error().find("malformed"), std::string::npos)
        << "actual: " << src->last_error();
}

TEST_F(ProcMetricsSourceTest, UnknownInterfaceIsReported) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(1000, 2000, 500, 100));

    auto src = make_source("does_not_exist");
    MetricSample s{};
    s.prepare(tsup::sys().size());

   
    EXPECT_FALSE(src->read(s));
    EXPECT_NE(src->last_error().find("does_not_exist"), std::string::npos)
        << "actual: " << src->last_error();

    write_file("stat", make_stat(200, 0, 200, 1600, 0));
    now_ms_ += 500;
    EXPECT_FALSE(src->read(s)) << "the interface is still missing";
    EXPECT_NE(src->last_error().find("does_not_exist"), std::string::npos)
        << "actual: " << src->last_error();
}

TEST_F(ProcMetricsSourceTest, LastErrorIsClearedAfterAValidReading) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(1000, 2000, 0, 0));

    auto src = make_source();
    MetricSample s{};
    s.prepare(tsup::sys().size());
    ASSERT_FALSE(src->read(s));
    ASSERT_FALSE(src->last_error().empty());

    write_file("stat", make_stat(200, 0, 200, 1600, 0));
    now_ms_ += 500;
    ASSERT_TRUE(src->read(s));
    EXPECT_TRUE(src->last_error().empty());
}

//  Interface contract 

TEST_F(ProcMetricsSourceTest, UsableThroughTheAbstractInterface) {
    write_file("stat", make_stat(100, 0, 100, 800, 0));
    write_file("meminfo", make_meminfo(1000000, 250000));
    write_file("net/dev", make_netdev(1000, 2000, 0, 0));

    std::unique_ptr<IMetricsSource> source = make_source();
    EXPECT_EQ(source->name(), "proc");

    MetricSample s{};

    s.prepare(tsup::sys().size());
    ASSERT_FALSE(source->read(s));

    write_file("stat", make_stat(200, 0, 200, 1600, 0));
    write_file("net/dev", make_netdev(2000, 3000, 0, 0));
    now_ms_ += 1000;

    ASSERT_TRUE(source->read(s));
    EXPECT_GE(s.values[tsup::CPU], 0.0);
    EXPECT_LE(s.values[tsup::CPU], 1.0);
    EXPECT_GE(s.values[tsup::MEM], 0.0);
    EXPECT_LE(s.values[tsup::MEM], 1.0);
    EXPECT_DOUBLE_EQ(s.values[tsup::RX], 1000.0);
}



TEST(ProcMetricsSourceLive, ReadsTheRealProcFilesystem) {
    if (!std::filesystem::exists("/proc/stat")) {
        GTEST_SKIP() << "no /proc on this platform";
    }

    ProcMetricsSource src(tsup::sys(), "");   
    MetricSample s{};
    s.prepare(tsup::sys().size());

    EXPECT_FALSE(src.read(s)) << "the first reading must always be discarded";
    ASSERT_TRUE(src.primed());

    volatile double sink = 0.0;
    for (int i = 0; i < 5'000'000; ++i) sink += i * 0.5;
    (void)sink;

    ASSERT_TRUE(src.read(s)) << src.last_error();
    EXPECT_GE(s.values[tsup::CPU], 0.0);
    EXPECT_LE(s.values[tsup::CPU], 1.0);
    EXPECT_GT(s.values[tsup::MEM], 0.0) << "a running system always uses some RAM";
    EXPECT_LE(s.values[tsup::MEM], 1.0);
    EXPECT_GE(s.values[tsup::RX], 0.0);
    EXPECT_GE(s.values[tsup::TX], 0.0);
    EXPECT_GT(s.timestamp_ms, 1'600'000'000'000LL) << "wall-clock ms since epoch";
}


namespace {
constexpr double kGigabitBytes = 125000000.0;
}

// link speed advisory (pure), moved here with the code it tests 

TEST(ProcLinkSpeed, ParsesWhatTheInterfaceReports) {
    EXPECT_EQ(proc_parse::parse_link_speed_mbps("1000\n"), 1000);
    EXPECT_EQ(proc_parse::parse_link_speed_mbps("  40  "), 40);
    EXPECT_EQ(proc_parse::parse_link_speed_mbps("-1\n"), -1);
}

TEST(ProcLinkSpeed, RejectsWhatIsNotANumber) {
    EXPECT_FALSE(proc_parse::parse_link_speed_mbps("").has_value());
    EXPECT_FALSE(proc_parse::parse_link_speed_mbps("   ").has_value());
    EXPECT_FALSE(proc_parse::parse_link_speed_mbps("abc").has_value());
    EXPECT_FALSE(proc_parse::parse_link_speed_mbps("12x").has_value());
    EXPECT_FALSE(proc_parse::parse_link_speed_mbps("-").has_value());
}


TEST(ProcLinkSpeed, SaysNothingWhenTheInterfaceReportsNoSpeed) {
    EXPECT_FALSE(proc_parse::link_speed_advice(kGigabitBytes, -1).has_value());
    EXPECT_FALSE(proc_parse::link_speed_advice(kGigabitBytes, 0).has_value());
    EXPECT_FALSE(proc_parse::link_speed_advice(kGigabitBytes, 99999999999LL).has_value());
}

TEST(ProcLinkSpeed, SaysNothingWhenTheCeilingIsPlausible) {
    EXPECT_FALSE(proc_parse::link_speed_advice(kGigabitBytes, 1000).has_value());
    EXPECT_FALSE(proc_parse::link_speed_advice(kGigabitBytes / 2, 1000).has_value());
}

TEST(ProcLinkSpeed, AdvisesWhenTheCeilingIsAboveTheLink) {
    const auto advice = proc_parse::link_speed_advice(2 * kGigabitBytes, 1000);
    ASSERT_TRUE(advice.has_value());
    EXPECT_NE(advice->find("ceiling"), std::string::npos);
    EXPECT_NE(advice->find("125000000"), std::string::npos);
}

TEST(ProcLinkSpeed, AdvisesWhenTheCeilingIsFarBelowTheLink) {
    const auto advice = proc_parse::link_speed_advice(kGigabitBytes / 10, 1000);
    ASSERT_TRUE(advice.has_value());
    EXPECT_NE(advice->find("far below"), std::string::npos);
}



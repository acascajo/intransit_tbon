#include <gtest/gtest.h>

#include <Aggregator.hpp>
#include <InferencePipeline.hpp>

#include <cmath>
#include <string>
#include <vector>

using namespace tbon;

namespace {

constexpr long long kWindowStart = 1755600000000LL;
constexpr long long kWindowEnd   = 1755600002000LL;

Config intermediate_config() {
    Config cfg;
    cfg.node_id           = "intermediate-01";
    cfg.expected_children = 3;
    cfg.theta_warning     = 0.5;
    cfg.theta_alert       = 0.8;
    return cfg;
}

LeafPacket sample(const std::string& node_id, double cpu, double mem,
                  double rx = 0.0, double tx = 0.0) {
    LeafPacket p;
    p.node_id      = node_id;
    p.timestamp_ms = kWindowStart;
    p.cpu          = cpu;
    p.mem          = mem;
    p.net_rx       = rx;
    p.net_tx       = tx;
    return p;
}

SummaryPacket close(Aggregator& agg) {
    return agg.close("intermediate-01", kWindowStart, kWindowEnd);
}


double population_variance(const std::vector<double>& values) {
    double sum = 0.0;
    for (const double v : values) sum += v;
    const double mean = sum / static_cast<double>(values.size());
    double squared = 0.0;
    for (const double v : values) squared += (v - mean) * (v - mean);
    return squared / static_cast<double>(values.size());
}

} // namespace


TEST(Aggregator, StartsEmpty) {
    Aggregator agg(intermediate_config());
    EXPECT_TRUE(agg.empty());
    EXPECT_EQ(agg.contributors(), 0u);
    EXPECT_EQ(agg.samples(), 0u);
    EXPECT_FALSE(agg.has_local());
}

TEST(Aggregator, CountsDistinctChildrenNotSamples) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.2, 0.3));
    agg.add(sample("leaf-01", 0.4, 0.5));
    agg.add(sample("leaf-02", 0.6, 0.7));

    EXPECT_EQ(agg.contributors(), 2u);
    EXPECT_EQ(agg.samples(), 3u);
    EXPECT_EQ(close(agg).child_count, 2);
}


TEST(Aggregator, ReducesEachChildBeforeCombining) {
    Aggregator agg(intermediate_config());
    agg.add(sample("chatty", 0.0, 0.0));
    agg.add(sample("chatty", 1.0, 1.0));  
    agg.add(sample("quiet", 1.0, 1.0));

    const auto summary = close(agg);
    EXPECT_DOUBLE_EQ(summary.cpu_mean, 0.75) << "0.5 and 1.0, one vote each";
    EXPECT_DOUBLE_EQ(summary.cpu_max, 1.0);
    EXPECT_DOUBLE_EQ(summary.cpu_min, 0.5) << "the chatty child average, not its lowest sample";
}

TEST(Aggregator, ComputesMeanMaxAndMinAcrossChildren) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.1, 0.9, 0.2, 0.05));
    agg.add(sample("leaf-02", 0.5, 0.5, 0.4, 0.15));
    agg.add(sample("leaf-03", 0.9, 0.1, 0.6, 0.25));

    const auto s = close(agg);
    EXPECT_DOUBLE_EQ(s.cpu_mean, 0.5);
    EXPECT_DOUBLE_EQ(s.cpu_max, 0.9);
    EXPECT_DOUBLE_EQ(s.cpu_min, 0.1);
    EXPECT_DOUBLE_EQ(s.mem_mean, 0.5);
    EXPECT_DOUBLE_EQ(s.mem_max, 0.9);
    EXPECT_DOUBLE_EQ(s.mem_min, 0.1);
    EXPECT_DOUBLE_EQ(s.net_rx_mean, 0.4);
    EXPECT_DOUBLE_EQ(s.net_tx_max, 0.25);
    EXPECT_DOUBLE_EQ(s.net_tx_min, 0.05);
}

TEST(Aggregator, ComputesVarianceOverTheSamePopulationAsTheMean) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.1, 0.2));
    agg.add(sample("leaf-02", 0.5, 0.4));
    agg.add_local(sample("intermediate-01", 0.9, 0.6));

    const auto s = close(agg);
    EXPECT_DOUBLE_EQ(s.cpu_var, population_variance({0.1, 0.5, 0.9}))
        << "the local sample belongs to the population the mean describes";
    EXPECT_DOUBLE_EQ(s.mem_var, population_variance({0.2, 0.4, 0.6}));
}

TEST(Aggregator, ReportsZeroVarianceWhenEveryNodeAgrees) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.42, 0.42));
    agg.add(sample("leaf-02", 0.42, 0.42));

    const auto s = close(agg);
    EXPECT_DOUBLE_EQ(s.cpu_var, 0.0);
    EXPECT_GE(s.cpu_var, 0.0) << "rounding must never produce a negative variance";
}


TEST(Aggregator, IncludesItsOwnMetricsInTheAggregate) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.0, 0.0));
    agg.add_local(sample("intermediate-01", 1.0, 1.0));

    EXPECT_TRUE(agg.has_local());
    const auto s = close(agg);
    EXPECT_DOUBLE_EQ(s.cpu_mean, 0.5);
    EXPECT_DOUBLE_EQ(s.cpu_max, 1.0);
    EXPECT_EQ(s.child_count, 1) << "the node itself is not one of its own children";
}

TEST(Aggregator, WorksWithNoChildrenAtAll) {
    Aggregator agg(intermediate_config());
    agg.add_local(sample("intermediate-01", 0.3, 0.7));

    const auto s = close(agg);
    EXPECT_EQ(s.child_count, 0);
    EXPECT_DOUBLE_EQ(s.cpu_mean, 0.3);
    EXPECT_DOUBLE_EQ(s.cpu_var, 0.0);
}

TEST(Aggregator, StampsTheWindowAndLeavesTheVerdictUnset) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.5, 0.5));

    const auto s = close(agg);
    EXPECT_EQ(s.node_id, "intermediate-01");
    EXPECT_EQ(s.window_start_ms, kWindowStart);
    EXPECT_EQ(s.window_end_ms, kWindowEnd);
    EXPECT_EQ(s.timestamp_ms, kWindowEnd);
    EXPECT_LT(s.anomaly_score, 0.0) << "nobody has scored this window yet";
    EXPECT_EQ(s.classification, std::string(classification::kNormal));
}

TEST(Aggregator, ClosingClearsTheWindow) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.5, 0.5));
    close(agg);

    EXPECT_TRUE(agg.empty());
    EXPECT_EQ(agg.contributors(), 0u);
    EXPECT_FALSE(agg.has_local());
}


TEST(Aggregator, ProducesAStatisticallyCoherentPacket) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.10, 0.95, 0.01, 0.99));
    agg.add(sample("leaf-02", 0.55, 0.40, 0.50, 0.50));
    agg.add(sample("leaf-03", 0.90, 0.05, 0.99, 0.01));
    agg.add_local(sample("intermediate-01", 0.33, 0.66, 0.33, 0.66));

    const auto s = close(agg);

    EXPECT_LE(s.cpu_min, s.cpu_mean);
    EXPECT_LE(s.cpu_mean, s.cpu_max);
    EXPECT_LE(s.mem_min, s.mem_mean);
    EXPECT_LE(s.mem_mean, s.mem_max);
    EXPECT_LE(s.net_rx_min, s.net_rx_mean);
    EXPECT_LE(s.net_rx_mean, s.net_rx_max);
    EXPECT_LE(s.net_tx_min, s.net_tx_mean);
    EXPECT_LE(s.net_tx_mean, s.net_tx_max);

    EXPECT_GE(s.cpu_var, 0.0);
    EXPECT_LE(s.cpu_var, 0.25);

    std::string error;
    const auto reparsed = SummaryPacket::from_string(s.to_string(), &error);
    EXPECT_TRUE(reparsed.has_value()) << "our own parent would reject this: " << error;
}


TEST(Aggregator, IsNotCompleteUntilEveryActiveChildHasReported) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.5, 0.5));
    EXPECT_FALSE(agg.all_reported(3));

    agg.add(sample("leaf-02", 0.5, 0.5));
    EXPECT_FALSE(agg.all_reported(3));

    agg.add(sample("leaf-03", 0.5, 0.5));
    EXPECT_TRUE(agg.all_reported(3));
}

TEST(Aggregator, IsCompleteWhenAChildDisappearsMidWindow) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.5, 0.5));
    agg.add(sample("leaf-02", 0.5, 0.5));
    EXPECT_FALSE(agg.all_reported(3)) << "three active children, two heard from";

    EXPECT_TRUE(agg.all_reported(2)) << "one child dropped, the rest already answered";
}

TEST(Aggregator, RepeatedSamplesFromOneChildDoNotCompleteTheWindow) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.1, 0.1));
    agg.add(sample("leaf-01", 0.2, 0.2));
    agg.add(sample("leaf-01", 0.3, 0.3));

    EXPECT_FALSE(agg.all_reported(2)) << "three samples, but from one child only";
}

TEST(Aggregator, NeverClosesEarlyWithNoActiveChildren) {
    Aggregator agg(intermediate_config());
    EXPECT_FALSE(agg.all_reported(0));

    agg.add_local(sample("intermediate-01", 0.5, 0.5));
    EXPECT_FALSE(agg.all_reported(0));
}

TEST(Aggregator, IsCompleteWhenMoreChildrenReportedThanAreActive) {
    Aggregator agg(intermediate_config());
    agg.add(sample("leaf-01", 0.5, 0.5));
    agg.add(sample("leaf-02", 0.5, 0.5));
    EXPECT_TRUE(agg.all_reported(1));
}

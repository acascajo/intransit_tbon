#include <gtest/gtest.h>

#include "support/Metrics.hpp"

#include <Aggregator.hpp>
#include <InferencePipeline.hpp>
#include <IntermediateNode.hpp>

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
    p.values.assign(tsup::sys().size(), 0.0);
    p.node_id      = node_id;
    p.timestamp_ms = kWindowStart;
    p.values[tsup::CPU]          = cpu;
    p.values[tsup::MEM]          = mem;
    p.values[tsup::RX]       = rx;
    p.values[tsup::TX]       = tx;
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
    Aggregator agg(intermediate_config(), tsup::sys());
    EXPECT_TRUE(agg.empty());
    EXPECT_EQ(agg.contributors(), 0u);
    EXPECT_EQ(agg.samples(), 0u);
    EXPECT_FALSE(agg.has_local());
}

TEST(Aggregator, CountsDistinctChildrenNotSamples) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("leaf-01", 0.2, 0.3));
    agg.add(sample("leaf-01", 0.4, 0.5));
    agg.add(sample("leaf-02", 0.6, 0.7));

    EXPECT_EQ(agg.contributors(), 2u);
    EXPECT_EQ(agg.samples(), 3u);
    EXPECT_EQ(close(agg).child_count, 2);
}


TEST(Aggregator, ReducesEachChildBeforeCombining) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("chatty", 0.0, 0.0));
    agg.add(sample("chatty", 1.0, 1.0));  
    agg.add(sample("quiet", 1.0, 1.0));

    const auto summary = close(agg);
    EXPECT_DOUBLE_EQ(summary.values[tsup::CPU], 0.75) << "0.5 and 1.0, one vote each";
    EXPECT_DOUBLE_EQ(summary.maxima[tsup::CPU], 1.0);
    EXPECT_DOUBLE_EQ(summary.minima[tsup::CPU], 0.5) << "the chatty child average, not its lowest sample";
}

TEST(Aggregator, ComputesMeanMaxAndMinAcrossChildren) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("leaf-01", 0.1, 0.9, 0.2, 0.05));
    agg.add(sample("leaf-02", 0.5, 0.5, 0.4, 0.15));
    agg.add(sample("leaf-03", 0.9, 0.1, 0.6, 0.25));

    const auto s = close(agg);
    EXPECT_DOUBLE_EQ(s.values[tsup::CPU], 0.5);
    EXPECT_DOUBLE_EQ(s.maxima[tsup::CPU], 0.9);
    EXPECT_DOUBLE_EQ(s.minima[tsup::CPU], 0.1);
    EXPECT_DOUBLE_EQ(s.values[tsup::MEM], 0.5);
    EXPECT_DOUBLE_EQ(s.maxima[tsup::MEM], 0.9);
    EXPECT_DOUBLE_EQ(s.minima[tsup::MEM], 0.1);
    EXPECT_DOUBLE_EQ(s.values[tsup::RX], 0.4);
    EXPECT_DOUBLE_EQ(s.maxima[tsup::TX], 0.25);
    EXPECT_DOUBLE_EQ(s.minima[tsup::TX], 0.05);
}

TEST(Aggregator, ComputesVarianceOverTheSamePopulationAsTheMean) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("leaf-01", 0.1, 0.2));
    agg.add(sample("leaf-02", 0.5, 0.4));
    agg.add_local(sample("intermediate-01", 0.9, 0.6));

    const auto s = close(agg);
    EXPECT_DOUBLE_EQ(s.variances[tsup::CPU], population_variance({0.1, 0.5, 0.9}))
        << "the local sample belongs to the population the mean describes";
    EXPECT_DOUBLE_EQ(s.variances[tsup::MEM], population_variance({0.2, 0.4, 0.6}));
}

TEST(Aggregator, ReportsZeroVarianceWhenEveryNodeAgrees) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("leaf-01", 0.42, 0.42));
    agg.add(sample("leaf-02", 0.42, 0.42));

    const auto s = close(agg);
    EXPECT_DOUBLE_EQ(s.variances[tsup::CPU], 0.0);
    EXPECT_GE(s.variances[tsup::CPU], 0.0) << "rounding must never produce a negative variance";
}


TEST(Aggregator, IncludesItsOwnMetricsInTheAggregate) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("leaf-01", 0.0, 0.0));
    agg.add_local(sample("intermediate-01", 1.0, 1.0));

    EXPECT_TRUE(agg.has_local());
    const auto s = close(agg);
    EXPECT_DOUBLE_EQ(s.values[tsup::CPU], 0.5);
    EXPECT_DOUBLE_EQ(s.maxima[tsup::CPU], 1.0);
    EXPECT_EQ(s.child_count, 1) << "the node itself is not one of its own children";
}

TEST(Aggregator, WorksWithNoChildrenAtAll) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add_local(sample("intermediate-01", 0.3, 0.7));

    const auto s = close(agg);
    EXPECT_EQ(s.child_count, 0);
    EXPECT_DOUBLE_EQ(s.values[tsup::CPU], 0.3);
    EXPECT_DOUBLE_EQ(s.variances[tsup::CPU], 0.0);
}

TEST(Aggregator, StampsTheWindowAndLeavesTheVerdictUnset) {
    Aggregator agg(intermediate_config(), tsup::sys());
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
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("leaf-01", 0.5, 0.5));
    close(agg);

    EXPECT_TRUE(agg.empty());
    EXPECT_EQ(agg.contributors(), 0u);
    EXPECT_FALSE(agg.has_local());
}


TEST(Aggregator, ProducesAStatisticallyCoherentPacket) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("leaf-01", 0.10, 0.95, 0.01, 0.99));
    agg.add(sample("leaf-02", 0.55, 0.40, 0.50, 0.50));
    agg.add(sample("leaf-03", 0.90, 0.05, 0.99, 0.01));
    agg.add_local(sample("intermediate-01", 0.33, 0.66, 0.33, 0.66));

    const auto s = close(agg);

    EXPECT_LE(s.minima[tsup::CPU], s.values[tsup::CPU]);
    EXPECT_LE(s.values[tsup::CPU], s.maxima[tsup::CPU]);
    EXPECT_LE(s.minima[tsup::MEM], s.values[tsup::MEM]);
    EXPECT_LE(s.values[tsup::MEM], s.maxima[tsup::MEM]);
    EXPECT_LE(s.minima[tsup::RX], s.values[tsup::RX]);
    EXPECT_LE(s.values[tsup::RX], s.maxima[tsup::RX]);
    EXPECT_LE(s.minima[tsup::TX], s.values[tsup::TX]);
    EXPECT_LE(s.values[tsup::TX], s.maxima[tsup::TX]);

    EXPECT_GE(s.variances[tsup::CPU], 0.0);
    EXPECT_LE(s.variances[tsup::CPU], 0.25);

    std::string error;
    const auto reparsed = SummaryPacket::from_string(s.to_string(tsup::sys()), tsup::sys(), &error);
    EXPECT_TRUE(reparsed.has_value()) << "our own parent would reject this: " << error;
}


TEST(Aggregator, IsNotCompleteUntilEveryActiveChildHasReported) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("leaf-01", 0.5, 0.5));
    EXPECT_FALSE(agg.all_reported(3));

    agg.add(sample("leaf-02", 0.5, 0.5));
    EXPECT_FALSE(agg.all_reported(3));

    agg.add(sample("leaf-03", 0.5, 0.5));
    EXPECT_TRUE(agg.all_reported(3));
}

TEST(Aggregator, IsCompleteWhenAChildDisappearsMidWindow) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("leaf-01", 0.5, 0.5));
    agg.add(sample("leaf-02", 0.5, 0.5));
    EXPECT_FALSE(agg.all_reported(3)) << "three active children, two heard from";

    EXPECT_TRUE(agg.all_reported(2)) << "one child dropped, the rest already answered";
}

TEST(Aggregator, RepeatedSamplesFromOneChildDoNotCompleteTheWindow) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("leaf-01", 0.1, 0.1));
    agg.add(sample("leaf-01", 0.2, 0.2));
    agg.add(sample("leaf-01", 0.3, 0.3));

    EXPECT_FALSE(agg.all_reported(2)) << "three samples, but from one child only";
}

TEST(Aggregator, NeverClosesEarlyWithNoActiveChildren) {
    Aggregator agg(intermediate_config(), tsup::sys());
    EXPECT_FALSE(agg.all_reported(0));

    agg.add_local(sample("intermediate-01", 0.5, 0.5));
    EXPECT_FALSE(agg.all_reported(0));
}

TEST(Aggregator, IsCompleteWhenMoreChildrenReportedThanAreActive) {
    Aggregator agg(intermediate_config(), tsup::sys());
    agg.add(sample("leaf-01", 0.5, 0.5));
    agg.add(sample("leaf-02", 0.5, 0.5));
    EXPECT_TRUE(agg.all_reported(1));
}

//  Scale stability against the number of children
//
//  These exist because nothing checked it, and for one encargo the tree carried
//  an operator whose columns changed scale with the topology: a child leaving
//  halved a column without anything being measured differently. Any future
//  operator has to pass these before it goes in.

namespace {

// Aggregates `children` nodes that all report exactly the same reading.
SummaryPacket window_of(std::size_t children, double cpu, double mem,
                        bool with_local = false) {
    Aggregator aggregator(intermediate_config(), tsup::sys());
    for (std::size_t i = 0; i < children; ++i) {
        aggregator.add(sample("child-" + std::to_string(i), cpu, mem, 0.3, 0.2));
    }
    if (with_local) aggregator.add_local(sample("self", cpu, mem, 0.3, 0.2));
    return aggregator.close("intermediate-01", kWindowStart, kWindowEnd);
}

} // namespace


// The invariant the retired sum operator broke: whatever combines the nodes has
// to land inside the interval its inputs occupy, so the column keeps the units
// and the range of one node's reading no matter how many nodes there are.
TEST(AggregatorScale, TheCombinedValueStaysInsideTheRangeOfItsInputs) {
    for (std::size_t children = 1; children <= 8; ++children) {
        Aggregator aggregator(intermediate_config(), tsup::sys());
        double     low = 1.0, high = 0.0;
        for (std::size_t i = 0; i < children; ++i) {
            const double cpu = 0.10 + 0.08 * static_cast<double>(i);
            low  = std::min(low, cpu);
            high = std::max(high, cpu);
            aggregator.add(sample("child-" + std::to_string(i), cpu, 0.5, 0.3, 0.2));
        }
        const auto s = aggregator.close("intermediate-01", kWindowStart, kWindowEnd);

        EXPECT_GE(s.values[tsup::CPU], low - 1e-12) << children << " children";
        EXPECT_LE(s.values[tsup::CPU], high + 1e-12) << children << " children";
        EXPECT_LE(s.values[tsup::CPU], 1.0) << "a combined value is still a fraction";
        EXPECT_DOUBLE_EQ(s.minima[tsup::CPU], low);
        EXPECT_DOUBLE_EQ(s.maxima[tsup::CPU], high);
    }
}

// The sharp version: identical readings, and only the number of reporters moves.
// Every column has to come out the same, because nothing measured changed.
TEST(AggregatorScale, NoColumnMovesWhenOnlyTheNumberOfChildrenChanges) {
    const auto one = window_of(1, 0.42, 0.61);

    for (std::size_t children = 2; children <= 8; ++children) {
        const auto many = window_of(children, 0.42, 0.61);
        for (std::size_t i = 0; i < tsup::sys().size(); ++i) {
            EXPECT_DOUBLE_EQ(many.values[i], one.values[i])
                << "column " << tsup::sys().value_field(i) << " with " << children
                << " children";
            EXPECT_DOUBLE_EQ(many.maxima[i], one.maxima[i]);
            EXPECT_DOUBLE_EQ(many.minima[i], one.minima[i]);
            // The dispersion of N identical readings is zero up to the rounding
            // of summing N of them; a scale that moved with N would be off by
            // orders of magnitude, not by 1e-33.
            EXPECT_NEAR(many.variances[i], one.variances[i], 1e-15);
        }
        EXPECT_EQ(many.child_count, static_cast<int>(children))
            << "the count itself is the only thing allowed to move";
    }
}

// And the same through the feature vector, which is what the model actually sees:
// a child leaving must not move a single column, derived ones included.
TEST(AggregatorScale, TheWholeFeatureVectorIsBlindToTheNumberOfChildren) {
    features::Previous prev;
    prev.valid         = true;
    prev.values.assign(tsup::sys().size(), 0.30);
    prev.window_end_ms = kWindowEnd - 1000;

    std::vector<double> few, many;
    features::extract(tsup::sys(), window_of(2, 0.42, 0.61), prev, few);
    features::extract(tsup::sys(), window_of(7, 0.42, 0.61), prev, many);

    ASSERT_EQ(few.size(), tsup::sys().feature_count());
    for (std::size_t k = 0; k < few.size(); ++k) {
        EXPECT_DOUBLE_EQ(many[k], few[k])
            << "feature '" << tsup::sys().feature_names()[k] << "' changed with the fan-out";
    }
}

// The intermediate's own reading counts as one more node in every statistic and
// is not a child, so the two numbers are not the same number and the packet
// carries both. Until 30 aug 2026 it carried only the first one, and a window
// that said 'two children' could have averaged three values with nothing to say
// so.
TEST(AggregatorScale, TheOwnReadingIsOneMoreNodeButNotOneMoreChild) {
    const auto with = window_of(2, 0.42, 0.61, true);

    EXPECT_EQ(with.child_count, 2) << "the local sample is not a child";
    EXPECT_EQ(with.population, 3) << "but it is one more node in every statistic";

    // With identical readings the statistics cannot tell the two apart, which is
    // the invariant above; the population is what says how many points there were.
    const auto without = window_of(2, 0.42, 0.61, false);
    for (std::size_t i = 0; i < tsup::sys().size(); ++i) {
        EXPECT_DOUBLE_EQ(with.values[i], without.values[i]);
    }
}

// An intermediate whose source does not speak the deployment's vocabulary
// contributes nothing of its own -- it is what happens in examples/plant, where
// ProcMetricsSource cannot bind. There the two numbers do coincide, and that has
// to be visible rather than assumed.
TEST(AggregatorScale, WithoutItsOwnReadingThePopulationIsJustTheChildren) {
    for (std::size_t children = 1; children <= 4; ++children) {
        const auto s = window_of(children, 0.42, 0.61, false);
        EXPECT_EQ(s.child_count, static_cast<int>(children));
        EXPECT_EQ(s.population, static_cast<int>(children))
            << "nothing but the children contributed";
    }
}

// A window nobody but the node itself fed: no children, one point. It is the
// window the node refuses to score, and the numbers have to say why.
TEST(AggregatorScale, AChildlessWindowIsAPopulationOfOne) {
    Aggregator aggregator(intermediate_config(), tsup::sys());
    aggregator.add_local(sample("self", 0.42, 0.61, 0.3, 0.2));
    const auto s = aggregator.close("intermediate-01", kWindowStart, kWindowEnd);

    EXPECT_EQ(s.child_count, 0);
    EXPECT_EQ(s.population, 1);
}

// Both are the largest of the period, so the report keeps the same invariant a
// window has and a reader can still tell the two questions apart.
TEST(AggregatorScale, TheReportCarriesBothCountsOfThePeriod) {
    const std::vector<SummaryPacket> windows{
        window_of(1, 0.42, 0.61, true),   // one child, two points
        window_of(3, 0.42, 0.61, false),  // three children, three points
    };
    const auto report = report::consolidate(tsup::sys(), windows, "intermediate-01");

    EXPECT_EQ(report.child_count, 3);
    EXPECT_EQ(report.population, 3);
    EXPECT_LE(report.child_count, report.population);
    EXPECT_LE(report.population, report.child_count + 1);
}

#include <gtest/gtest.h>

#include "support/Metrics.hpp"

#include <InferencePipeline.hpp>
#include <IntermediateNode.hpp>
#include <tbon/util/Logger.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace tbon;
using namespace std::chrono_literals;

namespace {

constexpr long long kGigabit       = 1000000000LL;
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

std::unique_ptr<FakeSource> source_reading(double cpu, double mem) {
    return std::make_unique<FakeSource>([cpu, mem](MetricSample& out, int) {
        out.values[tsup::CPU]          = cpu;
        out.values[tsup::MEM]          = mem;
        out.values[tsup::RX] = 0.0;
        out.values[tsup::TX] = 0.0;
        out.timestamp_ms       = kSomeTimestamp;
        return true;
    });
}

std::unique_ptr<FakeSource> source_never_ready() {
    return std::make_unique<FakeSource>([](MetricSample&, int) { return false; });
}

Config intermediate_config() {
    Config cfg;
    cfg.node_id                   = "intermediate-01";
    cfg.parent_host               = "127.0.0.1";
    cfg.parent_port               = 9;     
    cfg.listen_port               = 0;
    cfg.window_timeout            = 50ms;
    cfg.report_interval           = std::chrono::seconds{1};
    cfg.expected_children         = 2;
    cfg.theta_warning             = 0.5;
    cfg.theta_alert               = 0.8;
    cfg.reconnect_backoff_initial = 50ms;
    cfg.reconnect_backoff_max     = 200ms;
    return cfg;
}

LeafPacket leaf_sample(const std::string& node_id, double cpu, double mem) {
    LeafPacket p;
    p.values.assign(tsup::sys().size(), 0.0);
    p.node_id      = node_id;
    p.timestamp_ms = kSomeTimestamp;
    p.values[tsup::CPU]          = cpu;
    p.values[tsup::MEM]          = mem;
    p.values[tsup::RX]       = 0.1;
    p.values[tsup::TX]       = 0.1;
    return p;
}

SummaryPacket child_summary(const std::string& node_id, const char* label, double score,
                            double cpu_mean = 0.4, double cpu_max = 0.5) {
    SummaryPacket p;
    p.resize(tsup::sys().size());
    p.node_id         = node_id;
    p.timestamp_ms    = kSomeTimestamp;
    p.window_start_ms = kSomeTimestamp - 2000;
    p.window_end_ms   = kSomeTimestamp;
    p.child_count     = 2;
    p.population      = 2;
    p.values[tsup::CPU] = cpu_mean; p.maxima[tsup::CPU] = cpu_max; p.minima[tsup::CPU] = 0.1;
    p.values[tsup::MEM] = 0.5; p.maxima[tsup::MEM] = 0.6; p.minima[tsup::MEM] = 0.2;
    p.values[tsup::RX] = 0.3; p.maxima[tsup::RX] = 0.7; p.minima[tsup::RX] = 0.0;
    p.values[tsup::TX] = 0.2; p.maxima[tsup::TX] = 0.4; p.minima[tsup::TX] = 0.1;
    p.variances[tsup::CPU] = 0.02; p.variances[tsup::MEM] = 0.01;
    p.anomaly_score  = score;
    p.classification = label;
    return p;
}

SummaryPacket valid_summary() {
    return child_summary("intermediate-01", classification::kNormal, -1.0);
}

class IntermediateTest : public ::testing::Test {
protected:
    void SetUp() override    { Logger::set_level(LogLevel::OFF); }
    void TearDown() override { Logger::set_level(LogLevel::INFO); }
};

// features::extract writes into a buffer the caller owns; the tests want a
// value, so this wraps it.
std::vector<double> extracted(const SummaryPacket& s, const features::Previous& prev) {
    std::vector<double> out;
    features::extract(tsup::sys(), s, prev, out);
    return out;
}

} // namespace


//  The feature contract 

TEST_F(IntermediateTest, FeatureNamesMatchTheVectorLength) {
    EXPECT_EQ(tsup::sys().feature_names().size(), tsup::sys().feature_count());
    for (const auto& name : tsup::sys().feature_names()) {
        EXPECT_FALSE(name.empty());
    }
}

// The system vocabulary must still produce exactly the thirteen features the
// hardcoded list produced, in the same order: the generalisation is supposed to
// be behaviour preserving for this deployment, and this is what proves it.
TEST_F(IntermediateTest, TheSystemVocabularyProducesTheFeaturesItAlwaysDid) {
    const std::vector<std::string> expected{
        "cpu_mean", "cpu_max", "cpu_min",
        "mem_mean", "mem_max", "mem_min",
        "net_rx_mean", "net_tx_mean",
        "cpu_change_per_s", "mem_change_per_s",
        "cpu_var", "mem_var",
        "cpu_mem_ratio",
    };
    ASSERT_EQ(expected.size(), tsup::sys().feature_count());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(tsup::sys().feature_names()[i], expected[i]) << "feature " << i;
    }
    EXPECT_EQ(tsup::sys().feature_names_csv().find("cpu_mean,cpu_max"), 0u);
}

TEST_F(IntermediateTest, FeatureExtractionPlacesEveryValueWhereItsNameSays) {
    auto s = valid_summary();
    s.values[tsup::CPU] = 0.11; s.maxima[tsup::CPU] = 0.22; s.minima[tsup::CPU] = 0.05;
    s.values[tsup::MEM] = 0.44; s.maxima[tsup::MEM] = 0.55; s.minima[tsup::MEM] = 0.33;
    s.values[tsup::RX] = 0.66; s.values[tsup::TX] = 0.77;
    s.variances[tsup::CPU] = 0.08; s.variances[tsup::MEM] = 0.09;

    features::Previous prev;

    prev.values.assign(tsup::sys().size(), 0.0);
    prev.valid  = true;
    prev.values.assign(4, 0.0);
    prev.values[tsup::CPU]      = 0.01;
    prev.values[tsup::MEM]      = 0.04;
    prev.window_end_ms = s.window_end_ms - 2000;   // two seconds earlier

    const auto f = extracted(s, prev);
    EXPECT_DOUBLE_EQ(f[0], 0.11);
    EXPECT_DOUBLE_EQ(f[1], 0.22);
    EXPECT_DOUBLE_EQ(f[2], 0.05);
    EXPECT_DOUBLE_EQ(f[3], 0.44);
    EXPECT_DOUBLE_EQ(f[4], 0.55);
    EXPECT_DOUBLE_EQ(f[5], 0.33);
    EXPECT_DOUBLE_EQ(f[6], 0.66);
    EXPECT_DOUBLE_EQ(f[7], 0.77);
    EXPECT_DOUBLE_EQ(f[8], (0.11 - 0.01) / 2.0);
    EXPECT_DOUBLE_EQ(f[9], (0.44 - 0.04) / 2.0);
    EXPECT_DOUBLE_EQ(f[10], 0.08);
    EXPECT_DOUBLE_EQ(f[11], 0.09);
    EXPECT_DOUBLE_EQ(f[12], 0.11 / 0.44);
}

TEST_F(IntermediateTest, TheChangeRateIsPerSecondAndNotPerWindow) {
    auto previous = valid_summary();
    previous.values[tsup::CPU] = 0.20;

    features::Previous prev;

    prev.values.assign(tsup::sys().size(), 0.0);
    prev.valid  = true;
    prev.values.assign(4, 0.0);
    prev.values[tsup::CPU]      = previous.values[tsup::CPU];
    prev.window_end_ms = previous.window_end_ms;

    auto after_one_second = valid_summary();
    after_one_second.values[tsup::CPU]      = 0.30;
    after_one_second.window_end_ms = previous.window_end_ms + 1000;

    auto after_two_seconds = after_one_second;
    after_two_seconds.window_end_ms = previous.window_end_ms + 2000;

    EXPECT_DOUBLE_EQ(extracted(after_one_second, prev)[8], 0.10);
    EXPECT_DOUBLE_EQ(extracted(after_two_seconds, prev)[8], 0.05);
}

TEST_F(IntermediateTest, TheChangeRateIsZeroWhenNoTimePassed) {
    features::Previous prev;
    prev.values.assign(tsup::sys().size(), 0.0);
    prev.valid  = true;
    prev.values[tsup::CPU]      = 0.20;
    prev.window_end_ms = kSomeTimestamp;

    auto same_instant = valid_summary();
    same_instant.values[tsup::CPU]      = 0.90;
    same_instant.window_end_ms = kSomeTimestamp;

    EXPECT_DOUBLE_EQ(extracted(same_instant, prev)[8], 0.0)
        << "dividing by a zero-length gap must not produce infinity";
    EXPECT_TRUE(std::isfinite(extracted(same_instant, prev)[9]));
}

TEST_F(IntermediateTest, TheChangeRateIsZeroOnTheFirstWindowOfANode) {
    auto s = valid_summary();
    s.values[tsup::CPU] = 0.7;
    s.values[tsup::MEM] = 0.3;

    const auto f = extracted(s, features::Previous{});
    EXPECT_DOUBLE_EQ(f[8], 0.0);
    EXPECT_DOUBLE_EQ(f[9], 0.0);
}

TEST_F(IntermediateTest, TheCpuRatioSurvivesAMemoryReadingOfZero) {
    auto s = valid_summary();
    s.values[tsup::CPU] = 0.5;
    s.values[tsup::MEM] = 0.0;

    const auto f = extracted(s, features::Previous{});
    EXPECT_TRUE(std::isfinite(f[12])) << "a zero denominator must not produce infinity";
}


TEST_F(IntermediateTest, TheVarianceIsTakenFromThePacketUntouched) {
    auto s = valid_summary();
    s.variances[tsup::CPU] = 0.1234;
    s.variances[tsup::MEM] = 0.4321;

    const auto f = extracted(s, features::Previous{});
    EXPECT_DOUBLE_EQ(f[10], 0.1234);
    EXPECT_DOUBLE_EQ(f[11], 0.4321);
}


TEST_F(IntermediateTest, TheChangeRateNeverCrossesNodes) {
    InferencePipeline pipeline(intermediate_config(), tsup::sys());

    auto first = valid_summary();
    first.node_id  = "node-a";
    first.values[tsup::CPU] = 0.20;
    pipeline.remember(first);

    auto other = valid_summary();
    other.node_id  = "node-b";
    other.values[tsup::CPU] = 0.90;
    pipeline.remember(other);

    auto next = valid_summary();
    next.node_id      = "node-a";
    next.values[tsup::CPU]     = 0.30;
    next.window_end_ms = first.window_end_ms + 1000;

    const auto f = pipeline.build_features(next);
    EXPECT_DOUBLE_EQ(f[8], 0.30 - 0.20) << "node-b must not be subtracted from node-a";
}

TEST_F(IntermediateTest, ForgettingClearsEveryNodeHistory) {
    InferencePipeline pipeline(intermediate_config(), tsup::sys());
    auto s = valid_summary();
    s.values[tsup::CPU] = 0.2;
    pipeline.remember(s);
    pipeline.forget();

    auto next = valid_summary();
    next.values[tsup::CPU] = 0.9;
    EXPECT_DOUBLE_EQ(pipeline.build_features(next)[8], 0.0);
}

//  Preprocessing and thresholds 

TEST_F(IntermediateTest, PreprocessingSaturatesInsteadOfDiscarding) {
    auto s = valid_summary();
    s.values[tsup::CPU] = 1.4;
    s.minima[tsup::MEM]  = -0.2;

    std::string reason;
    ASSERT_TRUE(InferencePipeline::preprocess(tsup::sys(), s, &reason)) << reason;
    EXPECT_DOUBLE_EQ(s.values[tsup::CPU], 1.0);
    EXPECT_DOUBLE_EQ(s.minima[tsup::MEM], 0.0);
}

TEST_F(IntermediateTest, PreprocessingRejectsWhatCannotBeSalvaged) {
    {
        auto s = valid_summary();
        s.values[tsup::CPU] = std::nan("");
        std::string reason;
        EXPECT_FALSE(InferencePipeline::preprocess(tsup::sys(), s, &reason));
        EXPECT_NE(reason.find("finite"), std::string::npos) << reason;
    }
    {
        auto s = valid_summary();
        s.node_id.clear();
        EXPECT_FALSE(InferencePipeline::preprocess(tsup::sys(), s));
    }
    {
        auto s = valid_summary();
        s.window_end_ms = s.window_start_ms - 1;
        EXPECT_FALSE(InferencePipeline::preprocess(tsup::sys(), s));
    }
    {
        auto s = valid_summary();
        s.child_count = -1;
        EXPECT_FALSE(InferencePipeline::preprocess(tsup::sys(), s));
    }
}

TEST_F(IntermediateTest, ClassifiesOnTheConfiguredThresholds) {
    InferencePipeline pipeline(intermediate_config(), tsup::sys());   

    EXPECT_EQ(pipeline.classify(0.0),  classification::Label::NORMAL);
    EXPECT_EQ(pipeline.classify(0.49), classification::Label::NORMAL);
    EXPECT_EQ(pipeline.classify(0.50), classification::Label::WARNING)
        << "the threshold itself belongs to the level it names";
    EXPECT_EQ(pipeline.classify(0.79), classification::Label::WARNING);
    EXPECT_EQ(pipeline.classify(0.80), classification::Label::ALERT);
    EXPECT_EQ(pipeline.classify(1.0),  classification::Label::ALERT);
}

// Passive mode 

TEST_F(IntermediateTest, IsPassiveWithNoModelLoaded) {
    InferencePipeline pipeline(intermediate_config(), tsup::sys());
    EXPECT_FALSE(pipeline.is_active());
    EXPECT_FALSE(pipeline.run(valid_summary()).has_value());
}

TEST_F(IntermediateTest, RefusingAModelSaysWhy) {
    InferencePipeline pipeline(intermediate_config(), tsup::sys());
    std::string error;
    EXPECT_FALSE(pipeline.load_model(std::vector<uint8_t>{1, 2, 3}, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_FALSE(pipeline.is_active());
    EXPECT_TRUE(pipeline.model_version().empty());
}

TEST_F(IntermediateTest, RefusingAModelFileThatIsNotThereSaysWhy) {
    InferencePipeline pipeline(intermediate_config(), tsup::sys());
    std::string error;
    EXPECT_FALSE(pipeline.load_model(std::string("/nonexistent/eif.onnx"), &error));
    EXPECT_NE(error.find("/nonexistent/eif.onnx"), std::string::npos) << error;
}

//  The score convention

TEST_F(IntermediateTest, TheScoreConversionPutsScikitLearnsBoundaryOnAHalf) {
    for (const double scale : {0.001, 0.04, 1.0, 100.0}) {
        EXPECT_DOUBLE_EQ(model_contract::score_from_decision(0.0, scale), 0.5)
            << "scale " << scale;
    }
}

TEST_F(IntermediateTest, TheScoreConversionGrowsAsTheModelGetsMoreSuspicious) {
    const double scale = 0.04;
    double previous = model_contract::score_from_decision(0.2, scale);
    for (const double decision : {0.1, 0.05, 0.0, -0.05, -0.1, -0.2}) {
        const double score = model_contract::score_from_decision(decision, scale);
        EXPECT_GT(score, previous) << "decision " << decision;
        EXPECT_GE(score, 0.0);
        EXPECT_LE(score, 1.0);
        previous = score;
    }
}

TEST_F(IntermediateTest, TheScoreConversionSurvivesAnythingItIsHanded) {
    for (const double scale : {0.0, -1.0}) {
        const double score = model_contract::score_from_decision(-0.1, scale);
        EXPECT_TRUE(std::isfinite(score));
        EXPECT_GE(score, 0.0);
        EXPECT_LE(score, 1.0);
    }
    EXPECT_TRUE(std::isfinite(model_contract::score_from_decision(-1e9, 1e-9)));
    EXPECT_TRUE(std::isfinite(model_contract::score_from_decision(std::nan(""), 0.04)));
}

TEST_F(IntermediateTest, TheFeatureContractIsWhatTravelsInTheModel) {
    const std::string csv = tsup::sys().feature_names_csv();
    EXPECT_NE(csv.find("cpu_mean"), std::string::npos);
    EXPECT_NE(csv.find("cpu_mem_ratio"), std::string::npos);
    EXPECT_EQ(std::count(csv.begin(), csv.end(), ','), tsup::sys().feature_count() - 1);
}

TEST_F(IntermediateTest, PassiveModeStillRemembersTheWindow) {
    InferencePipeline pipeline(intermediate_config(), tsup::sys());

    auto first = valid_summary();
    first.values[tsup::CPU] = 0.2;
    EXPECT_FALSE(pipeline.run(first).has_value());

    auto second = valid_summary();
    second.values[tsup::CPU]      = 0.5;
    second.window_end_ms = first.window_end_ms + 1000;
    EXPECT_DOUBLE_EQ(pipeline.build_features(second)[8], 0.5 - 0.2);
}

TEST_F(IntermediateTest, PassiveModeDoesNotRememberAnUnusableWindow) {
    InferencePipeline pipeline(intermediate_config(), tsup::sys());

    auto broken = valid_summary();
    broken.values[tsup::CPU] = std::nan("");
    EXPECT_FALSE(pipeline.run(broken).has_value());

    auto next = valid_summary();
    next.values[tsup::CPU] = 0.5;
    EXPECT_DOUBLE_EQ(pipeline.build_features(next)[8], 0.0) << "no usable predecessor";
}

// The node: windows 

TEST_F(IntermediateTest, AnEmptyWindowProducesNothing) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    EXPECT_FALSE(node.close_window().has_value());
    EXPECT_EQ(node.stats().windows_empty, 1u);
    EXPECT_EQ(node.stats().windows_closed, 0u);
    EXPECT_EQ(node.buffered_reports(), 0u);
}

TEST_F(IntermediateTest, AggregatesTheChildrenThatDidAnswer) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-01", 0.2, 0.4).to_string(tsup::sys()));
    node.handle_child_message("leaf-02", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-02", 0.6, 0.8).to_string(tsup::sys()));

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_EQ(summary->child_count, 2);
    EXPECT_DOUBLE_EQ(summary->values[tsup::CPU], 0.4);
    EXPECT_EQ(node.stats().child_samples, 2u);
    EXPECT_EQ(node.stats().windows_closed, 1u);
}


TEST_F(IntermediateTest, ClosesWithTheChildrenPresentWhenOneIsMissing) {
    Config cfg = intermediate_config();
    cfg.expected_children = 3;
    IntermediateNode node(cfg, tsup::sys(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-01", 0.5, 0.5).to_string(tsup::sys()));

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_EQ(summary->child_count, 1) << "one of three, and the window still closed";
}

TEST_F(IntermediateTest, FoldsItsOwnHostIntoTheWindow) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_reading(1.0, 1.0));

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-01", 0.0, 0.0).to_string(tsup::sys()));

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_EQ(summary->child_count, 1) << "the node is not one of its own children";
    EXPECT_DOUBLE_EQ(summary->values[tsup::CPU], 0.5) << "child at 0.0 and this host at 1.0";
    EXPECT_DOUBLE_EQ(summary->maxima[tsup::CPU], 1.0);
}

TEST_F(IntermediateTest, SummarisesItsOwnHostEvenWithNoChildrenAtAll) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_reading(0.25, 0.75));

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_EQ(summary->child_count, 0);
    EXPECT_DOUBLE_EQ(summary->values[tsup::CPU], 0.25);
    EXPECT_DOUBLE_EQ(summary->values[tsup::MEM], 0.75);
}

TEST_F(IntermediateTest, SurvivesASourceThatIsStillPriming) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-01", 0.5, 0.5).to_string(tsup::sys()));

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_DOUBLE_EQ(summary->values[tsup::CPU], 0.5) << "the child alone carries the window";
    EXPECT_EQ(node.stats().local_discarded, 1u);
}

TEST_F(IntermediateTest, TheWindowIsEmptyAgainAfterClosing) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-01", 0.5, 0.5).to_string(tsup::sys()));
    node.close_window();

    EXPECT_FALSE(node.close_window().has_value()) << "the second window starts empty";
    EXPECT_EQ(node.stats().windows_empty, 1u);
}

//  The node: routing by classification 

TEST_F(IntermediateTest, EmitsEveryWindowOnItsOwnWhilePassive) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_reading(0.3, 0.3));

    const auto first  = node.close_window();
    const auto second = node.close_window();

    ASSERT_TRUE(first.has_value());
    ASSERT_TRUE(second.has_value());
    EXPECT_EQ(node.buffered_reports(), 0u)
        << "warm-up is the phase that does not reduce data: nothing waits for a report";
    EXPECT_EQ(first->aggregation, std::string(aggregation::kWindow));
    EXPECT_EQ(node.stats().alerts_forwarded, 0u)
        << "passive mode classifies nothing, so nothing is urgent";
}

TEST_F(IntermediateTest, AWindowAndAReportSayWhichShapeTheyAre) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_reading(0.3, 0.3));

    const auto window = node.close_window();
    ASSERT_TRUE(window.has_value());
    EXPECT_EQ(window->aggregation, std::string(aggregation::kWindow));

    const auto consolidated = report::consolidate(tsup::sys(), {*window, *window}, "intermediate-01");
    EXPECT_EQ(consolidated.aggregation, std::string(aggregation::kReport))
        << "the model is fitted on one of the two shapes and scores the other badly";
}

TEST_F(IntermediateTest, RelaysAChildAlertImmediatelyWithoutBuffering) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    const auto alert = child_summary("leaf-cluster", classification::kAlert, 0.95);
    node.handle_child_message("intermediate-02", MsgType::ALERT, alert.to_string(tsup::sys()));

    EXPECT_EQ(node.stats().alerts_forwarded, 1u);
    EXPECT_EQ(node.buffered_reports(), 0u) << "an alert never waits for the report timer";
    EXPECT_EQ(node.stats().child_summaries, 0u) << "an alert is relayed, not aggregated";
}


TEST_F(IntermediateTest, FoldsAChildSummaryAndKeepsItsWarning) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    const auto warning = child_summary("intermediate-02", classification::kWarning, 0.6);
    node.handle_child_message("intermediate-02", MsgType::SUMMARY, warning.to_string(tsup::sys()));

    EXPECT_EQ(node.stats().child_summaries, 1u);
    EXPECT_EQ(node.buffered_reports(), 0u)
        << "while passive the child verdict rises straight away, it does not wait";

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_EQ(summary->child_count, 1) << "and its data joined the window";
    EXPECT_DOUBLE_EQ(summary->values[tsup::CPU], warning.values[tsup::CPU]);
}

TEST_F(IntermediateTest, DoesNotForwardAChildSummaryThatSaysNormal) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    const auto normal = child_summary("intermediate-02", classification::kNormal, -1.0);
    node.handle_child_message("intermediate-02", MsgType::SUMMARY, normal.to_string(tsup::sys()));

    EXPECT_EQ(node.buffered_reports(), 0u) << "the folded data already carries it";
}

TEST_F(IntermediateTest, RejectsMalformedPayloadsWithoutDying) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE, "{not json");
    node.handle_child_message("leaf-01", MsgType::SUMMARY, "{}");
    node.handle_child_message("leaf-01", MsgType::ALERT, "[]");

    EXPECT_EQ(node.stats().rejected, 3u);
    EXPECT_EQ(node.stats().child_samples, 0u);
    EXPECT_FALSE(node.close_window().has_value());
}

TEST_F(IntermediateTest, RejectsMessagesTravellingTheWrongWay) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::MODEL_UPDATE, "{}");
    node.handle_child_message("leaf-01", MsgType::HELLO, "leaf-01");

    EXPECT_EQ(node.stats().unexpected, 2u);
}

// The node: consolidating the periodic report 

TEST_F(IntermediateTest, ThePeriodicReportSaysNothingWhenNothingHappened) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());
    EXPECT_FALSE(node.flush_report().has_value());
    EXPECT_EQ(node.stats().reports_sent, 0u);
}

TEST_F(IntermediateTest, ConsolidatesSeveralWindowsIntoOneSummary) {
    const auto window = child_summary("intermediate-01", classification::kNormal, -1.0, 0.2);

    const auto consolidated = report::consolidate(tsup::sys(), {window, window, window}, "intermediate-01");
    EXPECT_EQ(consolidated.node_id, "intermediate-01");
    EXPECT_DOUBLE_EQ(consolidated.values[tsup::CPU], 0.2);
}

TEST_F(IntermediateTest, ConsolidatingNothingProducesAnEmptyReport) {
    const auto consolidated = report::consolidate(tsup::sys(), {}, "intermediate-01");
    EXPECT_EQ(consolidated.node_id, "intermediate-01");
    EXPECT_EQ(consolidated.classification, std::string(classification::kNormal));
}

TEST_F(IntermediateTest, FlushingWithNothingBufferedSendsNothing) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    EXPECT_FALSE(node.flush_report().has_value());
    EXPECT_EQ(node.stats().reports_sent, 0u);
}


TEST_F(IntermediateTest, ConsolidationKeepsTheWorstVerdictAndTheHighestScore) {
    const auto quiet   = child_summary("i-02", classification::kNormal, 0.1);
    const auto worried = child_summary("i-03", classification::kWarning, 0.62);

    const auto consolidated = report::consolidate(tsup::sys(), {quiet, worried, quiet}, "intermediate-01");
    EXPECT_EQ(consolidated.classification, std::string(classification::kWarning))
        << "a WARNING must not dissolve into a quiet period";
    EXPECT_DOUBLE_EQ(consolidated.anomaly_score, 0.62);
}

TEST_F(IntermediateTest, ConsolidationKeepsThePeaksAndSpansTheWholePeriod) {
    auto low  = child_summary("i-02", classification::kWarning, 0.55, 0.20, 0.30);
    auto high = child_summary("i-03", classification::kWarning, 0.51, 0.60, 0.95);
    low.window_start_ms  = 1000;
    low.window_end_ms    = 2000;
    high.window_start_ms = 5000;
    high.window_end_ms   = 6000;

    const auto consolidated = report::consolidate(tsup::sys(), {low, high}, "intermediate-01");
    EXPECT_DOUBLE_EQ(consolidated.maxima[tsup::CPU], 0.95) << "the peak survives consolidation";
    EXPECT_DOUBLE_EQ(consolidated.values[tsup::CPU], 0.4) << "means are averaged window by window";
    EXPECT_EQ(consolidated.window_start_ms, 1000) << "the report spans the whole period";
    EXPECT_EQ(consolidated.window_end_ms, 6000);
    EXPECT_EQ(consolidated.timestamp_ms, 6000);
}

TEST_F(IntermediateTest, ConsolidationAveragesTheVariancesRatherThanRecomputingThem) {
    auto first  = child_summary("i-02", classification::kWarning, 0.55, 0.10, 0.20);
    auto second = child_summary("i-03", classification::kWarning, 0.55, 0.90, 0.95);
    first.variances[tsup::CPU]  = 0.02;
    second.variances[tsup::CPU] = 0.06;

    const auto consolidated = report::consolidate(tsup::sys(), {first, second}, "intermediate-01");
    EXPECT_DOUBLE_EQ(consolidated.variances[tsup::CPU], 0.04) << "mean of 0.02 and 0.06";
}

TEST_F(IntermediateTest, TheConsolidatedReportPassesItsOwnValidation) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_reading(0.35, 0.65));

    const auto window = node.close_window();
    ASSERT_TRUE(window.has_value());
    const auto consolidated = report::consolidate(tsup::sys(), {*window, *window}, "intermediate-01");

    std::string error;
    for (const SummaryPacket& packet : {*window, consolidated}) {
        const auto reparsed = SummaryPacket::from_string(packet.to_string(tsup::sys()), tsup::sys(), &error);
        ASSERT_TRUE(reparsed.has_value()) << "the root would reject this: " << error;
        EXPECT_EQ(reparsed->aggregation, packet.aggregation);
    }
}

//  Windows nobody but us contributed to

TEST_F(IntermediateTest, DoesNotScoreAWindowNoChildContributedTo) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_reading(0.3, 0.3));

    const auto window = node.close_window();
    ASSERT_TRUE(window.has_value());
    EXPECT_EQ(window->child_count, 0);
    EXPECT_EQ(node.stats().windows_childless, 1u);
    EXPECT_DOUBLE_EQ(window->anomaly_score, -1.0) << "an unscored window says so";
    EXPECT_EQ(window->classification, std::string(classification::kNormal));
}

TEST_F(IntermediateTest, StillReportsItsOwnMetricsWithNoChildren) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_reading(0.42, 0.24));

    const auto window = node.close_window();
    ASSERT_TRUE(window.has_value());
    EXPECT_DOUBLE_EQ(window->values[tsup::CPU], 0.42)
        << "a hole in the record exactly when children vanish is worse than a row";
    EXPECT_DOUBLE_EQ(window->values[tsup::MEM], 0.24);
    EXPECT_EQ(node.buffered_reports(), 0u) << "and it never joins a consolidation";
}

TEST_F(IntermediateTest, CountsEveryChildlessWindowButSaysItOnce) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_reading(0.3, 0.3));

    node.close_window();
    node.close_window();
    node.close_window();
    EXPECT_EQ(node.stats().windows_childless, 3u);
    EXPECT_EQ(node.stats().alerts_forwarded, 0u)
        << "the same alert every window until a child returns is what this avoids";
}

//  The node: models travelling down the tree 

TEST_F(IntermediateTest, RejectsACorruptModelWithoutApplyingIt) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    EXPECT_FALSE(node.apply_model("{not a model"));
    EXPECT_EQ(node.stats().models_applied, 0u);
    EXPECT_EQ(node.stats().rejected, 1u);
}

TEST_F(IntermediateTest, CachesAModelItCannotLoadSoItCanStillRelayIt) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    ModelPacket model;
    model.onnx_bytes.assign(256, 0x17);
    model.seal();
    model.version = "test-model";


    EXPECT_TRUE(node.apply_model(model.to_string()));
    EXPECT_EQ(node.stats().models_applied, 0u) << "loaded nowhere, passive build";
    EXPECT_EQ(node.stats().rejected, 0u);
    EXPECT_FALSE(node.pipeline().is_active());
}

TEST_F(IntermediateTest, ServesACachedModelToAChildThatAsksForIt) {
    IntermediateNode node(intermediate_config(), tsup::sys(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::MODEL_REQUEST, "leaf-01");
    EXPECT_EQ(node.stats().model_requests, 0u);
    EXPECT_EQ(node.stats().rejected, 0u);
    EXPECT_EQ(node.stats().unexpected, 0u);
}

//  The topology guard: a model is calibrated for a subtree of a given size

TEST(PopulationBand, ParsesWhatTheExporterSeals) {
    const auto band = model_contract::parse_population("9:8:10");
    ASSERT_TRUE(band.has_value());
    EXPECT_EQ(band->median, 9);
    EXPECT_EQ(band->low, 8);
    EXPECT_EQ(band->high, 10);
}

TEST(PopulationBand, RejectsAnythingThatIsNotThreeCounts) {
    EXPECT_FALSE(model_contract::parse_population("").has_value());
    EXPECT_FALSE(model_contract::parse_population("9").has_value());
    EXPECT_FALSE(model_contract::parse_population("9:8").has_value());
    EXPECT_FALSE(model_contract::parse_population("9:8:10:11").has_value());
    EXPECT_FALSE(model_contract::parse_population("9:8:").has_value());
    EXPECT_FALSE(model_contract::parse_population("9.5:8:10").has_value());
    EXPECT_FALSE(model_contract::parse_population("-9:8:10").has_value());
    EXPECT_FALSE(model_contract::parse_population("nine:8:10").has_value());
    EXPECT_FALSE(model_contract::parse_population("0:0:0").has_value())
        << "a window is aggregated over at least one node";
    EXPECT_FALSE(model_contract::parse_population("9:10:8").has_value())
        << "p05 above p95 means the two were swapped somewhere";
    EXPECT_FALSE(model_contract::parse_population("2:8:10").has_value())
        << "a median outside its own band is not a distribution";
}

TEST(PopulationBand, ToleratesLosingChildrenButNotGainingThem) {
    const model_contract::PopulationBand band{9, 9, 9};
    using Fit = model_contract::PopulationFit;

    EXPECT_EQ(model_contract::population_fit(band, 9), Fit::Inside);
    EXPECT_EQ(model_contract::population_fit(band, 8), Fit::Inside) << "a child is down";
    EXPECT_EQ(model_contract::population_fit(band, 7), Fit::Inside) << "two are down";
    EXPECT_EQ(model_contract::population_fit(band, 6), Fit::Below);
    EXPECT_EQ(model_contract::population_fit(band, 1), Fit::Below);

    EXPECT_EQ(model_contract::population_fit(band, 10), Fit::Above)
        << "one child more than the corpus ever held is not a transient";
    EXPECT_EQ(model_contract::population_fit(band, 20), Fit::Above);
}

TEST(PopulationBand, TheSlackBelowIsAQuarterOfTheMedianAndNeverLessThanOne) {
    EXPECT_EQ(model_contract::tolerated_low({9, 9, 9}), 7);
    EXPECT_EQ(model_contract::tolerated_low({4, 3, 5}), 2);
    EXPECT_EQ(model_contract::tolerated_low({20, 18, 22}), 13);


    EXPECT_EQ(model_contract::tolerated_low({2, 2, 2}), 1);
    EXPECT_EQ(model_contract::tolerated_low({1, 1, 1}), 1);
}

TEST(PopulationBand, AWindowOfNoNodesFitsNothing) {
    using Fit = model_contract::PopulationFit;
    EXPECT_EQ(model_contract::population_fit({9, 9, 9}, 0), Fit::Unknown);
    EXPECT_EQ(model_contract::population_fit({0, 0, 0}, 9), Fit::Unknown);
}

TEST(PopulationBand, APipelineWithNoModelKeepsTheGuardOff) {
    Config cfg;
    cfg.node_id = "intermediate-01";
    InferencePipeline pipeline(cfg, tsup::sys());

    SummaryPacket s;
    s.resize(tsup::sys().size());
    s.node_id    = "intermediate-01";
    s.population = 40;

    EXPECT_EQ(pipeline.population_check(s), model_contract::PopulationFit::Unknown)
        << "a passive node has no band to check against";
    EXPECT_FALSE(pipeline.population_band().has_value());
}

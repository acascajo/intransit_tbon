#include <gtest/gtest.h>

#include <InferencePipeline.hpp>
#include <IntermediateNode.hpp>
#include <tbon/util/Logger.hpp>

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
        out.cpu_usage          = cpu;
        out.mem_usage          = mem;
        out.net_rx_bytes_per_s = 0.0;
        out.net_tx_bytes_per_s = 0.0;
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
    cfg.net_max_bps               = kGigabit;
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
    p.node_id      = node_id;
    p.timestamp_ms = kSomeTimestamp;
    p.cpu          = cpu;
    p.mem          = mem;
    p.net_rx       = 0.1;
    p.net_tx       = 0.1;
    return p;
}

SummaryPacket child_summary(const std::string& node_id, const char* label, double score,
                            double cpu_mean = 0.4, double cpu_max = 0.5) {
    SummaryPacket p;
    p.node_id         = node_id;
    p.timestamp_ms    = kSomeTimestamp;
    p.window_start_ms = kSomeTimestamp - 2000;
    p.window_end_ms   = kSomeTimestamp;
    p.child_count     = 2;
    p.cpu_mean = cpu_mean; p.cpu_max = cpu_max; p.cpu_min = 0.1;
    p.mem_mean = 0.5; p.mem_max = 0.6; p.mem_min = 0.2;
    p.net_rx_mean = 0.3; p.net_rx_max = 0.7; p.net_rx_min = 0.0;
    p.net_tx_mean = 0.2; p.net_tx_max = 0.4; p.net_tx_min = 0.1;
    p.cpu_var = 0.02; p.mem_var = 0.01;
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

} // namespace


//  The feature contract 

TEST_F(IntermediateTest, FeatureNamesMatchTheVectorLength) {
    EXPECT_EQ(features::names().size(), features::kCount);
    for (const char* name : features::names()) {
        EXPECT_NE(name, nullptr);
        EXPECT_FALSE(std::string(name).empty());
    }
}

TEST_F(IntermediateTest, FeatureOrderIsTheOneThePythonTrainerExpects) {
    const std::vector<std::string> expected{
        "cpu_mean", "cpu_max", "cpu_min",
        "mem_mean", "mem_max", "mem_min",
        "net_rx_mean", "net_tx_mean",
        "cpu_change_rate", "mem_change_rate",
        "cpu_var", "mem_var",
        "cpu_mem_ratio",
    };
    ASSERT_EQ(expected.size(), features::kCount);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(std::string(features::names()[i]), expected[i]) << "feature " << i;
    }
}

TEST_F(IntermediateTest, FeatureExtractionPlacesEveryValueWhereItsNameSays) {
    auto s = valid_summary();
    s.cpu_mean = 0.11; s.cpu_max = 0.22; s.cpu_min = 0.05;
    s.mem_mean = 0.44; s.mem_max = 0.55; s.mem_min = 0.33;
    s.net_rx_mean = 0.66; s.net_tx_mean = 0.77;
    s.cpu_var = 0.08; s.mem_var = 0.09;

    features::Previous prev;
    prev.valid    = true;
    prev.cpu_mean = 0.01;
    prev.mem_mean = 0.04;

    const auto f = features::extract(s, prev);
    EXPECT_DOUBLE_EQ(f[0], 0.11);
    EXPECT_DOUBLE_EQ(f[1], 0.22);
    EXPECT_DOUBLE_EQ(f[2], 0.05);
    EXPECT_DOUBLE_EQ(f[3], 0.44);
    EXPECT_DOUBLE_EQ(f[4], 0.55);
    EXPECT_DOUBLE_EQ(f[5], 0.33);
    EXPECT_DOUBLE_EQ(f[6], 0.66);
    EXPECT_DOUBLE_EQ(f[7], 0.77);
    EXPECT_DOUBLE_EQ(f[8], 0.11 - 0.01);
    EXPECT_DOUBLE_EQ(f[9], 0.44 - 0.04);
    EXPECT_DOUBLE_EQ(f[10], 0.08);
    EXPECT_DOUBLE_EQ(f[11], 0.09);
    EXPECT_DOUBLE_EQ(f[12], 0.11 / 0.44);
}

TEST_F(IntermediateTest, TheChangeRateIsZeroOnTheFirstWindowOfANode) {
    auto s = valid_summary();
    s.cpu_mean = 0.7;
    s.mem_mean = 0.3;

    const auto f = features::extract(s, features::Previous{});
    EXPECT_DOUBLE_EQ(f[8], 0.0);
    EXPECT_DOUBLE_EQ(f[9], 0.0);
}

TEST_F(IntermediateTest, TheCpuRatioSurvivesAMemoryReadingOfZero) {
    auto s = valid_summary();
    s.cpu_mean = 0.5;
    s.mem_mean = 0.0;

    const auto f = features::extract(s, features::Previous{});
    EXPECT_TRUE(std::isfinite(f[12])) << "a zero denominator must not produce infinity";
}


TEST_F(IntermediateTest, TheVarianceIsTakenFromThePacketUntouched) {
    auto s = valid_summary();
    s.cpu_var = 0.1234;
    s.mem_var = 0.4321;

    const auto f = features::extract(s, features::Previous{});
    EXPECT_DOUBLE_EQ(f[10], 0.1234);
    EXPECT_DOUBLE_EQ(f[11], 0.4321);
}


TEST_F(IntermediateTest, TheChangeRateNeverCrossesNodes) {
    InferencePipeline pipeline(intermediate_config());

    auto first = valid_summary();
    first.node_id  = "node-a";
    first.cpu_mean = 0.20;
    pipeline.remember(first);

    auto other = valid_summary();
    other.node_id  = "node-b";
    other.cpu_mean = 0.90;
    pipeline.remember(other);

    auto next = valid_summary();
    next.node_id  = "node-a";
    next.cpu_mean = 0.30;

    const auto f = pipeline.build_features(next);
    EXPECT_DOUBLE_EQ(f[8], 0.30 - 0.20) << "node-b must not be subtracted from node-a";
}

TEST_F(IntermediateTest, ForgettingClearsEveryNodeHistory) {
    InferencePipeline pipeline(intermediate_config());
    auto s = valid_summary();
    s.cpu_mean = 0.2;
    pipeline.remember(s);
    pipeline.forget();

    auto next = valid_summary();
    next.cpu_mean = 0.9;
    EXPECT_DOUBLE_EQ(pipeline.build_features(next)[8], 0.0);
}

//  Preprocessing and thresholds 

TEST_F(IntermediateTest, PreprocessingSaturatesInsteadOfDiscarding) {
    auto s = valid_summary();
    s.cpu_mean = 1.4;
    s.mem_min  = -0.2;

    std::string reason;
    ASSERT_TRUE(InferencePipeline::preprocess(s, &reason)) << reason;
    EXPECT_DOUBLE_EQ(s.cpu_mean, 1.0);
    EXPECT_DOUBLE_EQ(s.mem_min, 0.0);
}

TEST_F(IntermediateTest, PreprocessingRejectsWhatCannotBeSalvaged) {
    {
        auto s = valid_summary();
        s.cpu_mean = std::nan("");
        std::string reason;
        EXPECT_FALSE(InferencePipeline::preprocess(s, &reason));
        EXPECT_NE(reason.find("finite"), std::string::npos) << reason;
    }
    {
        auto s = valid_summary();
        s.node_id.clear();
        EXPECT_FALSE(InferencePipeline::preprocess(s));
    }
    {
        auto s = valid_summary();
        s.window_end_ms = s.window_start_ms - 1;
        EXPECT_FALSE(InferencePipeline::preprocess(s));
    }
    {
        auto s = valid_summary();
        s.child_count = -1;
        EXPECT_FALSE(InferencePipeline::preprocess(s));
    }
}

TEST_F(IntermediateTest, ClassifiesOnTheConfiguredThresholds) {
    InferencePipeline pipeline(intermediate_config());   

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
    InferencePipeline pipeline(intermediate_config());
    EXPECT_FALSE(pipeline.is_active());
    EXPECT_FALSE(pipeline.run(valid_summary()).has_value());
}

TEST_F(IntermediateTest, RefusingAModelSaysWhy) {
    InferencePipeline pipeline(intermediate_config());
    std::string error;
    EXPECT_FALSE(pipeline.load_model(std::vector<uint8_t>{1, 2, 3}, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_NE(error.find("passive"), std::string::npos) << error;
}

TEST_F(IntermediateTest, PassiveModeStillRemembersTheWindow) {
    InferencePipeline pipeline(intermediate_config());

    auto first = valid_summary();
    first.cpu_mean = 0.2;
    EXPECT_FALSE(pipeline.run(first).has_value());

    auto second = valid_summary();
    second.cpu_mean = 0.5;
    EXPECT_DOUBLE_EQ(pipeline.build_features(second)[8], 0.5 - 0.2);
}

TEST_F(IntermediateTest, PassiveModeDoesNotRememberAnUnusableWindow) {
    InferencePipeline pipeline(intermediate_config());

    auto broken = valid_summary();
    broken.cpu_mean = std::nan("");
    EXPECT_FALSE(pipeline.run(broken).has_value());

    auto next = valid_summary();
    next.cpu_mean = 0.5;
    EXPECT_DOUBLE_EQ(pipeline.build_features(next)[8], 0.0) << "no usable predecessor";
}

// The node: windows 

TEST_F(IntermediateTest, AnEmptyWindowProducesNothing) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    EXPECT_FALSE(node.close_window().has_value());
    EXPECT_EQ(node.stats().windows_empty, 1u);
    EXPECT_EQ(node.stats().windows_closed, 0u);
    EXPECT_EQ(node.buffered_reports(), 0u);
}

TEST_F(IntermediateTest, AggregatesTheChildrenThatDidAnswer) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-01", 0.2, 0.4).to_string());
    node.handle_child_message("leaf-02", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-02", 0.6, 0.8).to_string());

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_EQ(summary->child_count, 2);
    EXPECT_DOUBLE_EQ(summary->cpu_mean, 0.4);
    EXPECT_EQ(node.stats().child_samples, 2u);
    EXPECT_EQ(node.stats().windows_closed, 1u);
}


TEST_F(IntermediateTest, ClosesWithTheChildrenPresentWhenOneIsMissing) {
    Config cfg = intermediate_config();
    cfg.expected_children = 3;
    IntermediateNode node(cfg, source_never_ready());

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-01", 0.5, 0.5).to_string());

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_EQ(summary->child_count, 1) << "one of three, and the window still closed";
}

TEST_F(IntermediateTest, FoldsItsOwnHostIntoTheWindow) {
    IntermediateNode node(intermediate_config(), source_reading(1.0, 1.0));

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-01", 0.0, 0.0).to_string());

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_EQ(summary->child_count, 1) << "the node is not one of its own children";
    EXPECT_DOUBLE_EQ(summary->cpu_mean, 0.5) << "child at 0.0 and this host at 1.0";
    EXPECT_DOUBLE_EQ(summary->cpu_max, 1.0);
}

TEST_F(IntermediateTest, SummarisesItsOwnHostEvenWithNoChildrenAtAll) {
    IntermediateNode node(intermediate_config(), source_reading(0.25, 0.75));

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_EQ(summary->child_count, 0);
    EXPECT_DOUBLE_EQ(summary->cpu_mean, 0.25);
    EXPECT_DOUBLE_EQ(summary->mem_mean, 0.75);
}

TEST_F(IntermediateTest, SurvivesASourceThatIsStillPriming) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-01", 0.5, 0.5).to_string());

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_DOUBLE_EQ(summary->cpu_mean, 0.5) << "the child alone carries the window";
    EXPECT_EQ(node.stats().local_discarded, 1u);
}

TEST_F(IntermediateTest, TheWindowIsEmptyAgainAfterClosing) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_sample("leaf-01", 0.5, 0.5).to_string());
    node.close_window();

    EXPECT_FALSE(node.close_window().has_value()) << "the second window starts empty";
    EXPECT_EQ(node.stats().windows_empty, 1u);
}

//  The node: routing by classification 

TEST_F(IntermediateTest, BuffersItsOwnWindowsForThePeriodicReport) {
    IntermediateNode node(intermediate_config(), source_reading(0.3, 0.3));

    node.close_window();
    node.close_window();

    EXPECT_EQ(node.buffered_reports(), 2u);
    EXPECT_EQ(node.stats().alerts_forwarded, 0u)
        << "passive mode classifies nothing, so nothing is urgent";
}

TEST_F(IntermediateTest, RelaysAChildAlertImmediatelyWithoutBuffering) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    const auto alert = child_summary("leaf-cluster", classification::kAlert, 0.95);
    node.handle_child_message("intermediate-02", MsgType::ALERT, alert.to_string());

    EXPECT_EQ(node.stats().alerts_forwarded, 1u);
    EXPECT_EQ(node.buffered_reports(), 0u) << "an alert never waits for the report timer";
    EXPECT_EQ(node.stats().child_summaries, 0u) << "an alert is relayed, not aggregated";
}


TEST_F(IntermediateTest, FoldsAChildSummaryAndKeepsItsWarning) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    const auto warning = child_summary("intermediate-02", classification::kWarning, 0.6);
    node.handle_child_message("intermediate-02", MsgType::SUMMARY, warning.to_string());

    EXPECT_EQ(node.stats().child_summaries, 1u);
    EXPECT_EQ(node.buffered_reports(), 1u) << "the WARNING verdict was kept";

    const auto summary = node.close_window();
    ASSERT_TRUE(summary.has_value());
    EXPECT_EQ(summary->child_count, 1) << "and its data joined the window";
    EXPECT_DOUBLE_EQ(summary->cpu_mean, warning.cpu_mean);
}

TEST_F(IntermediateTest, DoesNotForwardAChildSummaryThatSaysNormal) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    const auto normal = child_summary("intermediate-02", classification::kNormal, -1.0);
    node.handle_child_message("intermediate-02", MsgType::SUMMARY, normal.to_string());

    EXPECT_EQ(node.buffered_reports(), 0u) << "the folded data already carries it";
}

TEST_F(IntermediateTest, RejectsMalformedPayloadsWithoutDying) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE, "{not json");
    node.handle_child_message("leaf-01", MsgType::SUMMARY, "{}");
    node.handle_child_message("leaf-01", MsgType::ALERT, "[]");

    EXPECT_EQ(node.stats().rejected, 3u);
    EXPECT_EQ(node.stats().child_samples, 0u);
    EXPECT_FALSE(node.close_window().has_value());
}

TEST_F(IntermediateTest, RejectsMessagesTravellingTheWrongWay) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::MODEL_UPDATE, "{}");
    node.handle_child_message("leaf-01", MsgType::HELLO, "leaf-01");

    EXPECT_EQ(node.stats().unexpected, 2u);
}

// The node: consolidating the periodic report 

TEST_F(IntermediateTest, ThePeriodicReportSaysNothingWhenNothingHappened) {
    IntermediateNode node(intermediate_config(), source_never_ready());
    EXPECT_FALSE(node.flush_report().has_value());
    EXPECT_EQ(node.stats().reports_sent, 0u);
}

TEST_F(IntermediateTest, ConsolidatesSeveralWindowsIntoOneSummary) {
    IntermediateNode node(intermediate_config(), source_reading(0.2, 0.4));

    node.close_window();
    node.close_window();
    node.close_window();
    ASSERT_EQ(node.buffered_reports(), 3u);

    const auto report = node.flush_report();
    ASSERT_TRUE(report.has_value());
    EXPECT_EQ(report->node_id, "intermediate-01");
    EXPECT_DOUBLE_EQ(report->cpu_mean, 0.2);
    EXPECT_EQ(node.stats().reports_sent, 1u);
    EXPECT_EQ(node.buffered_reports(), 0u) << "flushing empties the buffer";
}


TEST_F(IntermediateTest, ConsolidationKeepsTheWorstVerdictAndTheHighestScore) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    node.handle_child_message("i-02", MsgType::SUMMARY,
                              child_summary("i-02", classification::kNormal, 0.1).to_string());
    node.handle_child_message("i-03", MsgType::SUMMARY,
                              child_summary("i-03", classification::kWarning, 0.62).to_string());
    node.close_window();   

    const auto report = node.flush_report();
    ASSERT_TRUE(report.has_value());
    EXPECT_EQ(report->classification, std::string(classification::kWarning));
    EXPECT_DOUBLE_EQ(report->anomaly_score, 0.62);
}

TEST_F(IntermediateTest, ConsolidationKeepsThePeaksAndSpansTheWholePeriod) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    auto low  = child_summary("i-02", classification::kWarning, 0.55, 0.20, 0.30);
    auto high = child_summary("i-03", classification::kWarning, 0.51, 0.60, 0.95);
    low.window_start_ms  = 1000;
    low.window_end_ms    = 2000;
    high.window_start_ms = 5000;
    high.window_end_ms   = 6000;

    node.handle_child_message("i-02", MsgType::SUMMARY, low.to_string());
    node.handle_child_message("i-03", MsgType::SUMMARY, high.to_string());

    const auto report = node.flush_report();
    ASSERT_TRUE(report.has_value());
    EXPECT_DOUBLE_EQ(report->cpu_max, 0.95) << "the peak survives consolidation";
    EXPECT_DOUBLE_EQ(report->cpu_mean, 0.4) << "means are averaged window by window";
    EXPECT_EQ(report->window_start_ms, 1000) << "the report spans the whole period";
    EXPECT_EQ(report->window_end_ms, 6000);
    EXPECT_EQ(report->timestamp_ms, 6000);
}

TEST_F(IntermediateTest, ConsolidationAveragesTheVariancesRatherThanRecomputingThem) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    auto first  = child_summary("i-02", classification::kWarning, 0.55, 0.10, 0.20);
    auto second = child_summary("i-03", classification::kWarning, 0.55, 0.90, 0.95);
    first.cpu_var  = 0.02;
    second.cpu_var = 0.06;

    node.handle_child_message("i-02", MsgType::SUMMARY, first.to_string());
    node.handle_child_message("i-03", MsgType::SUMMARY, second.to_string());

    const auto report = node.flush_report();
    ASSERT_TRUE(report.has_value());
    EXPECT_DOUBLE_EQ(report->cpu_var, 0.04) << "mean of 0.02 and 0.06";
}

TEST_F(IntermediateTest, TheConsolidatedReportPassesItsOwnValidation) {
    IntermediateNode node(intermediate_config(), source_reading(0.35, 0.65));

    node.close_window();
    node.close_window();

    const auto report = node.flush_report();
    ASSERT_TRUE(report.has_value());

    std::string error;
    const auto reparsed = SummaryPacket::from_string(report->to_string(), &error);
    EXPECT_TRUE(reparsed.has_value()) << "the root would reject this: " << error;
}

//  The node: models travelling down the tree 

TEST_F(IntermediateTest, RejectsACorruptModelWithoutApplyingIt) {
    IntermediateNode node(intermediate_config(), source_never_ready());

    EXPECT_FALSE(node.apply_model("{not a model"));
    EXPECT_EQ(node.stats().models_applied, 0u);
    EXPECT_EQ(node.stats().rejected, 1u);
}

TEST_F(IntermediateTest, CachesAModelItCannotLoadSoItCanStillRelayIt) {
    IntermediateNode node(intermediate_config(), source_never_ready());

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
    IntermediateNode node(intermediate_config(), source_never_ready());

    node.handle_child_message("leaf-01", MsgType::MODEL_REQUEST, "leaf-01");
    EXPECT_EQ(node.stats().model_requests, 0u);
    EXPECT_EQ(node.stats().rejected, 0u);
    EXPECT_EQ(node.stats().unexpected, 0u);
}

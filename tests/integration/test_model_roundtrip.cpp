#include <gtest/gtest.h>

#include <InferencePipeline.hpp>
#include <IntermediateNode.hpp>
#include <tbon/util/Logger.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace tbon;

namespace {

#ifdef TBON_WITH_ONNX
constexpr bool kHaveOnnx = true;
#else
constexpr bool kHaveOnnx = false;
#endif

constexpr double kTolerance = 1e-4;

std::string fixture(const std::string& name) {
    return std::string(TBON_FIXTURE_DIR) + "/" + name;
}

std::vector<uint8_t> read_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in),
                                std::istreambuf_iterator<char>());
}

std::string read_text(const std::string& path) {
    std::ifstream in(path);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}


struct Fixtures {
    bool           usable = false;
    bool           skip   = false;   // dependencies missing, not a failure
    std::string    reason;
    nlohmann::json expected;
};

Fixtures build_fixtures() {
    Fixtures          out;
    const std::string log = read_text(fixture("generate.log"));

    out.expected = nlohmann::json::parse(read_text(fixture("expected.json")), nullptr, false);
    if (out.expected.is_discarded() || !out.expected.contains("features")) {
        out.skip   = log.find("fixture dependencies missing") != std::string::npos;
        out.reason = (out.skip ? "the Python training dependencies are not installed: "
                               : "the fixture script produced no expectations: ") + log;
        return out;
    }

    out.usable = true;
    return out;
}

const Fixtures& fixtures() {
    static const Fixtures kFixtures = build_fixtures();
    return kFixtures;
}

Config pipeline_config() {
    Config cfg;
    cfg.node_id       = "intermediate-01";
    cfg.theta_warning = 0.5;
    cfg.theta_alert   = 0.8;
    return cfg;
}

class ConstantSource : public IMetricsSource {
public:
    ConstantSource(double cpu, double mem) : cpu_(cpu), mem_(mem) {}

    bool read(MetricSample& out) override {
        out.cpu_usage          = cpu_;
        out.mem_usage          = mem_;
        out.net_rx_bytes_per_s = 0.0;
        out.net_tx_bytes_per_s = 0.0;
        out.timestamp_ms       = 1755600000000LL;
        return true;
    }

    std::string name() const override { return "constant"; }

private:
    double cpu_, mem_;
};

SummaryPacket child_summary(const std::string& node_id, const char* label, double score,
                            double cpu_mean, double cpu_max) {
    SummaryPacket p;
    p.node_id         = node_id;
    p.timestamp_ms    = 1755600002000LL;
    p.window_start_ms = 1755600000000LL;
    p.window_end_ms   = 1755600002000LL;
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

LeafPacket leaf_row(const std::string& node_id, double cpu, double mem) {
    LeafPacket p;
    p.node_id      = node_id;
    p.timestamp_ms = 1755600000000LL;
    p.cpu          = cpu;
    p.mem          = mem;
    p.net_rx       = 0.1;
    p.net_tx       = 0.1;
    return p;
}

std::array<double, features::kCount> row(const nlohmann::json& expected, std::size_t i) {
    std::array<double, features::kCount> out{};
    const auto& values = expected["features"][i];
    for (std::size_t f = 0; f < features::kCount; ++f) out[f] = values[f].get<double>();
    return out;
}


class ModelRoundTrip : public ::testing::Test {
protected:
    void SetUp() override {
        Logger::set_level(LogLevel::OFF);
        if (fixtures().skip) GTEST_SKIP() << fixtures().reason;
        ASSERT_TRUE(fixtures().usable) << fixtures().reason;
        if (!kHaveOnnx) GTEST_SKIP() << "built without ONNX Runtime: the node stays passive";
    }
    void TearDown() override { Logger::set_level(LogLevel::INFO); }

    const nlohmann::json& expected() const { return fixtures().expected; }
};


TEST(ModelFixtures, ThePythonSideTrainsExportsAndRefusesWhatItMust) {
    if (fixtures().skip) GTEST_SKIP() << fixtures().reason;
    EXPECT_TRUE(fixtures().usable) << fixtures().reason;
}


TEST_F(ModelRoundTrip, LoadsWhatThePythonExporterProduced) {
    InferencePipeline pipeline(pipeline_config());
    std::string       error;

    ASSERT_TRUE(pipeline.load_model(fixture("model.onnx"), &error)) << error;
    EXPECT_TRUE(pipeline.is_active());
    EXPECT_FALSE(pipeline.model_version().empty());
}


TEST_F(ModelRoundTrip, ScoresEveryRowExactlyAsScikitLearnDid) {
    InferencePipeline pipeline(pipeline_config());
    std::string       error;
    ASSERT_TRUE(pipeline.load_model(fixture("model.onnx"), &error)) << error;

    const std::size_t rows = expected()["features"].size();
    ASSERT_GT(rows, 100u) << "the corpus is too small to prove anything";

    double worst = 0.0;
    for (std::size_t i = 0; i < rows; ++i) {
        const auto scored = pipeline.score(row(expected(), i));
        ASSERT_TRUE(scored.has_value()) << "row " << i << " did not score";

        const double want = expected()["scores"][i].get<double>();
        worst = std::max(worst, std::abs(*scored - want));
        ASSERT_NEAR(*scored, want, kTolerance) << "row " << i;
    }
    EXPECT_LT(worst, kTolerance);
}

TEST_F(ModelRoundTrip, TheFeatureNamesTravelInsideTheModel) {
    const auto& names = expected()["feature_names"];
    ASSERT_EQ(names.size(), features::kCount);
    for (std::size_t i = 0; i < features::kCount; ++i) {
        EXPECT_EQ(names[i].get<std::string>(), std::string(features::names()[i]))
            << "feature " << i << " drifted between the trainer and this build";
    }
}

TEST_F(ModelRoundTrip, RealScoresReachAllThreeBands) {
    InferencePipeline pipeline(pipeline_config());
    std::string       error;
    ASSERT_TRUE(pipeline.load_model(fixture("model.onnx"), &error)) << error;

    int normal = 0, warning = 0, alert = 0;
    for (std::size_t i = 0; i < expected()["features"].size(); ++i) {
        const auto scored = pipeline.score(row(expected(), i));
        ASSERT_TRUE(scored.has_value());
        switch (pipeline.classify(*scored)) {
            case classification::Label::NORMAL:  ++normal;  break;
            case classification::Label::WARNING: ++warning; break;
            case classification::Label::ALERT:   ++alert;   break;
        }
    }

    // A threshold that no real score can ever cross is a level that never fires.
    EXPECT_GT(normal, 0);
    EXPECT_GT(warning, 0);
    EXPECT_GT(alert, 0) << "theta_alert is unreachable with this score convention";
}

TEST_F(ModelRoundTrip, AWholeSummaryGoesThroughTheFourStages) {
    InferencePipeline pipeline(pipeline_config());
    std::string       error;
    ASSERT_TRUE(pipeline.load_model(fixture("model.onnx"), &error)) << error;

    SummaryPacket s;
    s.node_id         = "intermediate-01";
    s.timestamp_ms    = 1755600002000LL;
    s.window_start_ms = 1755600000000LL;
    s.window_end_ms   = 1755600002000LL;
    s.child_count     = 3;
    s.cpu_mean = 0.20; s.cpu_max = 0.25; s.cpu_min = 0.15;
    s.mem_mean = 0.40; s.mem_max = 0.45; s.mem_min = 0.35;
    s.net_rx_mean = 0.1; s.net_tx_mean = 0.1;
    s.cpu_var = 0.01; s.mem_var = 0.01;

    const auto result = pipeline.run(s);
    ASSERT_TRUE(result.has_value());
    EXPECT_GE(result->score, 0.0);
    EXPECT_LE(result->score, 1.0);
    EXPECT_EQ(result->label, pipeline.classify(result->score));
}



TEST_F(ModelRoundTrip, RefusesAModelOfADifferentWidth) {
    InferencePipeline pipeline(pipeline_config());
    std::string       error;

    EXPECT_FALSE(pipeline.load_model(fixture("model_narrow.onnx"), &error));
    EXPECT_NE(error.find("features"), std::string::npos) << error;
    EXPECT_FALSE(pipeline.is_active());
}

TEST_F(ModelRoundTrip, RefusesAModelThatScoresByAnotherConvention) {
    InferencePipeline pipeline(pipeline_config());
    std::string       error;

    EXPECT_FALSE(pipeline.load_model(fixture("model_badconvention.onnx"), &error));
    EXPECT_NE(error.find("convention"), std::string::npos) << error;
}

TEST_F(ModelRoundTrip, RefusesAModelTrainedOnOtherFeatures) {
    InferencePipeline pipeline(pipeline_config());
    std::string       error;

    EXPECT_FALSE(pipeline.load_model(fixture("model_badfeatures.onnx"), &error));
    EXPECT_NE(error.find("trained on features"), std::string::npos) << error;
}

TEST_F(ModelRoundTrip, RefusesAModelNobodyStamped) {
    InferencePipeline pipeline(pipeline_config());
    std::string       error;

    EXPECT_FALSE(pipeline.load_model(fixture("model_nometa.onnx"), &error));
    EXPECT_FALSE(error.empty());
}

TEST_F(ModelRoundTrip, RefusesBytesThatAreNotAModel) {
    InferencePipeline pipeline(pipeline_config());

    auto good = read_bytes(fixture("model.onnx"));
    ASSERT_FALSE(good.empty());

    {   
        std::vector<uint8_t> half(good.begin(), good.begin() + good.size() / 2);
        std::string          error;
        EXPECT_FALSE(pipeline.load_model(half, "half", &error));
        EXPECT_FALSE(error.empty());
    }
    {
        std::vector<uint8_t> garbage(good.size(), 0x5a);
        std::string          error;
        EXPECT_FALSE(pipeline.load_model(garbage, "garbage", &error));
        EXPECT_FALSE(error.empty());
    }
    {
        std::string error;
        EXPECT_FALSE(pipeline.load_model(std::vector<uint8_t>{}, "empty", &error));
        EXPECT_FALSE(error.empty());
    }
    EXPECT_FALSE(pipeline.is_active());
}



TEST_F(ModelRoundTrip, ARejectedModelLeavesThePreviousOneServing) {
    InferencePipeline pipeline(pipeline_config());
    std::string       error;

    ASSERT_TRUE(pipeline.load_model(fixture("model.onnx"), &error)) << error;
    const std::string version = pipeline.model_version();
    const auto        before  = pipeline.score(row(expected(), 0));
    ASSERT_TRUE(before.has_value());

    for (const char* bad : {"model_narrow.onnx", "model_badconvention.onnx",
                            "model_badfeatures.onnx", "model_nometa.onnx",
                            "does_not_exist.onnx"}) {
        EXPECT_FALSE(pipeline.load_model(fixture(bad), &error)) << bad;
        EXPECT_TRUE(pipeline.is_active()) << "rejecting " << bad << " unloaded the good model";
        EXPECT_EQ(pipeline.model_version(), version);
    }
    {
        auto truncated = read_bytes(fixture("model.onnx"));
        truncated.resize(truncated.size() / 3);
        EXPECT_FALSE(pipeline.load_model(truncated, "truncated", &error));
        EXPECT_TRUE(pipeline.is_active());
    }

    const auto after = pipeline.score(row(expected(), 0));
    ASSERT_TRUE(after.has_value());
    EXPECT_DOUBLE_EQ(*after, *before) << "the surviving model changed its answer";
}


TEST_F(ModelRoundTrip, ConsolidatesOnceItHasAModelAndSaysSo) {
    Config cfg = pipeline_config();
    cfg.net_max_bps = 1000000000LL;

    IntermediateNode node(cfg, std::make_unique<ConstantSource>(0.3, 0.4));
    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_row("leaf-01", 0.25, 0.45).to_string());

    const auto passive = node.close_window();
    ASSERT_TRUE(passive.has_value());
    EXPECT_EQ(node.buffered_reports(), 0u) << "passive emits per window";
    EXPECT_EQ(passive->aggregation, std::string(aggregation::kWindow));

    std::string error;
    ASSERT_TRUE(node.pipeline().load_model(fixture("model.onnx"), &error)) << error;

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_row("leaf-01", 0.25, 0.45).to_string());
    const auto scored = node.close_window();
    ASSERT_TRUE(scored.has_value());
    ASSERT_EQ(node.buffered_reports(), 1u) << "with a model it consolidates again";

    const auto consolidated = node.flush_report();
    ASSERT_TRUE(consolidated.has_value());
    EXPECT_EQ(consolidated->aggregation, std::string(aggregation::kReport));
    EXPECT_EQ(node.buffered_reports(), 0u);
}


TEST_F(ModelRoundTrip, AChildVerdictRisesWithoutItsDataCountingTwice) {
    Config cfg = pipeline_config();
    cfg.net_max_bps = 1000000000LL;

    cfg.theta_warning = 0.99;
    cfg.theta_alert   = 1.0;

    IntermediateNode node(cfg, std::make_unique<ConstantSource>(0.2, 0.2));
    std::string      error;
    ASSERT_TRUE(node.pipeline().load_model(fixture("model.onnx"), &error)) << error;

    auto worried = child_summary("intermediate-02", classification::kWarning, 0.62, 0.8, 0.9);
    node.handle_child_message("intermediate-02", MsgType::SUMMARY, worried.to_string());

    const auto window = node.close_window();
    ASSERT_TRUE(window.has_value());
    ASSERT_EQ(window->child_count, 1);
    ASSERT_DOUBLE_EQ(window->cpu_mean, 0.5) << "the child (0.8) and ourselves (0.2)";
    EXPECT_EQ(node.buffered_reports(), 1u)
        << "one row waits for the report: our window. The child packet is not a row";

    const auto consolidated = node.flush_report();
    ASSERT_TRUE(consolidated.has_value());

    EXPECT_DOUBLE_EQ(consolidated->cpu_mean, 0.5)
        << "buffering the child packet as well would pull this to 0.65";
    EXPECT_DOUBLE_EQ(consolidated->cpu_max, window->cpu_max);
    EXPECT_EQ(consolidated->classification, std::string(classification::kWarning))
        << "the verdict still rises, it is only the data that travels once";
    // Not equal to 0.62: our own window was scored too, and a report carries the
    // highest score of the period whoever it came from.
    EXPECT_GE(consolidated->anomaly_score, 0.62);
    EXPECT_EQ(consolidated->node_id, "intermediate-01");
}

TEST_F(ModelRoundTrip, AChildVerdictIsNotAppliedTwiceToLaterReports) {
    Config cfg = pipeline_config();
    cfg.net_max_bps   = 1000000000LL;
    cfg.theta_warning = 0.99;
    cfg.theta_alert   = 1.0;

    IntermediateNode node(cfg, std::make_unique<ConstantSource>(0.2, 0.2));
    std::string      error;
    ASSERT_TRUE(node.pipeline().load_model(fixture("model.onnx"), &error)) << error;

    node.handle_child_message(
        "intermediate-02", MsgType::SUMMARY,
        child_summary("intermediate-02", classification::kWarning, 0.95, 0.8, 0.9).to_string());
    node.close_window();
    ASSERT_TRUE(node.flush_report().has_value());

    node.handle_child_message(
        "intermediate-02", MsgType::SUMMARY,
        child_summary("intermediate-02", classification::kNormal, -1.0, 0.8, 0.9).to_string());
    node.close_window();

    const auto next = node.flush_report();
    ASSERT_TRUE(next.has_value());
    EXPECT_EQ(next->classification, std::string(classification::kNormal))
        << "a verdict that already travelled must not colour the next report";
    EXPECT_LT(next->anomaly_score, 0.95)
        << "nor must its score, which is why the slot is cleared when it is taken";
}

TEST_F(ModelRoundTrip, DoesNotScoreAWindowNoChildContributedTo) {
    Config cfg = pipeline_config();
    cfg.net_max_bps = 1000000000LL;

    IntermediateNode node(cfg, std::make_unique<ConstantSource>(0.9, 0.9));
    std::string      error;
    ASSERT_TRUE(node.pipeline().load_model(fixture("model.onnx"), &error)) << error;

    for (int i = 0; i < 5; ++i) {
        const auto window = node.close_window();
        ASSERT_TRUE(window.has_value());
        EXPECT_EQ(window->child_count, 0);
        EXPECT_DOUBLE_EQ(window->anomaly_score, -1.0)
            << "a window with no subtree in it is a connectivity event, not an anomaly";
        EXPECT_EQ(window->classification, std::string(classification::kNormal));
    }
    EXPECT_EQ(node.stats().windows_childless, 5u);
    EXPECT_EQ(node.stats().alerts_forwarded, 0u)
        << "this is the alert storm that used to fire every window";
}

TEST_F(ModelRoundTrip, AGoodModelReplacesTheOneBeforeIt) {
    InferencePipeline pipeline(pipeline_config());
    std::string       error;

    ASSERT_TRUE(pipeline.load_model(fixture("model.onnx"), &error)) << error;
    const auto bytes = read_bytes(fixture("model.onnx"));
    ASSERT_TRUE(pipeline.load_model(bytes, "v2", &error)) << error;
    EXPECT_EQ(pipeline.model_version(), "v2");
    EXPECT_TRUE(pipeline.score(row(expected(), 0)).has_value());
}

} // namespace

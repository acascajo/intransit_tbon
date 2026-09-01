#include <gtest/gtest.h>

#include "support/Metrics.hpp"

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

Fixtures build_fixtures(const std::string& name) {
    Fixtures          out;
    const std::string log = read_text(fixture("generate.log"));

    out.expected = nlohmann::json::parse(read_text(fixture(name)), nullptr, false);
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
    static const Fixtures kFixtures = build_fixtures("expected.json");
    return kFixtures;
}

// The same corpus, model and expectations for a vocabulary that has nothing to
// do with an operating system: five metrics, foreign names, one of them summed.
const Fixtures& plant_fixtures() {
    static const Fixtures kFixtures = build_fixtures("expected_plant.json");
    return kFixtures;
}

const tbon::Vocabulary& plant_vocab() {
    static const tbon::Vocabulary kVocab = [] {
        std::string error;
        auto        v = tbon::Vocabulary::from_file(TBON_PLANT_METRICS, &error);
        return v ? *v : tbon::Vocabulary{};
    }();
    return kVocab;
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
        out.prepare(tsup::sys().size());
        out.values[tsup::CPU]          = cpu_;
        out.values[tsup::MEM]          = mem_;
        out.values[tsup::RX] = 0.0;
        out.values[tsup::TX] = 0.0;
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
    p.resize(tsup::sys().size());
    p.node_id         = node_id;
    p.timestamp_ms    = 1755600002000LL;
    p.window_start_ms = 1755600000000LL;
    p.window_end_ms   = 1755600002000LL;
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

LeafPacket leaf_row(const std::string& node_id, double cpu, double mem) {
    LeafPacket p;
    p.values.assign(tsup::sys().size(), 0.0);
    p.node_id      = node_id;
    p.timestamp_ms = 1755600000000LL;
    p.values[tsup::CPU]          = cpu;
    p.values[tsup::MEM]          = mem;
    p.values[tsup::RX]       = 0.1;
    p.values[tsup::TX]       = 0.1;
    return p;
}

std::vector<double> row(const nlohmann::json& expected, std::size_t i) {
    std::vector<double> out(expected["features"][i].size(), 0.0);
    const auto& values = expected["features"][i];
    for (std::size_t f = 0; f < out.size(); ++f) out[f] = values[f].get<double>();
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
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
    std::string       error;

    ASSERT_TRUE(pipeline.load_model(fixture("model.onnx"), &error)) << error;
    EXPECT_TRUE(pipeline.is_active());
    EXPECT_FALSE(pipeline.model_version().empty());
}


TEST_F(ModelRoundTrip, ScoresEveryRowExactlyAsScikitLearnDid) {
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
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
    ASSERT_EQ(names.size(), tsup::sys().feature_count());
    for (std::size_t i = 0; i < tsup::sys().feature_count(); ++i) {
        EXPECT_EQ(names[i].get<std::string>(), std::string(tsup::sys().feature_names()[i]))
            << "feature " << i << " drifted between the trainer and this build";
    }
}

TEST_F(ModelRoundTrip, RealScoresReachAllThreeBands) {
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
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
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
    std::string       error;
    ASSERT_TRUE(pipeline.load_model(fixture("model.onnx"), &error)) << error;

    SummaryPacket s;

    s.resize(tsup::sys().size());
    s.node_id         = "intermediate-01";
    s.timestamp_ms    = 1755600002000LL;
    s.window_start_ms = 1755600000000LL;
    s.window_end_ms   = 1755600002000LL;
    s.child_count     = 3;
    s.population      = 3;
    s.values[tsup::CPU] = 0.20; s.maxima[tsup::CPU] = 0.25; s.minima[tsup::CPU] = 0.15;
    s.values[tsup::MEM] = 0.40; s.maxima[tsup::MEM] = 0.45; s.minima[tsup::MEM] = 0.35;
    s.values[tsup::RX] = 0.1; s.values[tsup::TX] = 0.1;
    s.variances[tsup::CPU] = 0.01; s.variances[tsup::MEM] = 0.01;

    const auto result = pipeline.run(s);
    ASSERT_TRUE(result.has_value());
    EXPECT_GE(result->score, 0.0);
    EXPECT_LE(result->score, 1.0);
    EXPECT_EQ(result->label, pipeline.classify(result->score));
}



TEST_F(ModelRoundTrip, RefusesAModelOfADifferentWidth) {
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
    std::string       error;

    EXPECT_FALSE(pipeline.load_model(fixture("model_narrow.onnx"), &error));
    EXPECT_NE(error.find("features"), std::string::npos) << error;
    EXPECT_FALSE(pipeline.is_active());
}

TEST_F(ModelRoundTrip, RefusesAModelThatScoresByAnotherConvention) {
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
    std::string       error;

    EXPECT_FALSE(pipeline.load_model(fixture("model_badconvention.onnx"), &error));
    EXPECT_NE(error.find("convention"), std::string::npos) << error;
}

TEST_F(ModelRoundTrip, RefusesAModelTrainedOnOtherFeatures) {
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
    std::string       error;

    EXPECT_FALSE(pipeline.load_model(fixture("model_badfeatures.onnx"), &error));
    EXPECT_NE(error.find("trained on features"), std::string::npos) << error;
}

TEST_F(ModelRoundTrip, RefusesAModelNobodyStamped) {
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
    std::string       error;

    EXPECT_FALSE(pipeline.load_model(fixture("model_nometa.onnx"), &error));
    EXPECT_FALSE(error.empty());
}

TEST_F(ModelRoundTrip, RefusesBytesThatAreNotAModel) {
    InferencePipeline pipeline(pipeline_config(), tsup::sys());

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
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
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

    IntermediateNode node(cfg, tsup::sys(), std::make_unique<ConstantSource>(0.3, 0.4));
    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_row("leaf-01", 0.25, 0.45).to_string(tsup::sys()));

    const auto passive = node.close_window();
    ASSERT_TRUE(passive.has_value());
    EXPECT_EQ(node.buffered_reports(), 0u) << "passive emits per window";
    EXPECT_EQ(passive->aggregation, std::string(aggregation::kWindow));

    std::string error;
    ASSERT_TRUE(node.pipeline().load_model(fixture("model.onnx"), &error)) << error;

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_row("leaf-01", 0.25, 0.45).to_string(tsup::sys()));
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

    cfg.theta_warning = 0.99;
    cfg.theta_alert   = 1.0;

    IntermediateNode node(cfg, tsup::sys(), std::make_unique<ConstantSource>(0.2, 0.2));
    std::string      error;
    ASSERT_TRUE(node.pipeline().load_model(fixture("model.onnx"), &error)) << error;

    auto worried = child_summary("intermediate-02", classification::kWarning, 0.62, 0.8, 0.9);
    node.handle_child_message("intermediate-02", MsgType::SUMMARY, worried.to_string(tsup::sys()));

    const auto window = node.close_window();
    ASSERT_TRUE(window.has_value());
    ASSERT_EQ(window->child_count, 1);
    ASSERT_DOUBLE_EQ(window->values[tsup::CPU], 0.5) << "the child (0.8) and ourselves (0.2)";
    EXPECT_EQ(node.buffered_reports(), 1u)
        << "one row waits for the report: our window. The child packet is not a row";

    const auto consolidated = node.flush_report();
    ASSERT_TRUE(consolidated.has_value());

    EXPECT_DOUBLE_EQ(consolidated->values[tsup::CPU], 0.5)
        << "buffering the child packet as well would pull this to 0.65";
    EXPECT_DOUBLE_EQ(consolidated->maxima[tsup::CPU], window->maxima[tsup::CPU]);
    EXPECT_EQ(consolidated->classification, std::string(classification::kWarning))
        << "the verdict still rises, it is only the data that travels once";
    // Not equal to 0.62: our own window was scored too, and a report carries the
    // highest score of the period whoever it came from.
    EXPECT_GE(consolidated->anomaly_score, 0.62);
    EXPECT_EQ(consolidated->node_id, "intermediate-01");
}

TEST_F(ModelRoundTrip, AChildVerdictIsNotAppliedTwiceToLaterReports) {
    Config cfg = pipeline_config();
    cfg.theta_warning = 0.99;
    cfg.theta_alert   = 1.0;

    IntermediateNode node(cfg, tsup::sys(), std::make_unique<ConstantSource>(0.2, 0.2));
    std::string      error;
    ASSERT_TRUE(node.pipeline().load_model(fixture("model.onnx"), &error)) << error;

    node.handle_child_message(
        "intermediate-02", MsgType::SUMMARY,
        child_summary("intermediate-02", classification::kWarning, 0.95, 0.8, 0.9).to_string(tsup::sys()));
    node.close_window();
    ASSERT_TRUE(node.flush_report().has_value());

    node.handle_child_message(
        "intermediate-02", MsgType::SUMMARY,
        child_summary("intermediate-02", classification::kNormal, -1.0, 0.8, 0.9).to_string(tsup::sys()));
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

    IntermediateNode node(cfg, tsup::sys(), std::make_unique<ConstantSource>(0.9, 0.9));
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
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
    std::string       error;

    ASSERT_TRUE(pipeline.load_model(fixture("model.onnx"), &error)) << error;
    const auto bytes = read_bytes(fixture("model.onnx"));
    ASSERT_TRUE(pipeline.load_model(bytes, "v2", &error)) << error;
    EXPECT_EQ(pipeline.model_version(), "v2");
    EXPECT_TRUE(pipeline.score(row(expected(), 0)).has_value());
}


//  The same machinery, a vocabulary from another world

class PlantRoundTrip : public ::testing::Test {
protected:
    void SetUp() override {
        Logger::set_level(LogLevel::OFF);
        if (fixtures().skip) GTEST_SKIP() << fixtures().reason;
        ASSERT_TRUE(plant_fixtures().usable) << plant_fixtures().reason;
        ASSERT_GT(plant_vocab().size(), 0u) << "the plant vocabulary did not load";
        if (!kHaveOnnx) GTEST_SKIP() << "built without ONNX Runtime: the node stays passive";
    }
    void TearDown() override { Logger::set_level(LogLevel::INFO); }

    const nlohmann::json& expected() const { return plant_fixtures().expected; }
};

// The fingerprint is what tells a node, a model and a corpus that they belong to
// each other, so the two languages have to derive the same one from the same
// file. Nothing else in the system checks this for them.
TEST(PlantVocabulary, BothLanguagesFingerprintTheSameFile) {
    if (fixtures().skip) GTEST_SKIP() << fixtures().reason;
    ASSERT_TRUE(fixtures().usable) << fixtures().reason;
    ASSERT_TRUE(plant_fixtures().usable) << plant_fixtures().reason;

    EXPECT_EQ(tsup::sys().id(), fixtures().expected["vocabulary"].get<std::string>());
    EXPECT_EQ(plant_vocab().id(), plant_fixtures().expected["vocabulary"].get<std::string>());
    EXPECT_NE(tsup::sys().id(), plant_vocab().id());
}

TEST(PlantVocabulary, DeclaresWhatTheFileSays) {
    ASSERT_EQ(plant_vocab().size(), 5u);
    EXPECT_EQ(plant_vocab().metrics()[0].name, "temp_inlet");
    EXPECT_DOUBLE_EQ(plant_vocab().metrics()[0].ceiling, 150.0);
    EXPECT_TRUE(plant_vocab().metrics()[0].variance);

    const auto flow = plant_vocab().index_of("flow_rate");
    ASSERT_TRUE(flow.has_value());
    EXPECT_DOUBLE_EQ(plant_vocab().metrics()[*flow].ceiling, 250.0);
    EXPECT_EQ(plant_vocab().value_field(*flow), "flow_rate_mean");
    EXPECT_FALSE(plant_vocab().metrics()[*flow].feature_min);

    EXPECT_EQ(plant_vocab().feature_count(), 20u);
    EXPECT_EQ(plant_vocab().feature_names().back(), "thermal_gradient");
}

TEST_F(PlantRoundTrip, ScoresEveryRowExactlyAsScikitLearnDid) {
    Config cfg = pipeline_config();
    InferencePipeline pipeline(cfg, plant_vocab());
    std::string       error;
    ASSERT_TRUE(pipeline.load_model(fixture("model_plant.onnx"), &error)) << error;

    const std::size_t rows = expected()["features"].size();
    ASSERT_GT(rows, 100u);

    for (std::size_t i = 0; i < rows; ++i) {
        const auto scored = pipeline.score(row(expected(), i));
        ASSERT_TRUE(scored.has_value()) << "row " << i;
        ASSERT_NEAR(*scored, expected()["scores"][i].get<double>(), kTolerance) << "row " << i;
    }
}

TEST_F(PlantRoundTrip, RefusesTheModelOfTheOtherVocabulary) {
    InferencePipeline pipeline(pipeline_config(), plant_vocab());
    std::string       error;

    EXPECT_FALSE(pipeline.load_model(fixture("model.onnx"), &error));
    EXPECT_FALSE(pipeline.is_active());
    EXPECT_NE(error.find("features"), std::string::npos) << error;
}

// A ceiling can move without a single name changing, and then every column means
// something else under the same heading. Only the fingerprint catches that.
TEST_F(ModelRoundTrip, RefusesAModelOfAnotherVocabularyWithTheSameFeatureNames) {
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
    std::string       error;

    EXPECT_FALSE(pipeline.load_model(fixture("model_badvocabulary.onnx"), &error));
    EXPECT_NE(error.find("vocabulary"), std::string::npos) << error;
    EXPECT_FALSE(pipeline.is_active());
}

} // namespace

//  The topology guard, against a model that really was fitted on a corpus

TEST_F(ModelRoundTrip, TheModelDeclaresThePopulationItWasFittedOn) {
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
    std::string       error;
    ASSERT_TRUE(pipeline.load_model(fixture("model.onnx"), &error)) << error;

    const auto band = pipeline.population_band();
    ASSERT_TRUE(band.has_value())
        << "the exporter must seal how many nodes the training windows covered";
    EXPECT_GE(band->low, 1);
    EXPECT_LE(band->low, band->median);
    EXPECT_LE(band->median, band->high);
}

TEST_F(ModelRoundTrip, DoesNotScoreAWindowWiderThanTheModelWasFittedOn) {
    Config cfg = pipeline_config();

    // No source of its own: the population of a window is then exactly the
    // children that reported, which is what this test wants to control.
    IntermediateNode node(cfg, tsup::sys(), nullptr);
    std::string      error;
    ASSERT_TRUE(node.pipeline().load_model(fixture("model.onnx"), &error)) << error;

    const auto band = node.pipeline().population_band();
    ASSERT_TRUE(band.has_value());

    const int children = band->high + 2;
    for (int i = 0; i < children; ++i) {
        const std::string id = "leaf-" + std::to_string(i);
        node.handle_child_message(id, MsgType::LEAF_SAMPLE,
                                  leaf_row(id, 0.25, 0.45).to_string(tsup::sys()));
    }

    const auto window = node.close_window();
    ASSERT_TRUE(window.has_value());
    ASSERT_EQ(window->population, children);

    // What says the window was not scored is where it went: an unscored window
    // travels on its own, like a childless one, and never joins a report that
    // would then carry a verdict nobody computed.
    EXPECT_EQ(node.buffered_reports(), 0u);
    EXPECT_EQ(node.stats().windows_wide, 1u);
    EXPECT_EQ(node.stats().alerts_forwarded, 0u);
    EXPECT_FALSE(node.flush_report().has_value());

    // The control: the same node, a window inside the band, and it is scored and
    // consolidated as usual.
    for (int i = 0; i < band->median; ++i) {
        const std::string id = "leaf-" + std::to_string(i);
        node.handle_child_message(id, MsgType::LEAF_SAMPLE,
                                  leaf_row(id, 0.25, 0.45).to_string(tsup::sys()));
    }
    ASSERT_TRUE(node.close_window().has_value());
    ASSERT_EQ(node.buffered_reports(), 1u);
    const auto report = node.flush_report();
    ASSERT_TRUE(report.has_value());
    EXPECT_GE(report->anomaly_score, 0.0);
    EXPECT_EQ(node.stats().windows_wide, 1u) << "the second window was inside the band";
}

TEST_F(ModelRoundTrip, StillScoresAWindowNarrowerThanTheModelWasFittedOn) {
    Config cfg = pipeline_config();

    IntermediateNode node(cfg, tsup::sys(), nullptr);
    std::string      error;
    ASSERT_TRUE(node.pipeline().load_model(fixture("model.onnx"), &error)) << error;

    const auto band = node.pipeline().population_band();
    ASSERT_TRUE(band.has_value());
    ASSERT_GT(model_contract::tolerated_low(*band), 1)
        << "this fixture cannot exercise the narrow case";

    node.handle_child_message("leaf-01", MsgType::LEAF_SAMPLE,
                              leaf_row("leaf-01", 0.25, 0.45).to_string(tsup::sys()));

    const auto window = node.close_window();
    ASSERT_TRUE(window.has_value());
    ASSERT_EQ(window->population, 1);
    ASSERT_EQ(node.buffered_reports(), 1u);

    // close_window() returns its own copy and dispatch() scores another, so the
    // score has to be read where it lands: in the report the window was
    // consolidated into.
    const auto report = node.flush_report();
    ASSERT_TRUE(report.has_value());
    EXPECT_GE(report->anomaly_score, 0.0)
        << "a child falling is normal and transient: losing detection then is the "
           "worst moment to lose it";
    EXPECT_EQ(node.stats().windows_narrow, 1u);
    EXPECT_EQ(node.stats().windows_wide, 0u);
}

TEST_F(ModelRoundTrip, CountsEveryWindowOutsideThePopulationBand) {
    Config cfg = pipeline_config();

    IntermediateNode node(cfg, tsup::sys(), nullptr);
    std::string      error;
    ASSERT_TRUE(node.pipeline().load_model(fixture("model.onnx"), &error)) << error;

    const auto band = node.pipeline().population_band();
    ASSERT_TRUE(band.has_value());
    const int children = band->high + 1;

    for (int window = 0; window < 4; ++window) {
        for (int i = 0; i < children; ++i) {
            const std::string id = "leaf-" + std::to_string(i);
            node.handle_child_message(id, MsgType::LEAF_SAMPLE,
                                      leaf_row(id, 0.25, 0.45).to_string(tsup::sys()));
        }
        ASSERT_TRUE(node.close_window().has_value());
    }

    EXPECT_EQ(node.stats().windows_wide, 4u) << "counted every time, said once in the log";
    EXPECT_EQ(node.stats().windows_closed, 4u);
}

TEST_F(ModelRoundTrip, ScoresAgainOnceTheTopologyIsBackInsideTheBand) {
    Config cfg = pipeline_config();

    IntermediateNode node(cfg, tsup::sys(), nullptr);
    std::string      error;
    ASSERT_TRUE(node.pipeline().load_model(fixture("model.onnx"), &error)) << error;

    const auto band = node.pipeline().population_band();
    ASSERT_TRUE(band.has_value());

    for (int i = 0; i < band->high + 1; ++i) {
        const std::string id = "leaf-" + std::to_string(i);
        node.handle_child_message(id, MsgType::LEAF_SAMPLE,
                                  leaf_row(id, 0.25, 0.45).to_string(tsup::sys()));
    }
    ASSERT_TRUE(node.close_window().has_value());
    ASSERT_EQ(node.buffered_reports(), 0u) << "the wide window was not consolidated";

    for (int i = 0; i < band->median; ++i) {
        const std::string id = "leaf-" + std::to_string(i);
        node.handle_child_message(id, MsgType::LEAF_SAMPLE,
                                  leaf_row(id, 0.25, 0.45).to_string(tsup::sys()));
    }
    ASSERT_TRUE(node.close_window().has_value());
    ASSERT_EQ(node.buffered_reports(), 1u);

    const auto back = node.flush_report();
    ASSERT_TRUE(back.has_value());
    EXPECT_GE(back->anomaly_score, 0.0)
        << "a deployment that grew and shrank back must not stay blind";
    EXPECT_EQ(node.stats().windows_wide, 1u);
}

TEST_F(ModelRoundTrip, LoadsAModelFromBeforeTheGuardAndLeavesItOff) {
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
    std::string       error;

    // Nothing about what a model measures or how it scores has changed, so a
    // model exported before the band existed is not wrong, only unguarded.
    ASSERT_TRUE(pipeline.load_model(fixture("model_nopopulation.onnx"), &error)) << error;
    EXPECT_TRUE(pipeline.is_active());
    EXPECT_FALSE(pipeline.population_band().has_value());

    SummaryPacket s;
    s.resize(tsup::sys().size());
    s.node_id     = "intermediate-01";
    s.child_count = 40;
    s.population  = 41;
    EXPECT_EQ(pipeline.population_check(s), model_contract::PopulationFit::Unknown)
        << "with no band declared there is nothing to check against";
}

TEST_F(ModelRoundTrip, RefusesAModelWhoseTrainingPopulationCannotBeRead) {
    InferencePipeline pipeline(pipeline_config(), tsup::sys());
    std::string       error;
    ASSERT_TRUE(pipeline.load_model(fixture("model.onnx"), &error)) << error;

    EXPECT_FALSE(pipeline.load_model(fixture("model_badpopulation.onnx"), &error));
    EXPECT_NE(error.find("median:p05:p95"), std::string::npos) << error;
    EXPECT_TRUE(pipeline.population_band().has_value())
        << "the model that was already serving keeps its band";
}

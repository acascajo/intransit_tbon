#include <gtest/gtest.h>

#include "support/Metrics.hpp"

#include <tbon/metrics/Vocabulary.hpp>

#include <cstdio>
#include <fstream>
#include <string>

using namespace tbon;

namespace {

testing::AssertionResult mentions(const std::string& text, const std::string& needle) {
    if (text.find(needle) != std::string::npos) return testing::AssertionSuccess();
    return testing::AssertionFailure() << "expected to find '" << needle << "' in: " << text;
}

#define EXPECT_MENTIONS(text, needle) EXPECT_TRUE(mentions((text), (needle)))

Vocabulary parse(const char* text) {
    std::string error;
    auto        v = Vocabulary::from_json(nlohmann::json::parse(text), &error);
    EXPECT_TRUE(v.has_value()) << error;
    return v ? *v : Vocabulary{};
}

std::string reject(const char* text) {
    std::string error;
    const auto  v = Vocabulary::from_json(nlohmann::json::parse(text), &error);
    EXPECT_FALSE(v.has_value()) << "accepted: " << text;
    return error;
}

constexpr const char* kTwo = R"({
    "vocabulary": "two",
    "metrics": [
        {"name": "a", "ceiling": 10, "variance": true, "change_rate": true},
        {"name": "b", "ceiling": 4,  "feature_min": false}
    ],
    "ratios": [{"name": "a_over_b", "numerator": "a", "denominator": "b"}]
})";

} // namespace


TEST(Vocabulary, ReadsWhatTheFileDeclares) {
    const auto v = parse(kTwo);
    ASSERT_EQ(v.size(), 2u);
    EXPECT_EQ(v.name(), "two");

    EXPECT_EQ(v.metrics()[0].name, "a");
    EXPECT_DOUBLE_EQ(v.metrics()[0].ceiling, 10.0);
    EXPECT_TRUE(v.metrics()[0].variance);
    EXPECT_TRUE(v.metrics()[0].change_rate);

    EXPECT_FALSE(v.metrics()[1].variance) << "not declared means no";
    EXPECT_FALSE(v.metrics()[1].feature_min);
}

// The suffix stays although there is only one operator: '<name>' is what one node
// reports and '<name>_mean' is the mean across the nodes, and they are different
// quantities that both travel.
TEST(Vocabulary, KeepsTheMeanSuffixOnTheCombinedField) {
    const auto v = parse(kTwo);
    EXPECT_EQ(v.value_field(0), "a_mean");
    EXPECT_EQ(v.value_field(1), "b_mean");
    EXPECT_EQ(v.leaf_field(1), "b");
    EXPECT_EQ(v.max_field(1), "b_max");
    EXPECT_EQ(v.var_field(0), "a_var");
}

// Retired, not ignored. A file that still asks for sum is asking for a scale that
// moved with the number of children, and it has to be told that it is gone.
TEST(Vocabulary, RefusesTheRetiredSumOperator) {
    const std::string error = reject(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "ceiling": 1, "aggregate": "sum"}]})");
    EXPECT_MENTIONS(error, "sum");
    EXPECT_MENTIONS(error, "retired");
}

// The files written before the retirement still say it, and they still work.
TEST(Vocabulary, StillAcceptsAnExplicitMean) {
    const auto plain = parse(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "ceiling": 1}]})");
    const auto spelled = parse(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "ceiling": 1, "aggregate": "mean"}]})");
    EXPECT_EQ(plain.id(), spelled.id())
        << "spelling out the only operator must not move the fingerprint";
}

TEST(Vocabulary, BuildsTheFeaturesInABlockOrderThatDoesNotDependOnTheFile) {
    const auto v = parse(kTwo);
    const std::vector<std::string> expected{
        "a_mean", "a_max", "a_min",
        "b_mean", "b_max",
        "a_change_per_s",
        "a_var",
        "a_over_b",
    };
    EXPECT_EQ(v.feature_names(), expected);
    EXPECT_EQ(v.feature_count(), expected.size());
    EXPECT_EQ(v.feature_plan().size(), expected.size());
}

TEST(Vocabulary, ResolvesRatiosToIndicesOnce) {
    const auto v = parse(kTwo);
    ASSERT_EQ(v.ratios().size(), 1u);
    EXPECT_EQ(v.ratios()[0].numerator, 0u);
    EXPECT_EQ(v.ratios()[0].denominator, 1u);
    EXPECT_EQ(v.index_of("b").value_or(99), 1u);
    EXPECT_FALSE(v.index_of("nope").has_value());
}

TEST(Vocabulary, TheFingerprintFollowsTheDeclarationAndNotTheFormatting) {
    const auto spaced = parse(R"({
        "vocabulary": "two",

        "metrics": [
            {"name": "a", "ceiling": 10,
             "aggregate": "mean", "variance": true, "change_rate": true},
            {"name": "b", "ceiling": 4, "feature_min": false}
        ],
        "ratios": [{"name": "a_over_b", "numerator": "a", "denominator": "b"}]
    })");
    EXPECT_EQ(parse(kTwo).id(), spaced.id());
    EXPECT_EQ(parse(kTwo).id().size(), 8u);
}

TEST(Vocabulary, TheFingerprintMovesWithAnythingThatChangesMeaning) {
    const std::string base = parse(kTwo).id();

    // A ceiling nobody renamed: every column rescales and the names do not move.
    EXPECT_NE(base, parse(R"({
        "vocabulary": "two",
        "metrics": [
            {"name": "a", "ceiling": 11, "variance": true, "change_rate": true},
            {"name": "b", "ceiling": 4, "feature_min": false}
        ],
        "ratios": [{"name": "a_over_b", "numerator": "a", "denominator": "b"}]
    })").id());

    // The order of the metrics, which is the order of every vector in the tree.
    EXPECT_NE(base, parse(R"({
        "vocabulary": "two",
        "metrics": [
            {"name": "b", "ceiling": 4, "feature_min": false},
            {"name": "a", "ceiling": 10, "variance": true, "change_rate": true}
        ],
        "ratios": [{"name": "a_over_b", "numerator": "a", "denominator": "b"}]
    })").id());
}

TEST(Vocabulary, RefusesWhatItCannotUse) {
    EXPECT_MENTIONS(reject(R"({"metrics": []})"), "vocabulary");
    EXPECT_MENTIONS(reject(R"({"vocabulary": "x", "metrics": []})"), "metrics");
    EXPECT_MENTIONS(reject(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "aggregate": "mean"}]})"), "ceiling");
    EXPECT_MENTIONS(reject(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "ceiling": 0, "aggregate": "mean"}]})"), "ceiling");
    EXPECT_MENTIONS(reject(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "ceiling": -1, "aggregate": "mean"}]})"), "ceiling");
    EXPECT_MENTIONS(reject(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "ceiling": 1, "aggregate": "median"}]})"), "mean");
    EXPECT_MENTIONS(reject(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "ceiling": 1, "aggregate": 7}]})"), "mean");
    EXPECT_MENTIONS(reject(R"({"vocabulary": "x",
        "metrics": [{"name": "a b", "ceiling": 1, "aggregate": "mean"}]})"), "a b");
    EXPECT_MENTIONS(reject(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "ceiling": 1, "aggregate": "mean"},
                    {"name": "a", "ceiling": 2, "aggregate": "mean"}]})"), "twice");
    EXPECT_MENTIONS(reject(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "ceiling": 1, "aggregate": "mean"}],
        "ratios": [{"name": "r", "numerator": "a", "denominator": "zzz"}]})"), "zzz");
    EXPECT_MENTIONS(reject(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "ceiling": 1, "aggregate": "mean",
                     "feature_value": false, "feature_max": false,
                     "feature_min": false}]})"), "no features");
}

// A ratio called like a statistic would silently take its place in the vector.
TEST(Vocabulary, RefusesTwoFeaturesWithTheSameName) {
    EXPECT_MENTIONS(reject(R"({"vocabulary": "x",
        "metrics": [{"name": "a", "ceiling": 1, "aggregate": "mean"}],
        "ratios": [{"name": "a_max", "numerator": "a", "denominator": "a"}]})"), "a_max");
}

TEST(Vocabulary, ReadsTheShippedSystemFileAndItMatchesTheBuiltInDefault) {
    std::string error;
    const auto  shipped = Vocabulary::from_file(TBON_SYSTEM_METRICS, &error);
    ASSERT_TRUE(shipped.has_value()) << error;
    EXPECT_EQ(shipped->id(), tsup::sys().id())
        << "config/metrics.json and Vocabulary::system_default() have drifted apart";
    EXPECT_EQ(shipped->feature_names(), tsup::sys().feature_names());
}

TEST(Vocabulary, SaysWhichFileItCouldNotRead) {
    std::string error;
    EXPECT_FALSE(Vocabulary::from_file("/nonexistent/metrics.json", &error).has_value());
    EXPECT_MENTIONS(error, "/nonexistent/metrics.json");
}

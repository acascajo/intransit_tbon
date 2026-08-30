#include <gtest/gtest.h>

#include "support/Metrics.hpp"
#include <tbon/data/Packet.hpp>

#include <cctype>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace tbon;
using nlohmann::json;

namespace {


json valid_leaf_json() {
    return json{
        {"node_id",      "leaf-01"},
        {"timestamp_ms", 1700000000000LL},
        {"cpu",          0.25},
        {"mem",          0.5},
        {"net_rx",       0.125},
        {"net_tx",       0.75},
    };
}

json valid_summary_json() {
    return json{
        {"node_id",         "inter-01"},
        {"timestamp_ms",    1700000002000LL},
        {"window_start_ms", 1700000000000LL},
        {"window_end_ms",   1700000002000LL},
        {"child_count",     3},
        {"population",      4},
        {"cpu_mean",        0.4},  {"cpu_max",    0.9},  {"cpu_min",    0.1},
        {"mem_mean",        0.5},  {"mem_max",    0.6},  {"mem_min",    0.4},
        {"net_rx_mean",     0.2},  {"net_rx_max", 0.3},  {"net_rx_min", 0.1},
        {"net_tx_mean",     0.25}, {"net_tx_max", 0.5},  {"net_tx_min", 0.0},
        {"cpu_var",         0.02}, {"mem_var",    0.01},
        {"anomaly_score",   0.73},
        {"classification",  "WARNING"},
        {"aggregation",     "window"},
    };
}

std::vector<uint8_t> sample_payload(std::size_t n) {
    std::vector<uint8_t> v;
    v.reserve(n);
    uint32_t state = 0x12345678u;
    for (std::size_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;   // LCG
        v.push_back(static_cast<uint8_t>(state >> 24));
    }
    return v;
}

ModelPacket sample_model(std::size_t n) {
    ModelPacket m;
    m.version    = "eif-v2.1";
    m.onnx_bytes = sample_payload(n);
    m.seal();
    return m;
}

// The rejection templates run over three packet types and only two of them
// speak a vocabulary, so the call is picked here instead of at every use.
template <typename T>
std::optional<T> parse(const json& j, std::string* error) {
    if constexpr (std::is_same_v<T, ModelPacket>) return T::from_json(j, error);
    else                                          return T::from_json(j, tsup::sys(), error);
}

template <typename T>
void expect_missing_field_rejected(const json& valid) {
    for (const auto& item : valid.items()) {
        json broken = valid;
        broken.erase(item.key());

        std::string err;
        const auto p = parse<T>(broken, &err);
        EXPECT_FALSE(p.has_value()) << "accepted a packet without '" << item.key() << "'";
        EXPECT_NE(err.find(item.key()), std::string::npos)
            << "the error should name the missing field, got: " << err;
    }
}

template <typename T>
void expect_wrong_type_rejected(const json& valid) {
    for (const auto& item : valid.items()) {
        json broken = valid;
        if (item.value().is_string()) broken[item.key()] = 42;
        else                          broken[item.key()] = "not-a-number";

        std::string err;
        const auto p = parse<T>(broken, &err);
        EXPECT_FALSE(p.has_value()) << "accepted a wrong-typed '" << item.key() << "'";
        EXPECT_FALSE(err.empty());
    }
}

} // namespace

//  codec: CRC-32 

TEST(CodecCrc32, MatchesTheStandardCheckVector) {
    const std::string s = "123456789";
    EXPECT_EQ(codec::crc32(reinterpret_cast<const uint8_t*>(s.data()), s.size()), 0xCBF43926u);
}

TEST(CodecCrc32, EmptyInputIsZero) {
    EXPECT_EQ(codec::crc32(nullptr, 0), 0u);
    EXPECT_EQ(codec::crc32(std::vector<uint8_t>{}), 0u);
}

TEST(CodecCrc32, DetectsASingleFlippedBit) {
    auto a = sample_payload(256);
    auto b = a;
    b[128] ^= 0x01;
    EXPECT_NE(codec::crc32(a), codec::crc32(b));
}

//  codec: base64

TEST(CodecBase64, MatchesRfc4648Vectors) {
    const std::pair<std::string, std::string> vectors[] = {
        {"",       ""},
        {"f",      "Zg=="},
        {"fo",     "Zm8="},
        {"foo",    "Zm9v"},
        {"foob",   "Zm9vYg=="},
        {"fooba",  "Zm9vYmE="},
        {"foobar", "Zm9vYmFy"},
    };
    for (const auto& v : vectors) {
        const std::vector<uint8_t> bytes(v.first.begin(), v.first.end());
        EXPECT_EQ(codec::base64_encode(bytes), v.second) << "encoding '" << v.first << "'";

        std::vector<uint8_t> decoded;
        ASSERT_TRUE(codec::base64_decode(v.second, decoded)) << "decoding '" << v.second << "'";
        EXPECT_EQ(decoded, bytes);
    }
}

TEST(CodecBase64, RoundTripsEveryLengthRemainder) {
    for (std::size_t n = 0; n < 32; ++n) {
        const auto original = sample_payload(n);
        std::vector<uint8_t> decoded;
        ASSERT_TRUE(codec::base64_decode(codec::base64_encode(original), decoded))
            << "length " << n;
        EXPECT_EQ(decoded, original) << "length " << n;
    }
}

TEST(CodecBase64, HandlesNulAndHighBytes) {
    const std::vector<uint8_t> bytes = {0x00, 0xFF, 0x00, 0x80, 0x7F, 0xC0, 0x00};
    std::vector<uint8_t> decoded;
    ASSERT_TRUE(codec::base64_decode(codec::base64_encode(bytes), decoded));
    EXPECT_EQ(decoded, bytes);
}

TEST(CodecBase64, CoversAllByteValues) {
    std::vector<uint8_t> all(256);
    for (int i = 0; i < 256; ++i) all[static_cast<std::size_t>(i)] = static_cast<uint8_t>(i);
    std::vector<uint8_t> decoded;
    ASSERT_TRUE(codec::base64_decode(codec::base64_encode(all), decoded));
    EXPECT_EQ(decoded, all);
}

TEST(CodecBase64, RejectsMalformedInput) {
    std::vector<uint8_t> out;
    EXPECT_FALSE(codec::base64_decode("Zm9vYmF", out))   << "length not a multiple of 4";
    EXPECT_FALSE(codec::base64_decode("Zm9v*mFy", out))  << "invalid character";
    EXPECT_FALSE(codec::base64_decode("Zm9v Yg==", out)) << "embedded space";
    EXPECT_FALSE(codec::base64_decode("=m9vYmFy", out))  << "padding in position 0";
    EXPECT_FALSE(codec::base64_decode("Z=9vYmFy", out))  << "padding in position 1";
    EXPECT_FALSE(codec::base64_decode("Zg==Zg==", out))  << "padding in a non-final quantum";
    EXPECT_FALSE(codec::base64_decode("Zm=v", out))      << "padding followed by data";
}

// clasificacion

TEST(Classification, AcceptsExactlyTheThreeLabels) {
    EXPECT_TRUE(classification::is_valid(classification::kNormal));
    EXPECT_TRUE(classification::is_valid(classification::kWarning));
    EXPECT_TRUE(classification::is_valid(classification::kAlert));

    EXPECT_FALSE(classification::is_valid(""));
    EXPECT_FALSE(classification::is_valid("normal"));   // case sensitive
    EXPECT_FALSE(classification::is_valid("CRITICAL"));
}

TEST(Classification, EnumAndWireFormAgree) {
    using classification::Label;

    EXPECT_STREQ(classification::to_string(Label::NORMAL),  classification::kNormal);
    EXPECT_STREQ(classification::to_string(Label::WARNING), classification::kWarning);
    EXPECT_STREQ(classification::to_string(Label::ALERT),   classification::kAlert);
}

TEST(Classification, RoundTripsBetweenEnumAndString) {
    using classification::Label;

    for (const Label label : {Label::NORMAL, Label::WARNING, Label::ALERT}) {
        const auto parsed = classification::from_string(classification::to_string(label));
        ASSERT_TRUE(parsed.has_value());
        EXPECT_EQ(*parsed, label);
    }
}

TEST(Classification, FromStringRejectsUnknownLabels) {
    EXPECT_FALSE(classification::from_string("").has_value());
    EXPECT_FALSE(classification::from_string("normal").has_value()); 
    EXPECT_FALSE(classification::from_string("CRITICAL").has_value());
}

// LeafPacket

TEST(LeafPacket, RoundTripsThroughJson) {
    LeafPacket original;
    original.values.assign(tsup::sys().size(), 0.0);
    original.node_id      = "leaf-07";
    original.timestamp_ms = 1700000000123LL;
    original.values[tsup::CPU]          = 0.3125;
    original.values[tsup::MEM]          = 0.875;
    original.values[tsup::RX]       = 0.0;
    original.values[tsup::TX]       = 1.0;

    std::string err;
    const auto parsed = LeafPacket::from_json(original.to_json(tsup::sys()), tsup::sys(), &err);
    ASSERT_TRUE(parsed.has_value()) << err;
    EXPECT_TRUE(err.empty());

    EXPECT_EQ(parsed->node_id, original.node_id);
    EXPECT_EQ(parsed->timestamp_ms, original.timestamp_ms);
    EXPECT_DOUBLE_EQ(parsed->values[tsup::CPU],    original.values[tsup::CPU]);
    EXPECT_DOUBLE_EQ(parsed->values[tsup::MEM],    original.values[tsup::MEM]);
    EXPECT_DOUBLE_EQ(parsed->values[tsup::RX], original.values[tsup::RX]);
    EXPECT_DOUBLE_EQ(parsed->values[tsup::TX], original.values[tsup::TX]);
}

TEST(LeafPacket, RoundTripsThroughTheWireFormat) {
    LeafPacket original;
    original.values.assign(tsup::sys().size(), 0.0);
    original.node_id      = "leaf-07";
    original.timestamp_ms = 1700000000123LL;
    original.values[tsup::CPU]          = 0.123456789;
    original.values[tsup::MEM]          = 0.987654321;
    original.values[tsup::RX]       = 0.5;
    original.values[tsup::TX]       = 0.25;

    const std::string wire = original.to_string(tsup::sys());
    EXPECT_EQ(wire.find(": "), std::string::npos) << "the wire format must be compact";
    EXPECT_EQ(wire.front(), '{');

    std::string err;
    const auto parsed = LeafPacket::from_string(wire, tsup::sys(), &err);
    ASSERT_TRUE(parsed.has_value()) << err;
    EXPECT_DOUBLE_EQ(parsed->values[tsup::CPU], original.values[tsup::CPU]) << "doubles must survive the text round trip";
    EXPECT_DOUBLE_EQ(parsed->values[tsup::MEM], original.values[tsup::MEM]);
}

TEST(LeafPacket, AcceptsTheRangeBoundaries) {
    json j = valid_leaf_json();
    j["cpu"] = 0.0;
    j["mem"] = 1.0;

    std::string err;
    EXPECT_TRUE(LeafPacket::from_json(j, tsup::sys(), &err).has_value()) << err;
}

TEST(LeafPacket, RejectsMissingFields) {
    expect_missing_field_rejected<LeafPacket>(valid_leaf_json());
}

TEST(LeafPacket, RejectsWrongTypes) {
    expect_wrong_type_rejected<LeafPacket>(valid_leaf_json());
}

TEST(LeafPacket, RejectsOutOfRangeMetrics) {
    for (const char* key : {"cpu", "mem", "net_rx", "net_tx"}) {
        for (const double bad : {-0.001, 1.001, 42.0, -1.0}) {
            json j = valid_leaf_json();
            j[key] = bad;

            std::string err;
            const auto p = LeafPacket::from_json(j, tsup::sys(), &err);
            EXPECT_FALSE(p.has_value()) << "accepted " << key << " = " << bad;
            EXPECT_NE(err.find("out of range"), std::string::npos) << err;
        }
    }
}

TEST(LeafPacket, RejectsNonFiniteMetrics) {
    json j = valid_leaf_json();
    j["cpu"] = std::numeric_limits<double>::infinity();

    std::string err;
    EXPECT_FALSE(LeafPacket::from_json(j, tsup::sys(), &err).has_value());
    EXPECT_NE(err.find("finite"), std::string::npos) << err;
}

TEST(LeafPacket, RejectsFractionalTimestamp) {
    json j = valid_leaf_json();
    j["timestamp_ms"] = 1700000000000.5;

    std::string err;
    EXPECT_FALSE(LeafPacket::from_json(j, tsup::sys(), &err).has_value());
    EXPECT_NE(err.find("integer"), std::string::npos) << err;
}

TEST(LeafPacket, RejectsNegativeTimestamp) {
    json j = valid_leaf_json();
    j["timestamp_ms"] = -1;

    std::string err;
    EXPECT_FALSE(LeafPacket::from_json(j, tsup::sys(), &err).has_value());
    EXPECT_NE(err.find("negative"), std::string::npos) << err;
}

TEST(LeafPacket, RejectsEmptyNodeId) {
    json j = valid_leaf_json();
    j["node_id"] = "";

    std::string err;
    EXPECT_FALSE(LeafPacket::from_json(j, tsup::sys(), &err).has_value());
    EXPECT_FALSE(err.empty());
}

TEST(LeafPacket, RejectsMalformedText) {
    const char* bad_inputs[] = {
        "",
        "{",
        "{\"node_id\": }",
        "not json at all",
        "\xFF\xFE binary garbage",
    };
    for (const char* text : bad_inputs) {
        std::string err;
        EXPECT_FALSE(LeafPacket::from_string(text, tsup::sys(), &err).has_value()) << "accepted: " << text;
        EXPECT_NE(err.find("malformed JSON"), std::string::npos) << err;
    }
}

TEST(LeafPacket, RejectsNonObjectPayloads) {
    for (const char* text : {"[1,2,3]", "\"a string\"", "42", "null", "true"}) {
        std::string err;
        EXPECT_FALSE(LeafPacket::from_string(text, tsup::sys(), &err).has_value()) << "accepted: " << text;
        EXPECT_NE(err.find("not a JSON object"), std::string::npos) << err;
    }
}

TEST(LeafPacket, IgnoresUnknownFields) {
    json j = valid_leaf_json();
    j["temperature"] = 0.5;
    j["future_flag"] = true;

    std::string err;
    EXPECT_TRUE(LeafPacket::from_json(j, tsup::sys(), &err).has_value()) << err;
}

TEST(LeafPacket, ErrorPointerIsOptional) {
    EXPECT_FALSE(LeafPacket::from_string("garbage", tsup::sys()).has_value());
    EXPECT_TRUE(LeafPacket::from_json(valid_leaf_json(), tsup::sys()).has_value());
}

// SummaryPacket

TEST(SummaryPacket, RoundTripsThroughTheWireFormat) {
    SummaryPacket original;
    original.resize(tsup::sys().size());
    original.node_id         = "inter-02";
    original.timestamp_ms    = 1700000002000LL;
    original.window_start_ms = 1700000000000LL;
    original.window_end_ms   = 1700000002000LL;
    original.child_count     = 4;
    original.population      = 4;
    original.values[tsup::CPU] = 0.4;  original.maxima[tsup::CPU] = 0.9;  original.minima[tsup::CPU] = 0.1;
    original.values[tsup::MEM] = 0.55; original.maxima[tsup::MEM] = 0.6;  original.minima[tsup::MEM] = 0.5;
    original.values[tsup::RX] = 0.2;  original.maxima[tsup::RX] = 0.35; original.minima[tsup::RX] = 0.05;
    original.values[tsup::TX] = 0.25; original.maxima[tsup::TX] = 0.5;  original.minima[tsup::TX] = 0.0;
    original.variances[tsup::CPU] = 0.03; original.variances[tsup::MEM] = 0.015;
    original.anomaly_score  = 0.8125;
    original.classification = classification::kAlert;

    std::string err;
    const auto parsed = SummaryPacket::from_string(original.to_string(tsup::sys()), tsup::sys(), &err);
    ASSERT_TRUE(parsed.has_value()) << err;

    EXPECT_EQ(parsed->node_id, original.node_id);
    EXPECT_EQ(parsed->window_start_ms, original.window_start_ms);
    EXPECT_EQ(parsed->window_end_ms,   original.window_end_ms);
    EXPECT_EQ(parsed->child_count,     original.child_count);
    EXPECT_DOUBLE_EQ(parsed->values[tsup::CPU],      original.values[tsup::CPU]);
    EXPECT_DOUBLE_EQ(parsed->maxima[tsup::CPU],       original.maxima[tsup::CPU]);
    EXPECT_DOUBLE_EQ(parsed->minima[tsup::CPU],       original.minima[tsup::CPU]);
    EXPECT_DOUBLE_EQ(parsed->minima[tsup::TX],    original.minima[tsup::TX]);
    EXPECT_DOUBLE_EQ(parsed->variances[tsup::CPU],       original.variances[tsup::CPU]);
    EXPECT_DOUBLE_EQ(parsed->variances[tsup::MEM],       original.variances[tsup::MEM]);
    EXPECT_DOUBLE_EQ(parsed->anomaly_score, original.anomaly_score);
    EXPECT_EQ(parsed->classification, original.classification);
}

TEST(SummaryPacket, RejectsMissingFields) {
    expect_missing_field_rejected<SummaryPacket>(valid_summary_json());
}

TEST(SummaryPacket, RejectsWrongTypes) {
    expect_wrong_type_rejected<SummaryPacket>(valid_summary_json());
}

TEST(SummaryPacket, AcceptsTheNotComputedScoreSentinel) {
    json j = valid_summary_json();
    j["anomaly_score"]  = -1.0;
    j["classification"] = "NORMAL";

    std::string err;
    const auto p = SummaryPacket::from_json(j, tsup::sys(), &err);
    ASSERT_TRUE(p.has_value()) << err;
    EXPECT_DOUBLE_EQ(p->anomaly_score, -1.0);
}

TEST(SummaryPacket, AcceptsBothAggregationShapes) {
    for (const char* shape : {"window", "report"}) {
        json j = valid_summary_json();
        j["aggregation"] = shape;

        std::string err;
        const auto p = SummaryPacket::from_json(j, tsup::sys(), &err);
        ASSERT_TRUE(p.has_value()) << err;
        EXPECT_EQ(p->aggregation, std::string(shape));
    }
}

TEST(SummaryPacket, RejectsAnUnknownAggregationShape) {
    for (const char* bad : {"windows", "WINDOW", "consolidated", ""}) {
        json j = valid_summary_json();
        j["aggregation"] = bad;

        std::string err;
        EXPECT_FALSE(SummaryPacket::from_json(j, tsup::sys(), &err).has_value()) << bad;
        EXPECT_NE(err.find("aggregation"), std::string::npos) << err;
    }
}

TEST(SummaryPacket, RejectsOutOfRangeScore) {
    for (const double bad : {1.5, -2.0, 100.0}) {
        json j = valid_summary_json();
        j["anomaly_score"] = bad;

        std::string err;
        EXPECT_FALSE(SummaryPacket::from_json(j, tsup::sys(), &err).has_value()) << "accepted " << bad;
        EXPECT_NE(err.find("anomaly_score"), std::string::npos) << err;
    }
}

TEST(SummaryPacket, RejectsUnknownClassificationLabel) {
    for (const char* bad : {"CRITICAL", "warning", "ALERTA_CRITICA", ""}) {
        json j = valid_summary_json();
        j["classification"] = bad;

        std::string err;
        EXPECT_FALSE(SummaryPacket::from_json(j, tsup::sys(), &err).has_value()) << "accepted '" << bad << "'";
        EXPECT_NE(err.find("classification"), std::string::npos) << err;
    }
}

TEST(SummaryPacket, RejectsInvertedWindow) {
    json j = valid_summary_json();
    j["window_start_ms"] = 1700000005000LL;
    j["window_end_ms"]   = 1700000000000LL;

    std::string err;
    EXPECT_FALSE(SummaryPacket::from_json(j, tsup::sys(), &err).has_value());
    EXPECT_NE(err.find("window"), std::string::npos) << err;
}

TEST(SummaryPacket, AcceptsAnInstantaneousWindow) {
    json j = valid_summary_json();
    j["window_start_ms"] = 1700000000000LL;
    j["window_end_ms"]   = 1700000000000LL;

    std::string err;
    EXPECT_TRUE(SummaryPacket::from_json(j, tsup::sys(), &err).has_value()) << err;
}

TEST(SummaryPacket, RejectsNegativeChildCount) {
    json j = valid_summary_json();
    j["child_count"] = -1;

    std::string err;
    EXPECT_FALSE(SummaryPacket::from_json(j, tsup::sys(), &err).has_value());
    EXPECT_NE(err.find("child_count"), std::string::npos) << err;
}

// The population is the children plus at most the node's own reading. Anything
// else means the count and the statistics came from different arithmetic, which
// is the discrepancy the field exists to make impossible.
TEST(SummaryPacket, RejectsAPopulationThatCannotComeFromItsChildren) {
    std::string err;

    json too_small = valid_summary_json();
    too_small["population"] = 2;   // three children reported
    EXPECT_FALSE(SummaryPacket::from_json(too_small, tsup::sys(), &err).has_value());
    EXPECT_NE(err.find("population"), std::string::npos) << err;

    json too_big = valid_summary_json();
    too_big["population"] = 5;
    EXPECT_FALSE(SummaryPacket::from_json(too_big, tsup::sys(), &err).has_value());
    EXPECT_NE(err.find("population"), std::string::npos) << err;
}

TEST(SummaryPacket, AcceptsAPopulationWithAndWithoutTheOwnReading) {
    json without = valid_summary_json();
    without["population"] = 3;   // the intermediate contributed nothing
    EXPECT_TRUE(SummaryPacket::from_json(without, tsup::sys()).has_value());

    json with = valid_summary_json();
    with["population"] = 4;
    EXPECT_TRUE(SummaryPacket::from_json(with, tsup::sys()).has_value());
}

TEST(SummaryPacket, RejectsInconsistentStats) {
    {   
        json j = valid_summary_json();
        j["cpu_min"]  = 0.9;
        j["cpu_max"]  = 0.1;
        j["cpu_mean"] = 0.5;

        std::string err;
        EXPECT_FALSE(SummaryPacket::from_json(j, tsup::sys(), &err).has_value());
        EXPECT_NE(err.find("inconsistent"), std::string::npos) << err;
    }
    {   
        json j = valid_summary_json();
        j["mem_min"]  = 0.4;
        j["mem_max"]  = 0.6;
        j["mem_mean"] = 0.95;

        std::string err;
        EXPECT_FALSE(SummaryPacket::from_json(j, tsup::sys(), &err).has_value());
        EXPECT_NE(err.find("inconsistent"), std::string::npos) << err;
    }
}

TEST(SummaryPacket, AcceptsDegenerateStatsFromASingleChild) {
    json j = valid_summary_json();
    j["child_count"] = 1;
    j["population"]  = 2;   // that child and the node's own reading
    j["cpu_mean"] = 0.42;
    j["cpu_max"]  = 0.42;
    j["cpu_min"]  = 0.42;

    std::string err;
    EXPECT_TRUE(SummaryPacket::from_json(j, tsup::sys(), &err).has_value()) << err;
}

TEST(SummaryPacket, RejectsOutOfRangeAggregates) {
    for (const char* key : {"cpu_mean", "mem_max", "net_rx_min", "net_tx_mean"}) {
        json j = valid_summary_json();
        j[key] = 1.5;

        std::string err;
        EXPECT_FALSE(SummaryPacket::from_json(j, tsup::sys(), &err).has_value()) << "accepted " << key;
        EXPECT_FALSE(err.empty());
    }
}

TEST(SummaryPacket, RejectsMalformedText) {
    std::string err;
    EXPECT_FALSE(SummaryPacket::from_string("{oops", tsup::sys(), &err).has_value());
    EXPECT_NE(err.find("malformed JSON"), std::string::npos) << err;
}

// ModelPacket 

TEST(ModelPacket, RoundTripsBinaryPayloadThroughTheWireFormat) {
    const ModelPacket original = sample_model(4096);
    ASSERT_TRUE(original.verify());

    std::string err;
    const auto parsed = ModelPacket::from_string(original.to_string(), &err);
    ASSERT_TRUE(parsed.has_value()) << err;

    EXPECT_EQ(parsed->version,    original.version);
    EXPECT_EQ(parsed->onnx_bytes, original.onnx_bytes);
    EXPECT_EQ(parsed->crc,        original.crc);
    EXPECT_TRUE(parsed->verify());
}

TEST(ModelPacket, RoundTripsALargePayload) {
    const ModelPacket original = sample_model(100000);

    std::string err;
    const auto parsed = ModelPacket::from_string(original.to_string(), &err);
    ASSERT_TRUE(parsed.has_value()) << err;
    EXPECT_EQ(parsed->onnx_bytes, original.onnx_bytes);
}

TEST(ModelPacket, SealAndVerifyTrackThePayload) {
    ModelPacket m = sample_model(64);
    EXPECT_TRUE(m.verify());

    m.onnx_bytes[10] ^= 0xFF;
    EXPECT_FALSE(m.verify()) << "a mutated payload must not match its sealed CRC";

    m.seal();
    EXPECT_TRUE(m.verify());
}

TEST(ModelPacket, DetectsCorruptedPayload) {
    const ModelPacket original = sample_model(512);
    json j = original.to_json();

   
    auto corrupted = original.onnx_bytes;
    corrupted[100] ^= 0x01;
    j["onnx_b64"] = codec::base64_encode(corrupted);

    std::string err;
    EXPECT_FALSE(ModelPacket::from_json(j, &err).has_value());
    EXPECT_NE(err.find("CRC-32"), std::string::npos) << err;
}

TEST(ModelPacket, DetectsTruncatedPayload) {
    const ModelPacket original = sample_model(512);
    json j = original.to_json();

    auto truncated = original.onnx_bytes;
    truncated.resize(truncated.size() - 8);
    j["onnx_b64"] = codec::base64_encode(truncated);  

    std::string err;
    EXPECT_FALSE(ModelPacket::from_json(j, &err).has_value());
    EXPECT_NE(err.find("size_bytes"), std::string::npos) << err;
}

TEST(ModelPacket, RejectsInvalidBase64) {
    json j = sample_model(64).to_json();
    j["onnx_b64"] = "this is not base64!!";

    std::string err;
    EXPECT_FALSE(ModelPacket::from_json(j, &err).has_value());
    EXPECT_NE(err.find("base64"), std::string::npos) << err;
}

TEST(ModelPacket, RejectsMalformedChecksumField) {
    for (const char* bad : {"", "xyz", "cbf4392", "cbf439266", "zzzzzzzz"}) {
        json j = sample_model(64).to_json();
        j["crc32"] = bad;

        std::string err;
        EXPECT_FALSE(ModelPacket::from_json(j, &err).has_value()) << "accepted '" << bad << "'";
        EXPECT_NE(err.find("crc32"), std::string::npos) << err;
    }
}

TEST(ModelPacket, AcceptsUppercaseChecksum) {
    json j = sample_model(64).to_json();
    std::string hex = j["crc32"].get<std::string>();
    for (char& c : hex) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    j["crc32"] = hex;

    std::string err;
    EXPECT_TRUE(ModelPacket::from_json(j, &err).has_value()) << err;
}

TEST(ModelPacket, RejectsEmptyPayload) {
    ModelPacket empty;
    empty.version = "eif-v0";
    empty.seal();

    std::string err;
    EXPECT_FALSE(ModelPacket::from_json(empty.to_json(), &err).has_value());
    EXPECT_NE(err.find("empty"), std::string::npos) << err;
}

TEST(ModelPacket, RejectsEmptyVersion) {
    ModelPacket m = sample_model(64);
    m.version = "";

    std::string err;
    EXPECT_FALSE(ModelPacket::from_json(m.to_json(), &err).has_value());
    EXPECT_NE(err.find("version"), std::string::npos) << err;
}

TEST(ModelPacket, RejectsMissingFields) {
    expect_missing_field_rejected<ModelPacket>(sample_model(64).to_json());
}

TEST(ModelPacket, RejectsWrongTypes) {
    expect_wrong_type_rejected<ModelPacket>(sample_model(64).to_json());
}

TEST(ModelPacket, RejectsMalformedText) {
    std::string err;
    EXPECT_FALSE(ModelPacket::from_string("{\"version\":", &err).has_value());
    EXPECT_NE(err.find("malformed JSON"), std::string::npos) << err;
}
#include "tbon/data/Packet.hpp"

#include <tbon/metrics/Vocabulary.hpp>

#include <array>
#include <cmath>
#include <utility>

namespace tbon {
namespace {

using nlohmann::json;

bool set_err(std::string* error, std::string msg) {
    if (error) *error = std::move(msg);
    return false;
}

std::string quoted(const char* key) {
    return "'" + std::string(key) + "'";
}


const json* field(const json& j, const char* key, std::string* error) {
    const auto it = j.find(key);
    if (it == j.end()) {
        set_err(error, "missing field " + quoted(key));
        return nullptr;
    }
    return &*it;
}

bool want_string(const json& j, const char* key, std::string& out, std::string* error) {
    const json* v = field(j, key, error);
    if (!v) return false;
    if (!v->is_string()) return set_err(error, "field " + quoted(key) + " is not a string");
    out = v->get<std::string>();
    return true;
}

bool want_double(const json& j, const char* key, double& out, std::string* error) {
    const json* v = field(j, key, error);
    if (!v) return false;
    if (!v->is_number()) return set_err(error, "field " + quoted(key) + " is not a number");
    const double d = v->get<double>();
    if (!std::isfinite(d)) return set_err(error, "field " + quoted(key) + " is not finite");
    out = d;
    return true;
}

bool want_unit(const json& j, const char* key, double& out, std::string* error) {
    double d = 0.0;
    if (!want_double(j, key, d, error)) return false;
    if (d < 0.0 || d > 1.0) {
        return set_err(error, "field " + quoted(key) + " out of range [0, 1]: " +
                              std::to_string(d));
    }
    out = d;
    return true;
}

bool want_i64(const json& j, const char* key, long long& out, std::string* error) {
    const json* v = field(j, key, error);
    if (!v) return false;
    if (!v->is_number_integer()) {
        return set_err(error, "field " + quoted(key) + " is not an integer");
    }
    out = v->get<long long>();
    return true;
}

bool want_nonneg_i64(const json& j, const char* key, long long& out, std::string* error) {
    long long v = 0;
    if (!want_i64(j, key, v, error)) return false;
    if (v < 0) {
        return set_err(error, "field " + quoted(key) + " is negative: " + std::to_string(v));
    }
    out = v;
    return true;
}


bool want_object(const json& j, std::string* error) {
    if (!j.is_object()) return set_err(error, "payload is not a JSON object");
    return true;
}

bool parse_text(std::string_view text, json& out, std::string* error) {
    out = json::parse(text.begin(), text.end(), nullptr, /*allow_exceptions=*/false);
    if (out.is_discarded()) return set_err(error, "malformed JSON");
    return true;
}


std::string dump_compact(const json& j) {
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}


std::string to_hex8(uint32_t v) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(8, '0');
    for (int i = 7; i >= 0; --i) {
        s[static_cast<std::size_t>(i)] = kHex[v & 0xFu];
        v >>= 4;
    }
    return s;
}

bool from_hex8(std::string_view s, uint32_t& out) {
    if (s.size() != 8) return false;
    uint32_t v = 0;
    for (const char c : s) {
        uint32_t d;
        if      (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}


constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

int b64_value(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

constexpr int kPad = -2;   

} // namespace



const char* classification::to_string(Label label) {
    switch (label) {
        case Label::NORMAL:  return kNormal;
        case Label::WARNING: return kWarning;
        case Label::ALERT:   return kAlert;
    }
    return kNormal;
}

std::optional<classification::Label> classification::from_string(std::string_view text) {
    if (text == kNormal)  return Label::NORMAL;
    if (text == kWarning) return Label::WARNING;
    if (text == kAlert)   return Label::ALERT;
    return std::nullopt;
}

bool classification::is_valid(std::string_view label) {
    return from_string(label).has_value();
}


const char* aggregation::to_string(Shape shape) {
    switch (shape) {
        case Shape::WINDOW: return kWindow;
        case Shape::REPORT: return kReport;
    }
    return kWindow;
}

std::optional<aggregation::Shape> aggregation::from_string(std::string_view text) {
    if (text == kWindow) return Shape::WINDOW;
    if (text == kReport) return Shape::REPORT;
    return std::nullopt;
}

bool aggregation::is_valid(std::string_view shape) {
    return from_string(shape).has_value();
}


std::string codec::base64_encode(const uint8_t* data, std::size_t len) {
    std::string out;
    out.resize((len + 2) / 3 * 4);   

    std::size_t o = 0, i = 0;
    for (; i + 3 <= len; i += 3) {
        const uint32_t v = (static_cast<uint32_t>(data[i])     << 16) |
                           (static_cast<uint32_t>(data[i + 1]) <<  8) |
                            static_cast<uint32_t>(data[i + 2]);
        out[o++] = kB64[(v >> 18) & 0x3F];
        out[o++] = kB64[(v >> 12) & 0x3F];
        out[o++] = kB64[(v >>  6) & 0x3F];
        out[o++] = kB64[ v        & 0x3F];
    }

    const std::size_t rem = len - i;
    if (rem == 1) {
        const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out[o++] = kB64[(v >> 18) & 0x3F];
        out[o++] = kB64[(v >> 12) & 0x3F];
        out[o++] = '=';
        out[o++] = '=';
    } else if (rem == 2) {
        const uint32_t v = (static_cast<uint32_t>(data[i])     << 16) |
                           (static_cast<uint32_t>(data[i + 1]) <<  8);
        out[o++] = kB64[(v >> 18) & 0x3F];
        out[o++] = kB64[(v >> 12) & 0x3F];
        out[o++] = kB64[(v >>  6) & 0x3F];
        out[o++] = '=';
    }
    return out;
}

std::string codec::base64_encode(const std::vector<uint8_t>& bytes) {
    return base64_encode(bytes.data(), bytes.size());
}

bool codec::base64_decode(std::string_view text, std::vector<uint8_t>& out) {
    out.clear();
    if (text.empty()) return true;
    if (text.size() % 4 != 0) return false;

    out.reserve(text.size() / 4 * 3);

    for (std::size_t i = 0; i < text.size(); i += 4) {
        const bool last = (i + 4 == text.size());
        int v[4];
        for (int k = 0; k < 4; ++k) {
            const char c = text[i + k];
            if (c == '=') {
                
                if (!last || k < 2) return false;
                v[k] = kPad;
            } else {
                v[k] = b64_value(c);
                if (v[k] < 0) return false;
            }
        }
        if (v[2] == kPad && v[3] != kPad) return false;  

        const uint32_t triple =
            (static_cast<uint32_t>(v[0]) << 18) |
            (static_cast<uint32_t>(v[1]) << 12) |
            (v[2] == kPad ? 0u : static_cast<uint32_t>(v[2]) << 6) |
            (v[3] == kPad ? 0u : static_cast<uint32_t>(v[3]));

        out.push_back(static_cast<uint8_t>((triple >> 16) & 0xFF));
        if (v[2] != kPad) out.push_back(static_cast<uint8_t>((triple >> 8) & 0xFF));
        if (v[3] != kPad) out.push_back(static_cast<uint8_t>( triple       & 0xFF));
    }
    return true;
}

uint32_t codec::crc32(const uint8_t* data, std::size_t len) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();

    uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

uint32_t codec::crc32(const std::vector<uint8_t>& bytes) {
    return crc32(bytes.data(), bytes.size());
}

// LeafPacket

json LeafPacket::to_json(const Vocabulary& vocab) const {
    json j{
        {"node_id",      node_id},
        {"timestamp_ms", timestamp_ms},
    };
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        j[vocab.leaf_field(i)] = i < values.size() ? values[i] : 0.0;
    }
    return j;
}

std::string LeafPacket::to_string(const Vocabulary& vocab) const {
    return to_json(vocab).dump(-1, ' ', false, json::error_handler_t::replace);
}

std::optional<LeafPacket> LeafPacket::from_json(const json& j, const Vocabulary& vocab,
                                                std::string* error) {
    if (error) error->clear();
    if (!want_object(j, error)) return std::nullopt;

    LeafPacket p;
    if (!want_string(j, "node_id", p.node_id, error)) return std::nullopt;
    if (p.node_id.empty()) {
        set_err(error, "field 'node_id' is empty");
        return std::nullopt;
    }
    if (!want_nonneg_i64(j, "timestamp_ms", p.timestamp_ms, error)) return std::nullopt;


    p.values.assign(vocab.size(), 0.0);
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        if (!want_unit(j, vocab.leaf_field(i).c_str(), p.values[i], error)) return std::nullopt;
    }
    return p;
}

std::optional<LeafPacket> LeafPacket::from_string(std::string_view text,
                                                  const Vocabulary& vocab,
                                                  std::string* error) {
    if (error) error->clear();
    json j;
    if (!parse_text(text, j, error)) return std::nullopt;
    return from_json(j, vocab, error);
}

// SummaryPacket

void SummaryPacket::resize(std::size_t metrics) {
    values.assign(metrics, 0.0);
    maxima.assign(metrics, 0.0);
    minima.assign(metrics, 0.0);
    variances.assign(metrics, 0.0);
}

json SummaryPacket::to_json(const Vocabulary& vocab) const {
    json j{
        {"node_id",         node_id},
        {"timestamp_ms",    timestamp_ms},
        {"window_start_ms", window_start_ms},
        {"window_end_ms",   window_end_ms},
        {"child_count",     child_count},
        {"population",      population},
    };

    for (std::size_t i = 0; i < vocab.size(); ++i) {
        j[vocab.value_field(i)] = i < values.size() ? values[i] : 0.0;
        j[vocab.max_field(i)]   = i < maxima.size() ? maxima[i] : 0.0;
        j[vocab.min_field(i)]   = i < minima.size() ? minima[i] : 0.0;
        if (vocab.metrics()[i].variance) {
            j[vocab.var_field(i)] = i < variances.size() ? variances[i] : 0.0;
        }
    }

    j["anomaly_score"]  = anomaly_score;
    j["classification"] = classification;
    j["aggregation"]    = aggregation;
    return j;
}

std::string SummaryPacket::to_string(const Vocabulary& vocab) const {
    return to_json(vocab).dump(-1, ' ', false, json::error_handler_t::replace);
}

std::optional<SummaryPacket> SummaryPacket::from_json(const json& j, const Vocabulary& vocab,
                                                      std::string* error) {
    if (error) error->clear();
    if (!want_object(j, error)) return std::nullopt;

    SummaryPacket p;
    if (!want_string(j, "node_id", p.node_id, error)) return std::nullopt;
    if (p.node_id.empty()) {
        set_err(error, "field 'node_id' is empty");
        return std::nullopt;
    }

    if (!want_nonneg_i64(j, "timestamp_ms",    p.timestamp_ms,    error)) return std::nullopt;
    if (!want_nonneg_i64(j, "window_start_ms", p.window_start_ms, error)) return std::nullopt;
    if (!want_nonneg_i64(j, "window_end_ms",   p.window_end_ms,   error)) return std::nullopt;
    if (p.window_end_ms < p.window_start_ms) {
        set_err(error, "aggregation window ends before it starts");
        return std::nullopt;
    }

    long long children = 0;
    if (!want_nonneg_i64(j, "child_count", children, error)) return std::nullopt;
    p.child_count = static_cast<int>(children);

    long long population = 0;
    if (!want_nonneg_i64(j, "population", population, error)) return std::nullopt;
    p.population = static_cast<int>(population);

    if (p.population < p.child_count || p.population > p.child_count + 1) {
        set_err(error, "field 'population' (" + std::to_string(p.population) +
                       ") must be 'child_count' (" + std::to_string(p.child_count) +
                       ") plus zero or one for the node's own reading");
        return std::nullopt;
    }

    p.resize(vocab.size());
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        const auto& m = vocab.metrics()[i];

        if (!want_unit(j, vocab.max_field(i).c_str(), p.maxima[i], error)) return std::nullopt;
        if (!want_unit(j, vocab.min_field(i).c_str(), p.minima[i], error)) return std::nullopt;
        if (p.minima[i] > p.maxima[i]) {
            set_err(error, "inconsistent stats: " + quoted(vocab.min_field(i).c_str()) + " > " +
                           quoted(vocab.max_field(i).c_str()));
            return std::nullopt;
        }

        if (!want_unit(j, vocab.value_field(i).c_str(), p.values[i], error)) {
            return std::nullopt;
        }
        constexpr double kEps = 1e-9;
        if (p.values[i] < p.minima[i] - kEps || p.values[i] > p.maxima[i] + kEps) {
            set_err(error, "inconsistent stats: " + quoted(vocab.value_field(i).c_str()) +
                           " outside [" + quoted(vocab.min_field(i).c_str()) + ", " +
                           quoted(vocab.max_field(i).c_str()) + "]");
            return std::nullopt;
        }

        if (m.variance) {
            if (!want_unit(j, vocab.var_field(i).c_str(), p.variances[i], error)) {
                return std::nullopt;
            }
        }
    }

    if (!want_double(j, "anomaly_score", p.anomaly_score, error)) return std::nullopt;
    if (p.anomaly_score < -1.0 || p.anomaly_score > 1.0) {
        set_err(error, "field 'anomaly_score' out of range [-1, 1]: " +
                       std::to_string(p.anomaly_score));
        return std::nullopt;
    }

    if (!want_string(j, "classification", p.classification, error)) return std::nullopt;
    if (!tbon::classification::is_valid(p.classification)) {
        set_err(error, "field 'classification' is not one of NORMAL/WARNING/ALERT: '" +
                       p.classification + "'");
        return std::nullopt;
    }

    if (!want_string(j, "aggregation", p.aggregation, error)) return std::nullopt;
    if (!tbon::aggregation::is_valid(p.aggregation)) {
        set_err(error, "field 'aggregation' is not one of window/report: '" +
                       p.aggregation + "'");
        return std::nullopt;
    }
    return p;
}

std::optional<SummaryPacket> SummaryPacket::from_string(std::string_view text,
                                                        const Vocabulary& vocab,
                                                        std::string* error) {
    if (error) error->clear();
    json j;
    if (!parse_text(text, j, error)) return std::nullopt;
    return from_json(j, vocab, error);
}


// ModelPacket 

void ModelPacket::seal() {
    crc = codec::crc32(onnx_bytes);
}

bool ModelPacket::verify() const {
    return crc == codec::crc32(onnx_bytes);
}

json ModelPacket::to_json() const {
    return json{
        {"version",    version},
        {"size_bytes", static_cast<long long>(onnx_bytes.size())},
        {"crc32",      to_hex8(crc)},
        {"onnx_b64",   codec::base64_encode(onnx_bytes)},
    };
}

std::string ModelPacket::to_string() const {
    return dump_compact(to_json());
}

std::optional<ModelPacket> ModelPacket::from_json(const json& j, std::string* error) {
    if (error) error->clear();
    if (!want_object(j, error)) return std::nullopt;

    ModelPacket p;
    if (!want_string(j, "version", p.version, error)) return std::nullopt;
    if (p.version.empty()) {
        set_err(error, "field 'version' is empty");
        return std::nullopt;
    }

    long long size_bytes = 0;
    if (!want_nonneg_i64(j, "size_bytes", size_bytes, error)) return std::nullopt;

    std::string crc_hex;
    if (!want_string(j, "crc32", crc_hex, error)) return std::nullopt;
    if (!from_hex8(crc_hex, p.crc)) {
        set_err(error, "field 'crc32' is not 8 hex digits: '" + crc_hex + "'");
        return std::nullopt;
    }

    std::string b64;
    if (!want_string(j, "onnx_b64", b64, error)) return std::nullopt;
    if (!codec::base64_decode(b64, p.onnx_bytes)) {
        set_err(error, "field 'onnx_b64' is not valid base64");
        return std::nullopt;
    }
    if (p.onnx_bytes.empty()) {
        set_err(error, "model payload is empty");
        return std::nullopt;
    }


    if (static_cast<long long>(p.onnx_bytes.size()) != size_bytes) {
        set_err(error, "model payload is " + std::to_string(p.onnx_bytes.size()) +
                       " bytes but 'size_bytes' says " + std::to_string(size_bytes));
        return std::nullopt;
    }
    if (!p.verify()) {
        set_err(error, "model payload fails its CRC-32 check (expected " + to_hex8(p.crc) +
                       ", got " + to_hex8(codec::crc32(p.onnx_bytes)) + ")");
        return std::nullopt;
    }
    return p;
}

std::optional<ModelPacket> ModelPacket::from_string(std::string_view text, std::string* error) {
    if (error) error->clear();
    json j;
    if (!parse_text(text, j, error)) return std::nullopt;
    return from_json(j, error);
}

} // namespace tbon
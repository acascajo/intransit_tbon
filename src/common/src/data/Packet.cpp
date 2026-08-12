#include "tbon/data/Packet.hpp"

#include <array>
#include <cmath>
#include <utility>

namespace tbon {
namespace {

using nlohmann::json;

// ── Error plumbing ────────────────────────────────────────────────────────────
// Mirrors ProcMetricsSource: failures are values, never exceptions, and every
// rejection carries a reason the caller can log before discarding the packet.

bool set_err(std::string* error, std::string msg) {
    if (error) *error = std::move(msg);
    return false;
}

std::string quoted(const char* key) {
    return "'" + std::string(key) + "'";
}

// ── Field accessors ───────────────────────────────────────────────────────────
// json::at() throws on a missing key and get<T>() throws on a type mismatch, so
// every field goes through find() plus an explicit type test instead.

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
    // JSON has no NaN/Infinity literals, but a programmatically built value can
    // still carry them and would silently serialise as null.
    if (!std::isfinite(d)) return set_err(error, "field " + quoted(key) + " is not finite");
    out = d;
    return true;
}

// Metric fields are normalised upstream; anything outside [0, 1] is corruption.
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

// mean/max/min of one metric, including the invariants that tie them together.
bool want_stats(const json& j,
                const char* k_mean, const char* k_max, const char* k_min,
                double& mean, double& mx, double& mn,
                std::string* error) {
    if (!want_unit(j, k_mean, mean, error)) return false;
    if (!want_unit(j, k_max,  mx,   error)) return false;
    if (!want_unit(j, k_min,  mn,   error)) return false;

    if (mn > mx) {
        return set_err(error, "inconsistent stats: " + quoted(k_min) + " > " + quoted(k_max));
    }
    constexpr double kEps = 1e-9;   // absorbs round-trip representation error
    if (mean < mn - kEps || mean > mx + kEps) {
        return set_err(error, "inconsistent stats: " + quoted(k_mean) + " outside [" +
                              quoted(k_min) + ", " + quoted(k_max) + "]");
    }
    return true;
}

bool want_object(const json& j, std::string* error) {
    if (!j.is_object()) return set_err(error, "payload is not a JSON object");
    return true;
}

// Parses text without throwing: in non-throwing mode json::parse marks the
// result as discarded instead of raising.
bool parse_text(std::string_view text, json& out, std::string* error) {
    out = json::parse(text.begin(), text.end(), nullptr, /*allow_exceptions=*/false);
    if (out.is_discarded()) return set_err(error, "malformed JSON");
    return true;
}

// dump() throws on invalid UTF-8 inside a string; `replace` keeps serialisation
// total, so a bad node_id can never take a node down mid-send.
std::string dump_compact(const json& j) {
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

// ── Hex helpers for the checksum field ────────────────────────────────────────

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

// ── base64 tables ─────────────────────────────────────────────────────────────

constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

int b64_value(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

constexpr int kPad = -2;   // marks an '=' slot inside a quantum

} // namespace

// ── classification ────────────────────────────────────────────────────────────

bool classification::is_valid(std::string_view label) {
    return label == kNormal || label == kWarning || label == kAlert;
}

// ── codec ─────────────────────────────────────────────────────────────────────

std::string codec::base64_encode(const uint8_t* data, std::size_t len) {
    std::string out;
    out.resize((len + 2) / 3 * 4);   // exact size: no reallocation while encoding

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
                // Padding is only legal in the final quantum, positions 2 and 3.
                if (!last || k < 2) return false;
                v[k] = kPad;
            } else {
                v[k] = b64_value(c);
                if (v[k] < 0) return false;
            }
        }
        if (v[2] == kPad && v[3] != kPad) return false;   // "AB=C" is not valid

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
    // Built once on first use; static local initialisation is thread-safe.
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

// ── LeafPacket ────────────────────────────────────────────────────────────────

json LeafPacket::to_json() const {
    return json{
        {"node_id",      node_id},
        {"timestamp_ms", timestamp_ms},
        {"cpu",          cpu},
        {"mem",          mem},
        {"net_rx",       net_rx},
        {"net_tx",       net_tx},
    };
}

std::string LeafPacket::to_string() const {
    return dump_compact(to_json());
}

std::optional<LeafPacket> LeafPacket::from_json(const json& j, std::string* error) {
    if (error) error->clear();
    if (!want_object(j, error)) return std::nullopt;

    LeafPacket p;
    if (!want_string(j, "node_id", p.node_id, error)) return std::nullopt;
    if (p.node_id.empty()) {
        set_err(error, "field 'node_id' is empty");
        return std::nullopt;
    }
    if (!want_nonneg_i64(j, "timestamp_ms", p.timestamp_ms, error)) return std::nullopt;
    if (!want_unit(j, "cpu",    p.cpu,    error)) return std::nullopt;
    if (!want_unit(j, "mem",    p.mem,    error)) return std::nullopt;
    if (!want_unit(j, "net_rx", p.net_rx, error)) return std::nullopt;
    if (!want_unit(j, "net_tx", p.net_tx, error)) return std::nullopt;
    return p;
}

std::optional<LeafPacket> LeafPacket::from_string(std::string_view text, std::string* error) {
    if (error) error->clear();
    json j;
    if (!parse_text(text, j, error)) return std::nullopt;
    return from_json(j, error);
}

// ── SummaryPacket ─────────────────────────────────────────────────────────────

json SummaryPacket::to_json() const {
    return json{
        {"node_id",         node_id},
        {"timestamp_ms",    timestamp_ms},
        {"window_start_ms", window_start_ms},
        {"window_end_ms",   window_end_ms},
        {"child_count",     child_count},
        {"cpu_mean",        cpu_mean},
        {"cpu_max",         cpu_max},
        {"cpu_min",         cpu_min},
        {"mem_mean",        mem_mean},
        {"mem_max",         mem_max},
        {"mem_min",         mem_min},
        {"net_rx_mean",     net_rx_mean},
        {"net_rx_max",      net_rx_max},
        {"net_rx_min",      net_rx_min},
        {"net_tx_mean",     net_tx_mean},
        {"net_tx_max",      net_tx_max},
        {"net_tx_min",      net_tx_min},
        {"anomaly_score",   anomaly_score},
        {"classification",  classification},
    };
}

std::string SummaryPacket::to_string() const {
    return dump_compact(to_json());
}

std::optional<SummaryPacket> SummaryPacket::from_json(const json& j, std::string* error) {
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

    if (!want_stats(j, "cpu_mean", "cpu_max", "cpu_min",
                    p.cpu_mean, p.cpu_max, p.cpu_min, error)) return std::nullopt;
    if (!want_stats(j, "mem_mean", "mem_max", "mem_min",
                    p.mem_mean, p.mem_max, p.mem_min, error)) return std::nullopt;
    if (!want_stats(j, "net_rx_mean", "net_rx_max", "net_rx_min",
                    p.net_rx_mean, p.net_rx_max, p.net_rx_min, error)) return std::nullopt;
    if (!want_stats(j, "net_tx_mean", "net_tx_max", "net_tx_min",
                    p.net_tx_mean, p.net_tx_max, p.net_tx_min, error)) return std::nullopt;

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
    return p;
}

std::optional<SummaryPacket> SummaryPacket::from_string(std::string_view text,
                                                        std::string* error) {
    if (error) error->clear();
    json j;
    if (!parse_text(text, j, error)) return std::nullopt;
    return from_json(j, error);
}

// ── ModelPacket ───────────────────────────────────────────────────────────────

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

    // Both checks exist on purpose: the length catches a truncated transfer
    // cheaply, the CRC catches silent corruption of the bytes themselves.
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
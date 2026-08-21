#include "tbon/util/Config.hpp"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <utility>

namespace tbon {
namespace {

using nlohmann::json;


constexpr const char* kNodeId            = "node_id";
constexpr const char* kParentHost        = "parent_host";
constexpr const char* kParentPort        = "parent_port";
constexpr const char* kListenPort        = "listen_port";
constexpr const char* kNetIface          = "net_iface";
constexpr const char* kNetMaxBps         = "net_max_bps";
constexpr const char* kSampleIntervalMs  = "sample_interval_ms";
constexpr const char* kExpectedChildren  = "expected_children";
constexpr const char* kWindowTimeoutMs   = "window_timeout_ms";
constexpr const char* kReportIntervalS   = "report_interval_s";
constexpr const char* kThetaWarning      = "theta_warning";
constexpr const char* kThetaAlert        = "theta_alert";
constexpr const char* kMaxMessageBytes   = "max_message_bytes";
constexpr const char* kBackoffInitialMs  = "reconnect_backoff_initial_ms";
constexpr const char* kBackoffMaxMs      = "reconnect_backoff_max_ms";
constexpr const char* kMaxSendAttempts   = "max_send_attempts";
constexpr const char* kMaxQueuedMessages = "max_queued_messages";
constexpr const char* kChildTimeoutMs    = "child_timeout_ms";
constexpr const char* kMaxQueuedPerChild = "max_queued_per_child";
constexpr const char* kModelPath         = "model_path";
constexpr const char* kAlertLogPath      = "alert_log_path";
constexpr const char* kAlertLogWarnBytes = "alert_log_warn_bytes";
constexpr const char* kLogLevel          = "log_level";
constexpr const char* kLogFile           = "log_file";
constexpr const char* kLogMaxBytes       = "log_max_bytes";
constexpr const char* kLogMaxFiles       = "log_max_files";
constexpr const char* kLogConsole        = "log_console";

constexpr std::size_t kMaxNodeIdLen      = 64;
constexpr long long   kMaxNetMaxBps      = 1000000LL * 1000000;  // 1 Tbit/s
constexpr long long   kMaxIntervalMs     = 3600LL * 1000;      
constexpr long long   kMaxReportS        = 24LL * 3600;        
constexpr long long   kMinMaxMessageBytes = 1024;             
constexpr long long   kMaxMaxMessageBytes = 1LL << 30;         
constexpr long long   kMinLogMaxBytes    = 1024;
constexpr long long   kMaxLogMaxBytes    = 1LL << 30;
constexpr long long   kMaxLogMaxFiles    = 100;
constexpr long long   kMinAlertWarnBytes = 1LL << 20;   // 1 MiB
constexpr long long   kMaxAlertWarnBytes = 1LL << 42;   // 4 TiB

bool set_err(std::string* error, std::string msg) {
    if (error) *error = std::move(msg);
    return false;
}

std::string quoted(const char* key) {
    return "'" + std::string(key) + "'";
}


const json* find(const json& j, const char* key) {
    const auto it = j.find(key);
    return it == j.end() ? nullptr : &*it;
}


bool as_string(const json& v, const char* key, std::string& out, std::string* error) {
    if (!v.is_string()) return set_err(error, "field " + quoted(key) + " is not a string");
    out = v.get<std::string>();
    return true;
}

bool as_bool(const json& v, const char* key, bool& out, std::string* error) {
    if (!v.is_boolean()) return set_err(error, "field " + quoted(key) + " is not a boolean");
    out = v.get<bool>();
    return true;
}

bool as_double(const json& v, const char* key, double& out, std::string* error) {
    if (!v.is_number()) return set_err(error, "field " + quoted(key) + " is not a number");
    const double d = v.get<double>();
    if (!std::isfinite(d)) return set_err(error, "field " + quoted(key) + " is not finite");
    out = d;
    return true;
}


bool as_i64_in(const json& v, const char* key, long long lo, long long hi,
               long long& out, std::string* error) {
    if (!v.is_number_integer()) {
        return set_err(error, "field " + quoted(key) + " is not an integer");
    }
    if (!v.is_number_unsigned() && v.get<long long>() < 0 && lo >= 0) {
        return set_err(error, "field " + quoted(key) + " is negative: " +
                              std::to_string(v.get<long long>()));
    }
    if (v.is_number_unsigned() &&
        v.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<long long>::max())) {
        return set_err(error, "field " + quoted(key) + " is out of range [" +
                              std::to_string(lo) + ", " + std::to_string(hi) + "]");
    }
    const long long n = v.get<long long>();
    if (n < lo || n > hi) {
        return set_err(error, "field " + quoted(key) + " is out of range [" +
                              std::to_string(lo) + ", " + std::to_string(hi) + "]: " +
                              std::to_string(n));
    }
    out = n;
    return true;
}


bool opt_string(const json& j, const char* key, std::string& out, std::string* error) {
    const json* v = find(j, key);
    return v ? as_string(*v, key, out, error) : true;
}

bool req_string(const json& j, const char* key, std::string& out, std::string* error) {
    const json* v = find(j, key);
    if (!v) {
        return set_err(error, "missing required field " + quoted(key) +
                              " (it has no sensible default)");
    }
    return as_string(*v, key, out, error);
}

bool opt_bool(const json& j, const char* key, bool& out, std::string* error) {
    const json* v = find(j, key);
    return v ? as_bool(*v, key, out, error) : true;
}

bool opt_double(const json& j, const char* key, double& out, std::string* error) {
    const json* v = find(j, key);
    return v ? as_double(*v, key, out, error) : true;
}

bool opt_port(const json& j, const char* key, uint16_t& out, std::string* error) {
    const json* v = find(j, key);
    if (!v) return true;
    long long n = 0;
    if (!as_i64_in(*v, key, 1, 65535, n, error)) return false;
    out = static_cast<uint16_t>(n);
    return true;
}

bool req_port(const json& j, const char* key, uint16_t& out, std::string* error) {
    if (!find(j, key)) {
        return set_err(error, "missing required field " + quoted(key) +
                              " (it has no sensible default)");
    }
    return opt_port(j, key, out, error);
}

bool opt_int(const json& j, const char* key, long long lo, long long hi,
             int& out, std::string* error) {
    const json* v = find(j, key);
    if (!v) return true;
    long long n = 0;
    if (!as_i64_in(*v, key, lo, hi, n, error)) return false;
    out = static_cast<int>(n);
    return true;
}

bool req_int(const json& j, const char* key, long long lo, long long hi,
             int& out, std::string* error) {
    if (!find(j, key)) {
        return set_err(error, "missing required field " + quoted(key) +
                              " (it has no sensible default)");
    }
    return opt_int(j, key, lo, hi, out, error);
}

bool opt_i64(const json& j, const char* key, long long lo, long long hi,
             long long& out, std::string* error) {
    const json* v = find(j, key);
    if (!v) return true;
    return as_i64_in(*v, key, lo, hi, out, error);
}

bool req_i64(const json& j, const char* key, long long lo, long long hi,
             long long& out, std::string* error) {
    if (!find(j, key)) {
        return set_err(error, "missing required field " + quoted(key) +
                              " (it has no sensible default)");
    }
    return opt_i64(j, key, lo, hi, out, error);
}

bool opt_u32(const json& j, const char* key, long long lo, long long hi,
             uint32_t& out, std::string* error) {
    const json* v = find(j, key);
    if (!v) return true;
    long long n = 0;
    if (!as_i64_in(*v, key, lo, hi, n, error)) return false;
    out = static_cast<uint32_t>(n);
    return true;
}

bool opt_size(const json& j, const char* key, long long lo, long long hi,
              std::size_t& out, std::string* error) {
    const json* v = find(j, key);
    if (!v) return true;
    long long n = 0;
    if (!as_i64_in(*v, key, lo, hi, n, error)) return false;
    out = static_cast<std::size_t>(n);
    return true;
}

template <typename Duration>
bool opt_duration(const json& j, const char* key, long long lo, long long hi,
                  Duration& out, std::string* error) {
    const json* v = find(j, key);
    if (!v) return true;
    long long n = 0;
    if (!as_i64_in(*v, key, lo, hi, n, error)) return false;
    out = Duration{n};
    return true;
}

bool opt_log_level(const json& j, const char* key, LogLevel& out, std::string* error) {
    const json* v = find(j, key);
    if (!v) return true;
    std::string text;
    if (!as_string(*v, key, text, error)) return false;
    const auto lvl = log_level_from_string(text);
    if (!lvl) {
        return set_err(error, "field " + quoted(key) + " is not a log level: '" + text +
                              "' (expected DEBUG, INFO, WARN, ERROR or OFF)");
    }
    out = *lvl;
    return true;
}


bool reject_field(const json& j, const char* key, const char* why, std::string* error) {
    if (!find(j, key)) return true;
    return set_err(error, "field " + quoted(key) + " does not belong in a " +
                          std::string(why) + " configuration");
}



bool validate(const Config& c, NodeRole role, std::string* error) {
    if (c.node_id.empty()) {
        return set_err(error, "field " + quoted(kNodeId) + " is empty");
    }
    if (c.node_id.size() > kMaxNodeIdLen) {
        return set_err(error, "field " + quoted(kNodeId) + " is longer than " +
                              std::to_string(kMaxNodeIdLen) + " characters");
    }
    for (const char ch : c.node_id) {
        const auto u = static_cast<unsigned char>(ch);
        if (u <= 0x20 || u >= 0x7F) {
            return set_err(error, "field " + quoted(kNodeId) +
                                  " contains a space or a non-printable character");
        }
    }

    if (role != NodeRole::Root && c.parent_host.empty()) {
        return set_err(error, "field " + quoted(kParentHost) + " is empty");
    }

    if (c.sample_interval.count() < 1 || c.sample_interval.count() > kMaxIntervalMs) {
        return set_err(error, "field " + quoted(kSampleIntervalMs) + " must be in [1, " +
                              std::to_string(kMaxIntervalMs) + "] ms: " +
                              std::to_string(c.sample_interval.count()));
    }
    if (c.window_timeout.count() < 1 || c.window_timeout.count() > kMaxIntervalMs) {
        return set_err(error, "field " + quoted(kWindowTimeoutMs) + " must be in [1, " +
                              std::to_string(kMaxIntervalMs) + "] ms: " +
                              std::to_string(c.window_timeout.count()));
    }
    if (c.report_interval.count() < 1 || c.report_interval.count() > kMaxReportS) {
        return set_err(error, "field " + quoted(kReportIntervalS) + " must be in [1, " +
                              std::to_string(kMaxReportS) + "] s: " +
                              std::to_string(c.report_interval.count()));
    }
    if (std::chrono::duration_cast<std::chrono::milliseconds>(c.report_interval) <
        c.window_timeout) {
        return set_err(error, "field " + quoted(kReportIntervalS) + " (" +
                              std::to_string(c.report_interval.count()) +
                              " s) is shorter than " + quoted(kWindowTimeoutMs) + " (" +
                              std::to_string(c.window_timeout.count()) +
                              " ms): the node would report windows it has not closed yet");
    }

    if (c.expected_children < 0) {
        return set_err(error, "field " + quoted(kExpectedChildren) + " is negative: " +
                              std::to_string(c.expected_children));
    }
    if (role == NodeRole::Intermediate && c.expected_children < 1) {
        return set_err(error, "field " + quoted(kExpectedChildren) +
                              " must be at least 1 for an intermediate node");
    }

    if (c.theta_warning <= 0.0 || c.theta_warning >= 1.0) {
        return set_err(error, "field " + quoted(kThetaWarning) + " must be in (0, 1): " +
                              std::to_string(c.theta_warning));
    }
    if (c.theta_alert <= 0.0 || c.theta_alert >= 1.0) {
        return set_err(error, "field " + quoted(kThetaAlert) + " must be in (0, 1): " +
                              std::to_string(c.theta_alert));
    }
    if (c.theta_warning >= c.theta_alert) {
        return set_err(error, "field " + quoted(kThetaWarning) + " (" +
                              std::to_string(c.theta_warning) + ") must be below " +
                              quoted(kThetaAlert) + " (" + std::to_string(c.theta_alert) + ")");
    }

    if (c.reconnect_backoff_initial.count() < 1) {
        return set_err(error, "field " + quoted(kBackoffInitialMs) + " must be at least 1 ms");
    }
    if (c.reconnect_backoff_max < c.reconnect_backoff_initial) {
        return set_err(error, "field " + quoted(kBackoffMaxMs) + " (" +
                              std::to_string(c.reconnect_backoff_max.count()) +
                              " ms) is below " + quoted(kBackoffInitialMs) + " (" +
                              std::to_string(c.reconnect_backoff_initial.count()) + " ms)");
    }
    if (c.child_timeout.count() < 1) {
        return set_err(error, "field " + quoted(kChildTimeoutMs) + " must be at least 1 ms");
    }

    if (c.max_send_attempts < 1) {
        return set_err(error, "field " + quoted(kMaxSendAttempts) +
                              " must be at least 1: nothing would ever be sent");
    }
    if (c.max_queued_messages == 0) {
        return set_err(error, "field " + quoted(kMaxQueuedMessages) +
                              " must be at least 1: every message would be dropped");
    }
    if (c.max_queued_per_child == 0) {
        return set_err(error, "field " + quoted(kMaxQueuedPerChild) +
                              " must be at least 1: every message would be dropped");
    }

    if (role != NodeRole::Leaf && c.model_path.empty()) {
        return set_err(error, "field " + quoted(kModelPath) + " is empty");
    }
    if (role == NodeRole::Root && c.alert_log_path.empty()) {
        return set_err(error, "field " + quoted(kAlertLogPath) + " is empty");
    }

    if (c.alert_log_warn_bytes > 0 &&
        static_cast<long long>(c.alert_log_warn_bytes) < kMinAlertWarnBytes) {
        return set_err(error, "field " + quoted(kAlertLogWarnBytes) +
                              " must be 0 (never warn) or at least " +
                              std::to_string(kMinAlertWarnBytes) + " bytes");
    }

    if (!c.log_file.empty() && c.log_max_bytes > 0 &&
        static_cast<long long>(c.log_max_bytes) < kMinLogMaxBytes) {
        return set_err(error, "field " + quoted(kLogMaxBytes) + " must be 0 (never rotate) " +
                              "or at least " + std::to_string(kMinLogMaxBytes) + " bytes");
    }

    return true;
}

} // namespace


const char* to_string(NodeRole role) {
    switch (role) {
        case NodeRole::Leaf:         return "leaf";
        case NodeRole::Intermediate: return "intermediate";
        case NodeRole::Root:         return "root";
    }
    return "leaf"; 
}


std::optional<Config> Config::from_json(const json& j, NodeRole role, std::string* error) {
    if (!j.is_object()) {
        set_err(error, "configuration is not a JSON object");
        return std::nullopt;
    }

    Config c;


    if (!req_string(j, kNodeId, c.node_id, error)) return std::nullopt;

    if (role == NodeRole::Root) {
        if (!reject_field(j, kParentHost, "root", error)) return std::nullopt;
        if (!reject_field(j, kParentPort, "root", error)) return std::nullopt;
    } else {
        if (!req_string(j, kParentHost, c.parent_host, error)) return std::nullopt;
        if (!req_port  (j, kParentPort, c.parent_port, error)) return std::nullopt;
    }

    if (role == NodeRole::Leaf) {
        if (!reject_field(j, kListenPort,       "leaf", error)) return std::nullopt;
        if (!reject_field(j, kExpectedChildren, "leaf", error)) return std::nullopt;
    } else {
        if (!opt_port(j, kListenPort, c.listen_port, error)) return std::nullopt;
        if (role == NodeRole::Intermediate) {
            if (!req_int(j, kExpectedChildren, 0, 4096, c.expected_children, error)) {
                return std::nullopt;
            }
        } else if (!opt_int(j, kExpectedChildren, 0, 4096, c.expected_children, error)) {
            return std::nullopt;
        }
    }


    if (role == NodeRole::Leaf) {
        if (!req_i64(j, kNetMaxBps, 1, kMaxNetMaxBps, c.net_max_bps, error)) {
            return std::nullopt;
        }
    } else if (!opt_i64(j, kNetMaxBps, 1, kMaxNetMaxBps, c.net_max_bps, error)) {
        return std::nullopt;
    }

    if (!opt_string  (j, kNetIface,         c.net_iface,        error) ||
        !opt_duration(j, kSampleIntervalMs, 0, kMaxIntervalMs,
                      c.sample_interval, error) ||
        !opt_duration(j, kWindowTimeoutMs,  0, kMaxIntervalMs,
                      c.window_timeout,  error) ||
        !opt_duration(j, kReportIntervalS,  0, kMaxReportS,
                      c.report_interval, error)) {
        return std::nullopt;
    }

    if (!opt_double(j, kThetaWarning, c.theta_warning, error) ||
        !opt_double(j, kThetaAlert,   c.theta_alert,   error)) {
        return std::nullopt;
    }

    if (!opt_u32     (j, kMaxMessageBytes, kMinMaxMessageBytes, kMaxMaxMessageBytes,
                      c.max_message_bytes, error) ||
        !opt_duration(j, kBackoffInitialMs, 0, kMaxIntervalMs,
                      c.reconnect_backoff_initial, error) ||
        !opt_duration(j, kBackoffMaxMs,     0, kMaxIntervalMs,
                      c.reconnect_backoff_max,     error) ||
        !opt_duration(j, kChildTimeoutMs,   0, kMaxIntervalMs,
                      c.child_timeout,      error) ||
        !opt_int     (j, kMaxSendAttempts,   0, 1000,   c.max_send_attempts,   error) ||
        !opt_size    (j, kMaxQueuedMessages, 0, 1000000, c.max_queued_messages, error) ||
        !opt_size    (j, kMaxQueuedPerChild, 0, 1000000, c.max_queued_per_child, error)) {
        return std::nullopt;
    }

    if (!opt_string   (j, kModelPath,    c.model_path,     error) ||
        !opt_string   (j, kAlertLogPath, c.alert_log_path, error) ||
        !opt_size     (j, kAlertLogWarnBytes, 0, kMaxAlertWarnBytes,
                       c.alert_log_warn_bytes, error) ||
        !opt_log_level(j, kLogLevel,     c.log_level,      error) ||
        !opt_string   (j, kLogFile,      c.log_file,       error) ||
        !opt_size     (j, kLogMaxBytes,  0, kMaxLogMaxBytes,     c.log_max_bytes, error) ||
        !opt_int      (j, kLogMaxFiles,  1, kMaxLogMaxFiles,     c.log_max_files, error) ||
        !opt_bool     (j, kLogConsole,   c.log_console,    error)) {
        return std::nullopt;
    }

    if (!validate(c, role, error)) return std::nullopt;
    return c;
}


std::optional<Config> Config::from_file(const std::string& path, NodeRole role,
                                        std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        set_err(error, "cannot open '" + path + "': " + std::strerror(errno));
        return std::nullopt;
    }

    const std::string text{std::istreambuf_iterator<char>(in),
                           std::istreambuf_iterator<char>()};
    if (in.bad()) {
        set_err(error, "cannot read '" + path + "' (is it a directory?)");
        return std::nullopt;
    }


    json j = json::parse(text, nullptr, /*allow_exceptions=*/false, /*ignore_comments=*/true);
    if (j.is_discarded()) {
        set_err(error, "malformed JSON in '" + path + "'");
        return std::nullopt;
    }

    std::string reason;
    auto cfg = from_json(j, role, &reason);
    if (!cfg) {
        set_err(error, path + ": " + reason);
        return std::nullopt;
    }
    return cfg;
}


bool configure_logging(const Config& cfg, std::string* error) {
    Logger::set_level(cfg.log_level);
    Logger::set_node_id(cfg.node_id);
    Logger::set_console(cfg.log_console);

    if (cfg.log_file.empty()) {
        Logger::close_file();
        return true;
    }
    return Logger::set_file(cfg.log_file, cfg.log_max_bytes, cfg.log_max_files, error);
}

} // namespace tbon

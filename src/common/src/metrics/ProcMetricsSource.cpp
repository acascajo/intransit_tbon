#include "tbon/metrics/ProcMetricsSource.hpp"
#include <tbon/util/Logger.hpp>
#include <fstream>
#include <limits>

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <charconv>
#include <chrono>
#include <system_error>
#include <utility>

namespace tbon {
namespace {

constexpr std::size_t kChunk = 4096;


constexpr int kCpuFields    = 8;
constexpr int kCpuMinFields = 4;   

constexpr int kNetFields  = 9;
constexpr int kNetTxIndex = 8;

inline double clamp01(double v) {
    return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
}

inline bool skip_blanks(std::string_view sv, std::size_t& pos) {
    while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '\t')) ++pos;
    return pos < sv.size();
}


bool next_int(std::string_view sv, std::size_t& pos, long long& value) {
    if (!skip_blanks(sv, pos)) return false;
    const auto res = std::from_chars(sv.data() + pos, sv.data() + sv.size(), value);
    if (res.ec != std::errc() || value < 0) return false;
    pos = static_cast<std::size_t>(res.ptr - sv.data());
    return true;
}

bool next_line(std::string_view sv, std::size_t& pos, std::string_view& line) {
    if (pos >= sv.size()) return false;
    const std::size_t nl = sv.find('\n', pos);
    if (nl == std::string_view::npos) {
        line = sv.substr(pos);
        pos  = sv.size();
    } else {
        line = sv.substr(pos, nl - pos);
        pos  = nl + 1;
    }
    return true;
}

std::string_view trim(std::string_view sv) {
    std::size_t b = 0, e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t')) ++b;
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r')) --e;
    return sv.substr(b, e - b);
}

long long wall_clock_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

long long steady_clock_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

} // namespace


bool proc_parse::cpu_times(std::string_view proc_stat, CpuTimes& out) {
    std::size_t pos = 0;
    std::string_view line;
    if (!next_line(proc_stat, pos, line)) return false;

    if (line.size() < 3 || line.compare(0, 3, "cpu") != 0) return false;
    std::size_t p = 3;
    if (p < line.size() && line[p] != ' ' && line[p] != '\t') return false;

    long long fields[kCpuFields] = {0};
    int n = 0;
    long long v = 0;
    while (n < kCpuFields && next_int(line, p, v)) fields[n++] = v;
    if (n < kCpuMinFields) return false;

    long long total = 0;
    for (int i = 0; i < n; ++i) total += fields[i];
    if (total <= 0) return false;

    out.idle  = fields[3] + (n > 4 ? fields[4] : 0);   
    out.total = total;
    return true;
}

bool proc_parse::mem_usage(std::string_view proc_meminfo, double& fraction) {
    long long total = -1, available = -1, mem_free = -1, buffers = -1, cached = -1;

    std::size_t pos = 0;
    std::string_view line;
    while (next_line(proc_meminfo, pos, line)) {
        const std::size_t colon = line.find(':');
        if (colon == std::string_view::npos) continue;

        const std::string_view key = line.substr(0, colon);
        std::size_t p = colon + 1;
        long long v = 0;
        if (!next_int(line, p, v)) continue;

        if      (key == "MemTotal")     total     = v;
        else if (key == "MemAvailable") available = v;
        else if (key == "MemFree")      mem_free  = v;
        else if (key == "Buffers")      buffers   = v;
        else if (key == "Cached")       cached    = v;

        if (total >= 0 && available >= 0) break;
    }

    if (total <= 0) return false;

    if (available < 0) {
        if (mem_free < 0) return false;
        available = mem_free + (buffers > 0 ? buffers : 0) + (cached > 0 ? cached : 0);
    }
    if (available > total) available = total;

    fraction = static_cast<double>(total - available) / static_cast<double>(total);
    return true;
}

bool proc_parse::net_counters(std::string_view proc_net_dev,
                             std::string_view iface,
                             NetCounters& out) {
    const bool aggregate = iface.empty() || iface == "any" || iface == "*";

    NetCounters acc;
    bool found = false;

    std::size_t pos = 0;
    std::string_view line;
    while (next_line(proc_net_dev, pos, line)) {
        const std::size_t colon = line.find(':');
        if (colon == std::string_view::npos) continue;

        const std::string_view name = trim(line.substr(0, colon));
        if (name.empty()) continue;
        if (aggregate) {
            if (name == "lo") continue;   
        } else if (name != iface) {
            continue;
        }

        std::size_t p = colon + 1;
        long long fields[kNetFields] = {0};
        int n = 0;
        long long v = 0;
        while (n < kNetFields && next_int(line, p, v)) fields[n++] = v;
        if (n < kNetFields) continue;   

        acc.rx_bytes += fields[0];
        acc.tx_bytes += fields[kNetTxIndex];
        found = true;
        if (!aggregate) break;
    }

    if (!found) return false;
    out = acc;
    return true;
}

// ProcMetricsSource 

std::optional<long long> proc_parse::parse_link_speed_mbps(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return std::nullopt;
    const auto last = text.find_last_not_of(" \t\r\n");
    text = text.substr(first, last - first + 1);

    bool        negative = false;
    std::size_t i        = 0;
    if (text[0] == '-' || text[0] == '+') {
        negative = text[0] == '-';
        i = 1;
    }
    if (i >= text.size()) return std::nullopt;

    long long value = 0;
    for (; i < text.size(); ++i) {
        const char c = text[i];
        if (c < '0' || c > '9') return std::nullopt;
        const long long digit = c - '0';
        if (value > (std::numeric_limits<long long>::max() - digit) / 10) return std::nullopt;
        value = value * 10 + digit;
    }
    return negative ? -value : value;
}

std::optional<std::string> proc_parse::link_speed_advice(double ceiling_bytes_per_s,
                                                         long long link_speed_mbps) {
    constexpr long long kMaxPlausibleMbps = 10LL * 1000 * 1000;   // 10 Tbit/s
    if (link_speed_mbps <= 0 || link_speed_mbps > kMaxPlausibleMbps) return std::nullopt;
    if (!(ceiling_bytes_per_s > 0.0)) return std::nullopt;

    // The vocabulary declares the ceiling in the units the source produces, and
    // this source produces bytes per second; the link reports megabits.
    const double link_bytes = static_cast<double>(link_speed_mbps) * 1000000.0 / 8.0;
    const std::string tail  = " (" + std::to_string(static_cast<long long>(link_bytes)) +
                              " B/s); consider that ceiling for 'net_rx' and 'net_tx'";

    if (ceiling_bytes_per_s > link_bytes) {
        return "the declared ceiling (" +
               std::to_string(static_cast<long long>(ceiling_bytes_per_s)) +
               " B/s) is above the link speed the interface reports" + tail;
    }
    if (ceiling_bytes_per_s < link_bytes / 4.0) {
        return "the declared ceiling (" +
               std::to_string(static_cast<long long>(ceiling_bytes_per_s)) +
               " B/s) is far below the link speed the interface reports" + tail;
    }
    return std::nullopt;
}

ProcMetricsSource::ProcMetricsSource(const Vocabulary& vocab, std::string net_iface,
                                     std::string proc_root, std::string sys_root)
    : iface_(std::move(net_iface)), clock_(&steady_clock_ms) {
    metrics_ = vocab.size();

    const auto cpu = vocab.index_of("cpu");
    const auto mem = vocab.index_of("mem");
    const auto rx  = vocab.index_of("net_rx");
    const auto tx  = vocab.index_of("net_tx");
    usable_ = cpu && mem && rx && tx;
    if (usable_) {
        i_cpu_ = *cpu;
        i_mem_ = *mem;
        i_rx_  = *rx;
        i_tx_  = *tx;
    } else {
        last_error_ = "vocabulary '" + vocab.name() + "' does not declare the four metrics "
                      "this source produces (cpu, mem, net_rx, net_tx)";
    }

    while (proc_root.size() > 1 && proc_root.back() == '/') proc_root.pop_back();

    stat_path_    = proc_root + "/stat";
    meminfo_path_ = proc_root + "/meminfo";
    netdev_path_  = proc_root + "/net/dev";
    buf_.reserve(kChunk);

    if (usable_) advise_on_link_speed(vocab, sys_root);
}


void ProcMetricsSource::advise_on_link_speed(const Vocabulary& vocab,
                                             const std::string& sys_root) {
    if (iface_.empty()) {
        TBON_LOG_DEBUG("no single interface configured: skipping the link speed check");
        return;
    }

    const std::string path = sys_root + "/class/net/" + iface_ + "/speed";
    std::ifstream     in(path, std::ios::binary);
    if (!in) {
        TBON_LOG_DEBUG("no link speed at " << path
                       << ": normal on virtual, container and WiFi interfaces");
        return;
    }
    const std::string text{std::istreambuf_iterator<char>(in),
                           std::istreambuf_iterator<char>()};

    const auto mbps = proc_parse::parse_link_speed_mbps(text);
    if (!mbps) {
        TBON_LOG_DEBUG("unreadable link speed at " << path);
        return;
    }

    const auto advice = proc_parse::link_speed_advice(vocab.metrics()[i_rx_].ceiling, *mbps);
    if (advice) TBON_LOG_WARN(iface_ << ": " << *advice);
}

void ProcMetricsSource::set_clock(ClockFn clock) {
    clock_ = clock ? std::move(clock) : ClockFn(&steady_clock_ms);
}

void ProcMetricsSource::reset() noexcept {
    prev_idle_ = prev_total_ = 0;
    prev_rx_bytes_ = prev_tx_bytes_ = prev_ts_ms_ = 0;
    have_prev_cpu_ = have_prev_net_ = false;
}

bool ProcMetricsSource::fail(std::string msg) {
   
    if (last_error_.empty() || error_is_priming_) {
        last_error_       = std::move(msg);
        error_is_priming_ = false;
    }
    return false;
}

bool ProcMetricsSource::note_priming(std::string msg) {
    if (last_error_.empty()) {
        last_error_       = std::move(msg);
        error_is_priming_ = true;
    }
    return false;
}

bool ProcMetricsSource::slurp(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return fail("cannot open " + path + ": " +
                    std::generic_category().message(errno));
    }

    buf_.clear();
    char chunk[kChunk];
    int  err = 0;
    for (;;) {
        const ssize_t n = ::read(fd, chunk, sizeof chunk);
        if (n > 0) {
            buf_.append(chunk, static_cast<std::size_t>(n));
            continue;
        }
        if (n == 0) break;             
        if (errno == EINTR) continue;
        err = errno;
        break;
    }
    ::close(fd);

    if (err != 0) {
        return fail("cannot read " + path + ": " + std::generic_category().message(err));
    }
    if (buf_.empty()) return fail(path + " is empty");
    return true;
}

bool ProcMetricsSource::read_cpu(double& cpu_fraction) {
    if (!slurp(stat_path_)) return false;

    CpuTimes cur;
    if (!proc_parse::cpu_times(buf_, cur)) {
        return fail("malformed aggregate cpu line in " + stat_path_);
    }

    const long long d_total = cur.total - prev_total_;
    const long long d_idle  = cur.idle  - prev_idle_;

    const bool had_prev = have_prev_cpu_;
    prev_total_    = cur.total;
    prev_idle_     = cur.idle;
    have_prev_cpu_ = true;

    if (!had_prev) return note_priming("first reading: no previous CPU sample to diff against");
    if (d_total <= 0) {
        return fail("CPU counters did not advance between samples (interval too "
                    "short or counter reset)");
    }

    cpu_fraction = clamp01(static_cast<double>(d_total - d_idle) /
                           static_cast<double>(d_total));
    return true;
}

bool ProcMetricsSource::read_mem(double& mem_fraction) {
    if (!slurp(meminfo_path_)) return false;

    double fraction = 0.0;
    if (!proc_parse::mem_usage(buf_, fraction)) {
        return fail("cannot derive memory usage from " + meminfo_path_ +
                    " (MemTotal/MemAvailable missing)");
    }

    mem_fraction = clamp01(fraction);
    return true;
}

bool ProcMetricsSource::read_net(double& rx_bps, double& tx_bps) {
    if (!slurp(netdev_path_)) return false;
    const long long now_ms = clock_();

    NetCounters cur;
    if (!proc_parse::net_counters(buf_, iface_, cur)) {
        return fail("no counters for interface '" +
                    (iface_.empty() ? std::string("<all>") : iface_) + "' in " +
                    netdev_path_);
    }

    const long long d_ms = now_ms - prev_ts_ms_;
    const long long d_rx = cur.rx_bytes - prev_rx_bytes_;
    const long long d_tx = cur.tx_bytes - prev_tx_bytes_;

    const bool had_prev = have_prev_net_;
    prev_rx_bytes_ = cur.rx_bytes;
    prev_tx_bytes_ = cur.tx_bytes;
    prev_ts_ms_    = now_ms;
    have_prev_net_ = true;

    if (!had_prev) return note_priming("first reading: no previous network sample to diff against");
    if (d_ms <= 0) return fail("elapsed time between network samples is not positive");
    if (d_rx < 0 || d_tx < 0) {
        return fail("network counters went backwards between samples (interface reset)");
    }

    rx_bps = static_cast<double>(d_rx) * 1000.0 / static_cast<double>(d_ms);
    tx_bps = static_cast<double>(d_tx) * 1000.0 / static_cast<double>(d_ms);
    return true;
}

bool ProcMetricsSource::read(MetricSample& out) {
    const std::string binding_error = usable_ ? std::string() : last_error_;
    last_error_.clear();
    error_is_priming_ = false;

    out.prepare(metrics_);
    out.timestamp_ms = wall_clock_ms();

    if (!usable_) return fail(binding_error);

    double cpu = 0.0, mem = 0.0, rx = 0.0, tx = 0.0;

    const bool mem_ok = read_mem(mem);
    const bool cpu_ok = read_cpu(cpu);
    const bool net_ok = read_net(rx, tx);

    out.values[i_cpu_] = cpu;
    out.values[i_mem_] = mem;
    out.values[i_rx_]  = rx;
    out.values[i_tx_]  = tx;

    return mem_ok && cpu_ok && net_ok;
}

} // namespace tbon
#include "LeafNode.hpp"

#include <tbon/util/Logger.hpp>

#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <utility>

namespace tbon {
namespace {

namespace asio = boost::asio;

ClientOptions client_options(const Config& cfg) {
    ClientOptions opts;
    opts.node_id             = cfg.node_id;
    opts.host                = cfg.parent_host;
    opts.port                = cfg.parent_port;
    opts.max_message_bytes   = cfg.max_message_bytes;
    opts.backoff_initial     = cfg.reconnect_backoff_initial;
    opts.backoff_max         = cfg.reconnect_backoff_max;
    opts.max_send_attempts   = cfg.max_send_attempts;
    opts.max_queued_messages = cfg.max_queued_messages;
    return opts;
}

double clamp01(double value) {
    if (value < 0.0) return 0.0;
    if (value > 1.0) return 1.0;
    return value;
}

bool all_finite(const MetricSample& s) {
    return std::isfinite(s.cpu_usage) && std::isfinite(s.mem_usage) &&
           std::isfinite(s.net_rx_bytes_per_s) && std::isfinite(s.net_tx_bytes_per_s);
}

std::optional<std::string> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (in.bad()) return std::nullopt;
    return text;
}

} // namespace


double leaf::normalise_rate(double bytes_per_second, long long max_bits_per_second) {
    if (max_bits_per_second <= 0) return 0.0;
    if (!std::isfinite(bytes_per_second) || bytes_per_second <= 0.0) return 0.0;

    const double ratio = (bytes_per_second * 8.0) / static_cast<double>(max_bits_per_second);
    return ratio > 1.0 ? 1.0 : ratio;
}

std::optional<long long> leaf::parse_link_speed_mbps(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return std::nullopt;
    const auto last = text.find_last_not_of(" \t\r\n");
    text = text.substr(first, last - first + 1);

    bool negative = false;
    std::size_t i = 0;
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

std::optional<std::string> leaf::link_speed_advice(long long configured_bps,
                                                   long long link_speed_mbps) {
    constexpr long long kMaxPlausibleMbps = 10LL * 1000 * 1000;   // 10 Tbit/s
    if (link_speed_mbps <= 0 || link_speed_mbps > kMaxPlausibleMbps) return std::nullopt;

    const long long link_bps = link_speed_mbps * 1000000LL;
    const std::string tail = " (" + std::to_string(link_bps) +
                             " bit/s); consider setting 'net_max_bps' to " +
                             std::to_string(link_bps);

    if (configured_bps > link_bps) {
        return "'net_max_bps' (" + std::to_string(configured_bps) +
               " bit/s) is above the link speed the interface reports" + tail;
    }
    if (configured_bps < link_bps / 4) {
        return "'net_max_bps' (" + std::to_string(configured_bps) +
               " bit/s) is far below the link speed the interface reports" + tail;
    }
    return std::nullopt;
}


LeafNode::LeafNode(const Config& cfg, std::unique_ptr<IMetricsSource> source)
    : cfg_(cfg),
      source_(std::move(source)),
      timer_(ioc_),
      signals_(ioc_, SIGINT, SIGTERM),
      parent_(ioc_, client_options(cfg)) {}

LeafNode::~LeafNode() {
    stop();
}

void LeafNode::run() {
    running_ = true;

    TBON_LOG_INFO("leaf node starting: parent " << cfg_.parent_host << ":" << cfg_.parent_port
                  << ", sampling every " << cfg_.sample_interval.count() << " ms from source '"
                  << (source_ ? source_->name() : "none") << "'");

    check_link_speed();

    signals_.async_wait([this](const boost::system::error_code& ec, int signal) {
        if (ec) return;
        TBON_LOG_INFO("signal " << signal << " received, shutting down");
        stop();
    });

    parent_.connect();
    next_tick_ = std::chrono::steady_clock::now() + cfg_.sample_interval;
    schedule_sample();

    ioc_.run();

    running_ = false;
    ioc_.restart();

    TBON_LOG_INFO("leaf node stopped: " << samples_read_.load() << " reading(s), "
                  << samples_discarded_.load() << " discarded, " << packets_queued_.load()
                  << " packet(s) handed to the transport, " << parent_.stats().sent
                  << " written to the wire");
}

void LeafNode::stop() {
    running_ = false;


    asio::post(ioc_, [this] {
        boost::system::error_code ignored;
        timer_.cancel(ignored);
        signals_.cancel(ignored);
        parent_.disconnect();
    });
}

void LeafNode::schedule_sample() {
    const auto now = std::chrono::steady_clock::now();
    if (next_tick_ <= now) {
        const auto missed = (now - next_tick_) / cfg_.sample_interval + 1;
        next_tick_ += cfg_.sample_interval * missed;
    }

    timer_.expires_at(next_tick_);
    timer_.async_wait([this](const boost::system::error_code& ec) { on_sample(ec); });
}

void LeafNode::on_sample(const boost::system::error_code& ec) {
    if (ec == asio::error::operation_aborted || !running_.load()) return;

    if (ec) {
        TBON_LOG_WARN("sampling timer failed: " << ec.message());
        schedule_sample();
        return;
    }

    if (const auto packet = build_sample()) {
        if (parent_.send(MsgType::LEAF_SAMPLE, packet->to_string(), TcpClient::Priority::Normal)) {
            ++packets_queued_;
        } else {
            ++packets_refused_;
        }
    }

    schedule_sample();
}

std::optional<LeafPacket> LeafNode::build_sample() {
    const uint64_t reading = ++samples_read_;

    MetricSample sample{};
    if (!source_ || !source_->read(sample)) {
        ++samples_discarded_;
        if (reading == 1) {
            TBON_LOG_INFO("first reading discarded: the source is priming its counters");
        } else {
            TBON_LOG_WARN("discarded an unusable reading from source '"
                          << (source_ ? source_->name() : "none") << "'");
        }
        return std::nullopt;
    }

    if (!all_finite(sample)) {
        ++samples_discarded_;
        TBON_LOG_WARN("discarded a reading with a non-finite value");
        return std::nullopt;
    }
    if (sample.timestamp_ms <= 0) {
        ++samples_discarded_;
        TBON_LOG_WARN("discarded a reading without a timestamp");
        return std::nullopt;
    }

    LeafPacket packet;
    packet.node_id      = cfg_.node_id;
    packet.timestamp_ms = sample.timestamp_ms;
    packet.cpu          = clamp01(sample.cpu_usage);
    packet.mem          = clamp01(sample.mem_usage);
    packet.net_rx       = leaf::normalise_rate(sample.net_rx_bytes_per_s, cfg_.net_max_bps);
    packet.net_tx       = leaf::normalise_rate(sample.net_tx_bytes_per_s, cfg_.net_max_bps);

    if (packet.net_rx >= 1.0 || packet.net_tx >= 1.0) {
        TBON_LOG_DEBUG("traffic reached the 'net_max_bps' ceiling: rx "
                       << sample.net_rx_bytes_per_s << " B/s, tx " << sample.net_tx_bytes_per_s << " B/s");
    }
    return packet;
}

void LeafNode::check_link_speed() {
    if (cfg_.net_iface.empty()) {
        TBON_LOG_DEBUG("no single interface configured: skipping the link speed check");
        return;
    }

    const std::string path = sys_root_ + "/class/net/" + cfg_.net_iface + "/speed";
    const auto text = read_file(path);
    if (!text) {
        TBON_LOG_DEBUG("no link speed at " << path
                       << ": normal on virtual, container and WiFi interfaces");
        return;
    }

    const auto mbps = leaf::parse_link_speed_mbps(*text);
    if (!mbps) {
        TBON_LOG_DEBUG("unreadable link speed at " << path);
        return;
    }

    if (const auto advice = leaf::link_speed_advice(cfg_.net_max_bps, *mbps)) {
        TBON_LOG_WARN(cfg_.net_iface << ": " << *advice);
    }
}

void LeafNode::set_sys_root(std::string root) {
    sys_root_ = std::move(root);
}

LeafNode::Stats LeafNode::stats() const {
    Stats out;
    out.samples_read      = samples_read_.load();
    out.samples_discarded = samples_discarded_.load();
    out.packets_queued    = packets_queued_.load();
    out.packets_refused   = packets_refused_.load();
    return out;
}

} // namespace tbon

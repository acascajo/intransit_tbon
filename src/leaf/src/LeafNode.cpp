#include "LeafNode.hpp"

#include <tbon/util/Logger.hpp>

#include <cmath>
#include <iterator>
#include <limits>
#include <utility>

namespace tbon {
namespace {

namespace asio = boost::asio;

ClientOptions client_options(const Config& cfg, const Vocabulary& vocab) {
    ClientOptions opts;
    opts.node_id             = cfg.node_id;
    opts.host                = cfg.parent_host;
    opts.port                = cfg.parent_port;
    opts.max_message_bytes   = cfg.max_message_bytes;
    opts.backoff_initial     = cfg.reconnect_backoff_initial;
    opts.backoff_max         = cfg.reconnect_backoff_max;
    opts.max_send_attempts   = cfg.max_send_attempts;
    opts.max_queued_messages = cfg.max_queued_messages;
    opts.vocabulary          = vocab.id();
    return opts;
}

bool all_finite(const MetricSample& s) {
    for (const double v : s.values) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

} // namespace


double leaf::normalise(double value, double ceiling) {
    if (!(ceiling > 0.0)) return 0.0;
    if (!std::isfinite(value) || value <= 0.0) return 0.0;

    const double ratio = value / ceiling;
    return ratio > 1.0 ? 1.0 : ratio;
}

LeafNode::LeafNode(const Config& cfg, Vocabulary vocab,
                   std::unique_ptr<IMetricsSource> source)
    : cfg_(cfg),
      vocab_(std::move(vocab)),
      source_(std::move(source)),
      timer_(ioc_),
      signals_(ioc_, SIGINT, SIGTERM),
      parent_(ioc_, client_options(cfg, vocab_)) {
    sample_.prepare(vocab_.size());
}

LeafNode::~LeafNode() {
    stop();
}

void LeafNode::run() {
    running_ = true;

    TBON_LOG_INFO("leaf node starting: parent " << cfg_.parent_host << ":" << cfg_.parent_port
                  << ", sampling every " << cfg_.sample_interval.count() << " ms from source '"
                  << (source_ ? source_->name() : "none") << "', vocabulary '"
                  << vocab_.name() << "' (" << vocab_.id() << ") with " << vocab_.size()
                  << " metric(s)");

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
        if (parent_.send(MsgType::LEAF_SAMPLE, packet->to_string(vocab_), TcpClient::Priority::Normal)) {
            ++packets_queued_;
        } else {
            ++packets_refused_;
        }
    }

    schedule_sample();
}

std::optional<LeafPacket> LeafNode::build_sample() {
    const uint64_t reading = ++samples_read_;

    MetricSample& sample = sample_;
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

    if (sample.values.size() != vocab_.size()) {
        ++samples_discarded_;
        TBON_LOG_WARN("discarded a reading of " << sample.values.size() << " value(s): the "
                      "vocabulary declares " << vocab_.size());
        return std::nullopt;
    }

    LeafPacket packet;
    packet.node_id      = cfg_.node_id;
    packet.timestamp_ms = sample.timestamp_ms;
    packet.values.resize(vocab_.size());
    for (std::size_t i = 0; i < vocab_.size(); ++i) {
        packet.values[i] = leaf::normalise(sample.values[i], vocab_.metrics()[i].ceiling);
        if (packet.values[i] >= 1.0) {
            TBON_LOG_DEBUG(vocab_.leaf_field(i) << " reached its declared ceiling: "
                           << sample.values[i] << " of " << vocab_.metrics()[i].ceiling);
        }
    }
    return packet;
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

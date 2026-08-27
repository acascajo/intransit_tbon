#include "IntermediateNode.hpp"

#include <tbon/util/Logger.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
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

ServerOptions server_options(const Config& cfg) {
    ServerOptions opts;
    opts.port                 = cfg.listen_port;
    opts.max_message_bytes    = cfg.max_message_bytes;
    opts.child_timeout        = cfg.child_timeout;
    opts.max_queued_per_child = cfg.max_queued_per_child;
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


double normalise_rate(double bytes_per_second, long long max_bits_per_second) {
    if (max_bits_per_second <= 0) return 0.0;
    if (!std::isfinite(bytes_per_second) || bytes_per_second <= 0.0) return 0.0;
    const double ratio = (bytes_per_second * 8.0) / static_cast<double>(max_bits_per_second);
    return ratio > 1.0 ? 1.0 : ratio;
}

classification::Label label_of(const SummaryPacket& s) {
    const auto label = classification::from_string(s.classification);
    return label ? *label : classification::Label::NORMAL;
}

bool worse(classification::Label a, classification::Label b) {
    return static_cast<int>(a) > static_cast<int>(b);
}


}  // namespace

SummaryPacket report::consolidate(const std::vector<SummaryPacket>& windows,
                                  const std::string&                self_node_id) {
    SummaryPacket out;
    out.node_id        = self_node_id;
    out.classification = tbon::classification::kNormal;
    out.anomaly_score  = -1.0;
    if (windows.empty()) return out;

    out.window_start_ms = windows.front().window_start_ms;
    out.window_end_ms   = windows.front().window_end_ms;

    out.cpu_max = windows.front().cpu_max; out.cpu_min = windows.front().cpu_min;
    out.mem_max = windows.front().mem_max; out.mem_min = windows.front().mem_min;
    out.net_rx_max = windows.front().net_rx_max; out.net_rx_min = windows.front().net_rx_min;
    out.net_tx_max = windows.front().net_tx_max; out.net_tx_min = windows.front().net_tx_min;

    double cpu_mean = 0.0, mem_mean = 0.0, rx_mean = 0.0, tx_mean = 0.0;
    double cpu_var = 0.0, mem_var = 0.0;
    auto   worst = classification::Label::NORMAL;

    for (const auto& w : windows) {
        cpu_mean += w.cpu_mean; mem_mean += w.mem_mean;
        rx_mean  += w.net_rx_mean; tx_mean += w.net_tx_mean;
        cpu_var  += w.cpu_var; mem_var += w.mem_var;

        out.cpu_max = std::max(out.cpu_max, w.cpu_max);
        out.cpu_min = std::min(out.cpu_min, w.cpu_min);
        out.mem_max = std::max(out.mem_max, w.mem_max);
        out.mem_min = std::min(out.mem_min, w.mem_min);
        out.net_rx_max = std::max(out.net_rx_max, w.net_rx_max);
        out.net_rx_min = std::min(out.net_rx_min, w.net_rx_min);
        out.net_tx_max = std::max(out.net_tx_max, w.net_tx_max);
        out.net_tx_min = std::min(out.net_tx_min, w.net_tx_min);

        out.window_start_ms = std::min(out.window_start_ms, w.window_start_ms);
        out.window_end_ms   = std::max(out.window_end_ms, w.window_end_ms);
        out.child_count     = std::max(out.child_count, w.child_count);

        const auto label = label_of(w);
        if (worse(label, worst)) worst = label;
        out.anomaly_score = std::max(out.anomaly_score, w.anomaly_score);
    }

    const double n = static_cast<double>(windows.size());
    out.cpu_mean    = cpu_mean / n;
    out.mem_mean    = mem_mean / n;
    out.net_rx_mean = rx_mean / n;
    out.net_tx_mean = tx_mean / n;
    out.cpu_var     = cpu_var / n;
    out.mem_var     = mem_var / n;

    out.timestamp_ms   = out.window_end_ms;
    out.classification = classification::to_string(worst);
    out.aggregation    = tbon::aggregation::kReport;
    return out;
}


IntermediateNode::IntermediateNode(const Config& cfg, std::unique_ptr<IMetricsSource> source)
    : cfg_(cfg),
      source_(std::move(source)),
      window_timer_(ioc_),
      report_timer_(ioc_),
      signals_(ioc_, SIGINT, SIGTERM),
      server_(ioc_, server_options(cfg),
              [this](const std::string& child_id, MsgType type, const std::string& payload) {
                  handle_child_message(child_id, type, payload);
              }),
      parent_(ioc_, client_options(cfg)),
      aggregator_(cfg),
      pipeline_(cfg) {
    server_.set_error_handler([](const std::string& reason) {
        TBON_LOG_DEBUG("intermediate listener: " << reason);
    });
    parent_.set_message_handler([this](MsgType type, const std::string& payload) {
        on_parent_message(type, payload);
    });
    parent_.set_connect_handler([this] { on_parent_connected(); });

    window_start_ms_ = now_ms();
}

IntermediateNode::~IntermediateNode() {
    stop();
}

long long IntermediateNode::now_ms() const {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

bool IntermediateNode::start(std::string* error) {
    if (error) error->clear();
    if (!server_.start()) {
        if (error) *error = server_.last_error();
        return false;
    }
    started_ = true;
    return true;
}

void IntermediateNode::run() {
    if (!started_.load()) {
        TBON_LOG_ERROR("intermediate node cannot run: start() was not called or it failed");
        return;
    }
    running_ = true;

    TBON_LOG_INFO("intermediate node starting: listening on " << server_.local_port()
                  << ", parent " << cfg_.parent_host << ":" << cfg_.parent_port
                  << ", window " << cfg_.window_timeout.count() << " ms, report every "
                  << cfg_.report_interval.count() << " s, source "
                  << (source_ ? source_->name() : "none"));

    await_signals();
    parent_.connect();

    {
        std::lock_guard<std::mutex> lock(mutex_);
        window_start_ms_ = now_ms();
    }
    schedule_window();
    schedule_report();

    ioc_.run();

    running_ = false;
    ioc_.restart();

    const Stats s = stats();
    TBON_LOG_INFO("intermediate node stopped: " << s.windows_closed << " window(s) ("
                  << s.windows_early << " closed early), " << s.alerts_forwarded
                  << " alert(s) forwarded, " << s.reports_sent << " periodic report(s)");
}

void IntermediateNode::stop() {
    running_ = false;
    asio::post(ioc_, [this] {
        boost::system::error_code ignored;
        window_timer_.cancel(ignored);
        report_timer_.cancel(ignored);
        signals_.cancel(ignored);
        parent_.disconnect();
        server_.stop();
    });
}

void IntermediateNode::await_signals() {
    signals_.async_wait([this](const boost::system::error_code& ec, int signal) {
        if (ec) return;
        TBON_LOG_INFO("signal " << signal << " received, shutting down");
        stop();
    });
}

void IntermediateNode::schedule_window() {
    window_timer_.expires_after(cfg_.window_timeout);
    window_timer_.async_wait([this](const boost::system::error_code& ec) { on_window_timer(ec); });
}

void IntermediateNode::on_window_timer(const boost::system::error_code& ec) {
    if (ec == asio::error::operation_aborted || !running_.load()) return;
    close_window(false);
    schedule_window();
}

void IntermediateNode::schedule_report() {
    report_timer_.expires_after(cfg_.report_interval);
    report_timer_.async_wait([this](const boost::system::error_code& ec) { on_report_timer(ec); });
}

void IntermediateNode::on_report_timer(const boost::system::error_code& ec) {
    if (ec == asio::error::operation_aborted || !running_.load()) return;
    flush_report();
    schedule_report();
}

void IntermediateNode::handle_child_message(const std::string& child_id, MsgType type,
                                            const std::string& payload) {
    switch (type) {
        case MsgType::LEAF_SAMPLE: {
            std::string reason;
            const auto pkt = LeafPacket::from_string(payload, &reason);
            if (!pkt) {
                ++rejected_;
                TBON_LOG_WARN("discarded a malformed sample from child " << child_id
                              << ": " << reason);
                return;
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                aggregator_.add(*pkt);
            }
            ++child_samples_;
            maybe_close_early();
            return;
        }

        case MsgType::SUMMARY: {
            std::string reason;
            const auto pkt = SummaryPacket::from_string(payload, &reason);
            if (!pkt) {
                ++rejected_;
                TBON_LOG_WARN("discarded a malformed summary from child " << child_id
                              << ": " << reason);
                return;
            }
            ++child_summaries_;

            LeafPacket folded;
            folded.node_id      = pkt->node_id;
            folded.timestamp_ms = pkt->timestamp_ms;
            folded.cpu          = pkt->cpu_mean;
            folded.mem          = pkt->mem_mean;
            folded.net_rx       = pkt->net_rx_mean;
            folded.net_tx       = pkt->net_tx_mean;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                aggregator_.add(folded);
            }
            if (label_of(*pkt) != classification::Label::NORMAL) {
                raise_child_verdict(*pkt);
            }
            maybe_close_early();
            return;
        }

        case MsgType::ALERT: {
            std::string reason;
            const auto pkt = SummaryPacket::from_string(payload, &reason);
            if (!pkt) {
                ++rejected_;
                TBON_LOG_WARN("discarded a malformed alert from child " << child_id
                              << ": " << reason);
                return;
            }

            ++alerts_forwarded_;
            TBON_LOG_WARN("relaying an ALERT raised by " << pkt->node_id << " via child "
                          << child_id << ": score " << pkt->anomaly_score);
            send_up(*pkt, MsgType::ALERT, TcpClient::Priority::Immediate);
            return;
        }

        case MsgType::MODEL_REQUEST: {
            std::string cached;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                cached = model_payload_;
            }
            if (cached.empty()) {
                TBON_LOG_DEBUG("child " << child_id << " asked for a model we do not have yet");
                return;
            }
            if (server_.send_to(child_id, MsgType::MODEL_UPDATE, cached)) {
                ++model_requests_;
                TBON_LOG_INFO("served the current model to child " << child_id << " on request");
            }
            return;
        }

        case MsgType::MODEL_UPDATE:
        case MsgType::HELLO:
            ++unexpected_;
            TBON_LOG_WARN("child " << child_id << " sent a " << framing::name(type)
                          << ", which never travels towards the root");
            return;
    }
}

void IntermediateNode::maybe_close_early() {
    const std::size_t active = server_.active_child_count();

    bool ready = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ready = aggregator_.all_reported(active);
    }
    if (!ready) return;


    boost::system::error_code ignored;
    window_timer_.cancel(ignored);
    close_window(true);
    if (running_.load()) schedule_window();
}

std::optional<LeafPacket> IntermediateNode::sample_local() {
    if (!source_) return std::nullopt;

    MetricSample sample{};
    if (!source_->read(sample)) {
        ++local_discarded_;
        TBON_LOG_DEBUG("no local sample this window: the source is priming or unreadable");
        return std::nullopt;
    }
    if (!all_finite(sample) || sample.timestamp_ms <= 0) {
        ++local_discarded_;
        TBON_LOG_WARN("discarded an unusable local reading");
        return std::nullopt;
    }

    LeafPacket pkt;
    pkt.node_id      = cfg_.node_id;
    pkt.timestamp_ms = sample.timestamp_ms;
    pkt.cpu          = clamp01(sample.cpu_usage);
    pkt.mem          = clamp01(sample.mem_usage);
    pkt.net_rx       = normalise_rate(sample.net_rx_bytes_per_s, cfg_.net_max_bps);
    pkt.net_tx       = normalise_rate(sample.net_tx_bytes_per_s, cfg_.net_max_bps);
    return pkt;
}

std::optional<SummaryPacket> IntermediateNode::close_window(bool early) {
    const auto local = sample_local();

    SummaryPacket summary;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (local) aggregator_.add_local(*local);

        if (aggregator_.empty()) {
            ++windows_empty_;
            window_start_ms_ = now_ms();
            return std::nullopt;
        }
        summary = aggregator_.close(cfg_.node_id, window_start_ms_, now_ms());
        window_start_ms_ = summary.window_end_ms;
    }

    ++windows_closed_;
    if (early) ++windows_early_;

    dispatch(summary);
    return summary;
}

void IntermediateNode::dispatch(SummaryPacket summary) {

    if (summary.child_count == 0) {
        ++windows_childless_;
        if (!childless_.exchange(true)) {
            TBON_LOG_WARN("no child contributed to this window: reporting our own metrics "
                          "unscored until one comes back");
        }
        send_up(summary, MsgType::SUMMARY, TcpClient::Priority::Normal);
        return;
    }
    if (childless_.exchange(false)) {
        TBON_LOG_INFO("a child is contributing again: windows are being scored once more");
    }

    if (const auto result = pipeline_.run(summary)) {
        summary.anomaly_score  = result->score;
        summary.classification = classification::to_string(result->label);
    }

    if (label_of(summary) == classification::Label::ALERT) {
        ++alerts_forwarded_;
        TBON_LOG_WARN("ALERT raised on our own window: score " << summary.anomaly_score);
        send_up(summary, MsgType::ALERT, TcpClient::Priority::Immediate);
        return;
    }

    buffer_or_send(std::move(summary));
}


void IntermediateNode::buffer_or_send(SummaryPacket summary) {
    if (!pipeline_.is_active()) {
        send_up(summary, MsgType::SUMMARY, TcpClient::Priority::Normal);
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    report_buffer_.push_back(std::move(summary));
}


void IntermediateNode::raise_child_verdict(const SummaryPacket& child) {
    if (!pipeline_.is_active()) {
        send_up(child, MsgType::SUMMARY, TcpClient::Priority::Normal);
        return;
    }

    const auto label = label_of(child);
    std::lock_guard<std::mutex> lock(mutex_);
    if (worse(label, child_verdict_)) child_verdict_ = label;
    child_score_ = std::max(child_score_, child.anomaly_score);
}

std::optional<SummaryPacket> IntermediateNode::flush_report() {
    std::vector<SummaryPacket> windows;
    auto   verdict       = classification::Label::NORMAL;
    double verdict_score = -1.0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (report_buffer_.empty()) return std::nullopt;
        windows.swap(report_buffer_);
        verdict        = child_verdict_;
        verdict_score  = child_score_;
        child_verdict_ = classification::Label::NORMAL;
        child_score_   = -1.0;
    }

    SummaryPacket consolidated = report::consolidate(windows, cfg_.node_id);
    if (worse(verdict, label_of(consolidated))) {
        consolidated.classification = classification::to_string(verdict);
    }
    consolidated.anomaly_score = std::max(consolidated.anomaly_score, verdict_score);
    ++reports_sent_;
    TBON_LOG_DEBUG("periodic report consolidating " << windows.size() << " window(s): "
                   << consolidated.classification);
    send_up(consolidated, MsgType::SUMMARY, TcpClient::Priority::Normal);
    return consolidated;
}

void IntermediateNode::send_up(const SummaryPacket& summary, MsgType type,
                               TcpClient::Priority priority) {
    parent_.send(type, summary.to_string(), priority);
}

void IntermediateNode::on_parent_connected() {
    parent_.send(MsgType::MODEL_REQUEST, cfg_.node_id, TcpClient::Priority::Immediate);
    TBON_LOG_DEBUG("connected to the parent: asked for the current model");
}

void IntermediateNode::on_parent_message(MsgType type, const std::string& payload) {
    if (type != MsgType::MODEL_UPDATE) {
        ++unexpected_;
        TBON_LOG_WARN("the parent sent a " << framing::name(type)
                      << ", which never travels towards a leaf");
        return;
    }
    apply_model(payload);
}

bool IntermediateNode::apply_model(const std::string& model_payload) {
    std::string reason;
    const auto pkt = ModelPacket::from_string(model_payload, &reason);
    if (!pkt) {
        ++rejected_;
        TBON_LOG_ERROR("rejected a model from the parent: " << reason);
        return false;
    }

    if (pipeline_.load_model(pkt->onnx_bytes, pkt->version, &reason)) {
        ++models_applied_;
        TBON_LOG_INFO("model " << pkt->version << " loaded (" << pkt->onnx_bytes.size()
                      << " bytes)");
    } else if (pipeline_.is_active()) {
        TBON_LOG_ERROR("model " << pkt->version << " rejected, still scoring with model "
                       << pipeline_.model_version() << ": " << reason);
    } else {
        TBON_LOG_WARN("model " << pkt->version << " received but not loaded: " << reason);
    }


    {
        std::lock_guard<std::mutex> lock(mutex_);
        model_payload_ = model_payload;
    }
    const std::size_t reached = server_.broadcast(MsgType::MODEL_UPDATE, model_payload);
    if (reached > 0) {
        ++models_relayed_;
        TBON_LOG_INFO("model " << pkt->version << " relayed to " << reached << " child(ren)");
    }
    return true;
}

uint16_t IntermediateNode::listen_port() const {
    return server_.local_port();
}

std::size_t IntermediateNode::buffered_reports() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return report_buffer_.size();
}

IntermediateNode::Stats IntermediateNode::stats() const {
    Stats out;
    out.child_samples    = child_samples_.load();
    out.child_summaries  = child_summaries_.load();
    out.rejected         = rejected_.load();
    out.unexpected       = unexpected_.load();
    out.windows_closed   = windows_closed_.load();
    out.windows_early    = windows_early_.load();
    out.windows_empty     = windows_empty_.load();
    out.windows_childless = windows_childless_.load();
    out.local_discarded  = local_discarded_.load();
    out.alerts_forwarded = alerts_forwarded_.load();
    out.reports_sent     = reports_sent_.load();
    out.models_applied   = models_applied_.load();
    out.models_relayed   = models_relayed_.load();
    out.model_requests   = model_requests_.load();
    return out;
}

} // namespace tbon

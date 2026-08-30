#include "RootNode.hpp"

#include <tbon/util/Logger.hpp>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <utility>

namespace tbon {
namespace {

namespace asio = boost::asio;

ServerOptions server_options(const Config& cfg, const Vocabulary& vocab) {
    ServerOptions opts;
    opts.port                 = cfg.listen_port;
    opts.max_message_bytes    = cfg.max_message_bytes;
    opts.child_timeout        = cfg.child_timeout;
    opts.max_queued_per_child = cfg.max_queued_per_child;
    opts.vocabulary           = vocab.id();
    return opts;
}

std::optional<std::vector<uint8_t>> read_binary(const std::string& path, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) *error = "cannot open '" + path + "': " + std::strerror(errno);
        return std::nullopt;
    }
    std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(in),
                               std::istreambuf_iterator<char>()};
    if (in.bad()) {
        if (error) *error = "cannot read '" + path + "'";
        return std::nullopt;
    }
    return bytes;
}


std::string model_version(uint32_t crc, std::size_t size) {
    char buf[24];
    std::snprintf(buf, sizeof buf, "%08x", crc);
    return std::string(buf) + "-" + std::to_string(size);
}

} // namespace


RootNode::RootNode(const Config& cfg, Vocabulary vocab)
    : cfg_(cfg),
      vocab_(std::move(vocab)),
      signals_(ioc_, SIGINT, SIGTERM),
      hangup_(ioc_, SIGHUP),
      server_(ioc_, server_options(cfg, vocab_),
              [this](const std::string& child_id, MsgType type, const std::string& payload) {
                  handle_message(child_id, type, payload);
              }),
      store_(cfg.alert_log_path, cfg.alert_log_warn_bytes, vocab_) {
    server_.set_error_handler([](const std::string& reason) {
        TBON_LOG_DEBUG("root transport: " << reason);
    });
}

RootNode::~RootNode() {
    stop();
}

bool RootNode::start(std::string* error) {
    if (error) error->clear();

    if (!store_.open(error)) return false;

    if (!server_.start()) {
        if (error) *error = server_.last_error();
        store_.close();
        return false;
    }

    started_ = true;
    return true;
}

void RootNode::run() {
    if (!started_.load()) {
        TBON_LOG_ERROR("root node cannot run: start() was not called or it failed");
        return;
    }
    running_ = true;

    TBON_LOG_INFO("root node listening on port " << server_.local_port()
                  << ", persisting to '" << store_.path() << "'");

    await_signals();
    await_hangup();

    ioc_.run();

    running_ = false;
    ioc_.restart();

    const Stats s = stats();
    TBON_LOG_INFO("root node stopped: " << s.alerts_recorded << " alert(s), "
                  << s.summaries_recorded << " summary(ies) persisted, " << s.rejected
                  << " rejected, " << s.persist_failures << " lost to write failures");

    store_.close();
}

void RootNode::stop() {
    running_ = false;


    asio::post(ioc_, [this] {
        boost::system::error_code ignored;
        signals_.cancel(ignored);
        hangup_.cancel(ignored);
        server_.stop();
    });
}

void RootNode::await_signals() {
    signals_.async_wait([this](const boost::system::error_code& ec, int signal) {
        if (ec) return;
        TBON_LOG_INFO("signal " << signal << " received, shutting down");
        stop();
    });
}

void RootNode::await_hangup() {
    hangup_.async_wait([this](const boost::system::error_code& ec, int) {
        if (ec) return;
        std::string error;
        if (const auto reached = publish_model(cfg_.model_path, &error)) {
            TBON_LOG_INFO("SIGHUP: model pushed to " << *reached << " child(ren)");
        } else {
            TBON_LOG_WARN("SIGHUP: model not published: " << error);
        }
        await_hangup();
    });
}

void RootNode::handle_message(const std::string& child_id, MsgType type,
                              const std::string& payload) {
    switch (type) {
        case MsgType::SUMMARY:
        case MsgType::ALERT: {
            std::string reason;
            const auto pkt = SummaryPacket::from_string(payload, vocab_, &reason);
            if (!pkt) {
                ++rejected_;
                TBON_LOG_WARN("discarded a malformed " << framing::name(type) << " from '"
                              << child_id << "': " << reason);
                return;
            }
            route(child_id, *pkt, type);
            return;
        }
        case MsgType::MODEL_REQUEST: {
            std::string cached;
            {
                std::lock_guard<std::mutex> lock(model_mutex_);
                cached = model_payload_;
            }
            if (cached.empty()) {
                TBON_LOG_DEBUG("child " << child_id << " asked for a model, none published yet");
                return;
            }
            if (server_.send_to(child_id, MsgType::MODEL_UPDATE, cached)) {
                ++model_requests_;
                TBON_LOG_INFO("served the current model to child " << child_id << " on request");
            }
            return;
        }

        case MsgType::LEAF_SAMPLE:
        case MsgType::MODEL_UPDATE:
        case MsgType::HELLO:
            ++unexpected_;
            TBON_LOG_WARN("child '" << child_id << "' sent a " << framing::name(type)
                          << ", which never travels towards the root");
            return;
    }
}

void RootNode::route(const std::string& child_id, const SummaryPacket& pkt, MsgType type) {
    const auto label    = classification::from_string(pkt.classification);
    const bool is_alert = label && *label == classification::Label::ALERT;

    if (is_alert != (type == MsgType::ALERT)) {
        TBON_LOG_WARN("child '" << child_id << "' sent a " << framing::name(type)
                      << " classified '" << pkt.classification
                      << "'; trusting the classification");
    }

    const bool ok = is_alert ? store_.record_alert(pkt) : store_.record_summary(pkt);
    if (!ok) {
        ++persist_failures_;
        return;
    }

    if (is_alert) {
        ++alerts_recorded_;
        TBON_LOG_WARN("ALERT from '" << pkt.node_id << "' via '" << child_id
                      << "': score " << pkt.anomaly_score << ", " << pkt.child_count
                      << " child(ren) in the window");
    } else {
        ++summaries_recorded_;
        TBON_LOG_DEBUG("summary from '" << pkt.node_id << "' via '" << child_id
                       << "': " << pkt.classification << ", score " << pkt.anomaly_score);
    }
}

std::optional<std::size_t> RootNode::publish_model(const std::string& onnx_path,
                                                   std::string*       error) {
    if (error) error->clear();

    const auto bytes = read_binary(onnx_path, error);
    if (!bytes) return std::nullopt;
    if (bytes->empty()) {
        if (error) *error = "model file '" + onnx_path + "' is empty";
        return std::nullopt;
    }

    ModelPacket pkt;
    pkt.onnx_bytes = *bytes;
    pkt.seal();
    pkt.version = model_version(pkt.crc, pkt.onnx_bytes.size());

    const std::string payload = pkt.to_string();


    if (payload.size() > cfg_.max_message_bytes) {
        if (error) {
            *error = "model '" + onnx_path + "' is " + std::to_string(pkt.onnx_bytes.size()) +
                     " bytes, which becomes " + std::to_string(payload.size()) +
                     " once encoded and exceeds 'max_message_bytes' (" +
                     std::to_string(cfg_.max_message_bytes) + ")";
        }
        return std::nullopt;
    }

    {
        std::lock_guard<std::mutex> lock(model_mutex_);
        model_payload_ = payload;
    }

    const std::size_t reached = server_.broadcast(MsgType::MODEL_UPDATE, payload);
    ++models_published_;

    TBON_LOG_INFO("model " << pkt.version << " (" << pkt.onnx_bytes.size()
                  << " bytes) broadcast to " << reached << " child(ren)");
    return reached;
}

uint16_t RootNode::listen_port() const {
    return server_.local_port();
}

RootNode::Stats RootNode::stats() const {
    Stats out;
    out.alerts_recorded    = alerts_recorded_.load();
    out.summaries_recorded = summaries_recorded_.load();
    out.rejected           = rejected_.load();
    out.unexpected         = unexpected_.load();
    out.persist_failures   = persist_failures_.load();
    out.models_published   = models_published_.load();
    out.model_requests     = model_requests_.load();
    return out;
}

} // namespace tbon
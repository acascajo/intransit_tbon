#include "tbon/net/TcpClient.hpp"
#include <tbon/net/TcpServer.hpp>

#include "tbon/util/Logger.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <deque>
#include <mutex>
#include <utility>

namespace tbon {
namespace {

namespace asio = boost::asio;
using tcp = asio::ip::tcp;

constexpr std::size_t kReadChunk = 16 * 1024;

} // namespace


class TcpClient::Impl : public std::enable_shared_from_this<TcpClient::Impl> {
public:
    Impl(asio::io_context& ioc, ClientOptions opts)
        : opts_(std::move(opts)),
          strand_(asio::make_strand(ioc)),
          socket_(strand_),
          resolver_(strand_),
          retry_timer_(strand_),
          decoder_(opts_.max_message_bytes),
          backoff_(opts_.backoff_initial) {}


    void start() {
        stopped_ = false;
        auto self = shared_from_this();
        asio::post(strand_, [self] {
            if (self->running_) return;
            self->running_ = true;
            self->backoff_ = self->opts_.backoff_initial;
            self->do_resolve();
        });
    }

    void stop() {
        stopped_ = true;
        auto self = shared_from_this();
        asio::post(strand_, [self] {
            self->running_      = false;
            self->connected_    = false;
            self->retry_pending_ = false;
            boost::system::error_code ignored;
            self->retry_timer_.cancel(ignored);
            self->close_socket();
        });
    }

    bool send(MsgType type, std::string payload, Priority priority) {
        if (payload.size() > opts_.max_message_bytes) {
            note_dropped(1);
            report_error("refusing to send a " + std::string(framing::name(type)) + " of " +
                         std::to_string(payload.size()) + " bytes: over the " +
                         std::to_string(opts_.max_message_bytes) + "-byte limit");
            return false;
        }
        if (stopped_) {
            report_error("refusing to send a " + std::string(framing::name(type)) +
                         ": the client is stopped");
            return false;
        }

        std::string evicted;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto& queue = (priority == Priority::Immediate) ? immediate_ : normal_;
            if (queue.size() >= opts_.max_queued_messages) {
                evicted = framing::name(queue.front().type);
                queue.pop_front();
                ++stats_.dropped;
            }
            queue.push_back(Outgoing{type, std::move(payload), priority, 0});
        }
        if (!evicted.empty()) {
            report_error("send queue full (" + std::to_string(opts_.max_queued_messages) +
                         "), oldest queued " + evicted + " discarded");
        }

        auto self = shared_from_this();
        asio::post(strand_, [self] { self->maybe_write(); });
        return true;
    }

    void set_message_handler(MessageHandler handler) {
        std::lock_guard<std::mutex> lock(mutex_);
        message_handler_ = std::move(handler);
    }

    void set_connect_handler(ConnectHandler handler) {
        std::lock_guard<std::mutex> lock(mutex_);
        connect_handler_ = std::move(handler);
    }

    void set_error_handler(ErrorHandler handler) {
        std::lock_guard<std::mutex> lock(mutex_);
        error_handler_ = std::move(handler);
    }


    void detach_handlers() {
        std::lock_guard<std::mutex> lock(mutex_);
        message_handler_ = nullptr;
        error_handler_   = nullptr;
        connect_handler_ = nullptr;
    }

    bool is_connected() const { return connected_; }

    std::string last_error() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return last_error_;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        Stats out = stats_;
        out.queued = immediate_.size() + normal_.size();
        return out;
    }

private:
    struct Outgoing {
        MsgType     type = MsgType::LEAF_SAMPLE;
        std::string payload;
        Priority    priority = Priority::Normal;
        int         attempts = 0;
    };


    void do_resolve() {
        if (!running_) return;
        close_socket();

        auto self = shared_from_this();
        resolver_.async_resolve(
            opts_.host, std::to_string(opts_.port),
            [self](const boost::system::error_code& ec, tcp::resolver::results_type results) {
                if (!self->running_) return;
                if (ec) {
                    self->handle_failure("cannot resolve '" + self->opts_.host +
                                         "': " + ec.message());
                    return;
                }
                self->do_connect(std::move(results));
            });
    }

    void do_connect(tcp::resolver::results_type results) {
        if (!running_) return;

        socket_ = tcp::socket(strand_);  
        auto self = shared_from_this();
        asio::async_connect(
            socket_, results,
            [self](const boost::system::error_code& ec, const tcp::endpoint&) {
                if (!self->running_) return;
                if (ec) {
                    self->handle_failure("cannot connect to " + self->target() + ": " +
                                         ec.message());
                    return;
                }
                self->on_connected();
            });
    }

    void on_connected() {
        connected_     = true;
        retry_pending_ = false;
        backoff_       = opts_.backoff_initial;
        decoder_.reset();

        boost::system::error_code ignored;
        socket_.set_option(tcp::no_delay(true), ignored);

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (++connections_ > 1) ++stats_.reconnects;
        }

        write_hello();
        start_read();
    }

    void write_hello() {
        hello_pending_ = true;
        hello_frame_.clear();
        framing::encode(MsgType::HELLO, net::hello_payload(opts_.node_id, opts_.vocabulary),
                        opts_.max_message_bytes, hello_frame_);

        auto self = shared_from_this();
        asio::async_write(socket_, asio::buffer(hello_frame_),
                          [self](const boost::system::error_code& ec, std::size_t) {
                              self->hello_pending_ = false;
                              if (!self->running_) return;
                              if (ec) {
                                  self->handle_failure("HELLO failed: " + ec.message());
                                  return;
                              }
                              self->announce_connected();
                              self->maybe_write();
                          });
    }

    // Fuera del mutex el handler puede llamar a send(), que lo vuelve a coger.
    void announce_connected() {
        ConnectHandler handler;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            handler = connect_handler_;
        }
        if (handler) handler();
    }

    void handle_failure(std::string reason) {
        report_error(std::move(reason));

        if (retry_pending_) return;

        connected_ = false;
        close_socket();
        penalise_queue();
        if (!running_) return;

        retry_pending_ = true;
        boost::system::error_code ignored;
        retry_timer_.cancel(ignored);
        retry_timer_.expires_after(backoff_);

        auto self = shared_from_this();
        retry_timer_.async_wait([self](const boost::system::error_code& ec) {
            self->retry_pending_ = false;
            if (ec == asio::error::operation_aborted || !self->running_) return;
            self->do_resolve();
        });

        backoff_ = std::min(backoff_ * 2, opts_.backoff_max);
    }

    void close_socket() {
        boost::system::error_code ignored;
        socket_.shutdown(tcp::socket::shutdown_both, ignored);
        socket_.close(ignored);
    }


    void maybe_write() {
        if (!running_ || !connected_ || writing_ || hello_pending_) return;

        Outgoing next;
        if (!pop_next(next)) return;

        write_frame_.clear();
        std::string error;
        if (!framing::encode(next.type, next.payload, opts_.max_message_bytes,
                             write_frame_, &error)) {
            note_dropped(1);
            report_error(error);
            maybe_write();
            return;
        }

        writing_   = true;
        in_flight_ = std::move(next);

        auto self = shared_from_this();
        asio::async_write(socket_, asio::buffer(write_frame_),
                          [self](const boost::system::error_code& ec, std::size_t) {
                              self->writing_ = false;
                              if (!self->running_) return;
                              if (ec) {
                                  self->requeue_in_flight();
                                  self->handle_failure("write failed: " + ec.message());
                                  return;
                              }
                              {
                                  std::lock_guard<std::mutex> lock(self->mutex_);
                                  ++self->stats_.sent;
                              }
                              self->maybe_write();
                          });
    }

    bool pop_next(Outgoing& out) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& queue = immediate_.empty() ? normal_ : immediate_;
        if (queue.empty()) return false;
        out = std::move(queue.front());
        queue.pop_front();
        return true;
    }

    void requeue_in_flight() {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& queue = (in_flight_.priority == Priority::Immediate) ? immediate_ : normal_;
        queue.push_front(std::move(in_flight_));
    }

   
    void penalise_queue() {
        std::size_t dropped = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (std::deque<Outgoing>* queue : {&immediate_, &normal_}) {
                for (auto it = queue->begin(); it != queue->end();) {
                    if (++it->attempts >= opts_.max_send_attempts) {
                        it = queue->erase(it);
                        ++dropped;
                    } else {
                        ++it;
                    }
                }
            }
            stats_.dropped += dropped;
        }
        if (dropped > 0) {
            report_error(std::to_string(dropped) + " packet(s) discarded after " +
                         std::to_string(opts_.max_send_attempts) + " failed attempts");
        }
    }


    void start_read() {
        auto self = shared_from_this();
        socket_.async_read_some(
            asio::buffer(read_chunk_),
            [self](const boost::system::error_code& ec, std::size_t bytes) {
                if (!self->running_) return;
                if (ec) {
                    std::string reason = (ec == asio::error::eof)
                                             ? "the parent closed the connection"
                                             : "read failed: " + ec.message();
                    if (self->decoder_.has_partial_message()) {
                        reason += " (" + std::to_string(self->decoder_.buffered_bytes()) +
                                  " bytes of an incomplete message discarded)";
                    }
                    self->handle_failure(std::move(reason));
                    return;
                }
                self->decoder_.append(self->read_chunk_.data(), bytes);
                if (!self->drain_decoder()) return;
                self->start_read();
            });
    }

    bool drain_decoder() {
        for (;;) {
            framing::Frame frame;
            std::string error;
            switch (decoder_.next(frame, &error)) {
                case framing::Decoded::Frame: {
                    MessageHandler handler;
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        ++stats_.received;
                        handler = message_handler_;
                    }
                    if (handler) handler(frame.type, frame.payload);
                    break;
                }
                case framing::Decoded::Skipped:
                    report_error(std::move(error));
                    break;
                case framing::Decoded::NeedMore:
                    return true;
                case framing::Decoded::Fatal:
                    handle_failure("protocol error from the parent: " + error);
                    return false;
            }
        }
    }


    void report_error(const std::string& reason) {
        ErrorHandler handler;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            last_error_ = reason;
            handler     = error_handler_;
        }
        TBON_LOG_WARN("parent " << target() << ": " << reason);
        if (handler) handler(reason);   
    }

    void note_dropped(uint64_t count) {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.dropped += count;
    }

    std::string target() const { return opts_.host + ":" + std::to_string(opts_.port); }

    ClientOptions opts_;

    asio::strand<asio::io_context::executor_type> strand_;
    tcp::socket        socket_;
    tcp::resolver      resolver_;
    asio::steady_timer retry_timer_;
    framing::Decoder   decoder_;
    std::chrono::milliseconds backoff_;

    std::array<char, kReadChunk> read_chunk_{};
    std::string hello_frame_;
    std::string write_frame_;
    Outgoing    in_flight_;

    // Strand-confined.
    bool running_       = false;
    bool writing_       = false;
    bool hello_pending_ = false;
    bool retry_pending_ = false;

    std::atomic<bool> connected_{false};
    std::atomic<bool> stopped_{false};

    mutable std::mutex   mutex_;
    std::deque<Outgoing> immediate_;
    std::deque<Outgoing> normal_;
    Stats                stats_;
    uint64_t             connections_ = 0;
    std::string          last_error_;
    MessageHandler       message_handler_;
    ErrorHandler         error_handler_;
    ConnectHandler       connect_handler_;
};


TcpClient::TcpClient(asio::io_context& ioc, ClientOptions opts)
    : impl_(std::make_shared<Impl>(ioc, std::move(opts))) {}

TcpClient::~TcpClient() {
    impl_->detach_handlers();
    impl_->stop();
}

void TcpClient::set_message_handler(MessageHandler handler) {
    impl_->set_message_handler(std::move(handler));
}

void TcpClient::set_error_handler(ErrorHandler handler) {
    impl_->set_error_handler(std::move(handler));
}

void TcpClient::set_connect_handler(ConnectHandler handler) {
    impl_->set_connect_handler(std::move(handler));
}

void TcpClient::connect()    { impl_->start(); }
void TcpClient::disconnect() { impl_->stop(); }

bool TcpClient::send(MsgType type, std::string payload, Priority priority) {
    return impl_->send(type, std::move(payload), priority);
}

bool              TcpClient::is_connected() const { return impl_->is_connected(); }
std::string       TcpClient::last_error()   const { return impl_->last_error(); }
TcpClient::Stats  TcpClient::stats()        const { return impl_->stats(); }

} // namespace tbon

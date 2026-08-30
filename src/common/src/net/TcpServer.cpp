#include "tbon/net/TcpServer.hpp"

#include "tbon/util/Logger.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <utility>

namespace tbon {

constexpr char kHelloSeparator = 10; 

std::string net::hello_payload(const std::string& node_id, const std::string& vocabulary) {
    if (vocabulary.empty()) return node_id;
    return node_id + kHelloSeparator + vocabulary;
}

void net::split_hello(const std::string& payload, std::string& node_id,
                      std::string& vocabulary) {
    const auto cut = payload.find(kHelloSeparator);
    if (cut == std::string::npos) {
        node_id = payload;
        vocabulary.clear();
        return;
    }
    node_id    = payload.substr(0, cut);
    vocabulary = payload.substr(cut + 1);
}

namespace {

namespace asio = boost::asio;
using tcp = asio::ip::tcp;

constexpr std::size_t kReadChunk = 16 * 1024;


constexpr int kDisconnectedRetentionFactor = 10;

long long steady_now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

} // namespace


class TcpServer::Impl : public std::enable_shared_from_this<Impl> {
public:
    class Session : public std::enable_shared_from_this<Session> {
    public:
        Session(asio::io_context& ioc, tcp::socket socket, std::weak_ptr<Impl> server,
                uint32_t max_message_bytes, std::size_t max_queued);

        void start();
        void stop();
        void deliver(const std::shared_ptr<const std::string>& frame);

        std::string child_id() const;   
        std::string remote() const { return remote_; }

    private:
        void read_next();
        bool drain();
        void write_next();
        void fail(const std::string& reason);
        void close(const std::string& reason);
        std::string label() const;

        asio::strand<asio::io_context::executor_type> strand_;
        tcp::socket      socket_;
        std::weak_ptr<Impl> server_;
        framing::Decoder decoder_;
        std::size_t      max_queued_;

        std::string remote_;
        std::string child_id_;
        bool        hello_done_ = false;
        bool        closed_     = false;

        std::array<char, kReadChunk> chunk_{};
        std::deque<std::shared_ptr<const std::string>> queue_;
        std::shared_ptr<const std::string>            in_flight_;
        bool writing_ = false;
    };

    Impl(asio::io_context& ioc, ServerOptions opts, MessageHandler handler)
        : ioc_(ioc),
          opts_(opts),
          acceptor_strand_(asio::make_strand(ioc)),
          acceptor_(ioc),
          message_handler_(std::move(handler)) {}

    bool start() {
        boost::system::error_code ec;
        const tcp::endpoint endpoint(tcp::v4(), opts_.port);

        acceptor_.open(endpoint.protocol(), ec);
        if (ec) return set_error("cannot open the acceptor: " + ec.message());

        acceptor_.set_option(asio::socket_base::reuse_address(true), ec);

        acceptor_.bind(endpoint, ec);
        if (ec) {
            boost::system::error_code ignored;
            acceptor_.close(ignored);
            return set_error("cannot bind port " + std::to_string(opts_.port) + ": " +
                             ec.message());
        }

        acceptor_.listen(asio::socket_base::max_listen_connections, ec);
        if (ec) {
            boost::system::error_code ignored;
            acceptor_.close(ignored);
            return set_error("cannot listen on port " + std::to_string(opts_.port) + ": " +
                             ec.message());
        }

        local_port_ = acceptor_.local_endpoint(ec).port();
        running_    = true;

        auto self = shared_from_this();
        asio::post(acceptor_strand_, [self] { self->accept_next(); });
        return true;
    }

    void stop() {
        running_ = false;

        auto self = shared_from_this();
        asio::post(acceptor_strand_, [self] {
            boost::system::error_code ignored;
            self->acceptor_.close(ignored);
        });

        std::set<std::shared_ptr<Session>> sessions;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            sessions.swap(sessions_);
        }
        for (const auto& session : sessions) session->stop();
    }

    void detach_handlers() {
        std::lock_guard<std::mutex> lock(mutex_);
        message_handler_ = nullptr;
        error_handler_   = nullptr;
    }


    void register_child(const std::string& child_id,
                        const std::shared_ptr<Session>& session,
                        const std::string& remote) {
        const long long now = now_ms();
        std::shared_ptr<Session> superseded;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            prune_locked(now);

            auto& entry = children_[child_id];
            
            if (entry.connected) {
                superseded = entry.session.lock();
                if (superseded == session) superseded.reset();
            }
            entry.session      = session;
            entry.remote       = remote;
            entry.last_seen_ms = now;
            entry.connected    = true;
        }
        if (superseded) {
            report_error("child '" + child_id + "' reconnected, dropping the previous connection");
            superseded->stop();
        }
    }

    void unregister_child(const std::string& child_id, const Session* session) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = sessions_.begin(); it != sessions_.end(); ++it) {
            if (it->get() == session) {
                sessions_.erase(it);
                break;
            }
        }
        if (child_id.empty()) return;

        const auto entry = children_.find(child_id);
        if (entry == children_.end()) return;

        if (entry->second.session.lock().get() == session) entry->second.connected = false;
    }

    void touch(const std::string& child_id) {
        const long long now = now_ms();
        std::lock_guard<std::mutex> lock(mutex_);
        const auto entry = children_.find(child_id);
        if (entry != children_.end()) entry->second.last_seen_ms = now;
    }

    void deliver_message(const std::string& child_id, MsgType type, const std::string& payload) {
        MessageHandler handler;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            handler = message_handler_;
        }
        if (handler) handler(child_id, type, payload);
    }

    void report_error(const std::string& reason) {
        ErrorHandler handler;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            last_error_ = reason;
            handler     = error_handler_;
        }
        TBON_LOG_WARN("listener :" << opts_.port << ": " << reason);
        if (handler) handler(reason);
    }


    std::vector<std::string> active_children() const {
        const long long now = now_ms();
        std::vector<std::string> out;
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& item : children_) {
            if (is_active_locked(item.second, now)) out.push_back(item.first);
        }
        return out;
    }

    std::size_t active_child_count() const {
        const long long now = now_ms();
        std::size_t count = 0;
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& item : children_) {
            if (is_active_locked(item.second, now)) ++count;
        }
        return count;
    }

    std::vector<ChildInfo> children() const {
        const long long now = now_ms();
        std::vector<ChildInfo> out;
        std::lock_guard<std::mutex> lock(mutex_);
        out.reserve(children_.size());
        for (const auto& item : children_) {
            ChildInfo info;
            info.child_id        = item.first;
            info.remote_endpoint = item.second.remote;
            info.last_seen_ms    = item.second.last_seen_ms;
            info.connected       = item.second.connected;
            info.active          = is_active_locked(item.second, now);
            out.push_back(std::move(info));
        }
        return out;
    }

    std::size_t connection_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return sessions_.size();
    }

    uint16_t local_port() const { return local_port_; }

    std::string last_error() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return last_error_;
    }

    void set_error_handler(ErrorHandler handler) {
        std::lock_guard<std::mutex> lock(mutex_);
        error_handler_ = std::move(handler);
    }

    void set_clock(Clock clock) {
        std::lock_guard<std::mutex> lock(mutex_);
        clock_ = std::move(clock);
    }


    bool send_to(const std::string& child_id, MsgType type, const std::string& payload) {
        const auto frame = encode_shared(type, payload);
        if (!frame) return false;

        std::shared_ptr<Session> session;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto entry = children_.find(child_id);
            if (entry != children_.end() && entry->second.connected) {
                session = entry->second.session.lock();
            }
        }
        if (!session) {
            report_error("cannot send a " + std::string(framing::name(type)) + " to '" +
                         child_id + "': not connected");
            return false;
        }
        session->deliver(frame);
        return true;
    }

    std::size_t broadcast(MsgType type, const std::string& payload) {

        const auto frame = encode_shared(type, payload);
        if (!frame) return 0;

        std::vector<std::shared_ptr<Session>> targets;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto& item : children_) {
                if (!item.second.connected) continue;
                if (auto session = item.second.session.lock()) targets.push_back(std::move(session));
            }
        }
        for (const auto& session : targets) session->deliver(frame);
        return targets.size();
    }

    const ServerOptions& options() const { return opts_; }

private:
    struct ChildEntry {
        std::weak_ptr<Session> session;
        std::string            remote;
        long long              last_seen_ms = 0;
        bool                   connected    = false;
    };

    void accept_next() {
        if (!running_) return;

        auto self = shared_from_this();
        acceptor_.async_accept(asio::bind_executor(
            acceptor_strand_,
            [self](const boost::system::error_code& ec, tcp::socket socket) {
                if (!self->running_) return;
                if (ec) {
                    if (ec == asio::error::operation_aborted) return;
                    self->report_error("accept failed: " + ec.message());
                    self->accept_next();
                    return;
                }
                self->on_accepted(std::move(socket));
                self->accept_next();
            }));
    }

    void on_accepted(tcp::socket socket) {
        if (opts_.max_connections > 0 && connection_count() >= opts_.max_connections) {
            boost::system::error_code ignored;
            const auto remote = socket.remote_endpoint(ignored);
            socket.close(ignored);
            report_error("refused a connection from " + endpoint_to_string(remote) +
                         ": already at " + std::to_string(opts_.max_connections) +
                         " connections");
            return;
        }

        auto session = std::make_shared<Session>(ioc_, std::move(socket), weak_from_this(),
                                                 opts_.max_message_bytes,
                                                 opts_.max_queued_per_child);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            sessions_.insert(session);
        }
        session->start();
    }

    std::shared_ptr<const std::string> encode_shared(MsgType type, const std::string& payload) {
        auto frame = std::make_shared<std::string>();
        std::string error;
        if (!framing::encode(type, payload, opts_.max_message_bytes, *frame, &error)) {
            report_error(error);
            return nullptr;
        }
        return frame;
    }

    bool is_active_locked(const ChildEntry& entry, long long now) const {
        if (!entry.connected) return false;
        return (now - entry.last_seen_ms) <= opts_.child_timeout.count();
    }

    void prune_locked(long long now) {
        const long long retention = opts_.child_timeout.count() * kDisconnectedRetentionFactor;
        for (auto it = children_.begin(); it != children_.end();) {
            if (!it->second.connected && (now - it->second.last_seen_ms) > retention) {
                it = children_.erase(it);
            } else {
                ++it;
            }
        }
    }

    long long now_ms() const {
        Clock clock;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            clock = clock_;
        }
        return clock ? clock() : steady_now_ms();
    }

    bool set_error(const std::string& reason) {
        report_error(reason);
        return false;
    }

    static std::string endpoint_to_string(const tcp::endpoint& endpoint) {
        boost::system::error_code ignored;
        return endpoint.address().to_string(ignored) + ":" + std::to_string(endpoint.port());
    }

    asio::io_context& ioc_;
    ServerOptions     opts_;

    asio::strand<asio::io_context::executor_type> acceptor_strand_;
    tcp::acceptor     acceptor_;

    std::atomic<bool>     running_{false};
    std::atomic<uint16_t> local_port_{0};

    mutable std::mutex                 mutex_;
    std::map<std::string, ChildEntry>  children_;
    std::set<std::shared_ptr<Session>> sessions_;
    std::string                        last_error_;
    MessageHandler                     message_handler_;
    ErrorHandler                       error_handler_;
    Clock                              clock_;

    friend class Session;
};


TcpServer::Impl::Session::Session(asio::io_context& ioc, tcp::socket socket,
                                  std::weak_ptr<Impl> server, uint32_t max_message_bytes,
                                  std::size_t max_queued)
    : strand_(asio::make_strand(ioc)),
      socket_(std::move(socket)),
      server_(std::move(server)),
      decoder_(max_message_bytes),
      max_queued_(max_queued) {
    boost::system::error_code ec;
    remote_ = endpoint_to_string(socket_.remote_endpoint(ec));

    boost::system::error_code ignored;
    socket_.set_option(tcp::no_delay(true), ignored);
}

std::string TcpServer::Impl::Session::child_id() const { return child_id_; }

std::string TcpServer::Impl::Session::label() const {
    return child_id_.empty() ? ("unidentified peer " + remote_) : ("child '" + child_id_ + "'");
}

void TcpServer::Impl::Session::start() {
    auto self = shared_from_this();
    asio::post(strand_, [self] { self->read_next(); });
}

void TcpServer::Impl::Session::stop() {
    auto self = shared_from_this();
    asio::post(strand_, [self] { self->close(std::string()); });
}

void TcpServer::Impl::Session::read_next() {
    if (closed_) return;

    auto self = shared_from_this();
    socket_.async_read_some(
        asio::buffer(chunk_),
        asio::bind_executor(
            strand_, [self](const boost::system::error_code& ec, std::size_t bytes) {
                if (self->closed_) return;
                if (ec) {
                    std::string reason = (ec == asio::error::eof)
                                             ? self->label() + " closed the connection"
                                             : self->label() + " read failed: " + ec.message();
                    if (self->decoder_.has_partial_message()) {
                        reason += " (" + std::to_string(self->decoder_.buffered_bytes()) +
                                  " bytes of an incomplete message discarded)";
                    }
                    self->close(reason);
                    return;
                }
                self->decoder_.append(self->chunk_.data(), bytes);
                if (!self->drain()) return;
                self->read_next();
            }));
}

bool TcpServer::Impl::Session::drain() {
    for (;;) {
        framing::Frame frame;
        std::string error;
        const auto status = decoder_.next(frame, &error);

        auto server = server_.lock();
        if (!server) {
            close(std::string());
            return false;
        }

        switch (status) {
            case framing::Decoded::NeedMore:
                return true;

            case framing::Decoded::Fatal:
                fail("protocol error from " + label() + ": " + error);
                return false;

            case framing::Decoded::Skipped:
                server->report_error(label() + ": " + error);
                if (hello_done_) server->touch(child_id_);
                break;

            case framing::Decoded::Frame: {
                if (!hello_done_) {
                    if (frame.type != MsgType::HELLO) {
                        fail("first frame from " + remote_ + " was " +
                             framing::name(frame.type) + ", expected HELLO");
                        return false;
                    }
                    std::string vocabulary;
                    net::split_hello(frame.payload, child_id_, vocabulary);
                    if (child_id_.empty()) {
                        fail("HELLO from " + remote_ + " carries an empty node_id");
                        return false;
                    }
                    const std::string& expected = server->options().vocabulary;
                    if (!expected.empty() && vocabulary != expected) {
                        fail("child '" + child_id_ + "' declares metrics vocabulary '" +
                             (vocabulary.empty() ? std::string("<none>") : vocabulary) +
                             "', this node speaks '" + expected + "'");
                        return false;
                    }
                    hello_done_ = true;
                    server->register_child(child_id_, shared_from_this(), remote_);
                    break;
                }
                if (frame.type == MsgType::HELLO) {
                    fail("a second HELLO from " + label());
                    return false;
                }
                server->touch(child_id_);
                server->deliver_message(child_id_, frame.type, frame.payload);
                break;
            }
        }
    }
}

void TcpServer::Impl::Session::deliver(const std::shared_ptr<const std::string>& frame) {
    auto self = shared_from_this();
    asio::post(strand_, [self, frame] {
        if (self->closed_) return;
        if (self->queue_.size() >= self->max_queued_) {
            self->queue_.pop_front();
            if (auto server = self->server_.lock()) {
                server->report_error("write queue for " + self->label() + " is full (" +
                                     std::to_string(self->max_queued_) +
                                     "), oldest frame discarded");
            }
        }
        self->queue_.push_back(frame);
        self->write_next();
    });
}

void TcpServer::Impl::Session::write_next() {
    if (closed_ || writing_ || queue_.empty()) return;

    in_flight_ = queue_.front();
    queue_.pop_front();
    writing_ = true;

    auto self = shared_from_this();
    asio::async_write(
        socket_, asio::buffer(*in_flight_),
        asio::bind_executor(strand_,
                            [self](const boost::system::error_code& ec, std::size_t) {
                                self->writing_   = false;
                                self->in_flight_ = nullptr;
                                if (self->closed_) return;
                                if (ec) {
                                    self->close(self->label() + " write failed: " + ec.message());
                                    return;
                                }
                                self->write_next();
                            }));
}

void TcpServer::Impl::Session::fail(const std::string& reason) {
    close(reason);
}

void TcpServer::Impl::Session::close(const std::string& reason) {
    if (closed_) return;
    closed_ = true;

    boost::system::error_code ignored;
    socket_.shutdown(tcp::socket::shutdown_both, ignored);
    socket_.close(ignored);
    queue_.clear();

    if (auto server = server_.lock()) {
        if (!reason.empty()) server->report_error(reason);
        server->unregister_child(child_id_, this);
    }
}


TcpServer::TcpServer(asio::io_context& ioc, ServerOptions opts, MessageHandler handler)
    : impl_(std::make_shared<Impl>(ioc, opts, std::move(handler))) {}

TcpServer::~TcpServer() {
    impl_->detach_handlers();
    impl_->stop();
}

void TcpServer::set_error_handler(ErrorHandler handler) {
    impl_->set_error_handler(std::move(handler));
}

void TcpServer::set_clock(Clock clock) { impl_->set_clock(std::move(clock)); }

bool TcpServer::start() { return impl_->start(); }
void TcpServer::stop()  { impl_->stop(); }

uint16_t TcpServer::local_port() const { return impl_->local_port(); }

std::vector<std::string> TcpServer::active_children() const { return impl_->active_children(); }
std::size_t TcpServer::active_child_count() const { return impl_->active_child_count(); }

std::vector<TcpServer::ChildInfo> TcpServer::children() const { return impl_->children(); }
std::size_t TcpServer::connection_count() const { return impl_->connection_count(); }

bool TcpServer::send_to(const std::string& child_id, MsgType type, const std::string& payload) {
    return impl_->send_to(child_id, type, payload);
}

std::size_t TcpServer::broadcast(MsgType type, const std::string& payload) {
    return impl_->broadcast(type, payload);
}

std::string TcpServer::last_error() const { return impl_->last_error(); }

} // namespace tbon

#include <gtest/gtest.h>

#include "support/Metrics.hpp"

#include <tbon/data/Packet.hpp>
#include <tbon/net/Framing.hpp>
#include <tbon/net/TcpClient.hpp>
#include <tbon/net/TcpServer.hpp>
#include <tbon/util/Logger.hpp>

#include <boost/asio.hpp>

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace tbon;

namespace asio = boost::asio;
using tcp = asio::ip::tcp;

namespace {

using namespace std::chrono_literals;

template <typename Predicate>
bool wait_for(Predicate predicate, std::chrono::milliseconds budget = 5000ms) {
    const auto deadline = std::chrono::steady_clock::now() + budget;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return predicate();
}

class Inbox {
public:
    struct Item {
        std::string child_id;
        MsgType     type;
        std::string payload;
    };

    void add(const std::string& child_id, MsgType type, const std::string& payload) {
        std::lock_guard<std::mutex> lock(mutex_);
        items_.push_back(Item{child_id, type, payload});
    }

    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return items_.size();
    }

    std::vector<Item> snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return items_;
    }

    std::size_t count_from(const std::string& child_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::size_t count = 0;
        for (const auto& item : items_) {
            if (item.child_id == child_id) ++count;
        }
        return count;
    }

private:
    mutable std::mutex mutex_;
    std::vector<Item>  items_;
};

class ErrorLog {
public:
    void add(const std::string& reason) {
        std::lock_guard<std::mutex> lock(mutex_);
        reasons_.push_back(reason);
    }

    bool contains(const std::string& needle) const {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& reason : reasons_) {
            if (reason.find(needle) != std::string::npos) return true;
        }
        return false;
    }

    std::string joined() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::string out;
        for (const auto& reason : reasons_) out += "\n  - " + reason;
        return out;
    }

private:
    mutable std::mutex       mutex_;
    std::vector<std::string> reasons_;
};

ClientOptions client_options(const std::string& node_id, uint16_t port) {
    ClientOptions options;
    options.node_id         = node_id;
    options.host            = "127.0.0.1";
    options.port            = port;
    options.backoff_initial = 20ms;
    options.backoff_max     = 80ms;
    return options;
}

ServerOptions server_options(uint16_t port = 0) {
    ServerOptions options;
    options.port = port;
    return options;
}

std::string leaf_payload(const std::string& node_id, double cpu) {
    LeafPacket packet;
    packet.values.assign(tsup::sys().size(), 0.0);
    packet.node_id      = node_id;
    packet.timestamp_ms = 1700000000000LL;
    packet.values[tsup::CPU] = cpu;
    packet.values[tsup::MEM] = 0.5;
    packet.values[tsup::RX]  = 0.25;
    packet.values[tsup::TX]  = 0.125;
    return packet.to_string(tsup::sys());
}

std::string raw_frame(uint8_t type, const std::string& body, uint32_t declared_length) {
    std::string out;
    out.push_back(static_cast<char>((declared_length >> 24) & 0xFF));
    out.push_back(static_cast<char>((declared_length >> 16) & 0xFF));
    out.push_back(static_cast<char>((declared_length >>  8) & 0xFF));
    out.push_back(static_cast<char>( declared_length        & 0xFF));
    out.push_back(static_cast<char>(type));
    out += body;
    return out;
}

std::string raw_frame(MsgType type, const std::string& body) {
    return raw_frame(static_cast<uint8_t>(type), body, static_cast<uint32_t>(body.size()));
}

class TcpFixture : public ::testing::Test {
protected:
    void SetUp() override {
        Logger::set_level(LogLevel::OFF);

        guard_.emplace(asio::make_work_guard(ioc_));
        thread_ = std::thread([this] { ioc_.run(); });
    }

    void TearDown() override {
        guard_.reset();
        ioc_.stop();
        if (thread_.joinable()) thread_.join();
        Logger::set_level(LogLevel::INFO);
    }


    uint16_t unused_port() {
        tcp::acceptor probe(ioc_, tcp::endpoint(tcp::v4(), 0));
        const uint16_t port = probe.local_endpoint().port();
        boost::system::error_code ignored;
        probe.close(ignored);
        return port;
    }

    tcp::socket raw_connect(uint16_t port) {
        tcp::socket socket(ioc_);
        socket.connect(tcp::endpoint(asio::ip::make_address("127.0.0.1"), port));
        return socket;
    }

    asio::io_context ioc_;
    std::optional<asio::executor_work_guard<asio::io_context::executor_type>> guard_;
    std::thread thread_;
};

// Round trip

TEST_F(TcpFixture, DeliversALeafPacketToTheServer) {
    auto inbox = std::make_shared<Inbox>();

    TcpServer server(ioc_, server_options(), [inbox](const std::string& child_id, MsgType type,
                                                     const std::string& payload) {
        inbox->add(child_id, type, payload);
    });
    ASSERT_TRUE(server.start()) << server.last_error();

    TcpClient client(ioc_, client_options("leaf-01", server.local_port()));
    client.connect();

    ASSERT_TRUE(wait_for([&] { return client.is_connected(); })) << client.last_error();
    ASSERT_TRUE(wait_for([&] { return server.active_child_count() == 1; }));

    const std::string payload = leaf_payload("leaf-01", 0.75);
    ASSERT_TRUE(client.send(MsgType::LEAF_SAMPLE, payload));

    ASSERT_TRUE(wait_for([&] { return inbox->size() == 1; })) << server.last_error();

    const auto items = inbox->snapshot();
    EXPECT_EQ(items[0].child_id, "leaf-01");
    EXPECT_EQ(items[0].type, MsgType::LEAF_SAMPLE);
    EXPECT_EQ(items[0].payload, payload);

    std::string error;
    const auto parsed = LeafPacket::from_string(items[0].payload, tsup::sys(), &error);
    ASSERT_TRUE(parsed.has_value()) << error;
    EXPECT_DOUBLE_EQ(parsed->values[tsup::CPU], 0.75);

    EXPECT_EQ(client.stats().sent, 1u);
    EXPECT_EQ(client.stats().dropped, 0u);
}

TEST_F(TcpFixture, DeliversAModelPacketDownstreamToTheChild) {
    auto received = std::make_shared<Inbox>();

    TcpServer server(ioc_, server_options(), [](const std::string&, MsgType, const std::string&) {});
    ASSERT_TRUE(server.start()) << server.last_error();

    TcpClient client(ioc_, client_options("inter-01", server.local_port()));
    client.set_message_handler([received](MsgType type, const std::string& payload) {
        received->add("parent", type, payload);
    });
    client.connect();

    ASSERT_TRUE(wait_for([&] { return server.active_child_count() == 1; }));

    ModelPacket model;
    model.version    = "eif-v3";
    model.onnx_bytes = std::vector<uint8_t>(200000, 0xAB);
    model.seal();
    const std::string payload = model.to_string();

    EXPECT_EQ(server.broadcast(MsgType::MODEL_UPDATE, payload), 1u);

    ASSERT_TRUE(wait_for([&] { return received->size() == 1; })) << client.last_error();

    const auto items = received->snapshot();
    EXPECT_EQ(items[0].type, MsgType::MODEL_UPDATE);

    std::string error;
    const auto parsed = ModelPacket::from_string(items[0].payload, &error);
    ASSERT_TRUE(parsed.has_value()) << error;
    EXPECT_EQ(parsed->version, "eif-v3");
    EXPECT_EQ(parsed->onnx_bytes.size(), model.onnx_bytes.size());
    EXPECT_TRUE(parsed->verify());
}

TEST_F(TcpFixture, SendsImmediateMessagesAheadOfQueuedPeriodicOnes) {
    auto inbox = std::make_shared<Inbox>();

    const uint16_t port = unused_port();

    ClientOptions options = client_options("inter-01", port);
    options.max_send_attempts   = 1000;   
    options.max_queued_messages = 32;

    TcpClient client(ioc_, options);
    client.connect();

    for (int i = 0; i < 5; ++i) {
        ASSERT_TRUE(client.send(MsgType::SUMMARY, "summary-" + std::to_string(i)));
    }
    ASSERT_TRUE(client.send(MsgType::ALERT, "critical", TcpClient::Priority::Immediate));

    TcpServer server(ioc_, server_options(port), [inbox](const std::string& child_id, MsgType type,
                                                         const std::string& payload) {
        inbox->add(child_id, type, payload);
    });
    ASSERT_TRUE(server.start()) << server.last_error();

    ASSERT_TRUE(wait_for([&] { return inbox->size() == 6; })) << client.last_error();

    const auto items = inbox->snapshot();
    EXPECT_EQ(items[0].type, MsgType::ALERT);
    EXPECT_EQ(items[0].payload, "critical");
    for (std::size_t i = 1; i < items.size(); ++i) {
        EXPECT_EQ(items[i].type, MsgType::SUMMARY) << "at " << i;
        EXPECT_EQ(items[i].payload, "summary-" + std::to_string(i - 1)) << "at " << i;
    }
}

// Reconnection 

TEST_F(TcpFixture, ReconnectsAfterTheServerGoesDown) {
    auto inbox = std::make_shared<Inbox>();
    auto handler = [inbox](const std::string& child_id, MsgType type, const std::string& payload) {
        inbox->add(child_id, type, payload);
    };

    uint16_t port = 0;
    {
        TcpServer first(ioc_, server_options(), handler);
        ASSERT_TRUE(first.start()) << first.last_error();
        port = first.local_port();

        TcpClient client(ioc_, client_options("leaf-01", port));
        client.connect();
        ASSERT_TRUE(wait_for([&] { return client.is_connected(); })) << client.last_error();
        ASSERT_TRUE(client.send(MsgType::LEAF_SAMPLE, leaf_payload("leaf-01", 0.1)));
        ASSERT_TRUE(wait_for([&] { return inbox->size() == 1; }));

        first.stop();
        ASSERT_TRUE(wait_for([&] { return !client.is_connected(); }));

        TcpServer second(ioc_, server_options(port), handler);
        ASSERT_TRUE(second.start()) << second.last_error();

        ASSERT_TRUE(wait_for([&] { return client.is_connected(); })) << client.last_error();
        ASSERT_TRUE(wait_for([&] { return second.active_child_count() == 1; }));


        ASSERT_TRUE(client.send(MsgType::LEAF_SAMPLE, leaf_payload("leaf-01", 0.9)));
        ASSERT_TRUE(wait_for([&] { return inbox->size() == 2; })) << client.last_error();

        const auto items = inbox->snapshot();
        EXPECT_EQ(items[1].child_id, "leaf-01");
        EXPECT_GE(client.stats().reconnects, 1u);
    }
}

TEST_F(TcpFixture, DiscardsQueuedPacketsAfterTheRetryLimit) {

    ClientOptions options  = client_options("leaf-01", unused_port());
    options.max_send_attempts = 3;

    TcpClient client(ioc_, options);
    client.connect();

    ASSERT_TRUE(client.send(MsgType::LEAF_SAMPLE, leaf_payload("leaf-01", 0.1)));
    ASSERT_TRUE(client.send(MsgType::LEAF_SAMPLE, leaf_payload("leaf-01", 0.2)));

    ASSERT_TRUE(wait_for([&] { return client.stats().queued == 0; })) << client.last_error();
    EXPECT_EQ(client.stats().dropped, 2u);
    EXPECT_EQ(client.stats().sent, 0u);
    EXPECT_FALSE(client.is_connected());
}

TEST_F(TcpFixture, BoundsTheSendQueueWhileTheParentIsUnreachable) {
    ClientOptions options       = client_options("leaf-01", unused_port());
    options.max_queued_messages = 4;
    options.max_send_attempts   = 1000;   

    TcpClient client(ioc_, options);
    client.connect();

    for (int i = 0; i < 10; ++i) {
        EXPECT_TRUE(client.send(MsgType::LEAF_SAMPLE, "sample-" + std::to_string(i)));
    }

    const auto stats = client.stats();
    EXPECT_LE(stats.queued, 4u);
    EXPECT_GE(stats.dropped, 6u);
    EXPECT_TRUE(client.last_error().find("queue full") != std::string::npos)
        << client.last_error();
}

TEST_F(TcpFixture, RefusesToSendAPayloadOverTheLimit) {
    ClientOptions options      = client_options("leaf-01", unused_port());
    options.max_message_bytes  = 1024;

    TcpClient client(ioc_, options);
    EXPECT_FALSE(client.send(MsgType::MODEL_UPDATE, std::string(2048, 'z')));
    EXPECT_EQ(client.stats().dropped, 1u);
    EXPECT_NE(client.last_error().find("limit"), std::string::npos) << client.last_error();
}

// Inactive children 

TEST_F(TcpFixture, MarksAChildInactiveAfterTheTimeout) {
    auto inbox = std::make_shared<Inbox>();
    auto now   = std::make_shared<std::atomic<long long>>(1000);

    ServerOptions options = server_options();
    options.child_timeout = 500ms;

    TcpServer server(ioc_, options, [inbox](const std::string& child_id, MsgType type,
                                            const std::string& payload) {
        inbox->add(child_id, type, payload);
    });
    server.set_clock([now] { return now->load(); });
    ASSERT_TRUE(server.start()) << server.last_error();

    TcpClient client(ioc_, client_options("leaf-01", server.local_port()));
    client.connect();

    ASSERT_TRUE(wait_for([&] { return server.active_child_count() == 1; }));
    ASSERT_TRUE(client.send(MsgType::LEAF_SAMPLE, leaf_payload("leaf-01", 0.4)));
    ASSERT_TRUE(wait_for([&] { return inbox->size() == 1; }));

    EXPECT_EQ(server.active_children().size(), 1u);

    now->store(1000 + 501);
    EXPECT_EQ(server.active_child_count(), 0u);

    const auto children = server.children();
    ASSERT_EQ(children.size(), 1u);
    EXPECT_EQ(children[0].child_id, "leaf-01");
    EXPECT_TRUE(children[0].connected);
    EXPECT_FALSE(children[0].active);

    ASSERT_TRUE(client.send(MsgType::LEAF_SAMPLE, leaf_payload("leaf-01", 0.6)));
    ASSERT_TRUE(wait_for([&] { return inbox->size() == 2; }));
    EXPECT_TRUE(wait_for([&] { return server.active_child_count() == 1; }));
}

TEST_F(TcpFixture, DropsAChildFromTheActiveSetWhenItDisconnects) {
    TcpServer server(ioc_, server_options(), [](const std::string&, MsgType, const std::string&) {});
    ASSERT_TRUE(server.start()) << server.last_error();

    {
        TcpClient client(ioc_, client_options("leaf-01", server.local_port()));
        client.connect();
        ASSERT_TRUE(wait_for([&] { return server.active_child_count() == 1; }));
    }

    EXPECT_TRUE(wait_for([&] { return server.active_child_count() == 0; }));
    EXPECT_TRUE(wait_for([&] { return server.connection_count() == 0; }));

    const auto children = server.children();
    ASSERT_EQ(children.size(), 1u);
    EXPECT_FALSE(children[0].connected);
}

// Malformed input 

TEST_F(TcpFixture, RejectsAMessageOverTheLimitAndKeepsServing) {
    auto inbox  = std::make_shared<Inbox>();
    auto errors = std::make_shared<ErrorLog>();

    ServerOptions options     = server_options();
    options.max_message_bytes = 1024;

    TcpServer server(ioc_, options, [inbox](const std::string& child_id, MsgType type,
                                            const std::string& payload) {
        inbox->add(child_id, type, payload);
    });
    server.set_error_handler([errors](const std::string& reason) { errors->add(reason); });
    ASSERT_TRUE(server.start()) << server.last_error();

    {
        tcp::socket rogue = raw_connect(server.local_port());
        asio::write(rogue, asio::buffer(raw_frame(MsgType::HELLO, "rogue-01")));
        ASSERT_TRUE(wait_for([&] { return server.active_child_count() == 1; }));

        const std::string bomb = raw_frame(static_cast<uint8_t>(MsgType::LEAF_SAMPLE), "", 100u * 1024 * 1024);
        boost::system::error_code ignored;
        asio::write(rogue, asio::buffer(bomb), ignored);

        EXPECT_TRUE(wait_for([&] { return errors->contains("exceeds"); })) << errors->joined();
        EXPECT_TRUE(wait_for([&] { return server.connection_count() == 0; }));
        EXPECT_EQ(inbox->size(), 0u);
    }

    TcpClient client(ioc_, client_options("leaf-02", server.local_port()));
    client.connect();
    ASSERT_TRUE(wait_for([&] { return client.is_connected(); })) << client.last_error();
    ASSERT_TRUE(client.send(MsgType::LEAF_SAMPLE, leaf_payload("leaf-02", 0.3)));
    ASSERT_TRUE(wait_for([&] { return inbox->size() == 1; })) << errors->joined();
    EXPECT_EQ(inbox->snapshot()[0].child_id, "leaf-02");
}

TEST_F(TcpFixture, DiscardsATruncatedMessage) {
    auto inbox  = std::make_shared<Inbox>();
    auto errors = std::make_shared<ErrorLog>();

    TcpServer server(ioc_, server_options(), [inbox](const std::string& child_id, MsgType type,
                                                     const std::string& payload) {
        inbox->add(child_id, type, payload);
    });
    server.set_error_handler([errors](const std::string& reason) { errors->add(reason); });
    ASSERT_TRUE(server.start()) << server.last_error();

    {
        tcp::socket rogue = raw_connect(server.local_port());
        asio::write(rogue, asio::buffer(raw_frame(MsgType::HELLO, "half-01")));
        ASSERT_TRUE(wait_for([&] { return server.active_child_count() == 1; }));

        asio::write(rogue, asio::buffer(raw_frame(static_cast<uint8_t>(MsgType::LEAF_SAMPLE),
                                                  std::string(16, 'x'), 512)));
        boost::system::error_code ignored;
        rogue.shutdown(tcp::socket::shutdown_both, ignored);
        rogue.close(ignored);
    }

    EXPECT_TRUE(wait_for([&] { return errors->contains("incomplete message"); })) << errors->joined();
    EXPECT_EQ(inbox->size(), 0u);
    EXPECT_TRUE(wait_for([&] { return server.connection_count() == 0; }));
}

TEST_F(TcpFixture, SkipsAnUnknownMessageTypeWithoutLosingTheStream) {
    auto inbox  = std::make_shared<Inbox>();
    auto errors = std::make_shared<ErrorLog>();

    TcpServer server(ioc_, server_options(), [inbox](const std::string& child_id, MsgType type,
                                                     const std::string& payload) {
        inbox->add(child_id, type, payload);
    });
    server.set_error_handler([errors](const std::string& reason) { errors->add(reason); });
    ASSERT_TRUE(server.start()) << server.last_error();

    tcp::socket peer = raw_connect(server.local_port());
    asio::write(peer, asio::buffer(raw_frame(MsgType::HELLO, "future-01")));

    std::string wire = raw_frame(0x7F, "a type this build does not know", 31);
    wire += raw_frame(MsgType::LEAF_SAMPLE, leaf_payload("future-01", 0.2));
    asio::write(peer, asio::buffer(wire));

    ASSERT_TRUE(wait_for([&] { return inbox->size() == 1; })) << errors->joined();
    EXPECT_TRUE(errors->contains("unknown message type")) << errors->joined();
    EXPECT_EQ(inbox->snapshot()[0].type, MsgType::LEAF_SAMPLE);
    EXPECT_EQ(server.connection_count(), 1u);

    boost::system::error_code ignored;
    peer.close(ignored);
}

TEST_F(TcpFixture, RejectsAConnectionThatSkipsTheHelloFrame) {
    auto inbox  = std::make_shared<Inbox>();
    auto errors = std::make_shared<ErrorLog>();

    TcpServer server(ioc_, server_options(), [inbox](const std::string& child_id, MsgType type,
                                                     const std::string& payload) {
        inbox->add(child_id, type, payload);
    });
    server.set_error_handler([errors](const std::string& reason) { errors->add(reason); });
    ASSERT_TRUE(server.start()) << server.last_error();

    tcp::socket peer = raw_connect(server.local_port());
    asio::write(peer, asio::buffer(raw_frame(MsgType::LEAF_SAMPLE, leaf_payload("ghost", 0.5))));

    EXPECT_TRUE(wait_for([&] { return errors->contains("expected HELLO"); })) << errors->joined();
    EXPECT_EQ(inbox->size(), 0u);
    EXPECT_TRUE(server.children().empty());

    boost::system::error_code ignored;
    peer.close(ignored);
}

// Concurrency 

TEST_F(TcpFixture, ServesSeveralChildrenAtOnce) {
    constexpr int kChildren = 8;
    constexpr int kMessages = 25;

    auto inbox = std::make_shared<Inbox>();

    TcpServer server(ioc_, server_options(), [inbox](const std::string& child_id, MsgType type,
                                                     const std::string& payload) {
        inbox->add(child_id, type, payload);
    });
    ASSERT_TRUE(server.start()) << server.last_error();

    std::vector<std::unique_ptr<TcpClient>> clients;
    for (int i = 0; i < kChildren; ++i) {
        const std::string id = "leaf-" + std::to_string(i);
        clients.push_back(std::make_unique<TcpClient>(ioc_, client_options(id, server.local_port())));
        clients.back()->connect();
    }

    ASSERT_TRUE(wait_for([&] {
        return server.active_child_count() == static_cast<std::size_t>(kChildren);
    }));

    for (int m = 0; m < kMessages; ++m) {
        for (int i = 0; i < kChildren; ++i) {
            ASSERT_TRUE(clients[static_cast<std::size_t>(i)]->send(
                MsgType::LEAF_SAMPLE, "leaf-" + std::to_string(i) + ":" + std::to_string(m)));
        }
    }

    ASSERT_TRUE(wait_for([&] {
        return inbox->size() == static_cast<std::size_t>(kChildren * kMessages);
    })) << "only " << inbox->size() << " of " << (kChildren * kMessages) << " arrived";

    // Every child is accounted for, and its stream arrived in order.
    const auto items = inbox->snapshot();
    for (int i = 0; i < kChildren; ++i) {
        const std::string id = "leaf-" + std::to_string(i);
        EXPECT_EQ(inbox->count_from(id), static_cast<std::size_t>(kMessages)) << id;

        int expected = 0;
        for (const auto& item : items) {
            if (item.child_id != id) continue;
            EXPECT_EQ(item.payload, id + ":" + std::to_string(expected));
            ++expected;
        }
    }

    for (const auto& client : clients) {
        EXPECT_EQ(client->stats().sent, static_cast<uint64_t>(kMessages));
        EXPECT_EQ(client->stats().dropped, 0u);
    }
}

TEST_F(TcpFixture, ReplacesTheOldSessionWhenAChildReconnectsWithTheSameId) {
    auto inbox = std::make_shared<Inbox>();

    TcpServer server(ioc_, server_options(), [inbox](const std::string& child_id, MsgType type,
                                                     const std::string& payload) {
        inbox->add(child_id, type, payload);
    });
    ASSERT_TRUE(server.start()) << server.last_error();

    TcpClient first(ioc_, client_options("leaf-01", server.local_port()));
    first.connect();
    ASSERT_TRUE(wait_for([&] { return server.active_child_count() == 1; }));

    TcpClient second(ioc_, client_options("leaf-01", server.local_port()));
    second.connect();
    ASSERT_TRUE(wait_for([&] { return second.is_connected(); })) << second.last_error();

    
    EXPECT_TRUE(wait_for([&] { return server.connection_count() == 1; }));
    EXPECT_EQ(server.children().size(), 1u);
    EXPECT_EQ(server.active_child_count(), 1u);

    ASSERT_TRUE(second.send(MsgType::LEAF_SAMPLE, leaf_payload("leaf-01", 0.8)));
    ASSERT_TRUE(wait_for([&] { return inbox->size() == 1; }));
}

} // namespace

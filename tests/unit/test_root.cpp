#include <gtest/gtest.h>

#include "support/Metrics.hpp"

#include <AlertStore.hpp>
#include <RootNode.hpp>
#include <tbon/util/Logger.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace tbon;
using nlohmann::json;

namespace {

constexpr long long kSomeTimestamp = 1755600000000LL;
constexpr std::size_t kNoWarning   = 0;


constexpr const char* kFullDevice = "/dev/full";

bool has_full_device() {
    std::ifstream in(kFullDevice);
    return in.good();
}

SummaryPacket make_summary(const std::string& node_id,
                           const char*        label = classification::kNormal,
                           double             score = -1.0) {
    SummaryPacket p;
    p.resize(tsup::sys().size());
    p.node_id         = node_id;
    p.timestamp_ms    = kSomeTimestamp;
    p.window_start_ms = kSomeTimestamp - 2000;
    p.window_end_ms   = kSomeTimestamp;
    p.child_count     = 3;
    p.population      = 3;
    p.values[tsup::CPU] = 0.4; p.maxima[tsup::CPU] = 0.9; p.minima[tsup::CPU] = 0.1;
    p.values[tsup::MEM] = 0.5; p.maxima[tsup::MEM] = 0.6; p.minima[tsup::MEM] = 0.2;
    p.values[tsup::RX] = 0.3; p.maxima[tsup::RX] = 0.7; p.minima[tsup::RX] = 0.0;
    p.values[tsup::TX] = 0.2; p.maxima[tsup::TX] = 0.4; p.minima[tsup::TX] = 0.1;
    p.anomaly_score  = score;
    p.classification = label;
    return p;
}

std::vector<std::string> read_lines(const std::string& path) {
    std::vector<std::string> lines;
    std::ifstream in(path, std::ios::binary);
    for (std::string line; std::getline(in, line); ) lines.push_back(line);
    return lines;
}


std::vector<json> read_records(const std::string& path) {
    std::vector<json> records;
    for (const auto& line : read_lines(path)) {
        json parsed = json::parse(line, nullptr, false);
        EXPECT_FALSE(parsed.is_discarded()) << "unparseable line: [" << line << "]";
        if (!parsed.is_discarded()) records.push_back(std::move(parsed));
    }
    return records;
}

class RootTest : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        path_ = ::testing::TempDir() + "tbon_" + info->name() + ".jsonl";
        std::remove(path_.c_str());
        Logger::set_level(LogLevel::OFF);
    }

    void TearDown() override {
        Logger::set_level(LogLevel::INFO);
        std::remove(path_.c_str());
    }

    Config root_config() const {
        Config cfg;
        cfg.node_id              = "root";
        cfg.listen_port          = 0;
        cfg.alert_log_path       = path_;
        cfg.alert_log_warn_bytes = kNoWarning;
        return cfg;
    }

    std::string path_;
};

} // namespace


// AlertStore: persistence round trip

TEST_F(RootTest, StoreWritesARecordThatCanBeReadBack) {
    AlertStore store(path_, kNoWarning, tsup::sys());
    std::string error;
    ASSERT_TRUE(store.open(&error)) << error;

    ASSERT_TRUE(store.record_summary(make_summary("intermediate-01")));
    store.close();

    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), 1u);

    const json& r = records[0];
    EXPECT_EQ(r["node_id"], "intermediate-01");
    EXPECT_EQ(r["kind"], alert_store::kSummaryKind);
    EXPECT_EQ(r["schema"], alert_store::kSchemaVersion);
    EXPECT_EQ(r["timestamp_ms"], kSomeTimestamp);
    EXPECT_EQ(r["child_count"], 3);
    EXPECT_DOUBLE_EQ(r["cpu_mean"].get<double>(), 0.4);
    EXPECT_DOUBLE_EQ(r["net_tx_min"].get<double>(), 0.1);
    EXPECT_TRUE(r.contains("recorded_ms"));
}


TEST_F(RootTest, StoreKeepsTheTrainerFieldsAtTheTopLevel) {
    AlertStore store(path_, kNoWarning, tsup::sys());
    ASSERT_TRUE(store.open());
    ASSERT_TRUE(store.record_summary(make_summary("intermediate-01")));
    store.close();

    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), 1u);
    for (const char* field : {"cpu_mean", "cpu_max", "cpu_min",
                              "mem_mean", "mem_max", "mem_min",
                              "net_rx_mean", "net_tx_mean"}) {
        EXPECT_TRUE(records[0].contains(field)) << "missing trainer input: " << field;
    }
}

TEST_F(RootTest, StoreStampsTheInjectedClock) {
    AlertStore store(path_, kNoWarning, tsup::sys());
    store.set_clock([] { return 1700000000123LL; });
    ASSERT_TRUE(store.open());
    ASSERT_TRUE(store.record_alert(make_summary("i-01", classification::kAlert, 0.95)));
    store.close();

    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0]["recorded_ms"], 1700000000123LL);
}

TEST_F(RootTest, StoreAppendsAcrossReopens) {
    {
        AlertStore store(path_, kNoWarning, tsup::sys());
        ASSERT_TRUE(store.open());
        ASSERT_TRUE(store.record_summary(make_summary("i-01")));
    }
    {
        AlertStore store(path_, kNoWarning, tsup::sys());
        ASSERT_TRUE(store.open());
        ASSERT_TRUE(store.record_summary(make_summary("i-02")));
    }

    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), 2u);
    EXPECT_EQ(records[0]["node_id"], "i-01");
    EXPECT_EQ(records[1]["node_id"], "i-02");
}

// AlertStore: the two natures 

TEST_F(RootTest, StoreMarksAlertsApartFromPeriodicSummaries) {
    AlertStore store(path_, kNoWarning, tsup::sys());
    ASSERT_TRUE(store.open());

    ASSERT_TRUE(store.record_summary(make_summary("i-01")));
    ASSERT_TRUE(store.record_alert(make_summary("i-01", classification::kAlert, 0.9)));
    ASSERT_TRUE(store.record_summary(make_summary("i-02")));
    store.close();

    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), 3u);
    EXPECT_EQ(records[0]["kind"], alert_store::kSummaryKind);
    EXPECT_EQ(records[1]["kind"], alert_store::kAlertKind);
    EXPECT_EQ(records[2]["kind"], alert_store::kSummaryKind);

    const auto stats = store.stats();
    EXPECT_EQ(stats.alerts, 1u);
    EXPECT_EQ(stats.summaries, 2u);
    EXPECT_EQ(stats.failed, 0u);
}


TEST_F(RootTest, StoreKeepsBothNaturesInOneFileInArrivalOrder) {
    AlertStore store(path_, kNoWarning, tsup::sys());
    ASSERT_TRUE(store.open());
    for (int i = 0; i < 4; ++i) {
        const bool alert = (i % 2) == 1;
        auto pkt = make_summary("i-0" + std::to_string(i));
        ASSERT_TRUE(alert ? store.record_alert(pkt) : store.record_summary(pkt));
    }
    store.close();

    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), 4u);
    for (std::size_t i = 0; i < records.size(); ++i) {
        EXPECT_EQ(records[i]["node_id"], "i-0" + std::to_string(i)) << "record " << i;
    }
}

// AlertStore: concurrency 

TEST_F(RootTest, StoreNeverSplitsALineUnderConcurrentWriters) {
    constexpr int kWriters       = 8;
    constexpr int kPerWriter     = 200;

    AlertStore store(path_, kNoWarning, tsup::sys());
    ASSERT_TRUE(store.open());

    std::vector<std::thread> writers;
    writers.reserve(kWriters);
    for (int w = 0; w < kWriters; ++w) {
        writers.emplace_back([&store, w] {
            const std::string id = "writer-" + std::to_string(w);
            for (int i = 0; i < kPerWriter; ++i) {
                const bool alert = (i % 5) == 0;
                auto pkt = make_summary(id);
                if (alert) {
                    store.record_alert(pkt);
                } else {
                    store.record_summary(pkt);
                }
            }
        });
    }
    for (auto& t : writers) t.join();
    store.close();

    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), static_cast<std::size_t>(kWriters * kPerWriter));

    std::map<std::string, int> per_writer;
    for (const auto& r : records) {
        ASSERT_TRUE(r.contains("node_id"));
        ++per_writer[r["node_id"].get<std::string>()];
    }
    ASSERT_EQ(per_writer.size(), static_cast<std::size_t>(kWriters));
    for (const auto& [id, count] : per_writer) {
        EXPECT_EQ(count, kPerWriter) << "writer " << id << " lost or duplicated records";
    }

    const auto stats = store.stats();
    EXPECT_EQ(stats.alerts + stats.summaries,
              static_cast<uint64_t>(kWriters * kPerWriter));
    EXPECT_EQ(stats.failed, 0u);
}

TEST_F(RootTest, StoreEscapesNewlinesInsideAField) {
    AlertStore store(path_, kNoWarning, tsup::sys());
    ASSERT_TRUE(store.open());
    ASSERT_TRUE(store.record_summary(make_summary("bad\nid\nwith\nnewlines")));
    store.close();

    EXPECT_EQ(read_lines(path_).size(), 1u);
    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0]["node_id"], "bad\nid\nwith\nnewlines");
}

// AlertStore: failure 

TEST_F(RootTest, StoreRefusesToOpenAnUnreachablePath) {
    const std::string bad = ::testing::TempDir() + "tbon_no_such_dir/alerts.jsonl";
    AlertStore store(bad, kNoWarning, tsup::sys());

    std::string error;
    EXPECT_FALSE(store.open(&error));
    EXPECT_FALSE(store.is_open());
    EXPECT_NE(error.find(bad), std::string::npos)
        << "the reason should name the path: [" << error << "]";
}

TEST_F(RootTest, StoreReportsAWriteFailureInsteadOfThrowing) {
    if (!has_full_device()) GTEST_SKIP() << "no " << kFullDevice << " on this system";

    AlertStore store(kFullDevice, kNoWarning, tsup::sys());
    ASSERT_TRUE(store.open()) << "/dev/full opens fine, it only refuses writes";

    EXPECT_FALSE(store.record_summary(make_summary("i-01")));

    const auto stats = store.stats();
    EXPECT_EQ(stats.failed, 1u);
    EXPECT_EQ(stats.summaries, 0u);
    EXPECT_FALSE(store.last_error().empty());
}


TEST_F(RootTest, StoreRecoversOnceThePathBecomesWritable) {
    namespace fs = std::filesystem;

    const fs::path dir  = fs::path(::testing::TempDir()) / "tbon_late_dir";
    const fs::path file = dir / "alerts.jsonl";
    fs::remove_all(dir);

    AlertStore store(file.string(), kNoWarning, tsup::sys());
    EXPECT_FALSE(store.open());
    EXPECT_FALSE(store.record_summary(make_summary("i-01")));
    EXPECT_EQ(store.stats().failed, 1u);

    ASSERT_TRUE(fs::create_directories(dir));

    EXPECT_TRUE(store.record_summary(make_summary("i-02")));
    store.close();

    const auto records = read_records(file.string());
    ASSERT_EQ(records.size(), 1u) << "only the record written after recovery survives";
    EXPECT_EQ(records[0]["node_id"], "i-02");

    fs::remove_all(dir);
}

// RootNode: routing 

TEST_F(RootTest, NodePersistsAnAlertAsAnAlert) {
    RootNode node(root_config(), tsup::sys());
    std::string error;
    ASSERT_TRUE(node.start(&error)) << error;

    const auto pkt = make_summary("intermediate-01", classification::kAlert, 0.95);
    node.handle_message("intermediate-01", MsgType::ALERT, pkt.to_string(tsup::sys()));
    node.store().close();

    EXPECT_EQ(node.stats().alerts_recorded, 1u);
    EXPECT_EQ(node.stats().summaries_recorded, 0u);

    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0]["kind"], alert_store::kAlertKind);
    EXPECT_DOUBLE_EQ(records[0]["anomaly_score"].get<double>(), 0.95);
}

TEST_F(RootTest, NodePersistsAPeriodicSummaryAsASummary) {
    RootNode node(root_config(), tsup::sys());
    ASSERT_TRUE(node.start());

    const auto pkt = make_summary("intermediate-01", classification::kNormal, 0.2);
    node.handle_message("intermediate-01", MsgType::SUMMARY, pkt.to_string(tsup::sys()));
    node.store().close();

    EXPECT_EQ(node.stats().summaries_recorded, 1u);
    EXPECT_EQ(node.stats().alerts_recorded, 0u);

    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0]["kind"], alert_store::kSummaryKind);
}


TEST_F(RootTest, NodeTrustsTheClassificationOverTheMessageType) {
    RootNode node(root_config(), tsup::sys());
    ASSERT_TRUE(node.start());

    const auto pkt = make_summary("intermediate-01", classification::kAlert, 0.99);
    node.handle_message("intermediate-01", MsgType::SUMMARY, pkt.to_string(tsup::sys()));
    node.store().close();

    EXPECT_EQ(node.stats().alerts_recorded, 1u);

    const auto records = read_records(path_);
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0]["kind"], alert_store::kAlertKind);
}


TEST_F(RootTest, NodeRecordsUnclassifiedWarmUpTrafficAsSummaries) {
    RootNode node(root_config(), tsup::sys());
    ASSERT_TRUE(node.start());

    for (int i = 0; i < 50; ++i) {
        const auto pkt = make_summary("intermediate-01", classification::kNormal, -1.0);
        node.handle_message("intermediate-01", MsgType::SUMMARY, pkt.to_string(tsup::sys()));
    }
    node.store().close();

    EXPECT_EQ(node.stats().summaries_recorded, 50u);
    EXPECT_EQ(node.stats().alerts_recorded, 0u);
    EXPECT_EQ(read_records(path_).size(), 50u);
}

TEST_F(RootTest, NodeRejectsAMalformedPayloadWithoutDying) {
    RootNode node(root_config(), tsup::sys());
    ASSERT_TRUE(node.start());

    node.handle_message("intermediate-01", MsgType::SUMMARY, "{not json");
    node.handle_message("intermediate-01", MsgType::ALERT, R"({"node_id":""})");
    node.store().close();

    EXPECT_EQ(node.stats().rejected, 2u);
    EXPECT_EQ(node.stats().alerts_recorded, 0u);
    EXPECT_EQ(node.stats().summaries_recorded, 0u);
    EXPECT_TRUE(read_lines(path_).empty());
}

TEST_F(RootTest, NodeRejectsAMessageTravellingTowardsTheRoot) {
    RootNode node(root_config(), tsup::sys());
    ASSERT_TRUE(node.start());

    node.handle_message("intermediate-01", MsgType::LEAF_SAMPLE, "{}");
    node.handle_message("intermediate-01", MsgType::MODEL_UPDATE, "{}");
    node.store().close();

    EXPECT_EQ(node.stats().unexpected, 2u);
    EXPECT_EQ(node.stats().rejected, 0u);
    EXPECT_TRUE(read_lines(path_).empty());
}

//  RootNode: refusing to run without persistence 

TEST_F(RootTest, NodeRefusesToStartWhenItCannotPersist) {
    Config cfg = root_config();
    cfg.alert_log_path = ::testing::TempDir() + "tbon_no_such_dir/alerts.jsonl";

    RootNode node(cfg, tsup::sys());
    std::string error;
    EXPECT_FALSE(node.start(&error));
    EXPECT_NE(error.find("alerts.jsonl"), std::string::npos)
        << "the reason should name the file: [" << error << "]";
}

TEST_F(RootTest, NodeCountsRecordsLostToAWriteFailure) {
    if (!has_full_device()) GTEST_SKIP() << "no " << kFullDevice << " on this system";

    Config cfg = root_config();
    cfg.alert_log_path = kFullDevice;

    RootNode node(cfg, tsup::sys());
    ASSERT_TRUE(node.start());

    const auto pkt = make_summary("intermediate-01", classification::kAlert, 0.9);
    node.handle_message("intermediate-01", MsgType::ALERT, pkt.to_string(tsup::sys()));

    EXPECT_EQ(node.stats().persist_failures, 1u);
    EXPECT_EQ(node.stats().alerts_recorded, 0u)
        << "a record that was not persisted must not be counted as recorded";
}

//  RootNode: model distribution 

TEST_F(RootTest, NodeRefusesToPublishAModelItCannotRead) {
    RootNode node(root_config(), tsup::sys());
    ASSERT_TRUE(node.start());

    std::string error;
    EXPECT_FALSE(node.publish_model(::testing::TempDir() + "tbon_no_such.onnx", &error));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(node.stats().models_published, 0u);
}

TEST_F(RootTest, NodeRefusesToPublishAModelTooBigForTheWire) {
    Config cfg = root_config();
    cfg.max_message_bytes = 1024;

    const std::string model = ::testing::TempDir() + "tbon_big.onnx";
    {
        std::ofstream out(model, std::ios::binary);
        out << std::string(4096, 'x');
    }

    RootNode node(cfg, tsup::sys());
    ASSERT_TRUE(node.start());

    std::string error;
    EXPECT_FALSE(node.publish_model(model, &error));
    EXPECT_NE(error.find("max_message_bytes"), std::string::npos)
        << "the reason should name the limit: [" << error << "]";

    std::remove(model.c_str());
}
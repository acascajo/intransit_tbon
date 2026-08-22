#include <gtest/gtest.h>

#include <tbon/util/Config.hpp>
#include <tbon/util/Logger.hpp>

#include <cstdio>
#include <fstream>
#include <string>

using namespace tbon;
using nlohmann::json;

namespace {


::testing::AssertionResult mentions(const std::string& text, const std::string& needle) {
    if (text.find(needle) != std::string::npos) return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure()
           << "reason [" << text << "] does not mention [" << needle << "]";
}

#define EXPECT_MENTIONS(text, needle) EXPECT_TRUE(mentions((text), (needle)))


json minimal_leaf() {
    return json{{"node_id", "leaf-01"},
                {"parent_host", "10.0.0.1"},
                {"parent_port", 9000},
                {"net_max_bps", 1000000000}};
}

json minimal_intermediate() {
    return json{{"node_id", "intermediate-01"},
                {"parent_host", "10.0.0.1"},
                {"parent_port", 9000},
                {"expected_children", 4},
                {"net_max_bps", 1000000000}};
}

json minimal_root() {
    return json{{"node_id", "root"}};
}

Config accept(const json& j, NodeRole role) {
    std::string error;
    auto cfg = Config::from_json(j, role, &error);
    EXPECT_TRUE(cfg.has_value()) << "unexpectedly rejected: " << error;
    return cfg.value_or(Config{});
}


std::string reject(const json& j, NodeRole role) {
    std::string error = "<no reason reported>";
    const auto cfg = Config::from_json(j, role, &error);
    EXPECT_FALSE(cfg.has_value()) << "unexpectedly accepted";
    return error;
}

std::string reject_leaf_with(const char* key, const json& value) {
    json j = minimal_leaf();
    j[key] = value;
    return reject(j, NodeRole::Leaf);
}

std::string write_temp(const std::string& name, const std::string& content) {
    const std::string path = ::testing::TempDir() + name;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << content;
    return path;
}

} // namespace


// parsing 

TEST(Config, ReadsEveryFieldOfAFullConfiguration) {
    const json j = {
        {"node_id", "intermediate-07"},
        {"parent_host", "192.168.1.1"},
        {"parent_port", 9100},
        {"listen_port", 9200},
        {"net_iface", "eth1"},
        {"net_max_bps", 10000000000},
        {"sample_interval_ms", 250},
        {"expected_children", 8},
        {"window_timeout_ms", 1500},
        {"report_interval_s", 60},
        {"theta_warning", 0.4},
        {"theta_alert", 0.9},
        {"max_message_bytes", 1048576},
        {"reconnect_backoff_initial_ms", 250},
        {"reconnect_backoff_max_ms", 10000},
        {"max_send_attempts", 5},
        {"max_queued_messages", 128},
        {"child_timeout_ms", 7000},
        {"max_queued_per_child", 16},
        {"model_path", "models/other.onnx"},
        {"alert_log_path", "logs/other.jsonl"},
        {"log_level", "DEBUG"},
        {"log_file", "logs/other.log"},
        {"log_max_bytes", 4096},
        {"log_max_files", 3},
        {"log_console", false},
    };

    const Config c = accept(j, NodeRole::Intermediate);

    EXPECT_EQ(c.node_id, "intermediate-07");
    EXPECT_EQ(c.parent_host, "192.168.1.1");
    EXPECT_EQ(c.parent_port, 9100);
    EXPECT_EQ(c.listen_port, 9200);
    EXPECT_EQ(c.net_iface, "eth1");
    EXPECT_EQ(c.sample_interval.count(), 250);
    EXPECT_EQ(c.expected_children, 8);
    EXPECT_EQ(c.window_timeout.count(), 1500);
    EXPECT_EQ(c.report_interval.count(), 60);
    EXPECT_DOUBLE_EQ(c.theta_warning, 0.4);
    EXPECT_DOUBLE_EQ(c.theta_alert, 0.9);
    EXPECT_EQ(c.max_message_bytes, 1048576u);
    EXPECT_EQ(c.reconnect_backoff_initial.count(), 250);
    EXPECT_EQ(c.reconnect_backoff_max.count(), 10000);
    EXPECT_EQ(c.max_send_attempts, 5);
    EXPECT_EQ(c.max_queued_messages, 128u);
    EXPECT_EQ(c.child_timeout.count(), 7000);
    EXPECT_EQ(c.max_queued_per_child, 16u);
    EXPECT_EQ(c.model_path, "models/other.onnx");
    EXPECT_EQ(c.alert_log_path, "logs/other.jsonl");
    EXPECT_EQ(c.log_level, LogLevel::DEBUG);
    EXPECT_EQ(c.log_file, "logs/other.log");
    EXPECT_EQ(c.log_max_bytes, 4096u);
    EXPECT_EQ(c.log_max_files, 3);
    EXPECT_FALSE(c.log_console);
}

TEST(Config, LeavesOmittedFieldsAtTheirStructDefault) {
    const Config c = accept(minimal_leaf(), NodeRole::Leaf);
    const Config defaults;

    EXPECT_EQ(c.net_iface, defaults.net_iface);
    EXPECT_EQ(c.sample_interval, defaults.sample_interval);
    EXPECT_EQ(c.window_timeout, defaults.window_timeout);
    EXPECT_EQ(c.report_interval, defaults.report_interval);
    EXPECT_DOUBLE_EQ(c.theta_warning, defaults.theta_warning);
    EXPECT_DOUBLE_EQ(c.theta_alert, defaults.theta_alert);
    EXPECT_EQ(c.max_message_bytes, defaults.max_message_bytes);
    EXPECT_EQ(c.reconnect_backoff_initial, defaults.reconnect_backoff_initial);
    EXPECT_EQ(c.reconnect_backoff_max, defaults.reconnect_backoff_max);
    EXPECT_EQ(c.max_send_attempts, defaults.max_send_attempts);
    EXPECT_EQ(c.max_queued_messages, defaults.max_queued_messages);
    EXPECT_EQ(c.child_timeout, defaults.child_timeout);
    EXPECT_EQ(c.max_queued_per_child, defaults.max_queued_per_child);
    EXPECT_EQ(c.model_path, defaults.model_path);
    EXPECT_EQ(c.alert_log_path, defaults.alert_log_path);
    EXPECT_EQ(c.log_level, defaults.log_level);
    EXPECT_EQ(c.log_file, defaults.log_file);
    EXPECT_TRUE(c.log_console);
}

TEST(Config, IgnoresUnknownFields) {
    json j = minimal_leaf();
    j["a_field_from_a_future_version"] = 42;
    j["another_one"] = json{{"nested", true}};

    const Config c = accept(j, NodeRole::Leaf);
    EXPECT_EQ(c.node_id, "leaf-01");
}

TEST(Config, AcceptsAnEmptyNetIfaceAsAggregateEveryInterface) {
    json j = minimal_leaf();
    j["net_iface"] = "";
    EXPECT_EQ(accept(j, NodeRole::Leaf).net_iface, "");
}

TEST(Config, ParsesLogLevelsCaseInsensitively) {
    json j = minimal_leaf();
    j["log_level"] = "warn";
    EXPECT_EQ(accept(j, NodeRole::Leaf).log_level, LogLevel::WARN);
    j["log_level"] = "Off";
    EXPECT_EQ(accept(j, NodeRole::Leaf).log_level, LogLevel::OFF);
}

TEST(Config, RejectsAnUnknownLogLevel) {
    EXPECT_MENTIONS(reject_leaf_with("log_level", "verbose"), "log_level");
}

TEST(Config, RejectsSomethingThatIsNotAnObject) {
    std::string error;
    EXPECT_FALSE(Config::from_json(json::array({1, 2}), NodeRole::Leaf, &error).has_value());
    EXPECT_MENTIONS(error, "not a JSON object");
}


// required vs. defaulted, per role

TEST(Config, RejectsAMissingNodeId) {
    json j = minimal_leaf();
    j.erase("node_id");
    const std::string error = reject(j, NodeRole::Leaf);
    EXPECT_MENTIONS(error, "node_id");
    EXPECT_MENTIONS(error, "required");
}

TEST(Config, RejectsAMissingParentOnALeaf) {
    json j = minimal_leaf();
    j.erase("parent_host");
    EXPECT_MENTIONS(reject(j, NodeRole::Leaf), "parent_host");

    j = minimal_leaf();
    j.erase("parent_port");
    EXPECT_MENTIONS(reject(j, NodeRole::Leaf), "parent_port");
}

TEST(Config, RejectsAMissingNetMaxBpsOnALeaf) {
    json j = minimal_leaf();
    j.erase("net_max_bps");
    const std::string error = reject(j, NodeRole::Leaf);
    EXPECT_MENTIONS(error, "net_max_bps");
    EXPECT_MENTIONS(error, "required");
}

TEST(Config, RejectsANetMaxBpsThatCannotBeARate) {
    EXPECT_MENTIONS(reject_leaf_with("net_max_bps", 0), "net_max_bps");
    EXPECT_MENTIONS(reject_leaf_with("net_max_bps", -1000), "net_max_bps");
    EXPECT_MENTIONS(reject_leaf_with("net_max_bps", "1Gbps"), "net_max_bps");
}

TEST(Config, ReadsANetMaxBpsBeyondThirtyTwoBits) {
    json j = minimal_leaf();
    j["net_max_bps"] = 10000000000LL;   // 10 Gbit/s
    EXPECT_EQ(accept(j, NodeRole::Leaf).net_max_bps, 10000000000LL);
}

TEST(Config, AcceptsARootWithoutANetMaxBps) {
    EXPECT_EQ(accept(minimal_root(), NodeRole::Root).net_max_bps, 0);
}

TEST(Config, RejectsAnIntermediateWithoutANetMaxBps) {
    json j = minimal_intermediate();
    j.erase("net_max_bps");
    EXPECT_MENTIONS(reject(j, NodeRole::Intermediate), "net_max_bps");
}

TEST(Config, RejectsAMissingParentOnAnIntermediate) {
    json j = minimal_intermediate();
    j.erase("parent_host");
    EXPECT_MENTIONS(reject(j, NodeRole::Intermediate), "parent_host");
}

TEST(Config, AcceptsARootWithoutAParent) {
    const Config c = accept(minimal_root(), NodeRole::Root);
    EXPECT_EQ(c.node_id, "root");
    EXPECT_TRUE(c.parent_host.empty());
}

TEST(Config, RejectsAParentInARootConfiguration) {
    json j = minimal_root();
    j["parent_host"] = "10.0.0.1";
    const std::string error = reject(j, NodeRole::Root);
    EXPECT_MENTIONS(error, "parent_host");
    EXPECT_MENTIONS(error, "root");
}

TEST(Config, RejectsChildSettingsInALeafConfiguration) {
    EXPECT_MENTIONS(reject_leaf_with("listen_port", 9000), "listen_port");
    EXPECT_MENTIONS(reject_leaf_with("expected_children", 2), "expected_children");
}

TEST(Config, RejectsAMissingExpectedChildrenOnAnIntermediate) {
    json j = minimal_intermediate();
    j.erase("expected_children");
    const std::string error = reject(j, NodeRole::Intermediate);
    EXPECT_MENTIONS(error, "expected_children");
    EXPECT_MENTIONS(error, "required");
}

TEST(Config, RejectsExpectedChildrenBelowOneOnAnIntermediate) {
    json j = minimal_intermediate();
    j["expected_children"] = 0;
    EXPECT_MENTIONS(reject(j, NodeRole::Intermediate), "expected_children");
}

TEST(Config, AcceptsARootWithoutExpectedChildren) {
    EXPECT_EQ(accept(minimal_root(), NodeRole::Root).expected_children, 0);
}


// types

TEST(Config, RejectsAFieldOfTheWrongType) {
    EXPECT_MENTIONS(reject_leaf_with("sample_interval_ms", "1000"), "sample_interval_ms");
    EXPECT_MENTIONS(reject_leaf_with("node_id", 7), "not a string");
    EXPECT_MENTIONS(reject_leaf_with("log_console", "yes"), "not a boolean");
    EXPECT_MENTIONS(reject_leaf_with("theta_warning", "0.5"), "not a number");
}

TEST(Config, RejectsAFractionalValueWhereAnIntegerIsRequired) {
    EXPECT_MENTIONS(reject_leaf_with("sample_interval_ms", 1.5), "not an integer");
}


// semantic validation

TEST(Config, RejectsThresholdsOutsideTheOpenUnitInterval) {
    EXPECT_MENTIONS(reject_leaf_with("theta_warning", 0.0), "theta_warning");
    EXPECT_MENTIONS(reject_leaf_with("theta_warning", -0.1), "theta_warning");
    EXPECT_MENTIONS(reject_leaf_with("theta_alert",   1.0), "theta_alert");
    EXPECT_MENTIONS(reject_leaf_with("theta_alert",   1.5), "theta_alert");
}

TEST(Config, RejectsAWarningThresholdNotBelowTheAlertThreshold) {
    json j = minimal_leaf();
    j["theta_warning"] = 0.9;
    j["theta_alert"]   = 0.4;
    EXPECT_MENTIONS(reject(j, NodeRole::Leaf), "theta_warning");


    j["theta_warning"] = 0.6;
    j["theta_alert"]   = 0.6;
    EXPECT_MENTIONS(reject(j, NodeRole::Leaf), "theta_alert");
}

TEST(Config, RejectsNonPositiveIntervals) {
    EXPECT_MENTIONS(reject_leaf_with("sample_interval_ms", 0), "sample_interval_ms");
    EXPECT_MENTIONS(reject_leaf_with("window_timeout_ms",  0), "window_timeout_ms");
    EXPECT_MENTIONS(reject_leaf_with("report_interval_s",  0), "report_interval_s");
    EXPECT_MENTIONS(reject_leaf_with("child_timeout_ms",   0), "child_timeout_ms");
    EXPECT_MENTIONS(reject_leaf_with("reconnect_backoff_initial_ms", 0), "reconnect_backoff_initial_ms");
}

TEST(Config, RejectsNegativeDurations) {
    const std::string error = reject_leaf_with("sample_interval_ms", -1000);
    EXPECT_MENTIONS(error, "sample_interval_ms");
    EXPECT_MENTIONS(error, "negative");
}

TEST(Config, RejectsAReportIntervalShorterThanTheAggregationWindow) {
    json j = minimal_intermediate();
    j["window_timeout_ms"] = 5000;
    j["report_interval_s"] = 2;   // 2000 ms < 5000 ms
    const std::string error = reject(j, NodeRole::Intermediate);
    EXPECT_MENTIONS(error, "report_interval_s");
    EXPECT_MENTIONS(error, "window_timeout_ms");
}

TEST(Config, AcceptsAReportIntervalEqualToTheWindow) {
    json j = minimal_intermediate();
    j["window_timeout_ms"] = 5000;
    j["report_interval_s"] = 5;
    EXPECT_EQ(accept(j, NodeRole::Intermediate).report_interval.count(), 5);
}

TEST(Config, RejectsQueueAndRetryLimitsOfZero) {
    EXPECT_MENTIONS(reject_leaf_with("max_send_attempts",    0), "max_send_attempts");
    EXPECT_MENTIONS(reject_leaf_with("max_queued_messages",  0), "max_queued_messages");
    EXPECT_MENTIONS(reject_leaf_with("max_queued_per_child", 0), "max_queued_per_child");
}

TEST(Config, RejectsAMessageLimitThatCannotHoldAPacket) {
    EXPECT_MENTIONS(reject_leaf_with("max_message_bytes", 0), "max_message_bytes");
    EXPECT_MENTIONS(reject_leaf_with("max_message_bytes", 100), "max_message_bytes");
}

TEST(Config, RejectsAMessageLimitLargerThanAnyModelWouldBe) {
    EXPECT_MENTIONS(reject_leaf_with("max_message_bytes", 4294967295LL), "max_message_bytes");
}

TEST(Config, RejectsABackoffCeilingBelowTheInitialBackoff) {
    json j = minimal_leaf();
    j["reconnect_backoff_initial_ms"] = 5000;
    j["reconnect_backoff_max_ms"]     = 1000;
    EXPECT_MENTIONS(reject(j, NodeRole::Leaf), "reconnect_backoff_max_ms");
}

TEST(Config, RejectsPortsOutsideTheSixteenBitRange) {
    EXPECT_MENTIONS(reject_leaf_with("parent_port", 0), "parent_port");
    EXPECT_MENTIONS(reject_leaf_with("parent_port", 65536), "parent_port");
    EXPECT_MENTIONS(reject_leaf_with("parent_port", -1), "parent_port");
}

TEST(Config, RejectsANodeIdThatWouldNotSurviveALogLineOrAHelloFrame) {
    EXPECT_MENTIONS(reject_leaf_with("node_id", ""), "empty");
    EXPECT_MENTIONS(reject_leaf_with("node_id", "leaf 01"), "node_id");
    EXPECT_MENTIONS(reject_leaf_with("node_id", "leaf\n01"), "node_id");
    EXPECT_MENTIONS(reject_leaf_with("node_id", std::string(65, 'x')), "node_id");
}

TEST(Config, RejectsEmptyPathsWhereTheRoleNeedsThem) {
    json j = minimal_root();
    j["alert_log_path"] = "";
    EXPECT_MENTIONS(reject(j, NodeRole::Root), "alert_log_path");

    j = minimal_intermediate();
    j["model_path"] = "";
    EXPECT_MENTIONS(reject(j, NodeRole::Intermediate), "model_path");
}

TEST(Config, RejectsARotationSizeTooSmallToBeUseful) {
    json j = minimal_leaf();
    j["log_file"]      = "logs/leaf.log";
    j["log_max_bytes"] = 100;
    EXPECT_MENTIONS(reject(j, NodeRole::Leaf), "log_max_bytes");
}

TEST(Config, AcceptsARotationSizeOfZeroAsNeverRotate) {
    json j = minimal_leaf();
    j["log_file"]      = "logs/leaf.log";
    j["log_max_bytes"] = 0;
    EXPECT_EQ(accept(j, NodeRole::Leaf).log_max_bytes, 0u);
}


// from_file 

TEST(ConfigFile, ReportsAMissingFileWithoutThrowing) {
    std::string error;
    const auto cfg = Config::from_file(::testing::TempDir() + "does_not_exist.json",
                                       NodeRole::Leaf, &error);
    EXPECT_FALSE(cfg.has_value());
    EXPECT_MENTIONS(error, "does_not_exist.json");
}

TEST(ConfigFile, ReportsMalformedJsonWithThePath) {
    const std::string path = write_temp("tbon_bad.json", "{ \"node_id\": ");
    std::string error;
    EXPECT_FALSE(Config::from_file(path, NodeRole::Leaf, &error).has_value());
    EXPECT_MENTIONS(error, "malformed JSON");
    EXPECT_MENTIONS(error, path);
    std::remove(path.c_str());
}

TEST(ConfigFile, PrefixesAFieldErrorWithThePath) {
    const std::string path = write_temp("tbon_incomplete.json", "{ \"node_id\": \"leaf-01\" }");
    std::string error;
    EXPECT_FALSE(Config::from_file(path, NodeRole::Leaf, &error).has_value());
    EXPECT_MENTIONS(error, path);
    EXPECT_MENTIONS(error, "parent_host");
    std::remove(path.c_str());
}

TEST(ConfigFile, AcceptsCommentsInAConfigFile) {
    const std::string path = write_temp("tbon_commented.json",
                                        "{\n"
                                        "  // the node this file belongs to\n"
                                        "  \"node_id\": \"leaf-09\",\n"
                                        "  \"parent_host\": \"10.0.0.1\",\n"
                                        "  \"parent_port\": 9000, /* inline */\n"
                                        "  \"net_max_bps\": 1000000000\n"
                                        "}\n");
    std::string error;
    const auto cfg = Config::from_file(path, NodeRole::Leaf, &error);
    ASSERT_TRUE(cfg.has_value()) << error;
    EXPECT_EQ(cfg->node_id, "leaf-09");
    std::remove(path.c_str());
}


TEST(ConfigFile, ParsesTheShippedConfigurations) {
    const std::string dir = TBON_CONFIG_DIR;
    std::string error;

    const auto leaf = Config::from_file(dir + "/leaf.json", NodeRole::Leaf, &error);
    ASSERT_TRUE(leaf.has_value()) << error;
    EXPECT_EQ(leaf->net_iface, "") << "the shipped leaf must aggregate every interface";

    const auto inter = Config::from_file(dir + "/intermediate.json",
                                         NodeRole::Intermediate, &error);
    ASSERT_TRUE(inter.has_value()) << error;

    const auto root = Config::from_file(dir + "/root.json", NodeRole::Root, &error);
    ASSERT_TRUE(root.has_value()) << error;
}


// configure_logging 

TEST(ConfigLogging, AppliesTheLevelToTheProcessLogger) {
    const LogLevel previous = Logger::level();

    json j = minimal_leaf();
    j["log_level"]   = "ERROR";
    j["log_console"] = false;
    const Config c = accept(j, NodeRole::Leaf);

    std::string error;
    EXPECT_TRUE(configure_logging(c, &error)) << error;
    EXPECT_EQ(Logger::level(), LogLevel::ERROR);

    Logger::set_level(previous);
    Logger::set_console(true);
}

TEST(ConfigLogging, ReportsAFileSinkItCannotOpenWithoutFailingTheNode) {
    const LogLevel previous = Logger::level();

    json j = minimal_leaf();
    j["log_file"]    = ::testing::TempDir() + "no_such_dir/leaf.log";
    j["log_console"] = false;
    const Config c = accept(j, NodeRole::Leaf);

    std::string error;
    EXPECT_FALSE(configure_logging(c, &error));
    EXPECT_MENTIONS(error, "cannot open log file");
    EXPECT_EQ(Logger::level(), c.log_level) << "the level is applied even so";

    Logger::close_file();
    Logger::set_level(previous);
    Logger::set_console(true);
}

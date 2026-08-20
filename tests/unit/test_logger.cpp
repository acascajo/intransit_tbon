#include <gtest/gtest.h>

#include <tbon/util/Logger.hpp>

#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace tbon;

namespace {


constexpr std::size_t kTimestampLen = 24;

std::vector<std::string> read_lines(const std::string& path) {
    std::vector<std::string> lines;
    std::ifstream in(path, std::ios::binary);
    for (std::string line; std::getline(in, line); ) lines.push_back(line);
    return lines;
}

bool file_exists(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return in.good();
}


class LoggerTest : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        path_ = ::testing::TempDir() + "tbon_" + info->name() + ".log";
        remove_generations();

        Logger::set_console(false);
        Logger::set_level(LogLevel::DEBUG);
        Logger::set_node_id("test-node");
    }

    void TearDown() override {
        Logger::close_file();
        Logger::set_node_id("");
        Logger::set_level(LogLevel::INFO);
        Logger::set_console(true);
        remove_generations();
    }

    void remove_generations() {
        std::remove(path_.c_str());
        for (int i = 1; i <= 8; ++i) std::remove((path_ + "." + std::to_string(i)).c_str());
    }

    std::string path_;
};

} // namespace


TEST_F(LoggerTest, WritesTimestampLevelAndNodeId) {
    ASSERT_TRUE(Logger::set_file(path_));
    Logger::info("a sample was sent");

    const auto lines = read_lines(path_);
    ASSERT_EQ(lines.size(), 1u);
    const std::string& line = lines[0];

    ASSERT_GT(line.size(), kTimestampLen);
    EXPECT_EQ(line[4],  '-');
    EXPECT_EQ(line[10], 'T');
    EXPECT_EQ(line[kTimestampLen - 1], 'Z');
    EXPECT_NE(line.find("[INFO ]"), std::string::npos);
    EXPECT_NE(line.find("[test-node]"), std::string::npos);
    EXPECT_NE(line.find("a sample was sent"), std::string::npos);
}

TEST_F(LoggerTest, SkipsMessagesBelowTheActiveLevel) {
    ASSERT_TRUE(Logger::set_file(path_));
    Logger::set_level(LogLevel::WARN);

    Logger::debug("invisible");
    Logger::info("invisible");
    Logger::warn("visible");
    Logger::error("visible too");

    const auto lines = read_lines(path_);
    ASSERT_EQ(lines.size(), 2u);
    EXPECT_NE(lines[0].find("[WARN ]"), std::string::npos);
    EXPECT_NE(lines[1].find("[ERROR]"), std::string::npos);
}

TEST_F(LoggerTest, OffSilencesEveryLevel) {
    ASSERT_TRUE(Logger::set_file(path_));
    Logger::set_level(LogLevel::OFF);

    Logger::debug("no");
    Logger::info("no");
    Logger::warn("no");
    Logger::error("no");

    EXPECT_TRUE(read_lines(path_).empty());
}


TEST_F(LoggerTest, EnabledTracksTheActiveLevel) {
    Logger::set_level(LogLevel::WARN);
    EXPECT_FALSE(Logger::enabled(LogLevel::DEBUG));
    EXPECT_FALSE(Logger::enabled(LogLevel::INFO));
    EXPECT_TRUE (Logger::enabled(LogLevel::WARN));
    EXPECT_TRUE (Logger::enabled(LogLevel::ERROR));

    Logger::set_level(LogLevel::OFF);
    EXPECT_FALSE(Logger::enabled(LogLevel::ERROR));
    EXPECT_FALSE(Logger::enabled(LogLevel::OFF));
}

TEST_F(LoggerTest, DoesNotBuildAMessageBelowTheActiveLevel) {
    ASSERT_TRUE(Logger::set_file(path_));
    Logger::set_level(LogLevel::INFO);

    int built = 0;
    const auto expensive = [&built]() { ++built; return "payload"; };

    TBON_LOG_DEBUG("skipped " << expensive());
    EXPECT_EQ(built, 0);

    TBON_LOG_INFO("emitted " << expensive());
    EXPECT_EQ(built, 1);

    const auto lines = read_lines(path_);
    ASSERT_EQ(lines.size(), 1u);
    EXPECT_NE(lines[0].find("emitted payload"), std::string::npos);
}

TEST_F(LoggerTest, KeepsAMultilineMessageOnASingleLine) {
    ASSERT_TRUE(Logger::set_file(path_));
    Logger::warn("first\nsecond\tthird");

    const auto lines = read_lines(path_);
    ASSERT_EQ(lines.size(), 1u);
    EXPECT_NE(lines[0].find("first\\nsecond\\tthird"), std::string::npos);
}

TEST_F(LoggerTest, RotatesWhenTheFileWouldGrowPastTheLimit) {
    ASSERT_TRUE(Logger::set_file(path_, /*max_bytes=*/200, /*max_files=*/3));

    for (int i = 0; i < 20; ++i) Logger::info("line " + std::to_string(i));

    EXPECT_TRUE(file_exists(path_));
    EXPECT_TRUE(file_exists(path_ + ".1"));
    EXPECT_TRUE(file_exists(path_ + ".2"));
    EXPECT_FALSE(file_exists(path_ + ".3")) << "max_files was not honoured";

    std::ifstream live(path_, std::ios::binary | std::ios::ate);
    EXPECT_LE(live.tellg(), 200);
}

TEST_F(LoggerTest, KeepsOnlyTheLiveFileWhenAskedForASingleGeneration) {
    ASSERT_TRUE(Logger::set_file(path_, /*max_bytes=*/200, /*max_files=*/1));

    for (int i = 0; i < 20; ++i) Logger::info("line " + std::to_string(i));

    EXPECT_TRUE(file_exists(path_));
    EXPECT_FALSE(file_exists(path_ + ".1"));
}

TEST_F(LoggerTest, NeverRotatesWhenTheLimitIsZero) {
    ASSERT_TRUE(Logger::set_file(path_, /*max_bytes=*/0));

    for (int i = 0; i < 50; ++i) Logger::info("line " + std::to_string(i));

    EXPECT_EQ(read_lines(path_).size(), 50u);
    EXPECT_FALSE(file_exists(path_ + ".1"));
}

TEST_F(LoggerTest, AppendsToAnExistingFile) {
    ASSERT_TRUE(Logger::set_file(path_));
    Logger::info("before");
    Logger::close_file();

    ASSERT_TRUE(Logger::set_file(path_));
    Logger::info("after");

    const auto lines = read_lines(path_);
    ASSERT_EQ(lines.size(), 2u);
    EXPECT_NE(lines[0].find("before"), std::string::npos);
    EXPECT_NE(lines[1].find("after"), std::string::npos);
}

TEST_F(LoggerTest, ReportsAFileItCannotOpen) {
    std::string error;
    EXPECT_FALSE(Logger::set_file(::testing::TempDir() + "no_such_dir/tbon.log",
                                  kDefaultLogMaxBytes, kDefaultLogMaxFiles, &error));
    EXPECT_NE(error.find("cannot open log file"), std::string::npos);
}


TEST_F(LoggerTest, ConcurrentWritersNeverInterleaveALine) {
    ASSERT_TRUE(Logger::set_file(path_, /*max_bytes=*/0));

    constexpr int kThreads = 8;
    constexpr int kPerThread = 200;

    std::vector<std::thread> writers;
    writers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        writers.emplace_back([t] {
            for (int i = 0; i < kPerThread; ++i) {
                Logger::info("payload t" + std::to_string(t) + "-i" + std::to_string(i));
            }
        });
    }
    for (auto& w : writers) w.join();

    const auto lines = read_lines(path_);
    ASSERT_EQ(lines.size(), static_cast<std::size_t>(kThreads * kPerThread));

    std::set<std::string> payloads;
    for (const std::string& line : lines) {
        const std::string prefix = "] [test-node] payload ";
        const auto at = line.find(prefix);
        ASSERT_NE(at, std::string::npos) << "torn line: " << line;
        const std::string payload = line.substr(at + prefix.size());
        EXPECT_EQ(payload.find(' '), std::string::npos) << "torn line: " << line;
        payloads.insert(payload);
    }
    EXPECT_EQ(payloads.size(), static_cast<std::size_t>(kThreads * kPerThread));
}

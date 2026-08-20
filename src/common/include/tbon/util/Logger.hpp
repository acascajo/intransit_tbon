#pragma once
#include <atomic>
#include <cstddef>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace tbon {

enum class LogLevel { DEBUG, INFO, WARN, ERROR, OFF };

const char* to_string(LogLevel lvl);


std::optional<LogLevel> log_level_from_string(std::string_view text);


inline constexpr std::size_t kDefaultLogMaxBytes = 10u * 1024u * 1024u;
inline constexpr int         kDefaultLogMaxFiles = 5;


class Logger {
public:
    static void     set_level(LogLevel lvl);
    static LogLevel level();

    static void set_node_id(const std::string& id);

    static void set_console(bool enabled);

   
    static bool set_file(const std::string& path,
                         std::size_t        max_bytes = kDefaultLogMaxBytes,
                         int                max_files = kDefaultLogMaxFiles,
                         std::string*       error     = nullptr);
    static void close_file();

   
    static bool enabled(LogLevel lvl) {
        return lvl != LogLevel::OFF && lvl >= level_.load(std::memory_order_relaxed);
    }

    static void log(LogLevel lvl, const std::string& msg);

    static void debug(const std::string& msg);
    static void info (const std::string& msg);
    static void warn (const std::string& msg);
    static void error(const std::string& msg);

private:
    inline static std::atomic<LogLevel> level_{LogLevel::INFO};
};

} // namespace tbon


#define TBON_LOG(level, expr)                                              \
    do {                                                                   \
        const ::tbon::LogLevel tbon_log_lvl_ = (level);                    \
        if (::tbon::Logger::enabled(tbon_log_lvl_)) {                      \
            std::ostringstream tbon_log_os_;                               \
            tbon_log_os_ << expr;                                          \
            ::tbon::Logger::log(tbon_log_lvl_, tbon_log_os_.str());        \
        }                                                                  \
    } while (false)

#define TBON_LOG_DEBUG(expr) TBON_LOG(::tbon::LogLevel::DEBUG, expr)
#define TBON_LOG_INFO(expr)  TBON_LOG(::tbon::LogLevel::INFO,  expr)
#define TBON_LOG_WARN(expr)  TBON_LOG(::tbon::LogLevel::WARN,  expr)
#define TBON_LOG_ERROR(expr) TBON_LOG(::tbon::LogLevel::ERROR, expr)

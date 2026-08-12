#pragma once
#include <string>
#include <sstream>

namespace tbon {

enum class LogLevel { DEBUG, INFO, WARN, ERROR };

class Logger {
public:
    static void set_level(LogLevel lvl);
    static void set_node_id(const std::string& id);

    static void debug(const std::string& msg);
    static void info (const std::string& msg);
    static void warn (const std::string& msg);
    static void error(const std::string& msg);

private:
    static void log(LogLevel lvl, const std::string& msg);
};

} // namespace tbon

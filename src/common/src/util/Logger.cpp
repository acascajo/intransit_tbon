#include "tbon/util/Logger.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>



namespace tbon {
namespace {

struct Sink {
    std::mutex  mu;
    std::string node_id   = "-";
    bool        console   = true;
    std::FILE*  file      = nullptr;
    std::string path;
    std::size_t max_bytes = kDefaultLogMaxBytes;
    int         max_files = kDefaultLogMaxFiles;
    std::size_t size      = 0;   // bytes already in `file`
};

Sink& sink() {
    static Sink* s = new Sink();
    return *s;
}

std::string timestamp_utc() {
    using namespace std::chrono;

    const auto now  = system_clock::now();
    const auto secs = time_point_cast<seconds>(now);
    const auto ms   = duration_cast<milliseconds>(now - secs).count();

    const std::time_t t = system_clock::to_time_t(secs);
    std::tm tm{};
    gmtime_r(&t, &tm);

    char buf[40];
    const int n = std::snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                                tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                                tm.tm_hour, tm.tm_min, tm.tm_sec,
                                static_cast<int>(ms));
    if (n <= 0) return "-";
    return std::string(buf, static_cast<std::size_t>(n));
}


std::string escape_line(const std::string& msg) {
    if (msg.find_first_of("\n\r\t") == std::string::npos) return msg;

    std::string out;
    out.reserve(msg.size() + 8);
    for (const char c : msg) {
        switch (c) {
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out += c;     break;
        }
    }
    return out;
}

void rotate_locked(Sink& s) {
    if (s.file) {
        std::fclose(s.file);
        s.file = nullptr;
    }

    if (s.max_files > 1) {
        const std::string oldest = s.path + "." + std::to_string(s.max_files - 1);
        std::remove(oldest.c_str());
        for (int i = s.max_files - 1; i >= 1; --i) {
            const std::string from = (i == 1) ? s.path : s.path + "." + std::to_string(i - 1);
            const std::string to   = s.path + "." + std::to_string(i);
            std::rename(from.c_str(), to.c_str());   
        }
    } else {
        std::remove(s.path.c_str());  
    }

    s.file = std::fopen(s.path.c_str(), "a");
    s.size = 0;
}

void write_locked(Sink& s, const std::string& line) {
    if (s.console) {
        std::fwrite(line.data(), 1, line.size(), stdout);
        std::fflush(stdout);
    }
    if (!s.file) return;

    if (s.max_bytes > 0 && s.size > 0 && s.size + line.size() > s.max_bytes) {
        rotate_locked(s);
        if (!s.file) return;   
    }

    const std::size_t written = std::fwrite(line.data(), 1, line.size(), s.file);
    std::fflush(s.file);
    s.size += written;
}

} // namespace


const char* to_string(LogLevel lvl) {
    switch (lvl) {
        case LogLevel::DEBUG: return "DEBUG";
        case LogLevel::INFO:  return "INFO";
        case LogLevel::WARN:  return "WARN";
        case LogLevel::ERROR: return "ERROR";
        case LogLevel::OFF:   return "OFF";
    }
    return "INFO";   
}

std::optional<LogLevel> log_level_from_string(std::string_view text) {
    std::string upper;
    upper.reserve(text.size());
    for (const char c : text) {
        upper += (c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : c;
    }

    if (upper == "DEBUG") return LogLevel::DEBUG;
    if (upper == "INFO")  return LogLevel::INFO;
    if (upper == "WARN" || upper == "WARNING") return LogLevel::WARN;
    if (upper == "ERROR") return LogLevel::ERROR;
    if (upper == "OFF"  || upper == "NONE")    return LogLevel::OFF;
    return std::nullopt;
}


void Logger::set_level(LogLevel lvl) {
    level_.store(lvl, std::memory_order_relaxed);
}

LogLevel Logger::level() {
    return level_.load(std::memory_order_relaxed);
}

void Logger::set_node_id(const std::string& id) {
    Sink& s = sink();
    std::lock_guard<std::mutex> lock(s.mu);
    s.node_id = id.empty() ? "-" : escape_line(id);
}

void Logger::set_console(bool enabled) {
    Sink& s = sink();
    std::lock_guard<std::mutex> lock(s.mu);
    s.console = enabled;
}

bool Logger::set_file(const std::string& path, std::size_t max_bytes, int max_files,
                      std::string* error) {
    if (path.empty()) {
        if (error) *error = "empty log file path";
        return false;
    }

    std::FILE* f = std::fopen(path.c_str(), "a");
    if (!f) {
        if (error) *error = "cannot open log file '" + path + "': " + std::strerror(errno);
        return false;
    }

    std::size_t size = 0;
    if (std::fseek(f, 0, SEEK_END) == 0) {
        const long pos = std::ftell(f);
        if (pos > 0) size = static_cast<std::size_t>(pos);
    }

    Sink& s = sink();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.file) std::fclose(s.file);
    s.file      = f;
    s.path      = path;
    s.max_bytes = max_bytes;
    s.max_files = max_files < 1 ? 1 : max_files;
    s.size      = size;
    return true;
}

void Logger::close_file() {
    Sink& s = sink();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.file) {
        std::fclose(s.file);
        s.file = nullptr;
    }
    s.path.clear();
    s.size = 0;
}

void Logger::log(LogLevel lvl, const std::string& msg) {
    if (!enabled(lvl)) return;

    const char* const label = to_string(lvl);

    Sink& s = sink();
    std::lock_guard<std::mutex> lock(s.mu);

    std::string line;
    line.reserve(msg.size() + 64);
    line += timestamp_utc();
    line += " [";
    line += label;
    line.append(5 - std::strlen(label), ' ');   
    line += "] [";
    line += s.node_id;
    line += "] ";
    line += escape_line(msg);
    line += '\n';

    write_locked(s, line);
}

void Logger::debug(const std::string& msg) { log(LogLevel::DEBUG, msg); }
void Logger::info (const std::string& msg) { log(LogLevel::INFO,  msg); }
void Logger::warn (const std::string& msg) { log(LogLevel::WARN,  msg); }
void Logger::error(const std::string& msg) { log(LogLevel::ERROR, msg); }

} // namespace tbon

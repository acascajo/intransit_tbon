#pragma once
#include <tbon/data/Packet.hpp>
#include <tbon/metrics/Vocabulary.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>

namespace tbon {

namespace alert_store {


inline constexpr int kSchemaVersion = 5;

inline constexpr const char* kVocabularyField = "vocabulary";

inline constexpr const char* kAlertKind   = "alert";
inline constexpr const char* kSummaryKind = "summary";

} // namespace alert_store


class AlertStore {
public:
    using Clock = std::function<long long()>;

    struct Stats {
        uint64_t alerts        = 0;
        uint64_t summaries     = 0;
        uint64_t failed        = 0;   
        uint64_t bytes_written = 0;   
    };


    AlertStore(std::string path, std::size_t warn_bytes, const Vocabulary& vocab);
    ~AlertStore();

    AlertStore(const AlertStore&)            = delete;
    AlertStore& operator=(const AlertStore&) = delete;

    bool open(std::string* error = nullptr);
    void close();
    bool is_open() const;

    void set_clock(Clock clock);

    bool record_alert  (const SummaryPacket& pkt);
    bool record_summary(const SummaryPacket& pkt);

    const std::string& path() const { return path_; }
    Stats              stats() const;
    std::string        last_error() const;

private:
    bool append(const char* kind, const SummaryPacket& pkt);
    bool open_locked(std::string* error);
    void fail_locked(const std::string& reason);

    const Vocabulary* vocab_;
    std::string path_;
    std::size_t warn_bytes_;
    Clock       clock_;

    mutable std::mutex mu_;
    std::FILE*  file_ = nullptr;
    std::size_t file_bytes_ = 0;    
    std::string last_error_;
    bool        degraded_ = false;   
    bool        warned_   = false;
    Stats       stats_;
};

} // namespace tbon
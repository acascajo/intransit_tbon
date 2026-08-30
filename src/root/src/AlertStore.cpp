#include "AlertStore.hpp"

#include <tbon/util/Logger.hpp>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <utility>


namespace tbon {
namespace {

using nlohmann::json;

constexpr const char* kSchemaField   = "schema";
constexpr const char* kKindField     = "kind";
constexpr const char* kRecordedField = "recorded_ms";

long long now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

std::string errno_reason() {
    return std::strerror(errno);
}

} // namespace


AlertStore::AlertStore(std::string path, std::size_t warn_bytes, const Vocabulary& vocab)
    : vocab_(&vocab), path_(std::move(path)), warn_bytes_(warn_bytes), clock_(&now_ms) {}

AlertStore::~AlertStore() {
    close();
}

bool AlertStore::open(std::string* error) {
    std::lock_guard<std::mutex> lock(mu_);
    if (error) error->clear();
    return open_locked(error);
}

bool AlertStore::open_locked(std::string* error) {
    if (file_) return true;

    if (path_.empty()) {
        last_error_ = "no alert log path configured";
        if (error) *error = last_error_;
        return false;
    }

    std::FILE* f = std::fopen(path_.c_str(), "ab");
    if (!f) {
        last_error_ = "cannot open alert log '" + path_ + "': " + errno_reason();
        if (error) *error = last_error_;
        return false;
    }


    file_bytes_ = 0;
    if (std::fseek(f, 0, SEEK_END) == 0) {
        const long end = std::ftell(f);
        if (end > 0) file_bytes_ = static_cast<std::size_t>(end);
    }

    file_ = f;
    return true;
}

void AlertStore::close() {
    std::lock_guard<std::mutex> lock(mu_);
    if (!file_) return;
    std::fflush(file_);
    std::fclose(file_);
    file_ = nullptr;
}

bool AlertStore::is_open() const {
    std::lock_guard<std::mutex> lock(mu_);
    return file_ != nullptr;
}

void AlertStore::set_clock(Clock clock) {
    std::lock_guard<std::mutex> lock(mu_);
    clock_ = clock ? std::move(clock) : Clock(&now_ms);
}

bool AlertStore::record_alert(const SummaryPacket& pkt) {
    return append(alert_store::kAlertKind, pkt);
}

bool AlertStore::record_summary(const SummaryPacket& pkt) {
    return append(alert_store::kSummaryKind, pkt);
}

bool AlertStore::append(const char* kind, const SummaryPacket& pkt) {
    json record = pkt.to_json(*vocab_);
    record[kSchemaField] = alert_store::kSchemaVersion;
    record[kKindField]   = kind;

    record[alert_store::kVocabularyField] = vocab_->id();

    long long recorded_ms = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        recorded_ms = clock_ ? clock_() : now_ms();
    }
    record[kRecordedField] = recorded_ms;

    std::string line = record.dump(-1, ' ', false, json::error_handler_t::replace);
    line.push_back('\n');

    std::lock_guard<std::mutex> lock(mu_);


    if (!file_ && !open_locked(nullptr)) {
        fail_locked(last_error_);
        return false;
    }

    if (std::fwrite(line.data(), 1, line.size(), file_) != line.size()) {
        fail_locked("cannot write to alert log '" + path_ + "': " + errno_reason());
        return false;
    }
    if (std::fflush(file_) != 0) {
        fail_locked("cannot flush alert log '" + path_ + "': " + errno_reason());
        return false;
    }

    if (degraded_) {
        degraded_ = false;
        TBON_LOG_INFO("alert log '" << path_ << "' is writable again");
    }

    stats_.bytes_written += line.size();
    file_bytes_          += line.size();
    if (std::strcmp(kind, alert_store::kAlertKind) == 0) {
        ++stats_.alerts;
    } else {
        ++stats_.summaries;
    }

    if (!warned_ && warn_bytes_ > 0 && file_bytes_ >= warn_bytes_) {
        warned_ = true;
        TBON_LOG_WARN("alert log '" << path_ << "' has passed " << file_bytes_
                      << " bytes; it is never rotated because it is training data — "
                      << "archive it and restart when you want a fresh corpus");
    }
    return true;
}

void AlertStore::fail_locked(const std::string& reason) {
    last_error_ = reason;
    ++stats_.failed;


    if (file_) {
        std::fclose(file_);
        file_ = nullptr;
    }
    if (!degraded_) {
        degraded_ = true;
        TBON_LOG_ERROR("alert log unusable, records are being lost: " << reason);
    }
}

AlertStore::Stats AlertStore::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

std::string AlertStore::last_error() const {
    std::lock_guard<std::mutex> lock(mu_);
    return last_error_;
}

} // namespace tbon
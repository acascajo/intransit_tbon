#pragma once
#include <tbon/data/Packet.hpp>
#include <string>
#include <mutex>

namespace tbon {

class AlertStore {
public:
    explicit AlertStore(const std::string& path);

    void record_alert  (const SummaryPacket& pkt);
    void record_summary(const SummaryPacket& pkt);

private:
    void append(const nlohmann::json& entry);

    std::string path_;
    std::mutex  mu_;
};

} // namespace tbon

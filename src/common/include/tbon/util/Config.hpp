#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <chrono>

namespace tbon {


struct Config {
    std::string parent_host;
    uint16_t    parent_port      = 9000;
    uint16_t    listen_port      = 9000;
    std::string node_id;

    std::string net_iface        = "eth0";
    std::chrono::milliseconds sample_interval{1000};

    int         expected_children  = 0;   
    std::chrono::milliseconds window_timeout{2000};

    std::chrono::seconds report_interval{30};

    double theta_warning = 0.5;  
    double theta_alert   = 0.8;  

    std::string model_path = "models/eif.onnx";

    std::string alert_log_path = "logs/alerts.jsonl";

    static Config from_file(const std::string& path);
    static Config from_json(const nlohmann::json& j);
};

} // namespace tbon

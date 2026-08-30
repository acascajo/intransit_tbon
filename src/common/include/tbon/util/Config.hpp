#pragma once
#include <tbon/util/Logger.hpp>

#include <nlohmann/json.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace tbon {

enum class NodeRole { Leaf, Intermediate, Root };

inline constexpr std::size_t kDefaultAlertLogWarnBytes = 1024ull * 1024 * 1024;   // 1 GiB

const char* to_string(NodeRole role);

struct Config {
    std::string node_id;                    
    std::string parent_host;                 
    uint16_t    parent_port      = 9000;     
    uint16_t    listen_port      = 9000;     

    std::string net_iface;

    std::string metrics_path = "config/metrics.json";
    std::chrono::milliseconds sample_interval{1000};      

    int         expected_children  = 0;      
    std::chrono::milliseconds window_timeout{2000};      

    std::chrono::seconds report_interval{30};             

    double theta_warning = 0.5;             
    double theta_alert   = 0.8;              

    uint32_t max_message_bytes = 64u * 1024u * 1024u;    
    std::chrono::milliseconds reconnect_backoff_initial{500};  
    std::chrono::milliseconds reconnect_backoff_max{30000};      

    int max_send_attempts = 3;              
    std::size_t max_queued_messages = 64;   

    std::chrono::milliseconds child_timeout{5000};        

    std::size_t max_queued_per_child = 32;   

    std::string model_path = "models/eif.onnx";
    std::string alert_log_path = "logs/alerts.jsonl";
    std::size_t alert_log_warn_bytes = kDefaultAlertLogWarnBytes;

    LogLevel    log_level = LogLevel::INFO; 
    std::string log_file;                    
    std::size_t log_max_bytes = kDefaultLogMaxBytes;      
    int         log_max_files = kDefaultLogMaxFiles;      
    bool        log_console   = true;      

  
    static std::optional<Config> from_json(const nlohmann::json& j,
                                           NodeRole              role,
                                           std::string*          error = nullptr);
    static std::optional<Config> from_file(const std::string& path,
                                           NodeRole           role,
                                           std::string*       error = nullptr);
};


bool configure_logging(const Config& cfg, std::string* error = nullptr);

} // namespace tbon

#pragma once
#include <nlohmann/json.hpp>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tbon {

//etiquetas de clasificación de anomalías

namespace classification {
inline constexpr const char* kNormal  = "NORMAL";
inline constexpr const char* kWarning = "WARNING";  // score >= theta_warning
inline constexpr const char* kAlert   = "ALERT";    // score >= theta_alert

enum class Label { NORMAL, WARNING, ALERT };

const char* to_string(Label label);

std::optional<Label> from_string(std::string_view text);

bool is_valid(std::string_view label);

} // namespace classification



namespace aggregation {
inline constexpr const char* kWindow = "window";  
inline constexpr const char* kReport = "report";   

enum class Shape { WINDOW, REPORT };

const char* to_string(Shape shape);

std::optional<Shape> from_string(std::string_view text);

bool is_valid(std::string_view shape);

} // namespace aggregation


namespace codec {

std::string base64_encode(const uint8_t* data, std::size_t len);
std::string base64_encode(const std::vector<uint8_t>& bytes);

bool base64_decode(std::string_view text, std::vector<uint8_t>& out);

uint32_t crc32(const uint8_t* data, std::size_t len);
uint32_t crc32(const std::vector<uint8_t>& bytes);

} // namespace codec


struct LeafPacket {
    std::string node_id;
    long long   timestamp_ms = 0;
    double      cpu     = 0.0;  // [0, 1]
    double      mem     = 0.0;  // [0, 1]
    double      net_rx  = 0.0;  // normalizado [0, 1]
    double      net_tx  = 0.0;  // normalizado [0, 1]

    static std::optional<LeafPacket> from_json(const nlohmann::json& j,
                                               std::string* error = nullptr);
    static std::optional<LeafPacket> from_string(std::string_view text,
                                                 std::string* error = nullptr);
    nlohmann::json to_json()   const;
    std::string    to_string() const;   
};

struct SummaryPacket {
    std::string node_id;
    long long   timestamp_ms    = 0;   
    long long   window_start_ms = 0;   
    long long   window_end_ms   = 0;
    int         child_count     = 0;   

    double cpu_mean = 0.0, cpu_max = 0.0, cpu_min = 0.0;
    double mem_mean = 0.0, mem_max = 0.0, mem_min = 0.0;
    double net_rx_mean = 0.0, net_rx_max = 0.0, net_rx_min = 0.0;
    double net_tx_mean = 0.0, net_tx_max = 0.0, net_tx_min = 0.0;

    double cpu_var = 0.0;
    double mem_var = 0.0;

    // Resultado de la inferencia, si está en negativo no computado, de lo contrario [0, 1].
    double      anomaly_score = -1.0;
    std::string classification = tbon::classification::kNormal;

    std::string aggregation = tbon::aggregation::kWindow;

    static std::optional<SummaryPacket> from_json(const nlohmann::json& j,
                                                  std::string* error = nullptr);
    static std::optional<SummaryPacket> from_string(std::string_view text,
                                                    std::string* error = nullptr);
    nlohmann::json to_json()   const;
    std::string    to_string() const;
};

// Paquete del modelo de inferencia, serializado en ONNX. Se envía desde el nodo raíz a los nodos intermedios.
struct ModelPacket {
    std::string          version;
    std::vector<uint8_t> onnx_bytes;
    uint32_t             crc = 0;   

    void seal();

    bool verify() const;

    static std::optional<ModelPacket> from_json(const nlohmann::json& j,
                                                std::string* error = nullptr);
    static std::optional<ModelPacket> from_string(std::string_view text,
                                                  std::string* error = nullptr);
    nlohmann::json to_json()   const;
    std::string    to_string() const;
};

enum class MsgType : uint8_t {
    LEAF_SAMPLE  = 1,
    SUMMARY      = 2,
    ALERT        = 3,
    MODEL_UPDATE = 4,
    HELLO        = 5,
    MODEL_REQUEST = 6,
};

} // namespace tbon
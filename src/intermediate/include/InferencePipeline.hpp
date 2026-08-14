#pragma once
#include <tbon/data/Packet.hpp>
#include <tbon/util/Config.hpp>
#include <cstdint>
#include <string>
#include <optional>
#include <vector>

#ifdef TBON_WITH_ONNX
#include <onnxruntime_cxx_api.h>
#endif

namespace tbon {

struct InferenceResult {
    double score;
    // The label and its wire form live together in tbon::classification, so the
    // root node can read back what the intermediate node wrote.
    classification::Label label;
};

// Valida → normaliza → deriva funciones → ejecuta el modelo EIF ONNX  → umbrales.
class InferencePipeline {
public:
    explicit InferencePipeline(const Config& cfg);

    // Si el modelo no está cargado devuelve std::nullopt
    std::optional<InferenceResult> run(const SummaryPacket& summary);

    bool is_active() const;
    void load_model(const std::string& onnx_path);
    void load_model(const std::vector<uint8_t>& onnx_bytes);

private:
    double theta_warning_;
    double theta_alert_;


    SummaryPacket prev_summary_{};
    bool          has_prev_ = false;

#ifdef TBON_WITH_ONNX
    Ort::Env         env_;
    Ort::Session     session_{nullptr};
    Ort::SessionOptions session_opts_;
    bool             model_loaded_ = false;

    InferenceResult score_to_result(float raw_score) const;
#endif
};

} // namespace tbon

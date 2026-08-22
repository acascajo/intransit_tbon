#pragma once
#include <tbon/data/Packet.hpp>
#include <tbon/util/Config.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#ifdef TBON_WITH_ONNX
#include <onnxruntime_cxx_api.h>
#endif

namespace tbon {

namespace features {

inline constexpr std::size_t kCount = 13;


inline constexpr double kRatioEpsilon = 1e-9;

const std::array<const char*, kCount>& names();


struct Previous {
    bool   valid    = false;
    double cpu_mean = 0.0;
    double mem_mean = 0.0;
};

std::array<double, kCount> extract(const SummaryPacket& s, const Previous& prev);

} // namespace features


struct InferenceResult {
    double                score;
    classification::Label label;
};


class InferencePipeline {
public:
    explicit InferencePipeline(const Config& cfg);

    std::optional<InferenceResult> run(const SummaryPacket& summary);

    bool is_active() const;

    bool load_model(const std::string& onnx_path, std::string* error = nullptr);
    bool load_model(const std::vector<uint8_t>& onnx_bytes, std::string* error = nullptr);


    static bool preprocess(SummaryPacket& summary, std::string* reason = nullptr);

    std::array<double, features::kCount> build_features(const SummaryPacket& summary) const;

    classification::Label classify(double score) const;


    void remember(const SummaryPacket& summary);

    void   forget();
    double theta_warning() const { return theta_warning_; }
    double theta_alert()   const { return theta_alert_; }

private:
    double theta_warning_;
    double theta_alert_;

    std::map<std::string, features::Previous> history_;

#ifdef TBON_WITH_ONNX
    Ort::Env            env_;
    Ort::SessionOptions session_opts_;
    Ort::Session        session_{nullptr};
    bool                model_loaded_ = false;
#endif
};

} // namespace tbon

#pragma once
#include <tbon/data/Packet.hpp>
#include <tbon/util/Config.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace tbon {

namespace features {

inline constexpr std::size_t kCount = 13;


inline constexpr double kRatioEpsilon = 1e-9;

const std::array<const char*, kCount>& names();

std::string names_csv();


struct Previous {
    bool      valid         = false;
    double    cpu_mean      = 0.0;
    double    mem_mean      = 0.0;
    long long window_end_ms = 0;
};

std::array<double, kCount> extract(const SummaryPacket& s, const Previous& prev);

} // namespace features


namespace model_contract {
inline constexpr const char* kConvention  = "sklearn_decision_function_logistic_v1";
inline constexpr const char* kScoreOutput = "scores";

inline constexpr const char* kMetaConvention = "tbon_score_convention";
inline constexpr const char* kMetaFeatures   = "tbon_feature_names";
inline constexpr const char* kMetaScale      = "tbon_score_scale";
inline constexpr const char* kMetaRows       = "tbon_trained_rows";
inline constexpr const char* kMetaSklearn    = "tbon_sklearn_version";

double score_from_decision(double decision, double scale);

} // namespace model_contract


struct InferenceResult {
    double                score;
    classification::Label label;
};


class InferencePipeline {
public:
    explicit InferencePipeline(const Config& cfg);
    ~InferencePipeline();

    InferencePipeline(const InferencePipeline&)            = delete;
    InferencePipeline& operator=(const InferencePipeline&) = delete;

    std::optional<InferenceResult> run(const SummaryPacket& summary);

    bool        is_active() const;
    std::string model_version() const;

    bool load_model(const std::string& onnx_path, std::string* error = nullptr);
    bool load_model(const std::vector<uint8_t>& onnx_bytes, std::string* error = nullptr);
    bool load_model(const std::vector<uint8_t>& onnx_bytes, const std::string& version,
                    std::string* error);

    std::optional<double> score(const std::array<double, features::kCount>& vector) const;

    static bool preprocess(SummaryPacket& summary, std::string* reason = nullptr);

    std::array<double, features::kCount> build_features(const SummaryPacket& summary) const;

    classification::Label classify(double score) const;


    void remember(const SummaryPacket& summary);

    void   forget();
    double theta_warning() const { return theta_warning_; }
    double theta_alert()   const { return theta_alert_; }

private:
    struct Session;   

    std::unique_ptr<Session> build_session(const std::vector<uint8_t>& onnx_bytes,
                                           const std::string&          version,
                                           std::string*                error);

    static std::optional<double> score_session(
        Session& session, const std::array<double, features::kCount>& vector);

    std::array<double, features::kCount> features_locked(const SummaryPacket& summary) const;
    void                                 remember_locked(const SummaryPacket& summary);
    std::optional<double>                score_locked(
        const std::array<double, features::kCount>& vector) const;

    double theta_warning_;
    double theta_alert_;

    mutable std::mutex                        mutex_;
    std::map<std::string, features::Previous> history_;
    std::unique_ptr<Session>                  session_;
};

} // namespace tbon

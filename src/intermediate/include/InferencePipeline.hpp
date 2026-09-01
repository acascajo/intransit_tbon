#pragma once
#include <tbon/data/Packet.hpp>
#include <tbon/metrics/Vocabulary.hpp>
#include <tbon/util/Config.hpp>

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


struct Previous {
    bool                valid         = false;
    std::vector<double> values;
    long long           window_end_ms = 0;
};


void extract(const Vocabulary& vocab, const SummaryPacket& s, const Previous& prev,
             std::vector<double>& out);

} // namespace features


namespace model_contract {


inline constexpr const char* kConvention  = "sklearn_decision_function_logistic_v1";
inline constexpr const char* kScoreOutput = "scores";

inline constexpr const char* kMetaConvention = "tbon_score_convention";
inline constexpr const char* kMetaFeatures   = "tbon_feature_names";
inline constexpr const char* kMetaVocabulary = "tbon_vocabulary";
inline constexpr const char* kMetaScale      = "tbon_score_scale";
inline constexpr const char* kMetaRows       = "tbon_trained_rows";
inline constexpr const char* kMetaSklearn    = "tbon_sklearn_version";
inline constexpr const char* kMetaPopulation = "tbon_population";


double score_from_decision(double decision, double scale);


struct PopulationBand {
    int median = 0;
    int low    = 0;   // p05 of the training corpus
    int high   = 0;   // p95 of the training corpus
};

std::optional<PopulationBand> parse_population(const std::string& text);


int tolerated_low(const PopulationBand& band);



enum class PopulationFit { Unknown, Inside, Below, Above };

PopulationFit population_fit(const PopulationBand& band, int population);

} // namespace model_contract


struct InferenceResult {
    double                score;
    classification::Label label;
};


class InferencePipeline {
public:
    InferencePipeline(const Config& cfg, const Vocabulary& vocab);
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

    std::optional<double> score(const std::vector<double>& vector) const;



    model_contract::PopulationFit population_check(const SummaryPacket& summary) const;

    std::optional<model_contract::PopulationBand> population_band() const;


    static bool preprocess(const Vocabulary& vocab, SummaryPacket& summary,
                           std::string* reason = nullptr);

    std::vector<double> build_features(const SummaryPacket& summary) const;

    classification::Label classify(double score) const;


    void remember(const SummaryPacket& summary);

    void   forget();
    double theta_warning() const { return theta_warning_; }
    double theta_alert()   const { return theta_alert_; }

private:
    struct Session;   // ONNX Runtime state, defined in the .cpp

    std::unique_ptr<Session> build_session(const std::vector<uint8_t>& onnx_bytes,
                                           const std::string&          version,
                                           std::string*                error);

    static std::optional<double> score_session(Session& session,
                                               const std::vector<double>& vector);

    void                  features_locked(const SummaryPacket& summary,
                                          std::vector<double>& out) const;
    void                  remember_locked(const SummaryPacket& summary);
    std::optional<double> score_locked(const std::vector<double>& vector) const;

    const Vocabulary* vocab_;
    double            theta_warning_;
    double            theta_alert_;

    mutable std::mutex                        mutex_;
    std::map<std::string, features::Previous> history_;
    std::unique_ptr<Session>                  session_;
    mutable std::vector<double>               scratch_;   
};

} // namespace tbon

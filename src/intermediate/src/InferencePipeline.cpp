#include "InferencePipeline.hpp"

#include <tbon/util/Logger.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

#ifdef TBON_WITH_ONNX
#include <onnxruntime_cxx_api.h>
#endif

namespace tbon {
namespace {

double clamp01(double value) {
    if (value < 0.0) return 0.0;
    if (value > 1.0) return 1.0;
    return value;
}

bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string* error) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (error) *error = "cannot open model file '" + path + "'";
        return false;
    }
    out.clear();
    uint8_t buffer[8192];
    while (const std::size_t got = std::fread(buffer, 1, sizeof(buffer), f)) {
        out.insert(out.end(), buffer, buffer + got);
    }
    const bool bad = std::ferror(f) != 0;
    std::fclose(f);
    if (bad) {
        if (error) *error = "cannot read model file '" + path + "'";
        return false;
    }
    if (out.empty()) {
        if (error) *error = "model file '" + path + "' is empty";
        return false;
    }
    return true;
}

#ifdef TBON_WITH_ONNX

Ort::Env& environment() {
    static Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "tbon"};
    return env;
}

std::string metadata_entry(const Ort::ModelMetadata& metadata, const char* key,
                           Ort::AllocatorWithDefaultOptions& allocator) {
    const auto value = metadata.LookupCustomMetadataMapAllocated(key, allocator);
    return value ? std::string(value.get()) : std::string();
}

#endif

} // namespace


struct InferencePipeline::Session {
#ifdef TBON_WITH_ONNX
    Ort::SessionOptions      options;
    Ort::Session             session{nullptr};
    Ort::MemoryInfo          memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,
                                                                 OrtMemTypeDefault);
    std::string              input_name;
    std::vector<const char*> input_names;
    std::vector<const char*> output_names{model_contract::kScoreOutput};
    std::vector<float>       input;
    Ort::RunOptions          run{nullptr};
#endif
    std::string version;
    double      scale = 0.0;

    bool                            has_population = false;
    model_contract::PopulationBand  population;
};


void features::extract(const Vocabulary& vocab, const SummaryPacket& s, const Previous& prev,
                       std::vector<double>& out) {
    const auto& plan = vocab.feature_plan();
    out.resize(plan.size());

    const double elapsed_s = prev.valid
                                 ? static_cast<double>(s.window_end_ms - prev.window_end_ms) / 1000.0
                                 : 0.0;
    const bool usable = prev.valid && elapsed_s > 0.0 &&
                        prev.values.size() == s.values.size();

    for (std::size_t k = 0; k < plan.size(); ++k) {
        const auto& op = plan[k];
        switch (op.kind) {
            case FeatureOp::Kind::Value:
                out[k] = op.a < s.values.size() ? s.values[op.a] : 0.0;
                break;
            case FeatureOp::Kind::Max:
                out[k] = op.a < s.maxima.size() ? s.maxima[op.a] : 0.0;
                break;
            case FeatureOp::Kind::Min:
                out[k] = op.a < s.minima.size() ? s.minima[op.a] : 0.0;
                break;
            case FeatureOp::Kind::ChangeRate:
                out[k] = usable ? (s.values[op.a] - prev.values[op.a]) / elapsed_s : 0.0;
                break;
            case FeatureOp::Kind::Variance:
                out[k] = op.a < s.variances.size() ? s.variances[op.a] : 0.0;
                break;
            case FeatureOp::Kind::Ratio: {
                const double numerator   = op.a < s.values.size() ? s.values[op.a] : 0.0;
                const double denominator = op.b < s.values.size() ? s.values[op.b] : 0.0;
                out[k] = numerator / std::max(denominator, Vocabulary::kRatioEpsilon);
                break;
            }
        }
    }
}

double model_contract::score_from_decision(double decision, double scale) {
    if (!(scale > 0.0) || !std::isfinite(decision)) return 0.5;
    return clamp01(1.0 / (1.0 + std::exp(decision / scale)));
}


std::optional<model_contract::PopulationBand>
model_contract::parse_population(const std::string& text) {
    if (text.empty()) return std::nullopt;

    int         values[3] = {0, 0, 0};
    std::size_t start     = 0;
    for (int i = 0; i < 3; ++i) {
        const std::size_t cut = text.find(':', start);
        if ((i < 2) == (cut == std::string::npos)) return std::nullopt;
        const std::string piece = text.substr(start, cut == std::string::npos ? cut : cut - start);
        if (piece.empty()) return std::nullopt;
        for (const char c : piece) {
            if (c < '0' || c > '9') return std::nullopt;   
        }
        try {
            values[i] = std::stoi(piece);
        } catch (const std::exception&) {
            return std::nullopt;
        }
        start = cut == std::string::npos ? cut : cut + 1;
    }

    PopulationBand band;
    band.median = values[0];
    band.low    = values[1];
    band.high   = values[2];
    if (band.median < 1 || band.low < 1 || band.high < 1) return std::nullopt;
    if (band.low > band.high) return std::nullopt;
    if (band.median < band.low || band.median > band.high) return std::nullopt;
    return band;
}

int model_contract::tolerated_low(const PopulationBand& band) {
    const int slack = static_cast<int>(std::lround(0.25 * static_cast<double>(band.median)));
    const int low   = band.low - (slack > 1 ? slack : 1);
    return low < 1 ? 1 : low;
}

model_contract::PopulationFit
model_contract::population_fit(const PopulationBand& band, int population) {
    if (band.median < 1 || population < 1) return PopulationFit::Unknown;
    if (population > band.high) return PopulationFit::Above;
    if (population < tolerated_low(band)) return PopulationFit::Below;
    return PopulationFit::Inside;
}


InferencePipeline::InferencePipeline(const Config& cfg, const Vocabulary& vocab)
    : vocab_(&vocab), theta_warning_(cfg.theta_warning), theta_alert_(cfg.theta_alert) {
    scratch_.reserve(vocab.feature_count());
}

InferencePipeline::~InferencePipeline() = default;

bool InferencePipeline::preprocess(const Vocabulary& vocab, SummaryPacket& summary,
                                   std::string* reason) {
    if (reason) reason->clear();

    if (summary.node_id.empty()) {
        if (reason) *reason = "summary without a node_id";
        return false;
    }
    if (summary.values.size() != vocab.size() || summary.maxima.size() != vocab.size() ||
        summary.minima.size() != vocab.size() || summary.variances.size() != vocab.size()) {
        if (reason) {
            *reason = "summary carries " + std::to_string(summary.values.size()) +
                      " metric(s), the vocabulary declares " + std::to_string(vocab.size());
        }
        return false;
    }
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        if (!std::isfinite(summary.values[i]) || !std::isfinite(summary.maxima[i]) ||
            !std::isfinite(summary.minima[i]) || !std::isfinite(summary.variances[i])) {
            if (reason) *reason = "summary carries a non-finite statistic";
            return false;
        }
    }
    if (summary.window_end_ms < summary.window_start_ms) {
        if (reason) *reason = "aggregation window ends before it starts";
        return false;
    }
    if (summary.child_count < 0) {
        if (reason) *reason = "negative child_count";
        return false;
    }
    if (summary.population < summary.child_count) {
        if (reason) *reason = "a population smaller than the number of children";
        return false;
    }

    for (std::size_t i = 0; i < vocab.size(); ++i) {
        summary.values[i]    = clamp01(summary.values[i]);
        summary.maxima[i]    = clamp01(summary.maxima[i]);
        summary.minima[i]    = clamp01(summary.minima[i]);
        summary.variances[i] = clamp01(summary.variances[i]);
    }
    return true;
}

void InferencePipeline::features_locked(const SummaryPacket& summary,
                                        std::vector<double>& out) const {
    static const features::Previous kNone;
    const auto it = history_.find(summary.node_id);
    features::extract(*vocab_, summary, it != history_.end() ? it->second : kNone, out);
}

std::vector<double> InferencePipeline::build_features(const SummaryPacket& summary) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<double>         out;
    features_locked(summary, out);
    return out;
}

void InferencePipeline::remember_locked(const SummaryPacket& summary) {
    auto& prev = history_[summary.node_id];
    prev.valid         = true;
    prev.values        = summary.values;
    prev.window_end_ms = summary.window_end_ms;
}

void InferencePipeline::remember(const SummaryPacket& summary) {
    std::lock_guard<std::mutex> lock(mutex_);
    remember_locked(summary);
}

void InferencePipeline::forget() {
    std::lock_guard<std::mutex> lock(mutex_);
    history_.clear();
}

classification::Label InferencePipeline::classify(double score) const {
    if (score >= theta_alert_)   return classification::Label::ALERT;
    if (score >= theta_warning_) return classification::Label::WARNING;
    return classification::Label::NORMAL;
}

bool InferencePipeline::is_active() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return session_ != nullptr;
}

std::string InferencePipeline::model_version() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return session_ ? session_->version : std::string();
}

std::optional<InferenceResult> InferencePipeline::run(const SummaryPacket& summary) {
    SummaryPacket staged = summary;
    std::string   reason;
    if (!preprocess(*vocab_, staged, &reason)) {
        TBON_LOG_WARN("inference skipped: " << reason);
        return std::nullopt;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    features_locked(staged, scratch_);
    remember_locked(staged);

    if (!session_) return std::nullopt;

    const auto score = score_locked(scratch_);
    if (!score) return std::nullopt;
    return InferenceResult{*score, classify(*score)};
}

std::optional<double> InferencePipeline::score(const std::vector<double>& vector) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return score_locked(vector);
}

std::optional<model_contract::PopulationBand> InferencePipeline::population_band() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!session_ || !session_->has_population) return std::nullopt;
    return session_->population;
}

model_contract::PopulationFit
InferencePipeline::population_check(const SummaryPacket& summary) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!session_ || !session_->has_population) return model_contract::PopulationFit::Unknown;
    return model_contract::population_fit(session_->population, summary.population);
}


#ifdef TBON_WITH_ONNX

std::optional<double> InferencePipeline::score_session(Session& s,
                                                       const std::vector<double>& vector) {
    if (vector.size() != s.input.size()) return std::nullopt;
    for (std::size_t i = 0; i < vector.size(); ++i) {
        s.input[i] = static_cast<float>(vector[i]);
    }

    const int64_t shape[2] = {1, static_cast<int64_t>(s.input.size())};
    try {
        auto tensor = Ort::Value::CreateTensor<float>(s.memory, s.input.data(), s.input.size(),
                                                      shape, 2);

        auto outputs = s.session.Run(s.run, s.input_names.data(), &tensor, 1,
                                     s.output_names.data(), 1);
        if (outputs.size() != 1 || !outputs[0].IsTensor()) return std::nullopt;

        const auto info = outputs[0].GetTensorTypeAndShapeInfo();
        if (info.GetElementCount() != 1) return std::nullopt;

        const float decision = *outputs[0].template GetTensorData<float>();
        if (!std::isfinite(decision)) return std::nullopt;
        return model_contract::score_from_decision(static_cast<double>(decision), s.scale);
    } catch (const Ort::Exception& e) {
        TBON_LOG_WARN("inference failed: " << e.what());
        return std::nullopt;
    }
}

std::optional<double> InferencePipeline::score_locked(const std::vector<double>& vector) const {
    if (!session_) return std::nullopt;
    return score_session(*session_, vector);
}

std::unique_ptr<InferencePipeline::Session>
InferencePipeline::build_session(const std::vector<uint8_t>& onnx_bytes,
                                 const std::string& version, std::string* error) {
    auto set_error = [error](const std::string& reason) -> std::unique_ptr<Session> {
        if (error) *error = reason;
        return nullptr;
    };

    if (onnx_bytes.empty()) return set_error("the model payload is empty");

    const std::size_t width = vocab_->feature_count();

    auto staged = std::make_unique<Session>();
    staged->version = version;
    staged->input.assign(width, 0.0f);
    staged->options.SetIntraOpNumThreads(1);
    staged->options.SetInterOpNumThreads(1);
    staged->options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    try {
        staged->session = Ort::Session(environment(), onnx_bytes.data(), onnx_bytes.size(),
                                       staged->options);
    } catch (const Ort::Exception& e) {
        return set_error(std::string("the payload is not a loadable ONNX model: ") + e.what());
    }

    try {
        Ort::AllocatorWithDefaultOptions allocator;

        if (staged->session.GetInputCount() != 1) {
            return set_error("the model takes " +
                             std::to_string(staged->session.GetInputCount()) +
                             " inputs, but the feature vector is a single tensor");
        }

        const auto shape = staged->session.GetInputTypeInfo(0)
                               .GetTensorTypeAndShapeInfo()
                               .GetShape();
        if (shape.size() != 2) {
            return set_error("the model input has rank " + std::to_string(shape.size()) +
                             ", expected a 2-D [batch, feature] tensor");
        }
        if (shape[1] != static_cast<int64_t>(width)) {
            return set_error("the model expects " + std::to_string(shape[1]) +
                             " features, but this vocabulary produces " +
                             std::to_string(width));
        }
        if (staged->session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType() !=
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            return set_error("the model input is not a float tensor");
        }

        auto input_name = staged->session.GetInputNameAllocated(0, allocator);
        staged->input_name = input_name.get();
        staged->input_names.assign(1, staged->input_name.c_str());

        bool has_scores = false;
        for (std::size_t i = 0; i < staged->session.GetOutputCount(); ++i) {
            const auto name = staged->session.GetOutputNameAllocated(i, allocator);
            if (std::string(name.get()) == model_contract::kScoreOutput) has_scores = true;
        }
        if (!has_scores) {
            return set_error(std::string("the model has no '") + model_contract::kScoreOutput +
                             "' output, so its scoring convention is unknown");
        }

      
        const auto metadata   = staged->session.GetModelMetadata();
        const auto convention = metadata_entry(metadata, model_contract::kMetaConvention,
                                               allocator);
        if (convention != model_contract::kConvention) {
            return set_error("the model declares score convention '" + convention +
                             "', this build understands '" + model_contract::kConvention + "'");
        }

        const auto declared = metadata_entry(metadata, model_contract::kMetaFeatures, allocator);
        if (declared != vocab_->feature_names_csv()) {
            return set_error("the model was trained on features [" + declared +
                             "], this vocabulary produces [" + vocab_->feature_names_csv() + "]");
        }


        const auto trained_on = metadata_entry(metadata, model_contract::kMetaVocabulary,
                                               allocator);
        if (trained_on != vocab_->id()) {
            return set_error("the model was trained on metrics vocabulary '" + trained_on +
                             "', this node loaded '" + vocab_->id() + "' (" + vocab_->name() + ")");
        }

        const auto scale = metadata_entry(metadata, model_contract::kMetaScale, allocator);
        try {
            staged->scale = std::stod(scale);
        } catch (const std::exception&) {
            staged->scale = 0.0;
        }
        if (!(staged->scale > 0.0) || !std::isfinite(staged->scale)) {
            return set_error("the model declares score scale '" + scale +
                             "', which is not a positive number");
        }


        const auto declared_population = metadata_entry(metadata,
                                                        model_contract::kMetaPopulation, allocator);
        if (!declared_population.empty()) {
            const auto band = model_contract::parse_population(declared_population);
            if (!band) {
                return set_error("the model declares training population '" +
                                 declared_population + "', which is not median:p05:p95");
            }
            staged->population     = *band;
            staged->has_population = true;
            TBON_LOG_INFO("model " << version << " was fitted on windows of "
                          << band->median << " node(s) (band " << band->low << "-"
                          << band->high << "); it will not score windows wider than "
                          << band->high << " nor narrower than "
                          << model_contract::tolerated_low(*band));
        } else {
            TBON_LOG_DEBUG("model " << version << " does not declare the population it was "
                           "fitted on: the topology guard stays off");
        }

        const auto rows    = metadata_entry(metadata, model_contract::kMetaRows, allocator);
        const auto sklearn = metadata_entry(metadata, model_contract::kMetaSklearn, allocator);
        if (!rows.empty()) {
            TBON_LOG_DEBUG("model " << version << " was trained on " << rows
                           << " window(s) with scikit-learn " << sklearn << ", score scale "
                           << staged->scale);
        }
    } catch (const Ort::Exception& e) {
        return set_error(std::string("the model could not be inspected: ") + e.what());
    }



    const std::vector<double> probe(width, 0.0);
    if (!score_session(*staged, probe)) {
        return set_error("the model loaded but could not score a probe vector");
    }

    return staged;
}

#else   // !TBON_WITH_ONNX

std::optional<double> InferencePipeline::score_session(Session&, const std::vector<double>&) {
    return std::nullopt;
}

std::optional<double> InferencePipeline::score_locked(const std::vector<double>&) const {
    return std::nullopt;
}

std::unique_ptr<InferencePipeline::Session>
InferencePipeline::build_session(const std::vector<uint8_t>&, const std::string&,
                                 std::string* error) {
    if (error) *error = "built without ONNX Runtime: staying in passive mode";
    return nullptr;
}

#endif


bool InferencePipeline::load_model(const std::vector<uint8_t>& onnx_bytes,
                                   const std::string& version, std::string* error) {
    if (error) error->clear();

    std::lock_guard<std::mutex> lock(mutex_);
    auto staged = build_session(onnx_bytes, version, error);
    if (!staged) return false;   // whatever was loaded before keeps serving

    session_ = std::move(staged);
    return true;
}

bool InferencePipeline::load_model(const std::vector<uint8_t>& onnx_bytes, std::string* error) {
    return load_model(onnx_bytes, "unversioned", error);
}

bool InferencePipeline::load_model(const std::string& onnx_path, std::string* error) {
    if (error) error->clear();

    std::vector<uint8_t> bytes;
    if (!read_file(onnx_path, bytes, error)) return false;
    return load_model(bytes, onnx_path, error);
}

} // namespace tbon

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

bool finite_stats(const SummaryPacket& s) {
    return std::isfinite(s.cpu_mean) && std::isfinite(s.cpu_max) && std::isfinite(s.cpu_min) &&
           std::isfinite(s.mem_mean) && std::isfinite(s.mem_max) && std::isfinite(s.mem_min) &&
           std::isfinite(s.net_rx_mean) && std::isfinite(s.net_rx_max) &&
           std::isfinite(s.net_rx_min) && std::isfinite(s.net_tx_mean) &&
           std::isfinite(s.net_tx_max) && std::isfinite(s.net_tx_min) &&
           std::isfinite(s.cpu_var) && std::isfinite(s.mem_var);
}

void clamp_stats(SummaryPacket& s) {
    s.cpu_mean = clamp01(s.cpu_mean); s.cpu_max = clamp01(s.cpu_max); s.cpu_min = clamp01(s.cpu_min);
    s.mem_mean = clamp01(s.mem_mean); s.mem_max = clamp01(s.mem_max); s.mem_min = clamp01(s.mem_min);
    s.net_rx_mean = clamp01(s.net_rx_mean);
    s.net_rx_max  = clamp01(s.net_rx_max);
    s.net_rx_min  = clamp01(s.net_rx_min);
    s.net_tx_mean = clamp01(s.net_tx_mean);
    s.net_tx_max  = clamp01(s.net_tx_max);
    s.net_tx_min  = clamp01(s.net_tx_min);
    s.cpu_var = clamp01(s.cpu_var);
    s.mem_var = clamp01(s.mem_var);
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
    Ort::SessionOptions          options;
    Ort::Session                 session{nullptr};
    Ort::MemoryInfo              memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,
                                                                     OrtMemTypeDefault);
    std::string                  input_name;
    std::vector<const char*>     input_names;
    std::vector<const char*>     output_names{model_contract::kScoreOutput};
    std::vector<float>           input{std::vector<float>(features::kCount, 0.0f)};
#endif
    std::string version;
    double      scale = 0.0;
};


const std::array<const char*, features::kCount>& features::names() {
    static const std::array<const char*, features::kCount> kNames{
        "cpu_mean", "cpu_max", "cpu_min",
        "mem_mean", "mem_max", "mem_min",
        "net_rx_mean", "net_tx_mean",
        "cpu_change_per_s", "mem_change_per_s",
        "cpu_var", "mem_var",
        "cpu_mem_ratio",
    };
    return kNames;
}

std::string features::names_csv() {
    std::string out;
    for (const char* name : names()) {
        if (!out.empty()) out.push_back(',');
        out += name;
    }
    return out;
}

std::array<double, features::kCount> features::extract(const SummaryPacket& s,
                                                       const Previous&      prev) {

    const double elapsed_s = prev.valid
                                 ? static_cast<double>(s.window_end_ms - prev.window_end_ms) / 1000.0
                                 : 0.0;
    const bool   usable    = prev.valid && elapsed_s > 0.0;

    const double cpu_change = usable ? (s.cpu_mean - prev.cpu_mean) / elapsed_s : 0.0;
    const double mem_change = usable ? (s.mem_mean - prev.mem_mean) / elapsed_s : 0.0;


    return std::array<double, features::kCount>{
        s.cpu_mean, s.cpu_max, s.cpu_min,
        s.mem_mean, s.mem_max, s.mem_min,
        s.net_rx_mean, s.net_tx_mean,
        cpu_change, mem_change,
        s.cpu_var, s.mem_var,
        s.cpu_mean / std::max(s.mem_mean, kRatioEpsilon),
    };
}

double model_contract::score_from_decision(double decision, double scale) {
    if (!(scale > 0.0) || !std::isfinite(decision)) return 0.5;
    return clamp01(1.0 / (1.0 + std::exp(decision / scale)));
}


InferencePipeline::InferencePipeline(const Config& cfg)
    : theta_warning_(cfg.theta_warning), theta_alert_(cfg.theta_alert) {}

InferencePipeline::~InferencePipeline() = default;

bool InferencePipeline::preprocess(SummaryPacket& summary, std::string* reason) {
    if (reason) reason->clear();

    if (summary.node_id.empty()) {
        if (reason) *reason = "summary without a node_id";
        return false;
    }
    if (!finite_stats(summary)) {
        if (reason) *reason = "summary carries a non-finite statistic";
        return false;
    }
    if (summary.window_end_ms < summary.window_start_ms) {
        if (reason) *reason = "aggregation window ends before it starts";
        return false;
    }
    if (summary.child_count < 0) {
        if (reason) *reason = "negative child_count";
        return false;
    }


    clamp_stats(summary);
    return true;
}

std::array<double, features::kCount>
InferencePipeline::features_locked(const SummaryPacket& summary) const {
    features::Previous prev;
    const auto it = history_.find(summary.node_id);
    if (it != history_.end()) prev = it->second;
    return features::extract(summary, prev);
}

std::array<double, features::kCount>
InferencePipeline::build_features(const SummaryPacket& summary) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return features_locked(summary);
}

void InferencePipeline::remember_locked(const SummaryPacket& summary) {
    features::Previous prev;
    prev.valid         = true;
    prev.cpu_mean      = summary.cpu_mean;
    prev.mem_mean      = summary.mem_mean;
    prev.window_end_ms = summary.window_end_ms;
    history_[summary.node_id] = prev;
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
    if (!preprocess(staged, &reason)) {
        TBON_LOG_WARN("inference skipped: " << reason);
        return std::nullopt;
    }

    std::lock_guard<std::mutex> lock(mutex_);


    const auto vector = features_locked(staged);
    remember_locked(staged);

    if (!session_) return std::nullopt;

    const auto score = score_locked(vector);
    if (!score) return std::nullopt;
    return InferenceResult{*score, classify(*score)};
}

std::optional<double>
InferencePipeline::score(const std::array<double, features::kCount>& vector) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return score_locked(vector);
}


#ifdef TBON_WITH_ONNX

std::optional<double>
InferencePipeline::score_session(Session& s, const std::array<double, features::kCount>& vector) {
    for (std::size_t i = 0; i < features::kCount; ++i) {
        s.input[i] = static_cast<float>(vector[i]);
    }

    const int64_t shape[2] = {1, static_cast<int64_t>(features::kCount)};
    try {
        auto tensor = Ort::Value::CreateTensor<float>(s.memory, s.input.data(), s.input.size(),
                                                      shape, 2);

        auto outputs = s.session.Run(Ort::RunOptions{nullptr}, s.input_names.data(), &tensor, 1,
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

std::optional<double>
InferencePipeline::score_locked(const std::array<double, features::kCount>& vector) const {
    if (!session_) return std::nullopt;
    return score_session(*session_, vector);
}

std::unique_ptr<InferencePipeline::Session>
InferencePipeline::build_session(const std::vector<uint8_t>& onnx_bytes,
                                 const std::string&          version,
                                 std::string*                error) {
    auto set_error = [error](const std::string& reason) -> std::unique_ptr<Session> {
        if (error) *error = reason;
        return nullptr;
    };

    if (onnx_bytes.empty()) return set_error("the model payload is empty");

    auto staged = std::make_unique<Session>();
    staged->version = version;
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
        if (shape[1] != static_cast<int64_t>(features::kCount)) {
            return set_error("the model expects " + std::to_string(shape[1]) +
                             " features, but this build produces " +
                             std::to_string(features::kCount));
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
        if (declared != features::names_csv()) {
            return set_error("the model was trained on features [" + declared +
                             "], this build produces [" + features::names_csv() + "]");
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



    if (!score_session(*staged, std::array<double, features::kCount>{})) {
        return set_error("the model loaded but could not score a probe vector");
    }

    return staged;
}

#else   // !TBON_WITH_ONNX

std::optional<double>
InferencePipeline::score_session(Session&, const std::array<double, features::kCount>&) {
    return std::nullopt;
}

std::optional<double>
InferencePipeline::score_locked(const std::array<double, features::kCount>&) const {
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

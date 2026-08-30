#pragma once
#include <nlohmann/json.hpp>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tbon {

inline constexpr const char* kAggregateName = "mean";


struct MetricDecl {
    std::string name;

    double ceiling = 1.0;

    bool variance    = false;
    bool change_rate = false;

    bool feature_value = true;
    bool feature_max   = true;
    bool feature_min   = true;
};


struct RatioDecl {
    std::string name;
    std::size_t numerator   = 0;
    std::size_t denominator = 0;
};


struct FeatureOp {
    enum class Kind { Value, Max, Min, ChangeRate, Variance, Ratio };
    Kind        kind = Kind::Value;
    std::size_t a    = 0;
    std::size_t b    = 0;
};


class Vocabulary {
public:
    static constexpr double kRatioEpsilon = 1e-9;

    static std::optional<Vocabulary> from_json(const nlohmann::json& j,
                                               std::string*          error = nullptr);
    static std::optional<Vocabulary> from_file(const std::string& path,
                                               std::string*       error = nullptr);

    static Vocabulary system_default();

    const std::string& name() const { return name_; }

    const std::string& id() const { return id_; }

    std::size_t                    size()    const { return metrics_.size(); }
    const std::vector<MetricDecl>& metrics() const { return metrics_; }
    const std::vector<RatioDecl>&  ratios()  const { return ratios_; }

    std::optional<std::size_t> index_of(std::string_view name) const;

    const std::string& value_field(std::size_t i) const { return value_fields_[i]; }
    const std::string& max_field(std::size_t i)   const { return max_fields_[i]; }
    const std::string& min_field(std::size_t i)   const { return min_fields_[i]; }
    const std::string& var_field(std::size_t i)   const { return var_fields_[i]; }
    const std::string& leaf_field(std::size_t i)  const { return metrics_[i].name; }

    std::size_t                     feature_count() const { return plan_.size(); }
    const std::vector<std::string>& feature_names() const { return feature_names_; }
    const std::string&              feature_names_csv() const { return feature_csv_; }
    const std::vector<FeatureOp>&   feature_plan() const { return plan_; }

    bool has_variance() const { return has_variance_; }

    std::string canonical_form() const;

private:
    bool build(std::string* error);

    std::string              name_;
    std::string              id_;
    std::vector<MetricDecl>  metrics_;
    std::vector<RatioDecl>   ratios_;

    std::vector<std::string> value_fields_, max_fields_, min_fields_, var_fields_;
    std::vector<FeatureOp>   plan_;
    std::vector<std::string> feature_names_;
    std::string              feature_csv_;
    bool                     has_variance_ = false;
};

} // namespace tbon

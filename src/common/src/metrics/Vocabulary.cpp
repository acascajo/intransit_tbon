#include <tbon/metrics/Vocabulary.hpp>

#include <tbon/data/Packet.hpp>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <utility>

namespace tbon {
namespace {

using nlohmann::json;

bool set_err(std::string* error, const std::string& reason) {
    if (error) *error = reason;
    return false;
}

std::string q(const std::string& text) {
    return "'" + text + "'";
}


std::string number(double value) {
    char buffer[40];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return buffer;
}

bool valid_name(const std::string& name) {
    if (name.empty() || name.size() > 32) return false;
    for (const char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_';
        if (!ok) return false;
    }
    return true;
}

bool want_bool(const json& j, const char* key, bool fallback, bool& out, std::string* error) {
    const auto it = j.find(key);
    if (it == j.end()) {
        out = fallback;
        return true;
    }
    if (!it->is_boolean()) return set_err(error, std::string("field '") + key + "' must be a boolean");
    out = it->get<bool>();
    return true;
}

} // namespace


std::optional<Vocabulary> Vocabulary::from_json(const json& j, std::string* error) {
    if (error) error->clear();
    if (!j.is_object()) {
        set_err(error, "the metrics vocabulary must be a JSON object");
        return std::nullopt;
    }

    Vocabulary v;

    const auto name_it = j.find("vocabulary");
    if (name_it == j.end() || !name_it->is_string()) {
        set_err(error, "field 'vocabulary' is missing or is not a string");
        return std::nullopt;
    }
    v.name_ = name_it->get<std::string>();
    if (v.name_.empty()) {
        set_err(error, "field 'vocabulary' is empty");
        return std::nullopt;
    }

    const auto metrics_it = j.find("metrics");
    if (metrics_it == j.end() || !metrics_it->is_array() || metrics_it->empty()) {
        set_err(error, "field 'metrics' is missing or is not a non-empty array");
        return std::nullopt;
    }
    if (metrics_it->size() > 64) {
        set_err(error, "field 'metrics' declares more than 64 metrics");
        return std::nullopt;
    }

    for (const auto& entry : *metrics_it) {
        if (!entry.is_object()) {
            set_err(error, "every entry of 'metrics' must be an object");
            return std::nullopt;
        }
        MetricDecl m;

        const auto n = entry.find("name");
        if (n == entry.end() || !n->is_string()) {
            set_err(error, "a metric is missing its 'name'");
            return std::nullopt;
        }
        m.name = n->get<std::string>();
        if (!valid_name(m.name)) {
            set_err(error, "metric name " + q(m.name) +
                           " must be 1-32 characters of [A-Za-z0-9_]");
            return std::nullopt;
        }
        for (const auto& seen : v.metrics_) {
            if (seen.name == m.name) {
                set_err(error, "metric " + q(m.name) + " is declared twice");
                return std::nullopt;
            }
        }

        const auto c = entry.find("ceiling");
        if (c == entry.end() || !c->is_number()) {
            set_err(error, "metric " + q(m.name) + " is missing its 'ceiling'");
            return std::nullopt;
        }
        m.ceiling = c->get<double>();
        if (!(m.ceiling > 0.0) || m.ceiling > 1e18) {
            set_err(error, "metric " + q(m.name) + " has a 'ceiling' of " +
                           number(m.ceiling) + ", which must be positive and finite");
            return std::nullopt;
        }


        const auto a = entry.find("aggregate");
        if (a != entry.end()) {
            if (!a->is_string() || a->get<std::string>() != kAggregateName) {
                const std::string asked = a->is_string() ? a->get<std::string>() : "<not a string>";
                set_err(error, "metric " + q(m.name) + " declares aggregate '" + asked +
                               "', and the only operator is '" + kAggregateName +
                               "'. The 'sum' operator was retired: its scale moved with "
                               "the number of contributing children instead of with what "
                               "was measured");
                return std::nullopt;
            }
        }

        if (!want_bool(entry, "variance", false, m.variance, error) ||
            !want_bool(entry, "change_rate", false, m.change_rate, error) ||
            !want_bool(entry, "feature_value", true, m.feature_value, error) ||
            !want_bool(entry, "feature_max", true, m.feature_max, error) ||
            !want_bool(entry, "feature_min", true, m.feature_min, error)) {
            return std::nullopt;
        }

        v.metrics_.push_back(std::move(m));
    }

    const auto ratios_it = j.find("ratios");
    if (ratios_it != j.end()) {
        if (!ratios_it->is_array()) {
            set_err(error, "field 'ratios' must be an array");
            return std::nullopt;
        }
        for (const auto& entry : *ratios_it) {
            if (!entry.is_object()) {
                set_err(error, "every entry of 'ratios' must be an object");
                return std::nullopt;
            }
            RatioDecl r;
            const auto n = entry.find("name");
            const auto num = entry.find("numerator");
            const auto den = entry.find("denominator");
            if (n == entry.end() || !n->is_string() ||
                num == entry.end() || !num->is_string() ||
                den == entry.end() || !den->is_string()) {
                set_err(error, "a ratio needs 'name', 'numerator' and 'denominator'");
                return std::nullopt;
            }
            r.name = n->get<std::string>();
            if (!valid_name(r.name)) {
                set_err(error, "ratio name " + q(r.name) +
                               " must be 1-32 characters of [A-Za-z0-9_]");
                return std::nullopt;
            }

            const auto a = v.index_of(num->get<std::string>());
            const auto b = v.index_of(den->get<std::string>());
            if (!a) {
                set_err(error, "ratio " + q(r.name) + " uses numerator '" +
                               num->get<std::string>() + "', which is not a declared metric");
                return std::nullopt;
            }
            if (!b) {
                set_err(error, "ratio " + q(r.name) + " uses denominator '" +
                               den->get<std::string>() + "', which is not a declared metric");
                return std::nullopt;
            }
            r.numerator   = *a;
            r.denominator = *b;
            v.ratios_.push_back(std::move(r));
        }
    }

    if (!v.build(error)) return std::nullopt;
    return v;
}

std::optional<Vocabulary> Vocabulary::from_file(const std::string& path, std::string* error) {
    if (error) error->clear();

    std::ifstream in(path);
    if (!in) {
        set_err(error, "cannot open the metrics vocabulary '" + path + "'");
        return std::nullopt;
    }
    std::stringstream buffer;
    buffer << in.rdbuf();


    const auto j = json::parse(buffer.str(), nullptr, false, true);
    if (j.is_discarded()) {
        set_err(error, "the metrics vocabulary '" + path + "' is not valid JSON");
        return std::nullopt;
    }
    auto v = from_json(j, error);
    if (!v && error) *error = path + ": " + *error;
    return v;
}

bool Vocabulary::build(std::string* error) {
    const std::size_t n = metrics_.size();
    value_fields_.reserve(n);
    max_fields_.reserve(n);
    min_fields_.reserve(n);
    var_fields_.reserve(n);

    for (const auto& m : metrics_) {
        value_fields_.push_back(m.name + "_" + kAggregateName);
        max_fields_.push_back(m.name + "_max");
        min_fields_.push_back(m.name + "_min");
        var_fields_.push_back(m.name + "_var");
        if (m.variance) has_variance_ = true;
    }

    for (std::size_t i = 0; i < n; ++i) {
        if (metrics_[i].feature_value) {
            plan_.push_back({FeatureOp::Kind::Value, i, 0});
            feature_names_.push_back(value_fields_[i]);
        }
        if (metrics_[i].feature_max) {
            plan_.push_back({FeatureOp::Kind::Max, i, 0});
            feature_names_.push_back(max_fields_[i]);
        }
        if (metrics_[i].feature_min) {
            plan_.push_back({FeatureOp::Kind::Min, i, 0});
            feature_names_.push_back(min_fields_[i]);
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!metrics_[i].change_rate) continue;
        plan_.push_back({FeatureOp::Kind::ChangeRate, i, 0});
        feature_names_.push_back(metrics_[i].name + "_change_per_s");
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!metrics_[i].variance) continue;
        plan_.push_back({FeatureOp::Kind::Variance, i, 0});
        feature_names_.push_back(var_fields_[i]);
    }
    for (const auto& r : ratios_) {
        plan_.push_back({FeatureOp::Kind::Ratio, r.numerator, r.denominator});
        feature_names_.push_back(r.name);
    }

    if (plan_.empty()) {
        return set_err(error, "the vocabulary produces no features at all");
    }

    for (std::size_t i = 0; i < feature_names_.size(); ++i) {
        for (std::size_t k = i + 1; k < feature_names_.size(); ++k) {
            if (feature_names_[i] == feature_names_[k]) {
                return set_err(error, "two features would be called " +
                                      q(feature_names_[i]));
            }
        }
        if (!feature_csv_.empty()) feature_csv_.push_back(',');
        feature_csv_ += feature_names_[i];
    }

    const auto form = canonical_form();
    char       hex[16];
    std::snprintf(hex, sizeof(hex), "%08x",
                  codec::crc32(reinterpret_cast<const uint8_t*>(form.data()), form.size()));
    id_ = hex;
    return true;
}

std::string Vocabulary::canonical_form() const {
    std::string out = name_;
    for (const auto& m : metrics_) {
        out += ';';
        out += m.name;
        out += '|';
        out += number(m.ceiling);
        out += '|';
        out += kAggregateName;
        out += '|';
        out += m.variance ? '1' : '0';
        out += m.change_rate ? '1' : '0';
        out += m.feature_value ? '1' : '0';
        out += m.feature_max ? '1' : '0';
        out += m.feature_min ? '1' : '0';
    }
    for (const auto& r : ratios_) {
        out += '#';
        out += r.name;
        out += '|';
        out += metrics_[r.numerator].name;
        out += '|';
        out += metrics_[r.denominator].name;
    }
    return out;
}

std::optional<std::size_t> Vocabulary::index_of(std::string_view name) const {
    for (std::size_t i = 0; i < metrics_.size(); ++i) {
        if (metrics_[i].name == name) return i;
    }
    return std::nullopt;
}

Vocabulary Vocabulary::system_default() {
    const auto j = json::parse(R"({
        "vocabulary": "system-v1",
        "metrics": [
            {"name": "cpu",    "ceiling": 1,         "variance": true,
             "change_rate": true},
            {"name": "mem",    "ceiling": 1,         "variance": true,
             "change_rate": true},
            {"name": "net_rx", "ceiling": 125000000, "feature_max": false,
             "feature_min": false},
            {"name": "net_tx", "ceiling": 125000000, "feature_max": false,
             "feature_min": false}
        ],
        "ratios": [
            {"name": "cpu_mem_ratio", "numerator": "cpu", "denominator": "mem"}
        ]
    })");
    std::string error;
    auto        v = from_json(j, &error);
    return v ? *v : Vocabulary{};
}

} // namespace tbon

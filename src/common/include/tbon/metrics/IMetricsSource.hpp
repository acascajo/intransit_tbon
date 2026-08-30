#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace tbon {


struct MetricSample {
    std::vector<double> values;
    long long           timestamp_ms = 0;

    void prepare(std::size_t metrics) {
        if (values.size() != metrics) values.assign(metrics, 0.0);
    }
};

// Interfaz abstracta de adquisición de datos, permite cambiar la implementación
// sin cambiar la lógica de los nodos. Una implementación nueva sólo tiene que
// rellenar `values` en el orden que declara el vocabulario.
class IMetricsSource {
public:
    virtual ~IMetricsSource() = default;

    virtual bool read(MetricSample& out) = 0;

    virtual std::string name() const = 0;
};

} // namespace tbon

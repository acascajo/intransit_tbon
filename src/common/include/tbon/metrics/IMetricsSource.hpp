#pragma once
#include <string>
#include <vector>

namespace tbon {

struct MetricSample {
    double cpu_usage;   // [0, 1]
    double mem_usage;   // [0, 1]
    double net_rx_bps;  // bytes/s (prenormalización)
    double net_tx_bps;  // bytes/s (prenormalización)
    long long timestamp_ms;
};

    // Interfaz abstracta de adquisición de datos, permite cambiar la implementación sin cambiar la lógica de los nodos.
class IMetricsSource {
public:
    virtual ~IMetricsSource() = default;

    virtual bool read(MetricSample& out) = 0;

    virtual std::string name() const = 0;
};

} // namespace tbon

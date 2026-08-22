#include "IntermediateNode.hpp"
#include <tbon/metrics/ProcMetricsSource.hpp>
#include <tbon/util/Config.hpp>
#include <tbon/util/Logger.hpp>
#include <iostream>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: tbon-intermediate <config.json>\n";
        return 1;
    }

    std::string error;
    const auto cfg = tbon::Config::from_file(argv[1], tbon::NodeRole::Intermediate, &error);
    if (!cfg) {
        std::cerr << "tbon-intermediate: " << error << "\n";
        return 1;
    }

    if (!tbon::configure_logging(*cfg, &error)) {
        tbon::Logger::warn("logging to file disabled: " + error);
    }

    auto source = std::make_unique<tbon::ProcMetricsSource>(cfg->net_iface);
    tbon::IntermediateNode node(*cfg, std::move(source));
    if (!node.start(&error)) {
        std::cerr << "tbon-intermediate: " << error << "\n";
        return 1;
    }
    node.run();
}

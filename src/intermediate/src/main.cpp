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
    const auto cfg = tbon::Config::from_file(argv[1]);
    tbon::Logger::set_node_id(cfg.node_id);

    auto source = std::make_unique<tbon::ProcMetricsSource>(cfg.net_iface);
    tbon::IntermediateNode node(cfg, std::move(source));
    node.run();
}

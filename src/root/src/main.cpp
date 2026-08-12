#include "RootNode.hpp"
#include <tbon/util/Config.hpp>
#include <tbon/util/Logger.hpp>
#include <iostream>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: tbon-root <config.json>\n";
        return 1;
    }
    const auto cfg = tbon::Config::from_file(argv[1]);
    tbon::Logger::set_node_id(cfg.node_id);

    tbon::RootNode node(cfg);
    node.run();
}

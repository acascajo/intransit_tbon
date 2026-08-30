#include "RootNode.hpp"
#include <tbon/metrics/Vocabulary.hpp>
#include <tbon/util/Config.hpp>
#include <tbon/util/Logger.hpp>
#include <iostream>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: tbon-root <config.json>\n";
        return 1;
    }

    std::string error;
    const auto cfg = tbon::Config::from_file(argv[1], tbon::NodeRole::Root, &error);
    if (!cfg) {
        std::cerr << "tbon-root: " << error << "\n";
        return 1;
    }

    if (!tbon::configure_logging(*cfg, &error)) {
        tbon::Logger::warn("logging to file disabled: " + error);
    }

    const auto vocab = tbon::Vocabulary::from_file(cfg->metrics_path, &error);
    if (!vocab) {
        std::cerr << "tbon-root: " << error << std::endl;
        return 1;
    }

    tbon::RootNode node(*cfg, *vocab);
    if (!node.start(&error)) {
        std::cerr << "tbon-root: " << error << "\n";
        return 1;
    }
    node.run();
}
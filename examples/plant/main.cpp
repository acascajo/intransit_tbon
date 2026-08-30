#include "PlantMetricsSource.hpp"

#include <LeafNode.hpp>
#include <tbon/metrics/Vocabulary.hpp>
#include <tbon/util/Config.hpp>
#include <tbon/util/Logger.hpp>

#include <iostream>
#include <memory>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: tbon-plant-leaf <config.json> [--upset]" << std::endl;
        return 1;
    }

    std::string error;
    const auto  cfg = tbon::Config::from_file(argv[1], tbon::NodeRole::Leaf, &error);
    if (!cfg) {
        std::cerr << "tbon-plant-leaf: " << error << std::endl;
        return 1;
    }

    if (!tbon::configure_logging(*cfg, &error)) {
        tbon::Logger::warn("logging to file disabled: " + error);
    }

    const auto vocab = tbon::Vocabulary::from_file(cfg->metrics_path, &error);
    if (!vocab) {
        std::cerr << "tbon-plant-leaf: " << error << std::endl;
        return 1;
    }

    auto source = std::make_unique<plant::PlantMetricsSource>(*vocab, cfg->node_id);
    if (!source->usable()) {
        std::cerr << "tbon-plant-leaf: " << source->last_error() << std::endl;
        return 1;
    }
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--upset") source->set_upset(true);
    }

    tbon::LeafNode node(*cfg, *vocab, std::move(source));
    node.run();
}

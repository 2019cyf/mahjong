#pragma once

#include <madrona/taskgraph_builder.hpp>
#include <madrona/custom_context.hpp>
#include <madrona/rand.hpp>

#include "consts.hpp"
#include "types.hpp"

namespace mjm {

class Engine;

enum class TaskGraphID : uint32_t {
    Step,
    NumTaskGraphs,
};

// Per-component export slot indices. Used by registerTypes() (in sim.cpp) and
// by Manager::*Tensor() (in mgr.cpp) to refer to the same export.
enum class ExportID : uint32_t {
    Reset,
    ActionInput,
    Obs,
    LegalMask,
    WinReward,
    ScoreReward,
    Done,
    Actor,
    TerminalInfo,
    DeckOverride,
    ActionHistory,
    WorldIDExport,
    NumExports,
};

struct Sim : public madrona::WorldBase {
    struct Config {
        bool autoReset;       // immediately re-deal after terminal
        RandKey initRandKey;  // base key, per-world splits derived from this
        int32_t defaultDealer;
        int32_t defaultPrevalentWind;
    };

    // We don't need any per-world init data beyond what's in Config.
    struct WorldInit {};

    static void registerTypes(madrona::ECSRegistry& registry, const Config& cfg);
    static void setupTasks(madrona::TaskGraphManager& mgr, const Config& cfg);

    Sim(Engine& ctx, const Config& cfg, const WorldInit&);

    RandKey initRandKey;
    bool autoReset;
    int32_t defaultDealer;
    int32_t defaultPrevalentWind;
    uint32_t curWorldEpisode;
};

class Engine : public madrona::CustomContext<Engine, Sim> {
public:
    using CustomContext::CustomContext;
};

}  // namespace mjm

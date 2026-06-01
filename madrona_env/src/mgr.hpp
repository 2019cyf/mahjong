#pragma once

#include <memory>

#include <madrona/py/utils.hpp>
#include <madrona/exec_mode.hpp>

namespace mjm {

class Manager {
public:
    struct Config {
        madrona::ExecMode execMode;    // CPU or CUDA
        int gpuID = 0;                  // ignored on CPU
        uint32_t numWorlds = 1;
        uint32_t randSeed = 0;
        bool autoReset = true;
        int32_t defaultDealer = 0;
        int32_t defaultPrevalentWind = 0;
    };

    explicit Manager(const Config& cfg);
    ~Manager();

    // Advance one decision per world.
    void step();

    // Exported singleton tensors (read/write from Python). All shape-prefixed
    // by [numWorlds, ...].
    madrona::py::Tensor resetTensor() const;        // [N, 1] int32
    madrona::py::Tensor actionTensor() const;       // [N, 1] int32
    madrona::py::Tensor obsTensor() const;          // [N, OBS_LEN] float32
    madrona::py::Tensor legalMaskTensor() const;    // [N, NUM_ACTIONS] int32
    madrona::py::Tensor winRewardTensor() const;    // [N, NUM_PLAYERS] float32
    madrona::py::Tensor scoreRewardTensor() const;  // [N, NUM_PLAYERS] float32
    madrona::py::Tensor doneTensor() const;         // [N, 1] int32
    madrona::py::Tensor actorTensor() const;        // [N, 1] int32
    madrona::py::Tensor terminalInfoTensor() const; // [N, 4] int32 (winner/hu_kind/fan/_pad)
    madrona::py::Tensor deckOverrideTensor() const;  // [N, 1+4*34] int32 (use, tiles...)
    madrona::py::Tensor actionHistoryTensor() const; // [N, maxHistory, 3] int32 (player, kind, tile)
    madrona::py::Tensor worldIdTensor() const;       // [N, 1] int32 — defensive assert that row i == worldID i

    // Convenience for tests / viewer.
    void triggerReset(int32_t world_idx);
    void setAction(int32_t world_idx, int32_t action);

    // Impl details are public to allow the free-function `initImpl` in
    // mgr.cpp to construct them. Users should still go through Manager's
    // public API and never touch these directly.
    struct Impl;
    struct CPUImpl;
#ifdef MADRONA_CUDA_SUPPORT
    struct CUDAImpl;
#endif

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace mjm

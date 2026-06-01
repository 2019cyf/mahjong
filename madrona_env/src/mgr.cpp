#include "mgr.hpp"
#include "sim.hpp"
#include "consts.hpp"

#include <madrona/mw_cpu.hpp>
#include <madrona/utils.hpp>

#ifdef MADRONA_CUDA_SUPPORT
#include <madrona/mw_gpu.hpp>
#include <madrona/cuda_utils.hpp>
#endif

#include <cstring>

using namespace madrona;
using namespace madrona::py;

namespace mjm {

struct Manager::Impl {
    Config cfg;
    WorldReset* resetBuffer;
    ActionInput* actionBuffer;

    Impl(const Config& c, WorldReset* r, ActionInput* a)
        : cfg(c), resetBuffer(r), actionBuffer(a) {}

    virtual ~Impl() = default;
    virtual void run() = 0;
    virtual Tensor exportTensor(ExportID slot, TensorElementType type,
                                Span<const int64_t> dims) const = 0;
};

struct Manager::CPUImpl final : Manager::Impl {
    using TaskGraphT = TaskGraphExecutor<Engine, Sim, Sim::Config, Sim::WorldInit>;
    TaskGraphT cpuExec;

    CPUImpl(const Config& c, WorldReset* r, ActionInput* a, TaskGraphT&& exec)
        : Impl(c, r, a), cpuExec(std::move(exec)) {}

    void run() override { cpuExec.run(); }

    Tensor exportTensor(ExportID slot, TensorElementType type,
                        Span<const int64_t> dims) const override {
        void* ptr = cpuExec.getExported((uint32_t)slot);
        return Tensor(ptr, type, dims, Optional<int>::none());
    }
};

#ifdef MADRONA_CUDA_SUPPORT
struct Manager::CUDAImpl final : Manager::Impl {
    MWCudaExecutor gpuExec;
    MWCudaLaunchGraph stepGraph;

    CUDAImpl(const Config& c, WorldReset* r, ActionInput* a, MWCudaExecutor&& exec)
        : Impl(c, r, a),
          gpuExec(std::move(exec)),
          stepGraph(gpuExec.buildLaunchGraphAllTaskGraphs()) {}

    void run() override { gpuExec.run(stepGraph); }

    Tensor exportTensor(ExportID slot, TensorElementType type,
                        Span<const int64_t> dims) const override {
        void* ptr = gpuExec.getExported((uint32_t)slot);
        return Tensor(ptr, type, dims, cfg.gpuID);
    }
};
#endif

static Manager::Impl* initImpl(const Manager::Config& cfg) {
    Sim::Config sim_cfg{};
    sim_cfg.autoReset = cfg.autoReset;
    sim_cfg.initRandKey = rand::initKey(cfg.randSeed);
    sim_cfg.defaultDealer = cfg.defaultDealer;
    sim_cfg.defaultPrevalentWind = cfg.defaultPrevalentWind;

    switch (cfg.execMode) {
    case ExecMode::CPU: {
        HeapArray<Sim::WorldInit> world_inits(cfg.numWorlds);

        Manager::CPUImpl::TaskGraphT cpu_exec{
            ThreadPoolExecutor::Config{
                .numWorlds = cfg.numWorlds,
                .numExportedBuffers = (uint32_t)ExportID::NumExports,
            },
            sim_cfg,
            world_inits.data(),
            (uint32_t)TaskGraphID::NumTaskGraphs,
        };

        auto* reset_buf = (WorldReset*)cpu_exec.getExported((uint32_t)ExportID::Reset);
        auto* action_buf = (ActionInput*)cpu_exec.getExported((uint32_t)ExportID::ActionInput);

        return new Manager::CPUImpl(cfg, reset_buf, action_buf, std::move(cpu_exec));
    }
    case ExecMode::CUDA: {
#ifdef MADRONA_CUDA_SUPPORT
        CUcontext cu_ctx = MWCudaExecutor::initCUDA(cfg.gpuID);
        HeapArray<Sim::WorldInit> world_inits(cfg.numWorlds);

        MWCudaExecutor gpu_exec({
            .worldInitPtr = world_inits.data(),
            .numWorldInitBytes = sizeof(Sim::WorldInit),
            .userConfigPtr = (void*)&sim_cfg,
            .numUserConfigBytes = sizeof(Sim::Config),
            .numWorldDataBytes = sizeof(Sim),
            .worldDataAlignment = alignof(Sim),
            .numWorlds = cfg.numWorlds,
            .numTaskGraphs = 1,
            .numExportedBuffers = (uint32_t)ExportID::NumExports,
        }, {
            { MAHJONG_GPU_SRC_LIST },
            { MAHJONG_GPU_COMPILE_FLAGS },
            CompileConfig::OptMode::LTO,
        }, cu_ctx);

        auto* reset_buf = (WorldReset*)gpu_exec.getExported((uint32_t)ExportID::Reset);
        auto* action_buf = (ActionInput*)gpu_exec.getExported((uint32_t)ExportID::ActionInput);

        return new Manager::CUDAImpl(cfg, reset_buf, action_buf, std::move(gpu_exec));
#else
        FATAL("Madrona built without CUDA support");
#endif
    }
    default: MADRONA_UNREACHABLE();
    }
}

Manager::Manager(const Config& cfg) : impl_(initImpl(cfg)) {
    // No need to force-reset like escape_room — Sim's constructor already
    // calls dealNewGame and computes initial obs/legal_mask. The first step()
    // from the trainer's perspective will read a fully populated state.
}

Manager::~Manager() = default;

void Manager::step() { impl_->run(); }

Tensor Manager::resetTensor() const {
    return impl_->exportTensor(ExportID::Reset, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 1});
}
Tensor Manager::actionTensor() const {
    return impl_->exportTensor(ExportID::ActionInput, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 1});
}
Tensor Manager::obsTensor() const {
    return impl_->exportTensor(ExportID::Obs, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, consts::obsLen});
}
Tensor Manager::legalMaskTensor() const {
    return impl_->exportTensor(ExportID::LegalMask, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, consts::numActions});
}
Tensor Manager::winRewardTensor() const {
    return impl_->exportTensor(ExportID::WinReward, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, consts::numPlayers});
}
Tensor Manager::scoreRewardTensor() const {
    return impl_->exportTensor(ExportID::ScoreReward, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, consts::numPlayers});
}
Tensor Manager::doneTensor() const {
    return impl_->exportTensor(ExportID::Done, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 1});
}
Tensor Manager::actorTensor() const {
    return impl_->exportTensor(ExportID::Actor, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 1});
}
Tensor Manager::terminalInfoTensor() const {
    return impl_->exportTensor(ExportID::TerminalInfo, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 4});
}
Tensor Manager::deckOverrideTensor() const {
    // Layout: 1 int32 (use) + 4*34 int32 (tiles) = 137 int32 per world.
    return impl_->exportTensor(ExportID::DeckOverride, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 1 + 4 * 34});
}
Tensor Manager::actionHistoryTensor() const {
    return impl_->exportTensor(ExportID::ActionHistory, TensorElementType::Int32,
                               {impl_->cfg.numWorlds,
                                consts::maxHistory, consts::historyFields});
}
Tensor Manager::worldIdTensor() const {
    return impl_->exportTensor(ExportID::WorldIDExport, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 1});
}

void Manager::triggerReset(int32_t world_idx) {
    WorldReset wr{.reset = 1};
    auto* ptr = impl_->resetBuffer + world_idx;
#ifdef MADRONA_CUDA_SUPPORT
    if (impl_->cfg.execMode == ExecMode::CUDA) {
        cudaMemcpy(ptr, &wr, sizeof(WorldReset), cudaMemcpyHostToDevice);
        return;
    }
#endif
    *ptr = wr;
}

void Manager::setAction(int32_t world_idx, int32_t action) {
    ActionInput a{.action = action};
    auto* ptr = impl_->actionBuffer + world_idx;
#ifdef MADRONA_CUDA_SUPPORT
    if (impl_->cfg.execMode == ExecMode::CUDA) {
        cudaMemcpy(ptr, &a, sizeof(ActionInput), cudaMemcpyHostToDevice);
        return;
    }
#endif
    *ptr = a;
}

}  // namespace mjm

// Tiny end-to-end smoke test: spin up N worlds, step random legal actions,
// confirm the env reaches terminal states and resets cleanly.
#include "mgr.hpp"
#include "consts.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

#include <madrona/py/utils.hpp>

using mjm::Manager;
using madrona::ExecMode;

int main(int argc, char** argv) {
    int num_worlds = argc > 1 ? std::atoi(argv[1]) : 4;
    int num_steps = argc > 2 ? std::atoi(argv[2]) : 200;
    uint32_t seed = argc > 3 ? (uint32_t)std::atoi(argv[3]) : 0xC0FFEEu;

    Manager mgr({
        .execMode = ExecMode::CPU,
        .gpuID = 0,
        .numWorlds = (uint32_t)num_worlds,
        .randSeed = seed,
        .autoReset = true,
        .defaultDealer = 0,
        .defaultPrevalentWind = 0,
    });

    auto legal = mgr.legalMaskTensor();
    auto actor = mgr.actorTensor();
    auto done = mgr.doneTensor();
    auto wr = mgr.winRewardTensor();
    auto ti = mgr.terminalInfoTensor();

    int32_t* legal_data = (int32_t*)legal.devicePtr();
    int32_t* actor_data = (int32_t*)actor.devicePtr();
    int32_t* done_data = (int32_t*)done.devicePtr();
    float* wr_data = (float*)wr.devicePtr();
    int32_t* ti_data = (int32_t*)ti.devicePtr();

    std::mt19937 rng(seed);

    int episode_count = 0;
    int hu_count = 0;
    int draw_count = 0;

    for (int step = 0; step < num_steps; ++step) {
        // Sample random legal action for each world.
        for (int w = 0; w < num_worlds; ++w) {
            int32_t a_seat = actor_data[w];
            if (a_seat < 0) {
                mgr.setAction(w, 0);  // PASS; env will auto-reset on next graph
                continue;
            }
            const int32_t* lm = legal_data + w * mjm::consts::numActions;
            int32_t legal_idxs[mjm::consts::numActions];
            int n_legal = 0;
            for (int i = 0; i < mjm::consts::numActions; ++i) {
                if (lm[i]) legal_idxs[n_legal++] = i;
            }
            int32_t action = (n_legal > 0)
                ? legal_idxs[std::uniform_int_distribution<int>(0, n_legal - 1)(rng)]
                : 0;
            mgr.setAction(w, action);
        }

        mgr.step();

        // Tally terminations.
        for (int w = 0; w < num_worlds; ++w) {
            if (done_data[w]) {
                episode_count += 1;
                int32_t hu_kind = ti_data[w * 4 + 1];
                if (hu_kind == mjm::consts::HuDraw) draw_count += 1;
                else if (hu_kind != mjm::consts::HuNone) hu_count += 1;
            }
        }
    }

    std::printf("steps=%d worlds=%d episodes=%d hu=%d draw=%d\n",
                num_steps, num_worlds, episode_count, hu_count, draw_count);
    return 0;
}

#include "mgr.hpp"

#include <madrona/macros.hpp>
#include <madrona/py/bindings.hpp>

namespace nb = nanobind;

namespace mjm {

NB_MODULE(madrona_mahjong, m) {
    madrona::py::setupMadronaSubmodule(m);

    nb::class_<Manager>(m, "SimManager")
        .def("__init__", [](Manager* self,
                            madrona::py::PyExecMode exec_mode,
                            int64_t gpu_id,
                            int64_t num_worlds,
                            int64_t rand_seed,
                            bool auto_reset,
                            int64_t default_dealer,
                            int64_t default_prevalent_wind) {
            new (self) Manager(Manager::Config{
                .execMode = exec_mode,
                .gpuID = (int)gpu_id,
                .numWorlds = (uint32_t)num_worlds,
                .randSeed = (uint32_t)rand_seed,
                .autoReset = auto_reset,
                .defaultDealer = (int32_t)default_dealer,
                .defaultPrevalentWind = (int32_t)default_prevalent_wind,
            });
        }, nb::arg("exec_mode"),
           nb::arg("gpu_id") = 0,
           nb::arg("num_worlds") = 1,
           nb::arg("rand_seed") = 0,
           nb::arg("auto_reset") = true,
           nb::arg("default_dealer") = 0,
           nb::arg("default_prevalent_wind") = 0)
        .def("step", &Manager::step)
        .def("reset_tensor", &Manager::resetTensor)
        .def("action_tensor", &Manager::actionTensor)
        .def("obs_tensor", &Manager::obsTensor)
        .def("legal_mask_tensor", &Manager::legalMaskTensor)
        .def("win_reward_tensor", &Manager::winRewardTensor)
        .def("score_reward_tensor", &Manager::scoreRewardTensor)
        .def("done_tensor", &Manager::doneTensor)
        .def("actor_tensor", &Manager::actorTensor)
        .def("terminal_info_tensor", &Manager::terminalInfoTensor)
        .def("deck_override_tensor", &Manager::deckOverrideTensor)
        .def("action_history_tensor", &Manager::actionHistoryTensor)
        .def("world_id_tensor", &Manager::worldIdTensor)
        .def("trigger_reset", &Manager::triggerReset)
        .def("set_action", &Manager::setAction)
    ;
}

}  // namespace mjm

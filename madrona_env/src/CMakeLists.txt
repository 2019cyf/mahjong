add_subdirectory(fan)

# ----------- sim core -----------
set(MAHJONG_SIM_SRCS
    types.hpp consts.hpp
    sim.hpp sim.cpp
)

add_library(mahjong_cpu_impl STATIC ${MAHJONG_SIM_SRCS})

target_link_libraries(mahjong_cpu_impl
    PUBLIC
        madrona_mw_core
    PRIVATE
        madrona_common
        mahjong_fan
)

# ----------- manager -----------
add_library(mahjong_mgr STATIC
    mgr.hpp mgr.cpp
)

target_link_libraries(mahjong_mgr
    PUBLIC
        madrona_python_utils
    PRIVATE
        mahjong_cpu_impl
        madrona_mw_cpu
        madrona_common
        mahjong_fan
)

# GPU backend: build sim sources for megakernel. Disabled when CUDA is off.
# fan/*.cpp must be compiled for the GPU too: the megakernel JIT-compiles
# sim.cpp via NVRTC, and sim.cpp calls into mahjong::is_basic_form_win /
# is_seven_pairs_win etc. defined in fan/. Without these in the GPU srcs we
# get unresolved-extern PTX-link errors.
if (TARGET madrona_mw_gpu)
    set(MAHJONG_GPU_SRCS
        ${MAHJONG_SIM_SRCS}
        fan/tile.h
        fan/standard_tiles.h
        fan/mjm_sort.h
        fan/fan_calculator.h fan/fan_calculator.cpp
        fan/shanten.h fan/shanten.cpp
    )
    madrona_build_compile_defns(
        OUT_TARGET     mahjong_gpu_srcs
        SOURCES_DEFN   MAHJONG_GPU_SRC_LIST
        FLAGS_DEFN     MAHJONG_GPU_COMPILE_FLAGS
        SRCS           ${MAHJONG_GPU_SRCS}
    )
    target_link_libraries(mahjong_mgr PRIVATE
        mahjong_gpu_srcs
        madrona_mw_gpu
    )
endif()

# ----------- Python module + headless binary -----------
madrona_python_module(madrona_mahjong
    bindings.cpp
)
target_link_libraries(madrona_mahjong PRIVATE mahjong_mgr)

add_executable(mahjong_headless headless.cpp)
target_link_libraries(mahjong_headless PRIVATE
    mahjong_mgr
    madrona_mw_core
    madrona_common  # pulls in Madrona's bundled libc++ link flags
)

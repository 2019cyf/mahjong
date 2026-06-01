# mahjong_fan: ported MCR fan calculator + shanten algorithms.
#
# Stage 1: builds with Madrona's host C++ toolchain (CPU executor path).
# Stage 2 (later): when wired into megakernel, may need NVRTC-friendly tweaks.
set(MAHJONG_FAN_SRCS
    tile.h
    standard_tiles.h
    fan_calculator.h fan_calculator.cpp
    shanten.h shanten.cpp
)

add_library(mahjong_fan STATIC ${MAHJONG_FAN_SRCS})

target_include_directories(mahjong_fan
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
)

# Built with Madrona's bundled C++20 toolchain (libc++); cxx_std_17 is the
# documented minimum, the actual std comes from Madrona's compile flags.
target_compile_features(mahjong_fan PUBLIC cxx_std_17)

# C-ABI shared shim for Python ctypes-based diff testing against PyMahjongGB.
# -fPIC so the static library can be folded in.
set_property(TARGET mahjong_fan PROPERTY POSITION_INDEPENDENT_CODE ON)
add_library(mahjong_fan_shim SHARED fan_shim.cpp)
target_link_libraries(mahjong_fan_shim PRIVATE mahjong_fan)
target_include_directories(mahjong_fan_shim PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

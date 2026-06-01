cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
cmake_policy(VERSION 3.18)

# Madrona uses its own toolchain bootstrap. Include before project().
set(MADRONA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external_madrona" CACHE PATH "Madrona source dir")
include("${MADRONA_DIR}/cmake/madrona_init.cmake")

project(mahjong_madrona LANGUAGES C CXX)

include(setup)
include(dependencies)

# Pull in Madrona itself
add_subdirectory("${MADRONA_DIR}" madrona EXCLUDE_FROM_ALL)

add_subdirectory(src)
add_subdirectory(tests)

cmake_minimum_required(VERSION 3.22)
project(prefix_cache_sim CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(prefix_cache_sim
    src/main.cpp
    src/simulator.cpp
    src/prefix_tree.cpp
)

target_include_directories(prefix_cache_sim PRIVATE include)
target_compile_options(prefix_cache_sim PRIVATE -O2 -Wall -Wextra)

cmake_minimum_required(VERSION 3.16)
project(opt_coursework LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/O2 /W3 /EHsc)
else()
    add_compile_options(-O3 -Wall -Wextra)
endif()

add_executable(opt_bench cpp/main.cpp)
target_include_directories(opt_bench PRIVATE cpp)

add_executable(test_geometry cpp/test_geometry.cpp)
target_include_directories(test_geometry PRIVATE cpp)

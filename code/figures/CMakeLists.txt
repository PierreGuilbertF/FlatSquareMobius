# flatmobius_figures: software-rendered PNG figures with transparent background.
# Needs zlib only (no OpenGL, no display, no CUDA).
find_package(ZLIB)
find_package(Threads REQUIRED)
if(NOT ZLIB_FOUND)
    message(STATUS "zlib not found: skipping flatmobius_figures")
    return()
endif()

add_executable(flatmobius_figures figures.cpp renderer.cpp image_png.cpp)
target_compile_features(flatmobius_figures PRIVATE cxx_std_20)
target_include_directories(flatmobius_figures PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(flatmobius_figures PRIVATE ZLIB::ZLIB Threads::Threads)

# Default output directory: <repository>/results/figures, whatever the working
# directory (override with -DFLATMOBIUS_FIGURES_DIR=... or the program argument).
# The figures/ directory of the repository holds the web-size paper figures.
get_filename_component(_figures_default "${PROJECT_SOURCE_DIR}/../results/figures" ABSOLUTE)
set(FLATMOBIUS_FIGURES_DIR "${_figures_default}" CACHE PATH
    "Default output directory of flatmobius_figures")
target_compile_definitions(flatmobius_figures PRIVATE
    "FLATMOBIUS_FIGURES_DIR=\"${FLATMOBIUS_FIGURES_DIR}\"")

# The stage figures evaluate the header-only jet stage (cu/stage_point.h) on
# the host, so CUDA is not required.
target_sources(flatmobius_figures PRIVATE
    ../cpp/src/phase.cpp ../cpp/src/mobius.cpp
    ../cpp/src/corrugation.cpp ../cpp/src/profile.cpp ../cpp/src/differential.cpp)
target_include_directories(flatmobius_figures PRIVATE ../cpp/include ../cu)
target_link_libraries(flatmobius_figures PRIVATE Eigen3::Eigen)

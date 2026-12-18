# CUDA implementation of the corrugation stage (enable with -DFLATMOBIUS_BUILD_CUDA=ON).
# The CUDA toolkit is not necessarily on PATH, e.g.
#   -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
# By default the architecture of the installed GPU is used (CMake >= 3.24);
# older CMake falls back to 12.0 (Blackwell). Override with
#   -DCMAKE_CUDA_ARCHITECTURES=<arch>     (e.g. 86 for Ampere, 89 for Ada)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES native)
    else()
        set(CMAKE_CUDA_ARCHITECTURES 120)
    endif()
endif()
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

# Eigen-free kernels.
add_library(flatmobius_cuda_core STATIC stage_gpu_core.cu)
set_target_properties(flatmobius_cuda_core PROPERTIES
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
target_include_directories(flatmobius_cuda_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(flatmobius_cuda_core PUBLIC CUDA::cudart)

# Host side: Eigen-based wrapper returning the same CorrugationStage as the CPU code.
set(CPU_SOURCES
    ../cpp/src/stage.cpp ../cpp/src/phase.cpp ../cpp/src/mobius.cpp
    ../cpp/src/corrugation.cpp ../cpp/src/profile.cpp ../cpp/src/differential.cpp)
add_library(flatmobius_stage_gpu STATIC stage_gpu.cpp ${CPU_SOURCES})
target_compile_features(flatmobius_stage_gpu PUBLIC cxx_std_20)
target_include_directories(flatmobius_stage_gpu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../cpp/include)
target_link_libraries(flatmobius_stage_gpu PUBLIC flatmobius_cuda_core Eigen3::Eigen)

add_executable(flatmobius_gpu main_gpu.cpp)
target_link_libraries(flatmobius_gpu PRIVATE flatmobius_stage_gpu)

# Stage with exact pointwise derivatives (jets), no grid. The fully unrolled
# jet arithmetic takes a few minutes to compile.
add_library(flatmobius_jet_core STATIC stage_jet.cu)
set_target_properties(flatmobius_jet_core PROPERTIES
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
target_include_directories(flatmobius_jet_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(flatmobius_jet_core PUBLIC CUDA::cudart)

add_executable(flatmobius_jet main_jet.cpp)
target_compile_features(flatmobius_jet PRIVATE cxx_std_20)
target_include_directories(flatmobius_jet PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../cpp/include)
target_link_libraries(flatmobius_jet PRIVATE flatmobius_jet_core)

# Every experiment of the study (geometry, wave order, margin / frequency sweep,
# final run), written as JSON files.
add_executable(flatmobius_experiments main_experiments.cpp)
target_compile_features(flatmobius_experiments PRIVATE cxx_std_20)
target_include_directories(flatmobius_experiments PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../cpp/include)
target_link_libraries(flatmobius_experiments PRIVATE flatmobius_jet_core)

if(BUILD_TESTING)
    add_executable(test_stage_gpu test_stage_gpu.cpp)
    target_link_libraries(test_stage_gpu PRIVATE flatmobius_stage_gpu)
    add_test(NAME StageGpu COMMAND test_stage_gpu)
    # Exit code 77: no CUDA device available.
    set_tests_properties(StageGpu PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_stage_jet test_stage_jet.cpp)
    target_link_libraries(test_stage_jet PRIVATE flatmobius_stage_gpu flatmobius_jet_core)
    add_test(NAME StageJet COMMAND test_stage_jet)
    set_tests_properties(StageJet PROPERTIES SKIP_RETURN_CODE 77)
endif()

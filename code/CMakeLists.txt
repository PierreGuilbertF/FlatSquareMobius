cmake_minimum_required(VERSION 3.16)
project(FlatSquareMobius LANGUAGES CXX)

# The stage evaluates billions of points: default to an optimized build.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
add_executable(flatmobius cpp/src/main.cpp cpp/src/stage.cpp cpp/src/phase.cpp cpp/src/mobius.cpp cpp/src/geometry.cpp cpp/src/differential.cpp cpp/src/corrugation.cpp cpp/src/profile.cpp)
set_target_properties(flatmobius PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(flatmobius PRIVATE cpp/include)
target_link_libraries(flatmobius PRIVATE Eigen3::Eigen)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_initial_mobius_short
        cpp/src/test_initial_mobius_short.cpp
        cpp/src/mobius.cpp
        cpp/src/geometry.cpp
    )
    set_target_properties(test_initial_mobius_short PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_include_directories(test_initial_mobius_short PRIVATE cpp/include)
    target_link_libraries(test_initial_mobius_short PRIVATE Eigen3::Eigen)
    add_test(NAME InitialMobiusShort COMMAND test_initial_mobius_short)
    set_tests_properties(InitialMobiusShort PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_initial_mobius_seam
        cpp/src/test_initial_mobius_seam.cpp
        cpp/src/mobius.cpp
    )
    set_target_properties(test_initial_mobius_seam PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_include_directories(test_initial_mobius_seam PRIVATE cpp/include)
    target_link_libraries(test_initial_mobius_seam PRIVATE Eigen3::Eigen)
    add_test(NAME InitialMobiusSeam COMMAND test_initial_mobius_seam)

    add_executable(test_numerical_jacobean
        cpp/src/test_numerical_jacobean.cpp
        cpp/src/differential.cpp
        cpp/src/mobius.cpp
    )
    set_target_properties(test_numerical_jacobean PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_include_directories(test_numerical_jacobean PRIVATE cpp/include)
    target_link_libraries(test_numerical_jacobean PRIVATE Eigen3::Eigen)
    add_test(NAME NumericalJacobean COMMAND test_numerical_jacobean)

    add_executable(test_phase cpp/src/test_phase.cpp cpp/src/phase.cpp)
    target_compile_features(test_phase PRIVATE cxx_std_20)
    target_include_directories(test_phase PRIVATE cpp/include)
    target_link_libraries(test_phase PRIVATE Eigen3::Eigen)
    add_test(NAME Phase COMMAND test_phase)

    add_executable(test_metric_decomposition cpp/src/test_metric_decomposition.cpp
        cpp/src/phase.cpp cpp/src/mobius.cpp)
    target_compile_features(test_metric_decomposition PRIVATE cxx_std_20)
    target_include_directories(test_metric_decomposition PRIVATE cpp/include)
    target_link_libraries(test_metric_decomposition PRIVATE Eigen3::Eigen)
    add_test(NAME MetricDecomposition COMMAND test_metric_decomposition)

    add_executable(test_profile cpp/src/test_profile.cpp cpp/src/profile.cpp)
    target_compile_features(test_profile PRIVATE cxx_std_20)
    target_include_directories(test_profile PRIVATE cpp/include)
    target_link_libraries(test_profile PRIVATE Eigen3::Eigen)
    add_test(NAME Profile COMMAND test_profile)

    add_executable(test_evaluate_corrugation cpp/src/test_evaluate_corrugation.cpp
        cpp/src/corrugation.cpp cpp/src/phase.cpp cpp/src/profile.cpp
        cpp/src/mobius.cpp cpp/src/differential.cpp)
    target_compile_features(test_evaluate_corrugation PRIVATE cxx_std_20)
    target_include_directories(test_evaluate_corrugation PRIVATE cpp/include)
    target_link_libraries(test_evaluate_corrugation PRIVATE Eigen3::Eigen)
    add_test(NAME EvaluateCorrugation COMMAND test_evaluate_corrugation)

    add_executable(test_stage cpp/src/test_stage.cpp cpp/src/stage.cpp
        cpp/src/corrugation.cpp cpp/src/phase.cpp cpp/src/profile.cpp
        cpp/src/mobius.cpp cpp/src/differential.cpp)
    target_compile_features(test_stage PRIVATE cxx_std_20)
    target_include_directories(test_stage PRIVATE cpp/include)
    target_link_libraries(test_stage PRIVATE Eigen3::Eigen)
    add_test(NAME Stage COMMAND test_stage)

    add_executable(test_corrugation cpp/src/test_corrugation.cpp
        cpp/src/corrugation.cpp cpp/src/profile.cpp cpp/src/mobius.cpp)
    target_compile_features(test_corrugation PRIVATE cxx_std_20)
    target_include_directories(test_corrugation PRIVATE cpp/include)
    target_link_libraries(test_corrugation PRIVATE Eigen3::Eigen)
    add_test(NAME Corrugation COMMAND test_corrugation)
endif()

option(FLATMOBIUS_BUILD_CUDA "Build the CUDA implementation of the stage" OFF)
if(FLATMOBIUS_BUILD_CUDA)
    add_subdirectory(cu)
endif()

option(FLATMOBIUS_BUILD_FIGURES "Build the PNG figure generator (needs zlib)" ON)
if(FLATMOBIUS_BUILD_FIGURES)
    add_subdirectory(figures)
endif()

option(FLATMOBIUS_BUILD_VIEWER "Build the interactive OpenGL viewer" OFF)
if(FLATMOBIUS_BUILD_VIEWER)
    add_subdirectory(viewer)
endif()

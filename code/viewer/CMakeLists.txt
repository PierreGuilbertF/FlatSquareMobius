find_package(SDL2 CONFIG REQUIRED)
find_package(OpenGL REQUIRED)

add_executable(flatmobius_viewer main.cpp ../cpp/src/stage.cpp ../cpp/src/mobius.cpp ../cpp/src/phase.cpp
    ../cpp/src/corrugation.cpp ../cpp/src/profile.cpp ../cpp/src/differential.cpp ../cpp/src/automatic_corrugation.cpp)
set_target_properties(flatmobius_viewer PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(flatmobius_viewer PRIVATE ../cpp/include)
target_link_libraries(flatmobius_viewer PRIVATE Eigen3::Eigen SDL2::SDL2 OpenGL::GL)

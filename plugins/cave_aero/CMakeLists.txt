cmake_minimum_required(VERSION 3.16)
project(cave_aero LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Gazebo Harmonic
find_package(gz-sim8 REQUIRED)
find_package(gz-plugin2 REQUIRED COMPONENTS register)
find_package(gz-transport13 REQUIRED)
find_package(gz-msgs10 REQUIRED)

add_library(CaveAero SHARED src/CaveAero.cc src/AeroModel.cc)
target_include_directories(CaveAero PRIVATE src)
target_link_libraries(CaveAero PRIVATE
  gz-sim8::gz-sim8
  gz-plugin2::register
  gz-transport13::gz-transport13
  gz-msgs10::gz-msgs10)

# Unit test of the pure aero formulas (no Gazebo needed at runtime)
add_executable(test_aero_model test/test_aero_model.cc src/AeroModel.cc)
target_include_directories(test_aero_model PRIVATE src)
enable_testing()
add_test(NAME aero_model COMMAND test_aero_model)

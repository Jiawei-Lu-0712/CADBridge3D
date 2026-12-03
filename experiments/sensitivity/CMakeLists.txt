cmake_minimum_required(VERSION 3.10)
project(cad_match_sensitivity CXX)

# Standalone sensitivity-experiment build. Deliberately mirrors the flags of the
# frozen root project (../CMakeLists.txt): same PCL components, same C++14, same
# generator usage, so the only difference versus the frozen binary is the source
# file itself (sensitivity_main.cpp = frozen main - guding.cpp + CLI switches).
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PCL 1.8 REQUIRED COMPONENTS common io filters features kdtree search registration)
find_package(OpenMP REQUIRED)

include_directories(${PCL_INCLUDE_DIRS})
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

add_executable(cad_match_sensitivity sensitivity_main.cpp)
target_link_libraries(cad_match_sensitivity ${PCL_LIBRARIES} OpenMP::OpenMP_CXX)

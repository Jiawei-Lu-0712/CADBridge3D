cmake_minimum_required(VERSION 3.10)
project(CADBridge3D LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PCL 1.8 REQUIRED COMPONENTS
    common io filters features kdtree search registration)
find_package(OpenMP REQUIRED)

add_definitions(${PCL_DEFINITIONS})
link_directories(${PCL_LIBRARY_DIRS})

add_executable(cadbridge3d src/cadbridge3d.cpp)
target_include_directories(cadbridge3d PRIVATE ${PCL_INCLUDE_DIRS})
target_link_libraries(cadbridge3d PRIVATE ${PCL_LIBRARIES} OpenMP::OpenMP_CXX)

option(CADBRIDGE3D_BUILD_MACPP_ADAPTER "Build the optional MAC++ adapter" OFF)
if(CADBRIDGE3D_BUILD_MACPP_ADAPTER)
    add_executable(cadbridge3d_macpp baselines/macpp/macpp_baseline.cpp)
    target_include_directories(cadbridge3d_macpp PRIVATE ${PCL_INCLUDE_DIRS})
    target_link_libraries(cadbridge3d_macpp PRIVATE ${PCL_LIBRARIES} OpenMP::OpenMP_CXX)
endif()

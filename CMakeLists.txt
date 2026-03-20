cmake_minimum_required(VERSION 3.20)
project(geom_detect LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(geom_detect main.cpp)

target_link_libraries(geom_detect PRIVATE ${OpenCV_LIBS})
target_include_directories(geom_detect PRIVATE ${OpenCV_INCLUDE_DIRS})

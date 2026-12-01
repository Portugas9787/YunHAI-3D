cmake_minimum_required(VERSION 3.16)
project(yunhai_orb_bridge LANGUAGES CXX)

set(ORB_SLAM3_ROOT "" CACHE PATH "Directory of the compiled ORB-SLAM3 checkout")
if(NOT EXISTS "${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so")
    message(FATAL_ERROR "Build ORB-SLAM3 first and set ORB_SLAM3_ROOT")
endif()

find_package(OpenCV 4 REQUIRED COMPONENTS core)
find_package(Eigen3 REQUIRED)
find_package(Pangolin REQUIRED)
add_library(yunhai_orb SHARED orb_bridge.cc)
target_compile_features(yunhai_orb PRIVATE cxx_std_17)
target_include_directories(yunhai_orb PRIVATE
    "${ORB_SLAM3_ROOT}"
    "${ORB_SLAM3_ROOT}/include"
    "${ORB_SLAM3_ROOT}/include/CameraModels"
    "${ORB_SLAM3_ROOT}/Thirdparty/Sophus"
)
target_link_libraries(yunhai_orb PRIVATE
    "${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so" Eigen3::Eigen ${OpenCV_LIBS} ${Pangolin_LIBRARIES}
)
add_executable(yunhai_orb_host orb_host.cc)
target_compile_features(yunhai_orb_host PRIVATE cxx_std_17)
target_link_libraries(yunhai_orb_host PRIVATE yunhai_orb)

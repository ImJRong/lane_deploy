cmake_minimum_required(VERSION 3.16)
project(LaneDeploy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# 依赖查找。ORT_ROOT / OpenVINO_DIR 可用 -D 覆盖，未指定时按解压目录、系统安装与 pip 包查找：
#   cmake -B build -DORT_ROOT=<onnxruntime 目录> -DOpenVINO_DIR=<openvino/cmake 目录>
if(DEFINED ORT_ROOT)
    set(ORT_HINT "${ORT_ROOT}")
else()
    set(ORT_HINT "$ENV{HOME}/onnxruntime-linux-x64-1.31.0")
endif()

find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS "${ORT_HINT}/include"
    PATH_SUFFIXES onnxruntime)
find_library(ORT_LIBRARY onnxruntime
    HINTS "${ORT_HINT}/lib"
    PATH_SUFFIXES ${CMAKE_LIBRARY_ARCHITECTURE})
if(NOT ORT_INCLUDE_DIR OR NOT ORT_LIBRARY)
    message(FATAL_ERROR
        "未找到 ONNX Runtime：用 -DORT_ROOT=<目录> 指定，或安装 libonnxruntime-dev。")
endif()
get_filename_component(ORT_LIB_DIR "${ORT_LIBRARY}" DIRECTORY)

if(NOT DEFINED OpenVINO_DIR)
    execute_process(
        COMMAND python3 -c "import openvino,os;print(os.path.dirname(openvino.__file__)+'/cmake')"
        OUTPUT_VARIABLE OpenVINO_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT EXISTS "${OpenVINO_DIR}/OpenVINOConfig.cmake")
    message(FATAL_ERROR
        "OpenVINO_DIR 无效：${OpenVINO_DIR}\n"
        "请用 -DOpenVINO_DIR=<目录> 指定，或 pip install openvino。")
endif()

find_package(OpenCV REQUIRED)
find_package(OpenVINO REQUIRED)
find_package(Threads REQUIRED)

# ONNX Runtime 版可执行文件
function(lane_add_ort target source)
    add_executable(${target} ${source})
    target_include_directories(${target} PRIVATE "${ORT_INCLUDE_DIR}" ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(${target} PRIVATE "${ORT_LIBRARY}" ${OpenCV_LIBS})
    set_target_properties(${target} PROPERTIES BUILD_RPATH "${ORT_LIB_DIR}")
endfunction()

# OpenVINO 版可执行文件，额外依赖通过 ARGN 传入
function(lane_add_ov target source)
    add_executable(${target} ${source})
    target_include_directories(${target} PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(${target} PRIVATE
        openvino::runtime openvino::frontend::onnx ${OpenCV_LIBS} ${ARGN})
endfunction()

# 单图检测
lane_add_ort(lane_ort src/lane_ort.cpp)
lane_add_ov(lane_ov src/lane_ov.cpp)

# 视频帧率测试
lane_add_ort(lane_fps_ort src/lane_fps_ort.cpp)
lane_add_ov(lane_fps_ov src/lane_fps_ov.cpp)

# 调试工具：多线程读帧、单图循环、逐层耗时
lane_add_ov(lane_fps_mt_ov src/lane_fps_mt_ov.cpp Threads::Threads)
lane_add_ov(lane_bench_ov src/lane_bench_ov.cpp)
lane_add_ov(lane_prof_ov src/lane_prof_ov.cpp)

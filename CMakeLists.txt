cmake_minimum_required(VERSION 3.16)
project(LaneDeploy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# 依赖路径。默认值对应当前开发机，换机器用 -D 覆盖：
#   cmake -B build -DORT_ROOT=<onnxruntime 解压目录> -DOpenVINO_DIR=<openvino/cmake 目录>
if(NOT DEFINED ORT_ROOT)
    set(ORT_ROOT "$ENV{HOME}/onnxruntime-linux-x64-1.31.0")
endif()
if(NOT DEFINED OpenVINO_DIR)
    set(OpenVINO_DIR "$ENV{HOME}/.local/lib/python3.14/site-packages/openvino/cmake")
endif()

if(NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR
        "ORT_ROOT 无效：${ORT_ROOT}\n"
        "请用 -DORT_ROOT=<onnxruntime 解压目录> 指定，该目录下应包含 include/ 和 lib/。")
endif()
if(NOT EXISTS "${OpenVINO_DIR}/OpenVINOConfig.cmake")
    message(FATAL_ERROR
        "OpenVINO_DIR 无效：${OpenVINO_DIR}\n"
        "请用 -DOpenVINO_DIR=<目录> 指定，可取：\n"
        "  python3 -c \"import openvino,os;print(os.path.dirname(openvino.__file__)+'/cmake')\"")
endif()

find_package(OpenCV REQUIRED)
find_package(OpenVINO REQUIRED)
find_package(Threads REQUIRED)

# ONNX Runtime 版可执行文件
function(lane_add_ort target source)
    add_executable(${target} ${source})
    target_include_directories(${target} PRIVATE "${ORT_ROOT}/include" ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(${target} PRIVATE "${ORT_ROOT}/lib/libonnxruntime.so" ${OpenCV_LIBS})
    set_target_properties(${target} PROPERTIES BUILD_RPATH "${ORT_ROOT}/lib")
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

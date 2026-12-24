cmake_minimum_required(VERSION 3.4.1)
project(rk_platform)

find_package(Threads REQUIRED)

# ================= 编译选项 =================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ================= 项目根路径 =================
set(PROJECT_ROOT ${CMAKE_CURRENT_SOURCE_DIR})

# ================= RK 相关库 =================
set(RKNN_API_PATH ${PROJECT_ROOT}/../rknn)
set(MPP_PATH      ${PROJECT_ROOT}/../mpp)

set(LIB_RKNN_RT   ${RKNN_API_PATH}/lib/librknnrt.so)
set(LIB_RKNN_API  ${RKNN_API_PATH}/lib/librknn_api.so)
set(LIB_RKMPP     ${MPP_PATH}/lib/librockchip_mpp.so)

# ================= FFmpeg =================
set(FFMPEG_ROOT        ${PROJECT_ROOT}/../ffmpeg-lite)
set(FFMPEG_INCLUDE_DIR ${FFMPEG_ROOT}/include)
set(FFMPEG_LIB_DIR     ${FFMPEG_ROOT}/lib)

# 检查FFmpeg目录是否存在
if(NOT EXISTS ${FFMPEG_ROOT})
    message(FATAL_ERROR "FFmpeg directory not found: ${FFMPEG_ROOT}")
endif()

# 检查 FFmpeg 头文件和库目录是否存在
if(NOT EXISTS ${FFMPEG_INCLUDE_DIR})
    message(FATAL_ERROR "FFmpeg include directory not found: ${FFMPEG_INCLUDE_DIR}")
endif()

if(NOT EXISTS ${FFMPEG_LIB_DIR})
    message(FATAL_ERROR "FFmpeg lib directory not found: ${FFMPEG_LIB_DIR}")
endif()

message(STATUS "Using local ffmpeg-lite from: ${FFMPEG_ROOT}")

# ================= OpenCV =================
set(OPENCV_ROOT        ${PROJECT_ROOT}/../opencv4-1)
set(OPENCV_INCLUDE_DIR ${OPENCV_ROOT}/include)
set(OPENCV_INCLUDE_OPENCV4_DIR ${OPENCV_ROOT}/include/opencv4)
set(OPENCV_LIB_DIR     ${OPENCV_ROOT}/lib)

# C++ OpenCV 头文件和动态库必须来自同一版本，否则 cv::Mat ABI 会损坏。
if(EXISTS ${OPENCV_INCLUDE_OPENCV4_DIR}
   AND EXISTS ${OPENCV_LIB_DIR}/libopencv_core.so
   AND EXISTS ${OPENCV_LIB_DIR}/libopencv_imgproc.so)
    set(OpenCV_LIBS
        ${OPENCV_LIB_DIR}/libopencv_core.so
        ${OPENCV_LIB_DIR}/libopencv_imgproc.so
    )
    set(OpenCV_INCLUDE_DIRS ${OPENCV_INCLUDE_OPENCV4_DIR})
    set(OPENCV_RUNTIME_RPATH "\$ORIGIN/../../opencv4-1/lib")
    message(STATUS "Using bundled OpenCV: ${OPENCV_ROOT}")
else()
    find_package(OpenCV REQUIRED COMPONENTS core imgproc)
    set(OPENCV_INCLUDE_DIR "")
    set(OPENCV_INCLUDE_OPENCV4_DIR ${OpenCV_INCLUDE_DIRS})
    set(OPENCV_RUNTIME_RPATH "")
    message(STATUS "Using system OpenCV ${OpenCV_VERSION}: ${OpenCV_INCLUDE_DIRS}")
endif()

# ================= 头文件 =================
include_directories(
    ${PROJECT_ROOT}
    ${PROJECT_ROOT}/include

    ${RKNN_API_PATH}/include
    ${MPP_PATH}/include

    ${FFMPEG_INCLUDE_DIR}
    ${OPENCV_INCLUDE_DIR}
    ${OPENCV_INCLUDE_OPENCV4_DIR}
)

# ================= demo 源码 =================
file(GLOB DEMO_LIB_SOURCES
    ${PROJECT_ROOT}/lib/*.cpp
)

add_executable(myDemo
    main.cpp
    ${DEMO_LIB_SOURCES}
)

# ================= 链接 =================
target_link_libraries(myDemo
    Threads::Threads
    # -------- FFmpeg --------
    ${FFMPEG_LIB_DIR}/libavcodec.so
    ${FFMPEG_LIB_DIR}/libavformat.so
    ${FFMPEG_LIB_DIR}/libavutil.so

    # -------- OpenCV --------
    ${OpenCV_LIBS}

    # -------- Rockchip --------
    ${LIB_RKMPP}
    ${LIB_RKNN_API}
    ${LIB_RKNN_RT}
)

# ================= 运行期 so 搜索路径 =================
# 构建RPATH列表（全部使用本地路径 + 系统库路径用于x264/x265）
set(RUNTIME_RPATH_LIST
    "\$ORIGIN/../../ffmpeg-lite/lib"
    "\$ORIGIN/../../rknn/lib"
    "\$ORIGIN/../../mpp/lib"
    ${OPENCV_RUNTIME_RPATH}
    /usr/lib/aarch64-linux-gnu
)

set_target_properties(myDemo PROPERTIES
    BUILD_RPATH "${RUNTIME_RPATH_LIST}"
    INSTALL_RPATH "${RUNTIME_RPATH_LIST}"
)

target_compile_options(myDemo PRIVATE -Wall -Wextra)

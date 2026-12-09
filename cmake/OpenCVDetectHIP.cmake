# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.
# Copyright (C) 2026, BigVision LLC, all rights reserved.
# Third party copyrights are property of their respective owners.

# Detection and reporting. With HAVE_HIP, opencv_core builds the HIP backend of the non-CPU HAL
# (modules/core/CMakeLists.txt); nothing here may change flags or definitions for other targets.

# check_language() finds hipcc even when no GPU architecture was found and HIP was not enabled
get_property(_ocv_enabled_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(NOT HAVE_ACCEL_HIP_JIT AND NOT "HIP" IN_LIST _ocv_enabled_languages)
  unset(_ocv_enabled_languages)
  message(STATUS "HIP: hipcc not enabled as a language, HIP support disabled.")
  return()
endif()
unset(_ocv_enabled_languages)

find_package(hip QUIET
  HINTS "${ROCM_PATH}" ENV ROCM_PATH ENV HIP_PATH PATHS /opt/rocm
  PATH_SUFFIXES lib/cmake/hip lib64/cmake/hip
  NO_DEFAULT_PATH)
if(NOT hip_FOUND)
  find_package(hip QUIET)
endif()
if(NOT hip_FOUND)
  message(STATUS "HIP: find_package(hip) failed, HIP support disabled.")
  return()
endif()

if(HAVE_ACCEL_HIP_JIT)
  set(_hiprtc_sdk "${hip_DIR};${hip_VERSION};${ROCM_PATH};$ENV{HIP_PATH}")
  if(NOT "${OPENCV_HIPRTC_SDK}" STREQUAL "${_hiprtc_sdk}")
    foreach(_cache OPENCV_HIPRTC_INCLUDE_DIR OPENCV_HIPRTC_LIBRARY OPENCV_HIPRTC_DLL)
      unset(${_cache} CACHE)
    endforeach()
  endif()
  set(OPENCV_HIPRTC_SDK "${_hiprtc_sdk}" CACHE INTERNAL "HIP SDK used for HIPRTC discovery" FORCE)
  unset(_hiprtc_sdk)
  find_path(OPENCV_HIPRTC_INCLUDE_DIR hip/hiprtc.h HINTS ${hip_INCLUDE_DIRS} ${HIP_INCLUDE_DIRS} "${hip_DIR}/../../../include" "${ROCM_PATH}/include" /opt/rocm/include)
  find_library(OPENCV_HIPRTC_LIBRARY hiprtc HINTS "${hip_LIB_INSTALL_DIR}" "${hip_DIR}/../.." "${ROCM_PATH}/lib" /opt/rocm/lib)
  if(NOT OPENCV_HIPRTC_INCLUDE_DIR)
    message(WARNING "HIP HAL JIT: hiprtc headers unavailable; operations will use the CPU. Set OPENCV_ACCEL_AOT=ON to compile the kernels with hipcc.")
  endif()
  if(WIN32)
    set(_hiprtc_dll_names hiprtc.dll)
    if(hip_VERSION MATCHES "^([0-9]+)\\.([0-9]+)")
      set(_hiprtc_major "${CMAKE_MATCH_1}")
      set(_hiprtc_minor "${CMAKE_MATCH_2}")
      foreach(_part major minor)
        if(_hiprtc_${_part} LESS 10)
          set(_hiprtc_${_part} "0${_hiprtc_${_part}}")
        endif()
      endforeach()
      list(INSERT _hiprtc_dll_names 0 "hiprtc${_hiprtc_major}${_hiprtc_minor}.dll")
    endif()
    find_file(OPENCV_HIPRTC_DLL NAMES ${_hiprtc_dll_names}
      HINTS "${hip_DIR}/../../../bin" "${ROCM_PATH}/bin" "$ENV{HIP_PATH}/bin")
    mark_as_advanced(OPENCV_HIPRTC_DLL)
    unset(_hiprtc_dll_names)
    unset(_hiprtc_major)
    unset(_hiprtc_minor)
  endif()
  mark_as_advanced(OPENCV_HIPRTC_INCLUDE_DIR OPENCV_HIPRTC_LIBRARY)
endif()

set(HAVE_HIP 1)

include("${OpenCV_SOURCE_DIR}/cmake/OpenCVDetectROCm.cmake")

if(NOT HAVE_ACCEL_HIP_JIT)
  set(_ocv_hip_kernels "AOT for ${CMAKE_HIP_ARCHITECTURES}")
else()
  set(_ocv_hip_kernels "JIT for the runtime device")
endif()
if(ROCM_FOUND)
  message(STATUS "HIP: ROCm ${ROCM_VERSION}, HIP ${hip_VERSION}, ${_ocv_hip_kernels}")
else()
  message(STATUS "HIP: ${hip_VERSION} (ROCm version unknown), ${_ocv_hip_kernels}")
endif()
unset(_ocv_hip_kernels)

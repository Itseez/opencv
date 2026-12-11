# Downloads the OpenVINO runtime package published by Intel (DOWNLOAD_OPENVINO=ON) and points
# OpenVINO_DIR to it. The package is checked against the SHA-256 published next to it.
#
# Result:
# - OpenVINO_DIR
# - OPENVINO_DOWNLOAD_ROOT: the unpacked package
# - ocv_openvino_deploy_download(): link and install rules, called once OpenVINO is found

if(NOT OPENVINO_DOWNLOAD_VERSION MATCHES "^([0-9]+)\\.([0-9]+)\\.([0-9]+)\\.[0-9]+\\.[0-9a-f]+$")
  message(FATAL_ERROR "DOWNLOAD_OPENVINO: OPENVINO_DOWNLOAD_VERSION='${OPENVINO_DOWNLOAD_VERSION}' is not a full "
                      "build number such as 2026.4.1.22982.07f9c262b05, as used in the package names at "
                      "https://storage.openvinotoolkit.org/repositories/openvino/packages/")
endif()
# 2026.1.0.21367.63e31528c62 is published in packages/2026.1, 2026.4.1.22982.07f9c262b05 in packages/2026.4.1
if(CMAKE_MATCH_3 EQUAL 0)
  set(_ov_release "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
else()
  set(_ov_release "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}.${CMAKE_MATCH_3}")
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _ov_cpu)
set(_ov_package "")
if(CMAKE_SYSTEM_NAME STREQUAL "Windows" AND (X86_64 OR _ov_cpu MATCHES "^(x86_64|amd64)$"))
  set(_ov_package "windows/openvino_toolkit_windows_${OPENVINO_DOWNLOAD_VERSION}_x86_64.zip")
  set(_ov_lib_subdir "runtime/bin/intel64/Release")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND _ov_cpu MATCHES "^(arm64|aarch64)$")
  set(_ov_package "macos/openvino_toolkit_macos_12_6_${OPENVINO_DOWNLOAD_VERSION}_arm64.tgz")
  set(_ov_lib_subdir "runtime/lib/arm64/Release")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND (X86_64 OR _ov_cpu MATCHES "^(x86_64|amd64)$"))
  # built on RHEL 8 (glibc 2.28), so it also runs on newer distributions
  set(_ov_package "linux/openvino_toolkit_rhel8_${OPENVINO_DOWNLOAD_VERSION}_x86_64.tgz")
  set(_ov_lib_subdir "runtime/lib/intel64")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND (AARCH64 OR _ov_cpu MATCHES "^(aarch64|arm64)$"))
  set(_ov_package "linux/openvino_toolkit_ubuntu22_${OPENVINO_DOWNLOAD_VERSION}_arm64.tgz")
  set(_ov_lib_subdir "runtime/lib/aarch64")
endif()
if(NOT _ov_package)
  message(FATAL_ERROR "DOWNLOAD_OPENVINO: there is no OpenVINO package for CMAKE_SYSTEM_NAME='${CMAKE_SYSTEM_NAME}', "
                      "CMAKE_SYSTEM_PROCESSOR='${CMAKE_SYSTEM_PROCESSOR}'. Disable DOWNLOAD_OPENVINO and set "
                      "OpenVINO_DIR to an installed OpenVINO.")
endif()

set(_ov_url "https://storage.openvinotoolkit.org/repositories/openvino/packages/${_ov_release}/${_ov_package}")
get_filename_component(_ov_file "${_ov_package}" NAME)
string(REGEX REPLACE "\\.(tgz|zip)$" "" _ov_name "${_ov_file}")
set(_ov_archive "${OPENCV_DOWNLOAD_PATH}/openvino/${_ov_file}")
set(OPENVINO_DOWNLOAD_ROOT "${OpenCV_BINARY_DIR}/3rdparty/openvino/${_ov_name}")

# The storage answers missing files with an HTML page, so the checksum file also tells
# whether the package exists
if(NOT EXISTS "${_ov_archive}.sha256")
  file(DOWNLOAD "${_ov_url}.sha256" "${_ov_archive}.sha256" STATUS _ov_status)
  list(GET _ov_status 0 _ov_status_code)
  if(NOT _ov_status_code EQUAL 0)
    file(REMOVE "${_ov_archive}.sha256")
    message(FATAL_ERROR "DOWNLOAD_OPENVINO: cannot download ${_ov_url}.sha256: ${_ov_status}")
  endif()
endif()
file(READ "${_ov_archive}.sha256" _ov_sha256 LIMIT 64)
string(LENGTH "${_ov_sha256}" _ov_sha256_length)
if(NOT _ov_sha256_length EQUAL 64 OR NOT _ov_sha256 MATCHES "^[0-9a-fA-F]+$")
  file(REMOVE "${_ov_archive}.sha256")
  message(FATAL_ERROR "DOWNLOAD_OPENVINO: no checksum at ${_ov_url}.sha256, so there is no such package. "
                      "Check OPENVINO_DOWNLOAD_VERSION, or set OpenVINO_DIR to an installed OpenVINO.")
endif()
string(TOLOWER "${_ov_sha256}" _ov_sha256)

# file(DOWNLOAD) keeps an existing archive if its hash matches
message(STATUS "OpenVINO: package ${_ov_url}")
file(DOWNLOAD "${_ov_url}" "${_ov_archive}" EXPECTED_HASH SHA256=${_ov_sha256} SHOW_PROGRESS STATUS _ov_status)
list(GET _ov_status 0 _ov_status_code)
if(NOT _ov_status_code EQUAL 0)
  file(REMOVE "${_ov_archive}")
  message(FATAL_ERROR "DOWNLOAD_OPENVINO: cannot download ${_ov_url}: ${_ov_status}")
endif()

if(NOT EXISTS "${OPENVINO_DOWNLOAD_ROOT}/runtime/cmake/OpenVINOConfig.cmake")
  message(STATUS "OpenVINO: unpacking ${_ov_file} to ${OPENVINO_DOWNLOAD_ROOT}")
  file(REMOVE_RECURSE "${OPENVINO_DOWNLOAD_ROOT}")
  file(MAKE_DIRECTORY "${OpenCV_BINARY_DIR}/3rdparty/openvino")
  execute_process(COMMAND "${CMAKE_COMMAND}" -E tar xf "${_ov_archive}"
                  WORKING_DIRECTORY "${OpenCV_BINARY_DIR}/3rdparty/openvino"
                  RESULT_VARIABLE _ov_result)
  if(NOT _ov_result EQUAL 0 OR NOT EXISTS "${OPENVINO_DOWNLOAD_ROOT}/runtime/cmake/OpenVINOConfig.cmake")
    message(FATAL_ERROR "DOWNLOAD_OPENVINO: cannot unpack ${_ov_archive}")
  endif()
endif()

set(OpenVINO_DIR "${OPENVINO_DOWNLOAD_ROOT}/runtime/cmake" CACHE PATH "OpenVINO package directory" FORCE)
set(OPENVINO_DOWNLOAD_LIB_DIR "${OPENVINO_DOWNLOAD_ROOT}/${_ov_lib_subdir}")
if(WIN32)
  set(OPENVINO_DOWNLOAD_TBB_DIR "${OPENVINO_DOWNLOAD_ROOT}/runtime/3rdparty/tbb/bin")
else()
  set(OPENVINO_DOWNLOAD_TBB_DIR "${OPENVINO_DOWNLOAD_ROOT}/runtime/3rdparty/tbb/lib")
endif()

# Appends to <link_var> what the downloaded runtime needs at link time, and installs the runtime
# libraries (core, device plugins, ONNX and IR frontends, TBB) next to the OpenCV libraries
function(ocv_openvino_deploy_download link_var)
  set(link "${${link_var}}")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND BUILD_SHARED_LIBS)
    # libopenvino.so and the plugins need libtbb.so.12 but have no RUNPATH, so the loader looks for it
    # in the system paths only, and finds there another TBB or none. Depending on TBB directly makes
    # the loader take it from the RUNPATH of the OpenCV libraries; libtbbbind needs libhwloc the same way.
    list(APPEND link "-Wl,--push-state,--no-as-needed"
                     "${OPENVINO_DOWNLOAD_TBB_DIR}/libtbb.so" "${OPENVINO_DOWNLOAD_TBB_DIR}/libhwloc.so"
                     "-Wl,--pop-state")
  endif()
  set(${link_var} "${link}" PARENT_SCOPE)

  if(WIN32)
    file(GLOB libs "${OPENVINO_DOWNLOAD_LIB_DIR}/openvino.dll" "${OPENVINO_DOWNLOAD_LIB_DIR}/openvino_*_plugin.dll"
                   "${OPENVINO_DOWNLOAD_LIB_DIR}/openvino_intel_npu_*.dll"
                   "${OPENVINO_DOWNLOAD_LIB_DIR}/openvino_onnx_frontend.dll" "${OPENVINO_DOWNLOAD_LIB_DIR}/openvino_ir_frontend.dll"
                   "${OPENVINO_DOWNLOAD_LIB_DIR}/cache.json"
                   "${OPENVINO_DOWNLOAD_TBB_DIR}/tbb*.dll")
    list(FILTER libs EXCLUDE REGEX "_debug\\.dll$")
    set(destination "${OPENCV_BIN_INSTALL_PATH}")
    # tests and samples find the DLLs, and openvino.dll finds the plugins, in the same folder
    foreach(lib ${libs})
      if(CMAKE_CONFIGURATION_TYPES)
        foreach(config ${CMAKE_CONFIGURATION_TYPES})
          file(COPY "${lib}" DESTINATION "${EXECUTABLE_OUTPUT_PATH}/${config}")
        endforeach()
      else()
        file(COPY "${lib}" DESTINATION "${EXECUTABLE_OUTPUT_PATH}")
      endif()
    endforeach()
  else()
    set(sfx "${CMAKE_SHARED_LIBRARY_SUFFIX}")
    file(GLOB libs "${OPENVINO_DOWNLOAD_LIB_DIR}/libopenvino${sfx}*" "${OPENVINO_DOWNLOAD_LIB_DIR}/libopenvino.*${sfx}"
                   "${OPENVINO_DOWNLOAD_LIB_DIR}/libopenvino_*_plugin.so"
                   "${OPENVINO_DOWNLOAD_LIB_DIR}/libopenvino_onnx_frontend*" "${OPENVINO_DOWNLOAD_LIB_DIR}/libopenvino_ir_frontend*"
                   "${OPENVINO_DOWNLOAD_LIB_DIR}/cache.json"
                   "${OPENVINO_DOWNLOAD_TBB_DIR}/lib*${sfx}*")
    set(destination "${OPENCV_LIB_INSTALL_PATH}")
  endif()
  install(FILES ${libs} DESTINATION "${destination}" COMPONENT libs)
  ocv_install_3rdparty_licenses(openvino "${OPENVINO_DOWNLOAD_ROOT}/docs/licensing/LICENSE")
  ocv_install_3rdparty_licenses(openvino-tbb "${OPENVINO_DOWNLOAD_ROOT}/runtime/3rdparty/tbb/TBB-LICENSE")
endfunction()

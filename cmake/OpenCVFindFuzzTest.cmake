# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.

set(HAVE_FUZZTEST OFF)

if(BUILD_FUZZ_TESTS)
  set(_fuzztest_src_dir "")
  if(FUZZTEST_SOURCE_PATH AND EXISTS "${FUZZTEST_SOURCE_PATH}/CMakeLists.txt")
    message(STATUS "Use external FuzzTest ${FUZZTEST_SOURCE_PATH}")
    set(_fuzztest_src_dir "${FUZZTEST_SOURCE_PATH}")
  else()
    ocv_update(FUZZTEST_VERSION "2026-06-29")
    ocv_update(FUZZTEST_HASH "7a98889baf1fc17db983d40d2cf5db7b")
    set(FUZZTEST_DOWNLOAD_DIR "${OpenCV_BINARY_DIR}/3rdparty/fuzztest")
    ocv_download(
      FILENAME "${FUZZTEST_VERSION}.tar.gz"
      HASH "${FUZZTEST_HASH}"
      URL
        "${OPENCV_FUZZTEST_URL}"
        "$ENV{OPENCV_FUZZTEST_URL}"
        "https://github.com/google/fuzztest/archive/refs/tags/"
      DESTINATION_DIR "${FUZZTEST_DOWNLOAD_DIR}"
      ID FUZZTEST
      STATUS _fuzztest_download_res
      UNPACK RELATIVE_URL
    )
    if(_fuzztest_download_res)
      set(_fuzztest_src_dir "${FUZZTEST_DOWNLOAD_DIR}/fuzztest-${FUZZTEST_VERSION}")
    else()
      message(WARNING "Failed to download FuzzTest. Disabling BUILD_FUZZ_TESTS.")
      set(BUILD_FUZZ_TESTS OFF CACHE BOOL "Build fuzz tests" FORCE)
    endif()
  endif()

  if(_fuzztest_src_dir)
    set(BUILD_SHARED_LIBS_SAVED ${BUILD_SHARED_LIBS})
    set(BUILD_SHARED_LIBS OFF)
    set(_fuzztest_saved_c_flags "${CMAKE_C_FLAGS}")
    set(_fuzztest_saved_cxx_flags "${CMAKE_CXX_FLAGS}")
    string(REPLACE "-fvisibility=hidden" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    string(REPLACE "-fvisibility-inlines-hidden" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    string(REPLACE "-fvisibility=hidden" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REPLACE "-fvisibility-inlines-hidden" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -w")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -w")
    set(CMAKE_SKIP_INSTALL_RULES_SAVED_DEFINED FALSE)
    if(DEFINED CMAKE_SKIP_INSTALL_RULES)
      set(CMAKE_SKIP_INSTALL_RULES_SAVED_DEFINED TRUE)
      set(CMAKE_SKIP_INSTALL_RULES_SAVED "${CMAKE_SKIP_INSTALL_RULES}")
    endif()
    set(CMAKE_SKIP_INSTALL_RULES ON)

    set(FUZZTEST_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(ANTLR_BUILD_CPP_TESTS OFF CACHE BOOL "" FORCE)
    set(ANTLR_BUILD_SHARED OFF CACHE BOOL "" FORCE)
    set(ANTLR4_INSTALL OFF CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

    add_subdirectory("${_fuzztest_src_dir}" "${OpenCV_BINARY_DIR}/3rdparty/fuzztest-build" EXCLUDE_FROM_ALL)

    if(CMAKE_SKIP_INSTALL_RULES_SAVED_DEFINED)
      set(CMAKE_SKIP_INSTALL_RULES "${CMAKE_SKIP_INSTALL_RULES_SAVED}")
    else()
      unset(CMAKE_SKIP_INSTALL_RULES)
    endif()
    set(CMAKE_C_FLAGS "${_fuzztest_saved_c_flags}")
    set(CMAKE_CXX_FLAGS "${_fuzztest_saved_cxx_flags}")
    set(BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS_SAVED})
    set(HAVE_FUZZTEST ON)
  endif()
endif()

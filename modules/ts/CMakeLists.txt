set(the_description "The ts module")

if(NOT BUILD_opencv_ts AND NOT BUILD_TESTS AND NOT BUILD_PERF_TESTS AND NOT BUILD_FUZZ_TESTS)
  ocv_module_disable(ts)
endif()

set(OPENCV_MODULE_TYPE STATIC)
set(OPENCV_MODULE_IS_PART_OF_WORLD FALSE)

if(WINRT)
  # WINRT doesn't have access to environment variables
  # so adding corresponding macros during CMake run
  add_env_definitions(OPENCV_TEST_DATA_PATH)
  add_env_definitions(OPENCV_PERF_VALIDATION_DIR)
endif()

ocv_warnings_disable(CMAKE_CXX_FLAGS -Wundef)

ocv_add_module(ts INTERNAL opencv_core opencv_imgproc opencv_imgcodecs opencv_videoio opencv_highgui)

ocv_glob_module_sources()
ocv_module_include_directories()
ocv_create_module()

if(CV_CLANG_CL AND AARCH64)
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/ts_gtest.cpp" PROPERTIES COMPILE_OPTIONS "/O1")
endif()

# generate config file
set(OPENCV_TESTS_CONFIG_FILE "${CMAKE_BINARY_DIR}/opencv_tests_config.hpp")
set(OPENCV_TESTS_CONFIG_STR "")
if(CMAKE_INSTALL_PREFIX)
  set(OPENCV_TESTS_CONFIG_STR "${OPENCV_TESTS_CONFIG_STR}
#define OPENCV_INSTALL_PREFIX \"${CMAKE_INSTALL_PREFIX}\"
")
endif()
if(OPENCV_TEST_DATA_INSTALL_PATH)
  set(OPENCV_TESTS_CONFIG_STR "${OPENCV_TESTS_CONFIG_STR}
#define OPENCV_TEST_DATA_INSTALL_PATH \"${OPENCV_TEST_DATA_INSTALL_PATH}\"
")
endif()
if(EXISTS "${OPENCV_TESTS_CONFIG_FILE}")
  file(READ "${OPENCV_TESTS_CONFIG_FILE}" __content)
endif()
if(NOT OPENCV_TESTS_CONFIG_STR STREQUAL "${__content}")
  file(WRITE "${OPENCV_TESTS_CONFIG_FILE}" "${OPENCV_TESTS_CONFIG_STR}")
endif()

if(OPENCV_DISABLE_THREAD_SUPPORT)
  # This is required to disable threads in the ts module, as
  # described in `ts_gtest.h`.
  ocv_target_compile_definitions(${the_module} PUBLIC GTEST_HAS_PTHREAD=0)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
  include(CheckLibraryExists)
  CHECK_LIBRARY_EXISTS(regex regexec "" HAVE_REGEX_LIBRARY)
  if(HAVE_REGEX_LIBRARY)
    ocv_target_link_libraries(${the_module} PUBLIC regex)
  endif()
endif()

if(BUILD_FUZZ_TESTS)
  set(CAN_BUILD_FUZZ_TEST OFF)
  if(NOT CMAKE_VERSION VERSION_LESS "3.19")
    set(BUILD_SHARED_LIBS_SAVED ${BUILD_SHARED_LIBS})
    set(BUILD_SHARED_LIBS OFF)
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

    if(IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/fuzztest)
      add_subdirectory(fuzztest EXCLUDE_FROM_ALL)
      set(CAN_BUILD_FUZZ_TEST ON)
    else()
      include(FetchContent)
      if(NOT CMAKE_VERSION VERSION_LESS "3.28")
        FetchContent_Declare(fuzztest
          GIT_REPOSITORY https://github.com/google/fuzztest.git
          GIT_TAG 2026-06-29
          EXCLUDE_FROM_ALL
        )
      else()
        FetchContent_Declare(fuzztest
          GIT_REPOSITORY https://github.com/google/fuzztest.git
          GIT_TAG 2026-06-29
        )
      endif()
      FetchContent_MakeAvailable(fuzztest)
      if(CMAKE_VERSION VERSION_LESS "3.28" AND DEFINED fuzztest_SOURCE_DIR)
        set_property(DIRECTORY "${fuzztest_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL TRUE)
      endif()
      set(CAN_BUILD_FUZZ_TEST ON)
    endif()

    if(CMAKE_SKIP_INSTALL_RULES_SAVED_DEFINED)
      set(CMAKE_SKIP_INSTALL_RULES "${CMAKE_SKIP_INSTALL_RULES_SAVED}")
    else()
      unset(CMAKE_SKIP_INSTALL_RULES)
    endif()
    set(BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS_SAVED})
  endif()

  if(CAN_BUILD_FUZZ_TEST)
    ocv_target_compile_definitions(${the_module} PUBLIC OPENCV_BUILD_FUZZ_TESTS)
    ocv_target_link_libraries(${the_module} PRIVATE fuzztest::fuzztest)
  endif()
endif(BUILD_FUZZ_TESTS)

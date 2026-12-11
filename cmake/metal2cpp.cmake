if(NOT EXISTS "${METAL_DIR}")
  message(FATAL_ERROR "Specified wrong Metal kernels directory: ${METAL_DIR}")
endif()

file(GLOB metal_list "${METAL_DIR}/*.metal")
list(SORT metal_list)

if(NOT metal_list)
  message(FATAL_ERROR "Can't find Metal kernels in directory: ${METAL_DIR}")
endif()

string(REGEX REPLACE "\\.cpp$" ".hpp" OUTPUT_HPP "${OUTPUT}")
get_filename_component(OUTPUT_HPP_NAME "${OUTPUT_HPP}" NAME)

set(ns_module "${MODULE_NAME}")
if(ns_module MATCHES "^[0-9]")
  set(ns_module "_${ns_module}")
endif()

set(guard_name "OPENCV_${ns_module}_METAL_KERNELS_HPP")
string(TOUPPER "${guard_name}" guard_name)

set(STR_HPP "// This file is auto-generated. Do not edit!
#ifndef ${guard_name}
#define ${guard_name}

namespace cv { namespace accel { namespace metal_impl { namespace ${ns_module}_kernels {
")

set(STR_CPP "// This file is auto-generated. Do not edit!
#include \"${OUTPUT_HPP_NAME}\"

namespace cv { namespace accel { namespace metal_impl { namespace ${ns_module}_kernels {
")

foreach(mtl ${metal_list})
  get_filename_component(mtl_name "${mtl}" NAME_WE)
  file(READ "${mtl}" lines)
  string(REPLACE "\r" "" lines "${lines}")
  string(REPLACE "\\" "\\\\" lines "${lines}")
  string(REPLACE "\"" "\\\"" lines "${lines}")
  string(REPLACE "\n" "\\n\"\n\"" lines "${lines}")

  set(STR_HPP "${STR_HPP}extern const char* const ${mtl_name}_msl;\n")
  set(STR_CPP "${STR_CPP}extern const char* const ${mtl_name}_msl =\n\"${lines}\\n\";\n\n")
endforeach()

set(STR_HPP "${STR_HPP}\n}}}} // namespace cv::accel::metal_impl::${ns_module}_kernels\n\n#endif // ${guard_name}\n")
set(STR_CPP "${STR_CPP}\n}}}} // namespace cv::accel::metal_impl::${ns_module}_kernels\n")

file(WRITE "${OUTPUT}" "${STR_CPP}")

set(hpp_lines "")
if(EXISTS "${OUTPUT_HPP}")
  file(READ "${OUTPUT_HPP}" hpp_lines)
endif()
if(NOT hpp_lines STREQUAL "${STR_HPP}")
  file(WRITE "${OUTPUT_HPP}" "${STR_HPP}")
endif()

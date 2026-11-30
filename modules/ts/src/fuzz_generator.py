#!/usr/bin/env python3
# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.

import argparse
import json
import os
import re
import sys

# Add python binding generator directory to find hdr_parser.py
opencv_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.append(os.path.join(opencv_root, "modules/python/src2"))

import hdr_parser

# Supported types: normalized header type -> (C++ parameter type, FuzzTest domain)
TYPE_SPECS = {
    "Mat": ("cv::Mat", "opencv_fuzztest::Arbitrary2DMat()"),
    "vector_Mat": ("std::vector<cv::Mat>", "opencv_fuzztest::ArbitraryVector2DMat()"),
    "vector<Mat>": ("std::vector<cv::Mat>", "opencv_fuzztest::ArbitraryVector2DMat()"),
    "int": ("int", "fuzztest::Arbitrary<int>()"),
    "int32_t": ("int", "fuzztest::Arbitrary<int>()"),
    "vector_int": ("std::vector<int>", "fuzztest::Arbitrary<std::vector<int>>()"),
    "vector<int>": ("std::vector<int>", "fuzztest::Arbitrary<std::vector<int>>()"),
    "float": ("float", "fuzztest::Arbitrary<float>()"),
    "vector_float": ("std::vector<float>", "fuzztest::Arbitrary<std::vector<float>>()"),
    "vector<float>": ("std::vector<float>", "fuzztest::Arbitrary<std::vector<float>>()"),
    "double": ("double", "fuzztest::Arbitrary<double>()"),
    "vector_double": ("std::vector<double>", "fuzztest::Arbitrary<std::vector<double>>()"),
    "vector<double>": ("std::vector<double>", "fuzztest::Arbitrary<std::vector<double>>()"),
    "bool": ("bool", "fuzztest::Arbitrary<bool>()"),
    "size_t": ("size_t", "fuzztest::Arbitrary<size_t>()"),
    "uchar": ("unsigned char", "fuzztest::Arbitrary<unsigned char>()"),
    "uint8_t": ("uint8_t", "fuzztest::Arbitrary<uint8_t>()"),
    "int64": ("int64_t", "fuzztest::Arbitrary<int64_t>()"),
    "int64_t": ("int64_t", "fuzztest::Arbitrary<int64_t>()"),
    "string": ("std::string", "fuzztest::Arbitrary<std::string>()"),
    "String": ("std::string", "fuzztest::Arbitrary<std::string>()"),
    "std::string": ("std::string", "fuzztest::Arbitrary<std::string>()"),
    "Scalar": ("cv::Scalar", "opencv_fuzztest::ArbitraryScalar()"),
    "Size": ("cv::Size", "opencv_fuzztest::ArbitrarySize()"),
    "Point": ("cv::Point", "opencv_fuzztest::ArbitraryPoint()"),
    "Point2f": ("cv::Point2f", "opencv_fuzztest::ArbitraryPoint2f()"),
    "Point3f": ("cv::Point3f", "opencv_fuzztest::ArbitraryPoint3f()"),
    "Point3d": ("cv::Point3d", "opencv_fuzztest::ArbitraryPoint3d()"),
    "Point3i": ("cv::Point3i", "opencv_fuzztest::ArbitraryPoint3i()"),
    "Rect": ("cv::Rect", "opencv_fuzztest::ArbitraryRect()"),
    "TermCriteria": ("cv::TermCriteria", "opencv_fuzztest::ArbitraryTermCriteria()"),
    "vector_Point": ("std::vector<cv::Point>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint())"),
    "vector<Point>": ("std::vector<cv::Point>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint())"),
    "vector_Point2f": ("std::vector<cv::Point2f>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint2f())"),
    "vector<Point2f>": ("std::vector<cv::Point2f>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint2f())"),
    "vector_Point3f": ("std::vector<cv::Point3f>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint3f())"),
    "vector<Point3f>": ("std::vector<cv::Point3f>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint3f())"),
    "vector_Point3d": ("std::vector<cv::Point3d>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint3d())"),
    "vector<Point3d>": ("std::vector<cv::Point3d>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint3d())"),
    "vector_Point3i": ("std::vector<cv::Point3i>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint3i())"),
    "vector<Point3i>": ("std::vector<cv::Point3i>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint3i())"),
    "vector_Size": ("std::vector<cv::Size>", "fuzztest::VectorOf(opencv_fuzztest::ArbitrarySize())"),
    "vector<Size>": ("std::vector<cv::Size>", "fuzztest::VectorOf(opencv_fuzztest::ArbitrarySize())"),
    "vector_Rect": ("std::vector<cv::Rect>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryRect())"),
    "vector<Rect>": ("std::vector<cv::Rect>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryRect())"),
    "vector_vector_Point": ("std::vector<std::vector<cv::Point>>", "fuzztest::VectorOf(fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint()))"),
    "vector<vector<Point>>": ("std::vector<std::vector<cv::Point>>", "fuzztest::VectorOf(fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint()))"),
    "vector_vector_Point2f": ("std::vector<std::vector<cv::Point2f>>", "fuzztest::VectorOf(fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint2f()))"),
    "vector<vector<Point2f>>": ("std::vector<std::vector<cv::Point2f>>", "fuzztest::VectorOf(fuzztest::VectorOf(opencv_fuzztest::ArbitraryPoint2f()))"),
    "vector_vector_Mat": ("std::vector<std::vector<cv::Mat>>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryVector2DMat())"),
    "vector<vector<Mat>>": ("std::vector<std::vector<cv::Mat>>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryVector2DMat())"),
    "vector_uchar": ("std::vector<uchar>", "fuzztest::Arbitrary<std::vector<uchar>>().WithMaxSize(4096)"),
    "vector<uchar>": ("std::vector<uchar>", "fuzztest::Arbitrary<std::vector<uchar>>().WithMaxSize(4096)"),
    "vector<unsigned char>": ("std::vector<unsigned char>", "fuzztest::Arbitrary<std::vector<unsigned char>>().WithMaxSize(4096)"),
    "vector<uint8_t>": ("std::vector<uint8_t>", "fuzztest::Arbitrary<std::vector<uint8_t>>().WithMaxSize(4096)"),
    "vector_char": ("std::vector<char>", "fuzztest::Arbitrary<std::vector<char>>().WithMaxSize(4096)"),
    "vector<char>": ("std::vector<char>", "fuzztest::Arbitrary<std::vector<char>>().WithMaxSize(4096)"),
    "vector_String": ("std::vector<std::string>", "fuzztest::VectorOf(fuzztest::Arbitrary<std::string>()).WithMaxSize(10)"),
    "vector<String>": ("std::vector<std::string>", "fuzztest::VectorOf(fuzztest::Arbitrary<std::string>()).WithMaxSize(10)"),
    "vector<std::string>": ("std::vector<std::string>", "fuzztest::VectorOf(fuzztest::Arbitrary<std::string>()).WithMaxSize(10)"),
    "Point2d": ("cv::Point2d", "opencv_fuzztest::ArbitraryPoint2d()"),
    "Point2i": ("cv::Point2i", "opencv_fuzztest::ArbitraryPoint()"),
    "Size2f": ("cv::Size2f", "opencv_fuzztest::ArbitrarySize2f()"),
    "Size2d": ("cv::Size2d", "opencv_fuzztest::ArbitrarySize2d()"),
    "Rect2d": ("cv::Rect2d", "opencv_fuzztest::ArbitraryRect2d()"),
    "RotatedRect": ("cv::RotatedRect", "opencv_fuzztest::ArbitraryRotatedRect()"),
    "Range": ("cv::Range", "opencv_fuzztest::ArbitraryRange()"),
    "KeyPoint": ("cv::KeyPoint", "opencv_fuzztest::ArbitraryKeyPoint()"),
    "vector_KeyPoint": ("std::vector<cv::KeyPoint>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryKeyPoint()).WithMaxSize(100)"),
    "vector<KeyPoint>": ("std::vector<cv::KeyPoint>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryKeyPoint()).WithMaxSize(100)"),
    "DMatch": ("cv::DMatch", "opencv_fuzztest::ArbitraryDMatch()"),
    "vector_DMatch": ("std::vector<cv::DMatch>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryDMatch()).WithMaxSize(100)"),
    "vector<DMatch>": ("std::vector<cv::DMatch>", "fuzztest::VectorOf(opencv_fuzztest::ArbitraryDMatch()).WithMaxSize(100)"),
    "Vec2f": ("cv::Vec2f", "opencv_fuzztest::ArbitraryVec<float, 2>()"),
    "Vec3f": ("cv::Vec3f", "opencv_fuzztest::ArbitraryVec<float, 3>()"),
    "Vec4f": ("cv::Vec4f", "opencv_fuzztest::ArbitraryVec<float, 4>()"),
    "Vec6f": ("cv::Vec6f", "opencv_fuzztest::ArbitraryVec<float, 6>()"),
    "Vec2d": ("cv::Vec2d", "opencv_fuzztest::ArbitraryVec<double, 2>()"),
    "Vec3d": ("cv::Vec3d", "opencv_fuzztest::ArbitraryVec<double, 3>()"),
    "Vec4d": ("cv::Vec4d", "opencv_fuzztest::ArbitraryVec<double, 4>()"),
    "Vec6d": ("cv::Vec6d", "opencv_fuzztest::ArbitraryVec<double, 6>()"),
    "Vec2i": ("cv::Vec2i", "opencv_fuzztest::ArbitraryVec<int, 2>()"),
    "Vec3i": ("cv::Vec3i", "opencv_fuzztest::ArbitraryVec<int, 3>()"),
    "Vec4i": ("cv::Vec4i", "opencv_fuzztest::ArbitraryVec<int, 4>()"),
    "AlgorithmHint": ("cv::AlgorithmHint", "fuzztest::ElementOf<cv::AlgorithmHint>({cv::ALGO_HINT_DEFAULT, cv::ALGO_HINT_ACCURATE, cv::ALGO_HINT_APPROX})"),
}

# Process-wide state setters and functions with filesystem/GUI side effects
# that are not tagged with /PATH by hdr_parser.
SKIP_FUNCTIONS = {
    "cv.setNumThreads",
    "cv.setUseOptimized",
    "cv.setRNGSeed",
    "cv.ipp.setUseIPP",
    "cv.ipp.setUseIPP_NotExact",
    "cv.ocl.setUseOpenCL",
    "cv.parallel.setParallelForBackend",
    "cv.utils.logging.setLogLevel",
    "cv.dnn.setInferenceEngineBackendType",
    "cv.FontFace.setBuiltinFont",
    "cv.writeOpticalFlow",
    "cv.readOpticalFlow",
    "cv.samples.findFile",
    "cv.samples.findFileOrKeep",
    "cv.samples.addSamplesDataSearchPath",
    "cv.samples.addSamplesDataSearchSubDirectory",
    "cv.DISK.create",
    "cv.XFeat.create",
    "cv.LightGlueMatcher.create",
}

SKIP_FUNCTION_PREFIXES = (
    "cv.viz3d.",
)


def clean_type(arg_type):
    arg_type = re.sub(r'\b(class|struct|enum)\s+', '', arg_type)
    arg_type = re.sub(r'\bcv::', '', arg_type)
    arg_type = arg_type.replace("const", "").replace("&", "").strip()
    return arg_type


def is_valid_header(h):
    if not h.endswith(".hpp"):
        return False
    bad_patterns = [
        r"fast_math\.hpp$",
        r"cuda",
        r"[/\\]hal[/\\]",
        r"[/\\]opencl[/\\]",
        r"[/\\]trace\.hpp$",
        r"\.inl\.h",
        r"_inl\.h",
        r"\.details\.h",
        r"\.private\.h",
        r"[/\\]private[/\\]",
        r"[/\\]private\.hpp$",
        r"[/\\]legacy[/\\]",
        r"bindings_utils\.hpp$",
        r"\.impl\.hpp$",
        r"directx\.hpp$",
        r"va_intel\.hpp$",
        r"eigen\.hpp$",
        r"simd_intrinsics\.hpp$",
        r"parallel/backend/",
    ]
    for pat in bad_patterns:
        if re.search(pat, h):
            return False

    # Check for compatibility header #error
    try:
        with open(h, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            if "compatibility header" in content:
                return False
    except Exception as e:
        print(f"Warning: failed to read {h}: {e}", file=sys.stderr)

    return True


def has_header_guard(h):
    try:
        with open(h, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            if "#pragma once" in content or "#ifndef" in content:
                return True
    except Exception as e:
        print(f"Warning: failed to read {h}: {e}", file=sys.stderr)
    return False


def main():
    arg_parser = argparse.ArgumentParser(description="Generate FuzzTest harnesses from OpenCV module headers.")
    arg_parser.add_argument("--defs", help="Path to JSON file containing preprocessor definitions.")
    arg_parser.add_argument("module_name", help="OpenCV module name.")
    arg_parser.add_argument("output_file", help="Path to generated C++ source file.")
    arg_parser.add_argument("headers", nargs="*", help="Module header files to parse.")
    parsed_args = arg_parser.parse_args()

    module_name = parsed_args.module_name
    output_file = parsed_args.output_file
    headers = parsed_args.headers

    preprocessor_defs = {}
    if parsed_args.defs:
        with open(parsed_args.defs, "r", encoding="utf-8") as f:
            preprocessor_defs = json.load(f)

    parser = hdr_parser.CppHeaderParser(preprocessor_definitions=preprocessor_defs)
    all_decls = []

    valid_headers = []
    include_paths = []
    seen_includes = set()
    for header in headers:
        if os.path.exists(header) and is_valid_header(header):
            valid_headers.append(header)
            try:
                decls = parser.parse(header, wmode=True)
                all_decls.extend(decls)
            except Exception as e:
                print(f"Warning: failed to parse {header}: {e}", file=sys.stderr)

    main_hdr = f"opencv2/{module_name}.hpp"
    has_main_hdr = any(h.endswith(f"/include/{main_hdr}") or h.endswith(f"/{main_hdr}") for h in valid_headers)

    for header in valid_headers:
        # Find path relative to include/ if possible
        idx = header.find("/include/")
        if idx != -1:
            inc_rel = header[idx + len("/include/"):]
        else:
            inc_rel = header

        # If header has no include guards and main module header is present,
        # skip including it directly to avoid duplicate symbol / default arg redefinitions.
        if has_main_hdr and inc_rel != main_hdr and not has_header_guard(header):
            continue

        if inc_rel not in seen_includes:
            seen_includes.add(inc_rel)
            include_paths.append(inc_rel)

    enum_domains = {}
    for decl in all_decls:
        if isinstance(decl, list) and decl[0].startswith("enum "):
            enum_name = decl[0]
            for prefix in ["enum class ", "enum struct ", "enum "]:
                if enum_name.startswith(prefix):
                    enum_name = enum_name[len(prefix):]
                    break
            enum_name = enum_name.strip()
            if "<unnamed>" in enum_name:
                continue
            values = []
            for item in decl[3]:
                v_name = item[0].replace("const ", "").strip().replace(".", "::")
                values.append(v_name)
            if values:
                cpp_enum = enum_name.replace(".", "::")
                short_enum = enum_name.split(".")[-1]
                rel_enum = re.sub(r'^cv::', '', cpp_enum)
                domain_expr = f"fuzztest::ElementOf<{cpp_enum}>({{{', '.join(values)}}})"
                enum_domains[short_enum] = (cpp_enum, domain_expr)
                enum_domains[rel_enum] = (cpp_enum, domain_expr)
                enum_domains[cpp_enum] = (cpp_enum, domain_expr)
                enum_domains[enum_name] = (cpp_enum, domain_expr)

    fuzz_tests = []
    seen_names = {}

    for decl in all_decls:
        # decl format: [funcname, return_value_type, <list_of_modifiers>, <list_of_arguments>, original_return_type, docstring]
        if not isinstance(decl, list) or len(decl) < 4:
            continue
        funcname = decl[0]
        if funcname.startswith("class ") or funcname.startswith("struct ") or funcname.startswith("enum "):
            continue
        if funcname in SKIP_FUNCTIONS or funcname.startswith(SKIP_FUNCTION_PREFIXES):
            continue

        modifiers = decl[2] if len(decl) > 2 else []
        args = decl[3]

        parts = funcname.split('.')
        # Check if it's a free function in a known namespace or a static member function
        is_free_func = False
        if len(parts) >= 2:
            ns_candidate = '.'.join(parts[:-1])
            if ns_candidate in parser.namespaces:
                is_free_func = True

        is_static_method = "/S" in modifiers

        if not (is_free_func or is_static_method):
            continue

        c_funcname = funcname.replace(".", "::")

        # Check if all arguments are supported
        valid = True
        domains = []
        param_decls = []
        call_args = []

        for i, arg in enumerate(args):
            raw_type = arg[0]
            arg_name = arg[1] if arg[1] else f"arg{i}"
            arg_mods = arg[3] if len(arg) > 3 else []
            if "/PATH" in arg_mods:
                valid = False
                break

            ctype = clean_type(raw_type)

            if ctype in TYPE_SPECS:
                cpp_type, domain_expr = TYPE_SPECS[ctype]
                domains.append(domain_expr)
                param_decls.append(f"{cpp_type} {arg_name}")
                call_args.append(arg_name)
            elif ctype in enum_domains:
                cpp_type, domain_expr = enum_domains[ctype]
                domains.append(domain_expr)
                param_decls.append(f"{cpp_type} {arg_name}")
                call_args.append(arg_name)
            else:
                valid = False
                break

        if not valid or len(domains) == 0:
            continue

        base_test_name = funcname.replace(".", "_")
        seen_names[base_test_name] = seen_names.get(base_test_name, 0) + 1
        test_name = f"{base_test_name}_{seen_names[base_test_name]}" if seen_names[base_test_name] > 1 else base_test_name

        params_str = ", ".join(param_decls)
        call_str = ", ".join(call_args)
        domains_str = ", ".join(domains)

        fuzz_code = f"""
void Fuzz_{test_name}({params_str}) {{
    try {{
        (void){c_funcname}({call_str});
    }} catch (const cv::Exception&) {{
        // Expected OpenCV exceptions safely caught
    }}
}}
FUZZ_TEST(OpencvFuzz_{module_name}, Fuzz_{test_name})
    .WithDomains({domains_str});
"""
        fuzz_tests.append(fuzz_code)

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"""// Auto-generated fuzz tests for OpenCV module: {module_name}
#include "opencv2/core.hpp"
#include "opencv2/ts/ts_fuzztest.hpp"
#include "fuzztest/fuzztest.h"

""")
        for inc in include_paths:
            f.write(f'#include "{inc}"\n')

        f.write(f"""
#ifdef OPENCV_BUILD_FUZZ_TESTS

namespace {{

static const bool initialized = []() {{
    opencv_fuzztest::InitializeOpenCV();
    return true;
}}();

""")
        for ft in fuzz_tests:
            f.write(ft)

        f.write(f"""
}} // namespace

#endif // OPENCV_BUILD_FUZZ_TESTS
""")


if __name__ == "__main__":
    main()

// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// not a standalone file, see test_onnx_conformance.cpp
#if 0
cout << "Filtering is disabled: OpenVINO" << endl;
#else


#if 0
// Stats for --gtest_filter=*ONNX_conformance*NGRAPH*
[ SKIPSTAT ] TAG='dnn_skip_ie_myriadx' skip 48 tests
[ SKIPSTAT ] TAG='dnn_skip_ie' skip 0 tests (149 times in extra skip list)
[ SKIPSTAT ] TAG='dnn_skip_ie_ngraph' skip 0 tests (149 times in extra skip list)
[ SKIPSTAT ] TAG='dnn_skip_ie_cpu' skip 29 tests
[ SKIPSTAT ] TAG='dnn_skip_ie_ocl' skip 34 tests
[ SKIPSTAT ] TAG='dnn_skip_ie_ocl_fp16' skip 38 tests
#endif


#define SKIP_TAGS \
    CV_TEST_TAG_DNN_SKIP_IE_NGRAPH, \
    CV_TEST_TAG_DNN_SKIP_IE, \
    CV_TEST_TAG_DNN_SKIP_ONNX_CONFORMANCE
#define SKIP_(...) applyTestTag(__VA_ARGS__, SKIP_TAGS)
#define SKIP applyTestTag(tag_target_skip, SKIP_TAGS)
#define SKIP_CPU if (target == DNN_TARGET_CPU) applyTestTag(tag_target_skip, SKIP_TAGS)
#define SKIP_NON_CPU if (target != DNN_TARGET_CPU) applyTestTag(tag_target_skip, SKIP_TAGS)
#define SKIP_OPENCL if (target == DNN_TARGET_OPENCL) applyTestTag(tag_target_skip, SKIP_TAGS)
#define SKIP_OPENCL_FP16 if (target == DNN_TARGET_OPENCL_FP16) applyTestTag(tag_target_skip, SKIP_TAGS)
#define SKIP_MYRIAD if (target == DNN_TARGET_MYRIAD) applyTestTag(tag_target_skip, SKIP_TAGS)

std::string tag_target_skip =
    (target == DNN_TARGET_CPU) ? CV_TEST_TAG_DNN_SKIP_IE_CPU :
    (target == DNN_TARGET_OPENCL) ? CV_TEST_TAG_DNN_SKIP_IE_OPENCL :
    (target == DNN_TARGET_OPENCL_FP16) ? CV_TEST_TAG_DNN_SKIP_IE_OPENCL_FP16 :
    (target == DNN_TARGET_MYRIAD) ? CV_TEST_TAG_DNN_SKIP_IE_MYRIAD_X :
    "";

ASSERT_FALSE(name.empty());

#define EOF_LABEL exit_filter_opencv
#define BEGIN_SWITCH() \
if (name.empty() /*false*/) \
{

#define CASE(t) \
    goto EOF_LABEL; \
} \
if (name == #t) \
{ \
    filterApplied = true;

#define END_SWITCH() \
    goto EOF_LABEL; \
} \
EOF_LABEL:

bool filterApplied = false;

#if INF_ENGINE_VER_MAJOR_EQ(2021040000) || INF_ENGINE_VER_MAJOR_EQ(2022010000)
#define SKIP_SET_1 1
#else
#define SKIP_SET_1 0
#endif

// Update note: execute <opencv_extra>/testdata/dnn/onnx/generate_conformance_list.py
BEGIN_SWITCH()
CASE(test_abs)
    // no filter
CASE(test_acos)
    // no filter
CASE(test_acos_example)
    // no filter
CASE(test_acosh)
    // no filter
CASE(test_acosh_example)
    // no filter
CASE(test_adagrad)
    // no filter
CASE(test_adagrad_multiple)
    // no filter
CASE(test_adam)
    // no filter
CASE(test_adam_multiple)
    // no filter
CASE(test_add)
    if (target == DNN_TARGET_OPENCL)
    {
        default_l1 = 0.00024;  // Expected: (normL1) <= (l1), actual: 0.000234754 vs 1e-05
        default_lInf = 0.0011;  // Expected: (normInf) <= (lInf), actual: 0.00106502 vs 0.0001
    }
CASE(test_add_bcast)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_add_int16)
    SKIP;
CASE(test_add_int8)
    SKIP;
CASE(test_add_uint16)
    SKIP;
CASE(test_add_uint32)
    SKIP;
CASE(test_add_uint64)
    SKIP;
CASE(test_add_uint8)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_affine_grid_3d)
    SKIP;
CASE(test_affine_grid_3d_expanded)
    SKIP;
CASE(test_affine_grid_3d_align_corners)
    SKIP;
CASE(test_affine_grid_3d_align_corners_expanded)
    SKIP;
CASE(test_affine_grid_2d)
    SKIP;
CASE(test_affine_grid_2d_expanded)
    SKIP;
CASE(test_affine_grid_2d_align_corners)
    SKIP;
CASE(test_affine_grid_2d_align_corners_expanded)
    SKIP;
CASE(test_and2d)
    // no filter
CASE(test_and3d)
    // no filter
CASE(test_and4d)
    // no filter
CASE(test_and_bcast3v1d)
    // no filter
CASE(test_and_bcast3v2d)
    // no filter
CASE(test_and_bcast4v2d)
    // no filter
CASE(test_and_bcast4v3d)
    // no filter
CASE(test_and_bcast4v4d)
    // no filter
CASE(test_argmax_default_axis_example)
    SKIP;
CASE(test_argmax_default_axis_example_select_last_index)
    SKIP;
CASE(test_argmax_default_axis_random)
    SKIP;
CASE(test_argmax_default_axis_random_select_last_index)
    SKIP;
CASE(test_argmax_keepdims_example)
    SKIP;
CASE(test_argmax_keepdims_example_select_last_index)
    SKIP;
CASE(test_argmax_keepdims_random)
    SKIP;
CASE(test_argmax_keepdims_random_select_last_index)
    SKIP;
CASE(test_argmax_negative_axis_keepdims_example)
    SKIP;
CASE(test_argmax_negative_axis_keepdims_example_select_last_index)
    SKIP;
CASE(test_argmax_negative_axis_keepdims_random)
    SKIP;
CASE(test_argmax_negative_axis_keepdims_random_select_last_index)
    SKIP;
CASE(test_argmax_no_keepdims_example)
    SKIP;
CASE(test_argmax_no_keepdims_example_select_last_index)
    SKIP;
CASE(test_argmax_no_keepdims_random)
    SKIP;
CASE(test_argmax_no_keepdims_random_select_last_index)
    SKIP;
CASE(test_argmin_default_axis_example)
    SKIP;
CASE(test_argmin_default_axis_example_select_last_index)
    SKIP;
CASE(test_argmin_default_axis_random)
    SKIP;
CASE(test_argmin_default_axis_random_select_last_index)
    SKIP;
CASE(test_argmin_keepdims_example)
    SKIP;
CASE(test_argmin_keepdims_example_select_last_index)
    SKIP;
CASE(test_argmin_keepdims_random)
    SKIP;
CASE(test_argmin_keepdims_random_select_last_index)
    SKIP;
CASE(test_argmin_negative_axis_keepdims_example)
    SKIP;
CASE(test_argmin_negative_axis_keepdims_example_select_last_index)
    SKIP;
CASE(test_argmin_negative_axis_keepdims_random)
    SKIP;
CASE(test_argmin_negative_axis_keepdims_random_select_last_index)
    SKIP;
CASE(test_argmin_no_keepdims_example)
    SKIP;
CASE(test_argmin_no_keepdims_example_select_last_index)
    SKIP;
CASE(test_argmin_no_keepdims_random)
    SKIP;
CASE(test_argmin_no_keepdims_random_select_last_index)
    SKIP;
CASE(test_asin)
    // no filter
CASE(test_asin_example)
    // no filter
CASE(test_asinh)
    // no filter
CASE(test_asinh_example)
    // no filter
CASE(test_atan)
    // no filter
CASE(test_atan_example)
    // no filter
CASE(test_atanh)
    // no filter
CASE(test_atanh_example)
    // no filter
CASE(test_averagepool_1d_default)
    // no filter
CASE(test_averagepool_2d_ceil)
    // no filter
CASE(test_averagepool_2d_ceil_last_window_starts_on_pad)
    SKIP;
CASE(test_averagepool_2d_dilations)
    SKIP;
CASE(test_averagepool_2d_default)
    // no filter
CASE(test_averagepool_2d_pads)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_averagepool_2d_pads_count_include_pad)
#if SKIP_SET_1
    SKIP_CPU;
    // MYRIAD is ok
    SKIP_OPENCL;
    SKIP_OPENCL_FP16;
#endif
CASE(test_averagepool_2d_precomputed_pads)
    // no filter
CASE(test_averagepool_2d_precomputed_pads_count_include_pad)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_averagepool_2d_precomputed_same_upper)
    // no filter
CASE(test_averagepool_2d_precomputed_strides)
    // no filter
CASE(test_averagepool_2d_same_lower)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_averagepool_2d_same_upper)
    // no filter
CASE(test_averagepool_2d_strides)
    // no filter
CASE(test_averagepool_3d_default)
    // no filter
CASE(test_averagepool_3d_dilations_large_count_include_pad_is_0_ceil_mode_is_False)
    SKIP;
CASE(test_averagepool_3d_dilations_large_count_include_pad_is_0_ceil_mode_is_True)
    SKIP;
CASE(test_averagepool_3d_dilations_large_count_include_pad_is_1_ceil_mode_is_False)
    SKIP;
CASE(test_averagepool_3d_dilations_large_count_include_pad_is_1_ceil_mode_is_True)
    SKIP;
CASE(test_averagepool_3d_dilations_small)
    SKIP;
CASE(test_basic_conv_with_padding)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_basic_conv_without_padding)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_basic_convinteger)
    SKIP;
CASE(test_basic_deform_conv_with_padding)
    SKIP;
CASE(test_basic_deform_conv_without_padding)
    SKIP;
CASE(test_batchnorm_epsilon)
    SKIP;
CASE(test_batchnorm_epsilon_training_mode)
    // no filter
CASE(test_batchnorm_example)
    SKIP;
CASE(test_batchnorm_example_training_mode)
    // no filter
CASE(test_bernoulli)
    // no filter
CASE(test_bernoulli_double)
    // no filter
CASE(test_bernoulli_double_expanded)
    // no filter
CASE(test_bernoulli_expanded)
    // no filter
CASE(test_bernoulli_seed)
    // no filter
CASE(test_bernoulli_seed_expanded)
    // no filter
CASE(test_bitwise_and_i16_3d)
    SKIP;
CASE(test_bitwise_and_i32_2d)
    SKIP;
CASE(test_bitwise_and_ui64_bcast_3v1d)
    SKIP;
CASE(test_bitwise_and_ui8_bcast_4v3d)
    SKIP;
CASE(test_bitwise_not_2d)
    SKIP;
CASE(test_bitwise_not_3d)
    SKIP;
CASE(test_bitwise_not_4d)
    SKIP;
CASE(test_bitwise_or_i16_4d)
    SKIP;
CASE(test_bitwise_or_i32_2d)
    SKIP;
CASE(test_bitwise_or_ui64_bcast_3v1d)
    SKIP;
CASE(test_bitwise_or_ui8_bcast_4v3d)
    SKIP;
CASE(test_bitwise_xor_i16_3d)
    SKIP;
CASE(test_bitwise_xor_i32_2d)
    SKIP;
CASE(test_bitwise_xor_ui64_bcast_3v1d)
    SKIP;
CASE(test_bitwise_xor_ui8_bcast_4v3d)
    SKIP;
CASE(test_bitshift_left_uint16)
    SKIP;
CASE(test_bitshift_left_uint32)
    SKIP;
CASE(test_bitshift_left_uint64)
    SKIP;
CASE(test_bitshift_left_uint8)
    SKIP;
CASE(test_bitshift_right_uint16)
    SKIP;
CASE(test_bitshift_right_uint32)
    SKIP;
CASE(test_bitshift_right_uint64)
    SKIP;
CASE(test_bitshift_right_uint8)
    SKIP;
CASE(test_blackmanwindow)
    SKIP;
CASE(test_blackmanwindow_expanded)
    SKIP;
CASE(test_blackmanwindow_symmetric)
    SKIP;
CASE(test_blackmanwindow_symmetric_expanded)
    SKIP;
CASE(test_cast_BFLOAT16_to_FLOAT)
    SKIP;
CASE(test_cast_DOUBLE_to_FLOAT)
    SKIP;
CASE(test_cast_DOUBLE_to_FLOAT16)
    SKIP;
CASE(test_cast_FLOAT16_to_DOUBLE)
    SKIP;
CASE(test_cast_FLOAT16_to_FLOAT)
    SKIP;
CASE(test_cast_FLOAT_to_BFLOAT16)
    SKIP;
CASE(test_cast_FLOAT_to_DOUBLE)
    SKIP;
CASE(test_cast_FLOAT_to_FLOAT16)
    SKIP;
CASE(test_cast_FLOAT_to_STRING)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_cast_STRING_to_FLOAT)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_castlike_BFLOAT16_to_FLOAT)
    SKIP;
CASE(test_castlike_BFLOAT16_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_DOUBLE_to_FLOAT)
    SKIP;
CASE(test_castlike_DOUBLE_to_FLOAT16)
    SKIP;
CASE(test_castlike_DOUBLE_to_FLOAT16_expanded)
    SKIP;
CASE(test_castlike_DOUBLE_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_FLOAT16_to_DOUBLE)
    SKIP;
CASE(test_castlike_FLOAT16_to_DOUBLE_expanded)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_BFLOAT16)
    SKIP;
CASE(test_castlike_FLOAT_to_BFLOAT16_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_DOUBLE)
    SKIP;
CASE(test_castlike_FLOAT_to_DOUBLE_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT16)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT16_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_STRING)
    // no filter
CASE(test_castlike_FLOAT_to_STRING_expanded)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_castlike_STRING_to_FLOAT)
    // no filter
CASE(test_castlike_STRING_to_FLOAT_expanded)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_castlike_no_saturate_FLOAT16_to_FLOAT8E4M3FN)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT16_to_FLOAT8E4M3FNUZ)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT16_to_FLOAT8E4M3FNUZ_expanded)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT16_to_FLOAT8E4M3FN_expanded)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT16_to_FLOAT8E5M2)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT16_to_FLOAT8E5M2FNUZ)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT16_to_FLOAT8E5M2FNUZ_expanded)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT16_to_FLOAT8E5M2_expanded)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT_to_FLOAT8E4M3FN)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT_to_FLOAT8E4M3FN_expanded)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT_to_FLOAT8E4M3FNUZ)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT_to_FLOAT8E4M3FNUZ_expanded)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT_to_FLOAT8E5M2)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT_to_FLOAT8E5M2FNUZ)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT_to_FLOAT8E5M2FNUZ_expanded)
    SKIP;
CASE(test_castlike_no_saturate_FLOAT_to_FLOAT8E5M2_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_UINT4)
    SKIP;
CASE(test_castlike_FLOAT_to_UINT4_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT4E2M1)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT4E2M1_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT8E4M3FN)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT8E4M3FNUZ)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT8E4M3FNUZ_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT8E4M3FN_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT8E5M2)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT8E5M2FNUZ)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT8E5M2FNUZ_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_FLOAT8E5M2_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_INT4)
    SKIP;
CASE(test_castlike_FLOAT_to_INT4_expanded)
    SKIP;
CASE(test_cast_FLOAT16_to_FLOAT4E2M1)
    SKIP;
CASE(test_cast_FLOAT16_to_FLOAT8E4M3FN)
    SKIP;
CASE(test_cast_FLOAT16_to_FLOAT8E4M3FNUZ)
    SKIP;
CASE(test_cast_FLOAT16_to_FLOAT8E5M2)
    SKIP;
CASE(test_cast_FLOAT16_to_FLOAT8E5M2FNUZ)
    SKIP;
CASE(test_cast_FLOAT16_to_INT2)
    SKIP;
CASE(test_cast_FLOAT16_to_INT4)
    SKIP;
CASE(test_cast_FLOAT16_to_UINT2)
    SKIP;
CASE(test_cast_FLOAT16_to_UINT4)
    SKIP;
CASE(test_cast_FLOAT4E2M1_to_FLOAT)
    SKIP;
CASE(test_cast_FLOAT4E2M1_to_FLOAT16)
    SKIP;
CASE(test_cast_FLOAT8E4M3FNUZ_to_FLOAT)
    SKIP;
CASE(test_cast_FLOAT8E4M3FNUZ_to_FLOAT16)
    SKIP;
CASE(test_cast_FLOAT8E4M3FN_to_FLOAT)
    SKIP;
CASE(test_cast_FLOAT8E4M3FN_to_FLOAT16)
    SKIP;
CASE(test_cast_FLOAT8E5M2FNUZ_to_FLOAT)
    SKIP;
CASE(test_cast_FLOAT8E5M2FNUZ_to_FLOAT16)
    SKIP;
CASE(test_cast_FLOAT8E5M2_to_FLOAT)
    SKIP;
CASE(test_cast_FLOAT8E5M2_to_FLOAT16)
    SKIP;
CASE(test_cast_FLOAT_to_FLOAT4E2M1)
    SKIP;
CASE(test_cast_FLOAT_to_FLOAT8E4M3FN)
    SKIP;
CASE(test_cast_FLOAT_to_FLOAT8E4M3FNUZ)
    SKIP;
CASE(test_cast_FLOAT_to_FLOAT8E5M2)
    SKIP;
CASE(test_cast_FLOAT_to_FLOAT8E5M2FNUZ)
    SKIP;
CASE(test_cast_FLOAT_to_INT2)
    SKIP;
CASE(test_cast_FLOAT_to_INT4)
    SKIP;
CASE(test_cast_FLOAT_to_UINT2)
    SKIP;
CASE(test_cast_FLOAT_to_UINT4)
    SKIP;
CASE(test_cast_INT2_to_FLOAT)
    SKIP;
CASE(test_cast_INT2_to_FLOAT16)
    SKIP;
CASE(test_cast_INT2_to_INT8)
    SKIP;
CASE(test_cast_INT4_to_FLOAT)
    SKIP;
CASE(test_cast_INT4_to_FLOAT16)
    SKIP;
CASE(test_cast_INT4_to_INT8)
    SKIP;
CASE(test_cast_UINT2_to_FLOAT)
    SKIP;
CASE(test_cast_UINT2_to_FLOAT16)
    SKIP;
CASE(test_cast_UINT2_to_UINT8)
    SKIP;
CASE(test_cast_UINT4_to_FLOAT)
    SKIP;
CASE(test_cast_UINT4_to_FLOAT16)
    SKIP;
CASE(test_cast_UINT4_to_UINT8)
    SKIP;
CASE(test_cast_e8m0_FLOAT16_to_FLOAT8E8M0)
    SKIP;
CASE(test_cast_e8m0_FLOAT8E8M0_to_FLOAT)
    SKIP;
CASE(test_cast_e8m0_FLOAT8E8M0_to_FLOAT16)
    SKIP;
CASE(test_cast_e8m0_FLOAT_to_FLOAT8E8M0)
    SKIP;
CASE(test_cast_no_saturate_FLOAT16_to_FLOAT8E4M3FN)
    SKIP;
CASE(test_cast_no_saturate_FLOAT16_to_FLOAT8E4M3FNUZ)
    SKIP;
CASE(test_cast_no_saturate_FLOAT16_to_FLOAT8E5M2)
    SKIP;
CASE(test_cast_no_saturate_FLOAT16_to_FLOAT8E5M2FNUZ)
    SKIP;
CASE(test_cast_no_saturate_FLOAT_to_FLOAT8E4M3FN)
    SKIP;
CASE(test_cast_no_saturate_FLOAT_to_FLOAT8E4M3FNUZ)
    SKIP;
CASE(test_cast_no_saturate_FLOAT_to_FLOAT8E5M2)
    SKIP;
CASE(test_cast_no_saturate_FLOAT_to_FLOAT8E5M2FNUZ)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT4E2M1)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT4E2M1_expanded)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT8E4M3FN)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT8E4M3FNUZ)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT8E4M3FNUZ_expanded)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT8E4M3FN_expanded)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT8E5M2)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT8E5M2FNUZ)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT8E5M2FNUZ_expanded)
    SKIP;
CASE(test_castlike_FLOAT16_to_FLOAT8E5M2_expanded)
    SKIP;
CASE(test_castlike_FLOAT16_to_INT2)
    SKIP;
CASE(test_castlike_FLOAT16_to_INT2_expanded)
    SKIP;
CASE(test_castlike_FLOAT16_to_INT4)
    SKIP;
CASE(test_castlike_FLOAT16_to_INT4_expanded)
    SKIP;
CASE(test_castlike_FLOAT16_to_UINT2)
    SKIP;
CASE(test_castlike_FLOAT16_to_UINT2_expanded)
    SKIP;
CASE(test_castlike_FLOAT16_to_UINT4)
    SKIP;
CASE(test_castlike_FLOAT16_to_UINT4_expanded)
    SKIP;
CASE(test_castlike_FLOAT4E2M1_to_FLOAT)
    SKIP;
CASE(test_castlike_FLOAT4E2M1_to_FLOAT16)
    SKIP;
CASE(test_castlike_FLOAT4E2M1_to_FLOAT16_expanded)
    SKIP;
CASE(test_castlike_FLOAT4E2M1_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_FLOAT8E4M3FNUZ_to_FLOAT)
    SKIP;
CASE(test_castlike_FLOAT8E4M3FNUZ_to_FLOAT16)
    SKIP;
CASE(test_castlike_FLOAT8E4M3FNUZ_to_FLOAT16_expanded)
    SKIP;
CASE(test_castlike_FLOAT8E4M3FNUZ_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_FLOAT8E4M3FN_to_FLOAT)
    SKIP;
CASE(test_castlike_FLOAT8E4M3FN_to_FLOAT16)
    SKIP;
CASE(test_castlike_FLOAT8E4M3FN_to_FLOAT16_expanded)
    SKIP;
CASE(test_castlike_FLOAT8E4M3FN_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_FLOAT8E5M2FNUZ_to_FLOAT)
    SKIP;
CASE(test_castlike_FLOAT8E5M2FNUZ_to_FLOAT16)
    SKIP;
CASE(test_castlike_FLOAT8E5M2FNUZ_to_FLOAT16_expanded)
    SKIP;
CASE(test_castlike_FLOAT8E5M2FNUZ_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_FLOAT8E5M2_to_FLOAT)
    SKIP;
CASE(test_castlike_FLOAT8E5M2_to_FLOAT16)
    SKIP;
CASE(test_castlike_FLOAT8E5M2_to_FLOAT16_expanded)
    SKIP;
CASE(test_castlike_FLOAT8E5M2_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_INT2)
    SKIP;
CASE(test_castlike_FLOAT_to_INT2_expanded)
    SKIP;
CASE(test_castlike_FLOAT_to_UINT2)
    SKIP;
CASE(test_castlike_FLOAT_to_UINT2_expanded)
    SKIP;
CASE(test_castlike_INT2_to_FLOAT)
    SKIP;
CASE(test_castlike_INT2_to_FLOAT16)
    SKIP;
CASE(test_castlike_INT2_to_FLOAT16_expanded)
    SKIP;
CASE(test_castlike_INT2_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_INT2_to_INT8)
    SKIP;
CASE(test_castlike_INT2_to_INT8_expanded)
    SKIP;
CASE(test_castlike_INT4_to_FLOAT)
    SKIP;
CASE(test_castlike_INT4_to_FLOAT16)
    SKIP;
CASE(test_castlike_INT4_to_FLOAT16_expanded)
    SKIP;
CASE(test_castlike_INT4_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_INT4_to_INT8)
    SKIP;
CASE(test_castlike_INT4_to_INT8_expanded)
    SKIP;
CASE(test_castlike_UINT2_to_FLOAT)
    SKIP;
CASE(test_castlike_UINT2_to_FLOAT16)
    SKIP;
CASE(test_castlike_UINT2_to_FLOAT16_expanded)
    SKIP;
CASE(test_castlike_UINT2_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_UINT2_to_UINT8)
    SKIP;
CASE(test_castlike_UINT2_to_UINT8_expanded)
    SKIP;
CASE(test_castlike_UINT4_to_FLOAT)
    SKIP;
CASE(test_castlike_UINT4_to_FLOAT16)
    SKIP;
CASE(test_castlike_UINT4_to_FLOAT16_expanded)
    SKIP;
CASE(test_castlike_UINT4_to_FLOAT_expanded)
    SKIP;
CASE(test_castlike_UINT4_to_UINT8)
    SKIP;
CASE(test_castlike_UINT4_to_UINT8_expanded)
    SKIP;
CASE(test_ceil)
    // no filter
CASE(test_ceil_example)
    // no filter
CASE(test_celu)
    // no filter
CASE(test_celu_expanded)
    // no filter
CASE(test_center_crop_pad_crop)
    SKIP;
CASE(test_center_crop_pad_crop_and_pad)
    SKIP;
CASE(test_center_crop_pad_crop_and_pad_expanded)
    SKIP;
CASE(test_center_crop_pad_crop_axes_chw)
    SKIP;
CASE(test_center_crop_pad_crop_axes_chw_expanded)
    SKIP;
CASE(test_center_crop_pad_crop_axes_hwc)
    SKIP;
CASE(test_center_crop_pad_crop_axes_hwc_expanded)
    SKIP;
CASE(test_center_crop_pad_crop_expanded)
    SKIP;
CASE(test_center_crop_pad_crop_negative_axes_hwc)
    SKIP;
CASE(test_center_crop_pad_crop_negative_axes_hwc_expanded)
    SKIP;
CASE(test_center_crop_pad_pad)
    SKIP;
CASE(test_center_crop_pad_pad_expanded)
    SKIP;
CASE(test_clip)
    SKIP;
CASE(test_clip_default_inbounds)
    SKIP;
CASE(test_clip_default_inbounds_expanded)
    SKIP;
CASE(test_clip_default_int8_inbounds)
    SKIP;
CASE(test_clip_default_int8_inbounds_expanded)
    SKIP;
CASE(test_clip_default_int8_max)
    SKIP;
CASE(test_clip_default_int8_max_expanded)
    SKIP;
CASE(test_clip_default_int8_min)
    SKIP;
CASE(test_clip_default_int8_min_expanded)
    SKIP;
CASE(test_clip_default_max)
    SKIP;
CASE(test_clip_default_max_expanded)
    SKIP;
CASE(test_clip_default_min)
    SKIP;
CASE(test_clip_default_min_expanded)
    SKIP;
CASE(test_clip_example)
    SKIP;
CASE(test_clip_example_expanded)
    SKIP;
CASE(test_clip_expanded)
    SKIP;
CASE(test_clip_inbounds)
    SKIP;
CASE(test_clip_inbounds_expanded)
    SKIP;
CASE(test_clip_min_greater_than_max)
    SKIP;
CASE(test_clip_min_greater_than_max_expanded)
    SKIP;
CASE(test_clip_outbounds)
    SKIP;
CASE(test_clip_outbounds_expanded)
    SKIP;
CASE(test_clip_splitbounds)
    SKIP;
CASE(test_clip_splitbounds_expanded)
    SKIP;
CASE(test_col2im)
    SKIP;
CASE(test_col2im_5d)
    SKIP;
CASE(test_col2im_dilations)
    SKIP;
CASE(test_col2im_pads)
    SKIP;
CASE(test_col2im_strides)
    SKIP;
CASE(test_compress_0)
    SKIP;
CASE(test_compress_1)
    SKIP;
CASE(test_compress_default_axis)
    SKIP;
CASE(test_compress_negative_axis)
    SKIP;
CASE(test_concat_1d_axis_0)
    // no filter
CASE(test_concat_1d_axis_negative_1)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_concat_2d_axis_0)
    // no filter
CASE(test_concat_2d_axis_1)
    // no filter
CASE(test_concat_2d_axis_negative_1)
    // no filter
CASE(test_concat_2d_axis_negative_2)
    // no filter
CASE(test_concat_3d_axis_0)
    // no filter
CASE(test_concat_3d_axis_1)
    // no filter
CASE(test_concat_3d_axis_2)
    // no filter
CASE(test_concat_3d_axis_negative_1)
    // no filter
CASE(test_concat_3d_axis_negative_2)
    // no filter
CASE(test_concat_3d_axis_negative_3)
    // no filter
CASE(test_constant)
    SKIP;
CASE(test_constant_pad)
    SKIP;
CASE(test_constant_pad_axes)
    SKIP;
CASE(test_constant_pad_negative_axes)
    SKIP;
CASE(test_constantofshape_float_ones)
    SKIP;
CASE(test_constantofshape_int_shape_zero)
    SKIP;
CASE(test_constantofshape_int_zeros)
    SKIP;
CASE(test_conv_with_autopad_same)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_conv_with_strides_and_asymmetric_padding)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_conv_with_strides_no_padding)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_conv_with_strides_padding)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_convinteger_with_padding)
    SKIP;
CASE(test_convinteger_without_padding)
    SKIP;
CASE(test_convtranspose)
    SKIP;
CASE(test_convtranspose_1d)
    SKIP;
CASE(test_convtranspose_3d)
    SKIP;
CASE(test_convtranspose_autopad_same)
    SKIP;
CASE(test_convtranspose_dilations)
    SKIP;
CASE(test_convtranspose_kernel_shape)
    SKIP;
CASE(test_convtranspose_group_2)
    SKIP;
CASE(test_convtranspose_group_2_image_3)
    SKIP;
CASE(test_convtranspose_output_shape)
    SKIP;
CASE(test_convtranspose_pad)
    SKIP;
CASE(test_convtranspose_pads)
    SKIP;
CASE(test_convtranspose_with_kernel)
    SKIP;
CASE(test_cos)
    // no filter
CASE(test_cos_example)
    // no filter
CASE(test_cosh)
    // no filter
CASE(test_cosh_example)
    // no filter
CASE(test_cumsum_1d)
    // no filter
CASE(test_cumsum_1d_exclusive)
    // no filter
CASE(test_cumsum_1d_int32_exclusive)
    SKIP;
CASE(test_cumsum_1d_reverse)
    // no filter
CASE(test_cumsum_1d_reverse_exclusive)
    // no filter
CASE(test_cumsum_2d_axis_0)
    // no filter
CASE(test_cumsum_2d_axis_1)
    // no filter
CASE(test_cumsum_2d_int32)
    SKIP;
CASE(test_cumsum_2d_negative_axis)
    // no filter
CASE(test_deform_conv_with_mask_bias)
    SKIP;
CASE(test_deform_conv_with_multiple_offset_groups)
    SKIP;
CASE(test_depthtospace_crd_mode)
    // no filter
    if (target == DNN_TARGET_OPENCL)
    {
        default_l1 = 1e-4;  // Expected: (normL1) <= (l1), actual: 9.33057e-05 vs 1e-05
        default_lInf = 2.5e-4;  // Expected: (normInf) <= (lInf), actual: 0.000243843 vs 0.0001
    }
CASE(test_depthtospace_crd_mode_example)
    // no filter
CASE(test_depthtospace_dcr_mode)
    // no filter
    if (target == DNN_TARGET_OPENCL)
    {
        default_l1 = 1e-4;  // Expected: (normL1) <= (l1), actual: 9.33057e-05 vs 1e-05
        default_lInf = 2.5e-4;  // Expected: (normInf) <= (lInf), actual: 0.000243843 vs 0.0001
    }
CASE(test_depthtospace_example)
    // no filter
CASE(test_dequantizelinear)
    SKIP;
CASE(test_dequantizelinear_axis)
    SKIP;
CASE(test_dequantizelinear_blocked)
    SKIP;
CASE(test_dequantizelinear_e4m3fn)
    SKIP;
CASE(test_dequantizelinear_e4m3fn_float16)
    SKIP;
CASE(test_dequantizelinear_e4m3fn_zero_point)
    SKIP;
CASE(test_dequantizelinear_e5m2)
    SKIP;
CASE(test_dequantizelinear_float4e2m1)
    SKIP;
CASE(test_dequantizelinear_int16)
    SKIP;
CASE(test_dequantizelinear_int2)
    SKIP;
CASE(test_dequantizelinear_int4)
    SKIP;
CASE(test_dequantizelinear_uint16)
    SKIP;
CASE(test_dequantizelinear_uint2)
    SKIP;
CASE(test_dequantizelinear_uint4)
    SKIP;
CASE(test_det_2d)
    SKIP;
CASE(test_det_nd)
    SKIP;
CASE(test_dft)
    SKIP;
CASE(test_dft_axis)
    SKIP;
CASE(test_dft_axis_opset19)
    SKIP;
CASE(test_dft_inverse)
    SKIP;
CASE(test_dft_inverse_opset19)
    SKIP;
CASE(test_dft_opset19)
    SKIP;
CASE(test_div)
    // no filter
CASE(test_div_bcast)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_div_example)
    // no filter
CASE(test_div_int16)
    SKIP;
CASE(test_div_int8)
    SKIP;
CASE(test_div_uint16)
    SKIP;
CASE(test_div_uint32)
    SKIP;
CASE(test_div_uint64)
    SKIP;
CASE(test_div_uint8)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_dropout_default)
    // no filter
CASE(test_dropout_default_mask)
    SKIP;
CASE(test_dropout_default_mask_ratio)
    SKIP;
CASE(test_dropout_default_old)
    // no filter
CASE(test_dropout_default_ratio)
    // no filter
CASE(test_dropout_random_old)
    // no filter
CASE(test_dynamicquantizelinear)
    SKIP;
CASE(test_dynamicquantizelinear_expanded)
    SKIP;
CASE(test_dynamicquantizelinear_max_adjusted)
    SKIP;
CASE(test_dynamicquantizelinear_max_adjusted_expanded)
    SKIP;
CASE(test_dynamicquantizelinear_min_adjusted)
    SKIP;
CASE(test_dynamicquantizelinear_min_adjusted_expanded)
    SKIP;
CASE(test_edge_pad)
    SKIP;
CASE(test_einsum_batch_diagonal)
    SKIP;
CASE(test_einsum_batch_matmul)
    // no filter
CASE(test_einsum_inner_prod)
    SKIP;
CASE(test_einsum_sum)
    // no filter
CASE(test_einsum_transpose)
    // no filter
CASE(test_einsum_scalar)
    SKIP;
CASE(test_elu)
    // no filter
CASE(test_elu_default)
    // no filter
CASE(test_elu_default_expanded_ver18)
    SKIP;
CASE(test_elu_example)
    // no filter
CASE(test_elu_example_expanded_ver18)
    SKIP;
CASE(test_elu_expanded_ver18)
    SKIP;
CASE(test_equal)
    // no filter
CASE(test_equal_bcast)
    // no filter
CASE(test_equal_int16)
    SKIP;
CASE(test_equal_int8)
    SKIP;
CASE(test_equal_uint16)
    SKIP;
CASE(test_equal_uint32)
    SKIP;
CASE(test_equal_uint64)
    SKIP;
CASE(test_equal_uint8)
    SKIP;
CASE(test_erf)
    // no filter
CASE(test_exp)
    // no filter
CASE(test_exp_example)
    // no filter
CASE(test_expand_dim_changed)
    SKIP;
CASE(test_expand_dim_unchanged)
    SKIP;
CASE(test_eyelike_populate_off_main_diagonal)
    SKIP;
CASE(test_eyelike_with_dtype)
    SKIP;
CASE(test_eyelike_without_dtype)
    SKIP;
CASE(test_flatten_axis0)
    // no filter
CASE(test_flatten_axis1)
    // no filter
CASE(test_flatten_axis2)
    // no filter
CASE(test_flatten_axis3)
    // no filter
CASE(test_flatten_default_axis)
    // no filter
CASE(test_flatten_negative_axis1)
    // no filter
CASE(test_flatten_negative_axis2)
    // no filter
CASE(test_flatten_negative_axis3)
    // no filter
CASE(test_flatten_negative_axis4)
    // no filter
CASE(test_floor)
    // no filter
CASE(test_floor_example)
    // no filter
CASE(test_gather_0)
    // no filter
CASE(test_gather_1)
    // no filter
CASE(test_gather_2d_indices)
    // no filter
CASE(test_gather_elements_0)
    // no filter
CASE(test_gather_elements_1)
    // no filter
CASE(test_gather_elements_negative_indices)
    // no filter
CASE(test_gather_negative_indices)
    // no filter
CASE(test_gathernd_example_float32)
    // no filter
CASE(test_gathernd_example_int32)
    // no filter
CASE(test_gathernd_example_int32_batch_dim1)
    // no filter
CASE(test_gelu_default_1)
    // no filter
CASE(test_gelu_default_1_expanded)
    // no filter
CASE(test_gelu_default_2)
    // no filter
CASE(test_gelu_default_2_expanded)
    // no filter
CASE(test_gelu_tanh_1)
    if (target == DNN_TARGET_CPU) {
        default_l1 = 0.00011; // Expected: (normL1) <= (l1), actual: 0.000101805 vs 1e-05
        default_lInf = 0.00016; // Expected: (normInf) <= (lInf), actual: 0.000152707 vs 0.0001
    }
    if (target == DNN_TARGET_OPENCL) {
        default_l1 = 0.00011; // Expected: (normL1) <= (l1), actual: 0.000101815 vs 1e-05
        default_lInf = 0.00016; // Expected: (normInf) <= (lInf), actual: 0.000152737 vs 0.0001
    }
CASE(test_gelu_tanh_1_expanded)
    // no filter
CASE(test_gelu_tanh_2)
    if (target == DNN_TARGET_CPU) {
        default_l1 = 9e-5; // Expected: (normL1) <= (l1), actual: 8.80057e-05 vs 1e-05
        default_lInf = 0.00046; // Expected: (normInf) <= (lInf), actual: 0.000455521 vs 0.0001
    }
    if (target == DNN_TARGET_OPENCL) {
        default_l1 = 9e-5; // Expected: (normL1) <= (l1), actual: 8.80144e-05 vs 1e-05
        default_lInf = 0.00046; // Expected: (normInf) <= (lInf), actual: 0.000455445 vs 0.0001
    }
CASE(test_gelu_tanh_2_expanded)
    // no filter
CASE(test_gemm_all_attributes)
    SKIP;
CASE(test_gemm_alpha)
    SKIP;
CASE(test_gemm_beta)
    SKIP;
CASE(test_gemm_default_matrix_bias)
    SKIP; // https://github.com/opencv/opencv/issues/25472
CASE(test_gemm_default_no_bias)
    SKIP;
CASE(test_gemm_default_scalar_bias)
    SKIP;
CASE(test_gemm_default_single_elem_vector_bias)
    SKIP;
CASE(test_gemm_default_vector_bias)
    SKIP;
CASE(test_gemm_default_zero_bias)
    SKIP;
CASE(test_gemm_transposeA)
    SKIP;
CASE(test_gemm_transposeB)
    SKIP;
CASE(test_globalaveragepool)
    // no filter
CASE(test_globalaveragepool_precomputed)
    // no filter
CASE(test_globalmaxpool)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_globalmaxpool_precomputed)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_greater)
    // no filter
CASE(test_greater_bcast)
    // no filter
CASE(test_greater_int16)
    SKIP;
CASE(test_greater_int8)
    SKIP;
CASE(test_greater_uint16)
    SKIP;
CASE(test_greater_uint32)
    SKIP;
CASE(test_greater_uint64)
    SKIP;
CASE(test_greater_uint8)
    SKIP;
CASE(test_greater_equal)
    // no filter
CASE(test_greater_equal_bcast)
    // no filter
CASE(test_greater_equal_bcast_expanded)
    // no filter
CASE(test_greater_equal_expanded)
    // no filter
CASE(test_greater_equal_int16)
    SKIP;
CASE(test_greater_equal_int16_expanded)
    SKIP;
CASE(test_greater_equal_int8)
    SKIP;
CASE(test_greater_equal_int8_expanded)
    SKIP;
CASE(test_greater_equal_uint16)
    SKIP;
CASE(test_greater_equal_uint16_expanded)
    SKIP;
CASE(test_greater_equal_uint32)
    SKIP;
CASE(test_greater_equal_uint32_expanded)
    SKIP;
CASE(test_greater_equal_uint64)
    SKIP;
CASE(test_greater_equal_uint64_expanded)
    SKIP;
CASE(test_greater_equal_uint8)
    SKIP;
CASE(test_greater_equal_uint8_expanded)
    SKIP;
CASE(test_gridsample)
    SKIP;
CASE(test_gridsample_aligncorners_true)
    SKIP;
CASE(test_gridsample_bicubic)
    SKIP;
CASE(test_gridsample_bicubic_align_corners_0_additional_1)
    SKIP;
CASE(test_gridsample_bicubic_align_corners_1_additional_1)
    SKIP;
CASE(test_gridsample_bilinear)
    SKIP;
CASE(test_gridsample_border_padding)
    SKIP;
CASE(test_gridsample_nearest)
    SKIP;
CASE(test_gridsample_reflection_padding)
    SKIP;
CASE(test_gridsample_zeros_padding)
    SKIP;
CASE(test_gridsample_bilinear_align_corners_0_additional_1)
    SKIP;
CASE(test_gridsample_bilinear_align_corners_1_additional_1)
    SKIP;
CASE(test_gridsample_nearest_align_corners_0_additional_1)
    SKIP;
CASE(test_gridsample_nearest_align_corners_1_additional_1)
    SKIP;
CASE(test_gridsample_volumetric_bilinear_align_corners_0)
    SKIP;
CASE(test_gridsample_volumetric_bilinear_align_corners_1)
    SKIP;
CASE(test_gridsample_volumetric_nearest_align_corners_0)
    SKIP;
CASE(test_gridsample_volumetric_nearest_align_corners_1)
    SKIP;
CASE(test_group_normalization_epsilon)
    // no filter
CASE(test_group_normalization_example)
    // no filter
CASE(test_group_normalization_epsilon_expanded)
    SKIP;
CASE(test_group_normalization_example_expanded)
    SKIP;
CASE(test_gru_batchwise)
    SKIP;
CASE(test_gru_defaults)
    SKIP;
CASE(test_gru_seq_length)
    SKIP;
CASE(test_gru_with_initial_bias)
    SKIP;
CASE(test_hammingwindow)
    SKIP;
CASE(test_hammingwindow_expanded)
    SKIP;
CASE(test_hammingwindow_symmetric)
    SKIP;
CASE(test_hammingwindow_symmetric_expanded)
    SKIP;
CASE(test_hannwindow)
    SKIP;
CASE(test_hannwindow_expanded)
    SKIP;
CASE(test_hannwindow_symmetric)
    SKIP;
CASE(test_hannwindow_symmetric_expanded)
    SKIP;
CASE(test_hardmax_axis_0)
    SKIP;
CASE(test_hardmax_axis_1)
    SKIP;
CASE(test_hardmax_axis_2)
    SKIP;
CASE(test_hardmax_default_axis)
    SKIP;
CASE(test_hardmax_example)
    SKIP;
CASE(test_hardmax_negative_axis)
    SKIP;
CASE(test_hardmax_one_hot)
    SKIP;
CASE(test_einsum_batch_matmul)
    // no filter
CASE(test_einsum_inner_prod)
    // no filter
CASE(test_einsum_sum)
    // no filter
CASE(test_einsum_transpose)
    // no filter
CASE(test_elu)
    // no filter
CASE(test_elu_default)
    // no filter
CASE(test_elu_default_expanded_ver18)
    // no filter
CASE(test_elu_example)
    // no filter
CASE(test_elu_example_expanded_ver18)
    // no filter
CASE(test_elu_expanded_ver18)
    // no filter
CASE(test_equal)
    // no filter
CASE(test_equal_bcast)
    // no filter
CASE(test_equal_int16)
    SKIP;
CASE(test_equal_int8)
    SKIP;
CASE(test_equal_uint16)
    SKIP;
CASE(test_equal_uint32)
    SKIP;
CASE(test_equal_uint64)
    SKIP;
CASE(test_equal_uint8)
    SKIP;
CASE(test_erf)
    // no filter
CASE(test_exp)
    // no filter
CASE(test_exp_example)
    // no filter
CASE(test_expand_dim_changed)
    SKIP;
CASE(test_expand_dim_unchanged)
    SKIP;
CASE(test_eyelike_populate_off_main_diagonal)
    // no filter
CASE(test_eyelike_with_dtype)
    // no filter
CASE(test_eyelike_without_dtype)
    // no filter
CASE(test_flatten_axis0)
    // no filter
CASE(test_flatten_axis1)
    // no filter
CASE(test_flatten_axis2)
    // no filter
CASE(test_flatten_axis3)
    // no filter
CASE(test_flatten_default_axis)
    // no filter
CASE(test_flatten_negative_axis1)
    // no filter
CASE(test_flatten_negative_axis2)
    // no filter
CASE(test_flatten_negative_axis3)
    // no filter
CASE(test_flatten_negative_axis4)
    // no filter
CASE(test_floor)
    // no filter
CASE(test_floor_example)
    // no filter
CASE(test_gather_0)
    // no filter
CASE(test_gather_1)
    // no filter
CASE(test_gather_2d_indices)
    // no filter
CASE(test_gather_elements_0)
    // no filter
CASE(test_gather_elements_1)
    // no filter
CASE(test_gather_elements_negative_indices)
    // no filter
CASE(test_gather_negative_indices)
    // no filter
CASE(test_gathernd_example_float32)
    // no filter
CASE(test_gathernd_example_int32)
    // no filter
CASE(test_gathernd_example_int32_batch_dim1)
    // no filter
CASE(test_gelu_default_1)
    // no filter
CASE(test_gelu_default_1_expanded)
    // no filter
CASE(test_gelu_default_2)
    // no filter
CASE(test_gelu_default_2_expanded)
    // no filter
CASE(test_gelu_tanh_1)
    if (target == DNN_TARGET_CPU) {
        default_l1 = 0.00011; // Expected: (normL1) <= (l1), actual: 0.000101805 vs 1e-05
        default_lInf = 0.00016; // Expected: (normInf) <= (lInf), actual: 0.000152707 vs 0.0001
    }
    if (target == DNN_TARGET_OPENCL) {
        default_l1 = 0.00011; // Expected: (normL1) <= (l1), actual: 0.000101815 vs 1e-05
        default_lInf = 0.00016; // Expected: (normInf) <= (lInf), actual: 0.000152737 vs 0.0001
    }
CASE(test_gelu_tanh_1_expanded)
    // no filter
CASE(test_gelu_tanh_2)
    if (target == DNN_TARGET_CPU) {
        default_l1 = 9e-5; // Expected: (normL1) <= (l1), actual: 8.80057e-05 vs 1e-05
        default_lInf = 0.00046; // Expected: (normInf) <= (lInf), actual: 0.000455521 vs 0.0001
    }
    if (target == DNN_TARGET_OPENCL) {
        default_l1 = 9e-5; // Expected: (normL1) <= (l1), actual: 8.80144e-05 vs 1e-05
        default_lInf = 0.00046; // Expected: (normInf) <= (lInf), actual: 0.000455445 vs 0.0001
    }
CASE(test_gelu_tanh_2_expanded)
    // no filter
CASE(test_gemm_all_attributes)
    SKIP;
CASE(test_gemm_alpha)
    SKIP;
CASE(test_gemm_beta)
    SKIP;
CASE(test_gemm_default_matrix_bias)
    SKIP; // https://github.com/opencv/opencv/issues/25472
CASE(test_gemm_default_no_bias)
    SKIP;
CASE(test_gemm_default_scalar_bias)
    SKIP;
CASE(test_gemm_default_single_elem_vector_bias)
    SKIP;
CASE(test_gemm_default_vector_bias)
    SKIP;
CASE(test_gemm_default_zero_bias)
    SKIP;
CASE(test_gemm_transposeA)
    SKIP;
CASE(test_gemm_transposeB)
    SKIP;
CASE(test_globalaveragepool)
    // no filter
CASE(test_globalaveragepool_precomputed)
    // no filter
CASE(test_globalmaxpool)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_globalmaxpool_precomputed)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_greater)
    // no filter
CASE(test_greater_bcast)
    // no filter
CASE(test_greater_int16)
    SKIP;
CASE(test_greater_int8)
    SKIP;
CASE(test_greater_uint16)
    SKIP;
CASE(test_greater_uint32)
    SKIP;
CASE(test_greater_uint64)
    SKIP;
CASE(test_greater_uint8)
    SKIP;
CASE(test_greater_equal)
    // no filter
CASE(test_greater_equal_bcast)
    // no filter
CASE(test_greater_equal_bcast_expanded)
    // no filter
CASE(test_greater_equal_expanded)
    // no filter
CASE(test_greater_equal_int16)
    SKIP;
CASE(test_greater_equal_int16_expanded)
    SKIP;
CASE(test_greater_equal_int8)
    SKIP;
CASE(test_greater_equal_int8_expanded)
    SKIP;
CASE(test_greater_equal_uint16)
    SKIP;
CASE(test_greater_equal_uint16_expanded)
    SKIP;
CASE(test_greater_equal_uint32)
    SKIP;
CASE(test_greater_equal_uint32_expanded)
    SKIP;
CASE(test_greater_equal_uint64)
    SKIP;
CASE(test_greater_equal_uint64_expanded)
    SKIP;
CASE(test_greater_equal_uint8)
    SKIP;
CASE(test_greater_equal_uint8_expanded)
    SKIP;
CASE(test_hardsigmoid)
    // no filter
CASE(test_hardsigmoid_default)
    // no filter
CASE(test_hardsigmoid_example)
    // no filter
CASE(test_hardsigmoid_default_expanded_ver18)
    SKIP;
CASE(test_hardsigmoid_example_expanded_ver18)
    SKIP;
CASE(test_hardsigmoid_expanded_ver18)
    SKIP;
CASE(test_hardswish)
    // no filter
CASE(test_hardswish_expanded)
    // no filter
CASE(test_identity)
    // no filter
CASE(test_identity_opt)
    // no filter
CASE(test_identity_sequence)
    // no filter
CASE(test_if)
    SKIP;
CASE(test_if_opt)
    // no filter
CASE(test_if_seq)
    // no filter
CASE(test_image_decoder_decode_bmp_rgb)
    SKIP;
CASE(test_image_decoder_decode_jpeg2k_rgb)
    SKIP;
CASE(test_image_decoder_decode_jpeg_bgr)
    SKIP;
CASE(test_image_decoder_decode_jpeg_grayscale)
    SKIP;
CASE(test_image_decoder_decode_jpeg_rgb)
    SKIP;
CASE(test_image_decoder_decode_png_rgb)
    SKIP;
CASE(test_image_decoder_decode_pnm_rgb)
    SKIP;
CASE(test_image_decoder_decode_tiff_rgb)
    SKIP;
CASE(test_image_decoder_decode_webp_rgb)
    SKIP;
CASE(test_instancenorm_epsilon)
    // no filter
CASE(test_instancenorm_example)
    // no filter
CASE(test_isinf)
    SKIP;
CASE(test_isinf_float16)
    SKIP;
CASE(test_isinf_negative)
    SKIP;
CASE(test_isinf_positive)
    SKIP;
CASE(test_isnan)
    SKIP;
CASE(test_isnan_float16)
    SKIP;
CASE(test_l1normalization_axis_0)
    SKIP;
CASE(test_l1normalization_axis_1)
    SKIP;
CASE(test_l1normalization_axis_last)
    SKIP;
CASE(test_l2normalization_axis_0)
    SKIP;
CASE(test_l2normalization_axis_1)
    SKIP;
CASE(test_layer_normalization_2d_axis0)
    SKIP;
CASE(test_layer_normalization_2d_axis0_expanded)
    SKIP;
CASE(test_layer_normalization_2d_axis0_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_2d_axis1)
    SKIP;
CASE(test_layer_normalization_2d_axis1_expanded)
    SKIP;
CASE(test_layer_normalization_2d_axis1_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_2d_axis_negative_1)
    SKIP;
CASE(test_layer_normalization_2d_axis_negative_1_expanded)
    SKIP;
CASE(test_layer_normalization_2d_axis_negative_1_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_2d_axis_negative_2)
    SKIP;
CASE(test_layer_normalization_2d_axis_negative_2_expanded)
    SKIP;
CASE(test_layer_normalization_2d_axis_negative_2_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_3d_axis0_epsilon)
    SKIP;
CASE(test_layer_normalization_3d_axis0_epsilon_expanded)
    SKIP;
CASE(test_layer_normalization_3d_axis0_epsilon_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_3d_axis1_epsilon)
    SKIP;
CASE(test_layer_normalization_3d_axis1_epsilon_expanded)
    SKIP;
CASE(test_layer_normalization_3d_axis1_epsilon_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_3d_axis2_epsilon)
    SKIP;
CASE(test_layer_normalization_3d_axis2_epsilon_expanded)
    SKIP;
CASE(test_layer_normalization_3d_axis2_epsilon_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_3d_axis_negative_1_epsilon)
    SKIP;
CASE(test_layer_normalization_3d_axis_negative_1_epsilon_expanded)
    SKIP;
CASE(test_layer_normalization_3d_axis_negative_1_epsilon_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_3d_axis_negative_2_epsilon)
    SKIP;
CASE(test_layer_normalization_3d_axis_negative_2_epsilon_expanded)
    SKIP;
CASE(test_layer_normalization_3d_axis_negative_2_epsilon_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_3d_axis_negative_3_epsilon)
    SKIP;
CASE(test_layer_normalization_3d_axis_negative_3_epsilon_expanded)
    SKIP;
CASE(test_layer_normalization_3d_axis_negative_3_epsilon_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_4d_axis0)
    SKIP;
CASE(test_layer_normalization_4d_axis0_expanded)
    SKIP;
CASE(test_layer_normalization_4d_axis0_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_4d_axis1)
    SKIP;
CASE(test_layer_normalization_4d_axis1_expanded)
    SKIP;
CASE(test_layer_normalization_4d_axis1_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_4d_axis2)
    SKIP;
CASE(test_layer_normalization_4d_axis2_expanded)
    SKIP;
CASE(test_layer_normalization_4d_axis2_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_4d_axis3)
    SKIP;
CASE(test_layer_normalization_4d_axis3_expanded)
    SKIP;
CASE(test_layer_normalization_4d_axis3_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_1)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_1_expanded)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_1_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_2)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_2_expanded)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_2_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_3)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_3_expanded)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_3_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_4)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_4_expanded)
    SKIP;
CASE(test_layer_normalization_4d_axis_negative_4_expanded_ver18)
    SKIP;
CASE(test_layer_normalization_default_axis)
    SKIP;
CASE(test_layer_normalization_default_axis_expanded)
    SKIP;
CASE(test_layer_normalization_default_axis_expanded_ver18)
    SKIP;
CASE(test_lpnormalization_default)
    SKIP;
CASE(test_leakyrelu)
    // no filter
CASE(test_leakyrelu_default)
    // no filter
CASE(test_leakyrelu_example)
    // no filter
CASE(test_leakyrelu_default_expanded)
    SKIP;
CASE(test_leakyrelu_example_expanded)
    SKIP;
CASE(test_leakyrelu_expanded)
    SKIP;
CASE(test_less)
    // no filter
CASE(test_less_bcast)
    // no filter
CASE(test_less_int16)
    SKIP;
CASE(test_less_int8)
    SKIP;
CASE(test_less_uint16)
    SKIP;
CASE(test_less_uint32)
    SKIP;
CASE(test_less_uint64)
    SKIP;
CASE(test_less_uint8)
    SKIP;
CASE(test_less_equal)
    // no filter
CASE(test_less_equal_bcast)
    // no filter
CASE(test_less_equal_bcast_expanded)
    // no filter
CASE(test_less_equal_expanded)
    // no filter
CASE(test_less_equal_int16)
    SKIP;
CASE(test_less_equal_int16_expanded)
    SKIP;
CASE(test_less_equal_int8)
    SKIP;
CASE(test_less_equal_int8_expanded)
    SKIP;
CASE(test_less_equal_uint16)
    SKIP;
CASE(test_less_equal_uint16_expanded)
    SKIP;
CASE(test_less_equal_uint32)
    SKIP;
CASE(test_less_equal_uint32_expanded)
    SKIP;
CASE(test_less_equal_uint64)
    SKIP;
CASE(test_less_equal_uint64_expanded)
    SKIP;
CASE(test_less_equal_uint8)
    SKIP;
CASE(test_less_equal_uint8_expanded)
    SKIP;
CASE(test_log)
    // no filter
CASE(test_log_example)
    // no filter
CASE(test_logsoftmax_axis_0)
#if SKIP_SET_1
    SKIP_OPENCL;
    SKIP_OPENCL_FP16;
#endif
CASE(test_logsoftmax_axis_0_expanded)
#if SKIP_SET_1
    SKIP_OPENCL;
    SKIP_OPENCL_FP16;
#endif
CASE(test_logsoftmax_axis_0_expanded_ver18)
    SKIP;
CASE(test_logsoftmax_axis_1)
    // no filter
CASE(test_logsoftmax_axis_1_expanded)
    // no filter
CASE(test_logsoftmax_axis_1_expanded_ver18)
    SKIP;
CASE(test_logsoftmax_axis_2)
    // no filter
CASE(test_logsoftmax_axis_2_expanded)
    // no filter
CASE(test_logsoftmax_axis_2_expanded_ver18)
    SKIP;
CASE(test_logsoftmax_default_axis)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_logsoftmax_default_axis_expanded)
    // no filter
CASE(test_logsoftmax_default_axis_expanded_ver18)
    SKIP;
CASE(test_logsoftmax_example_1)
    // no filter
CASE(test_logsoftmax_example_1_expanded)
    // no filter
CASE(test_logsoftmax_example_1_expanded_ver18)
    SKIP;
CASE(test_logsoftmax_large_number)
#if SKIP_SET_1
    SKIP_OPENCL_FP16;
    SKIP_MYRIAD;
#endif
CASE(test_logsoftmax_large_number_expanded)
#if SKIP_SET_1
    SKIP_OPENCL_FP16;
    SKIP_MYRIAD;
#endif
CASE(test_logsoftmax_large_number_expanded_ver18)
    SKIP;
CASE(test_logsoftmax_negative_axis)
    // no filter
CASE(test_logsoftmax_negative_axis_expanded)
    // no filter
CASE(test_logsoftmax_negative_axis_expanded_ver18)
    SKIP;
CASE(test_loop11)
    SKIP;
CASE(test_loop13_seq)
    // no filter
CASE(test_loop16_seq_none)
    // no filter
CASE(test_lppool_1d_default)
    SKIP; // no nGraph/OpenVINO backend for LpPool, fallback to CPU
CASE(test_lppool_2d_default)
    SKIP;
CASE(test_lppool_2d_dilations)
    SKIP;
CASE(test_lppool_2d_pads)
    SKIP;
CASE(test_lppool_2d_same_lower)
    SKIP;
CASE(test_lppool_2d_same_upper)
    SKIP;
CASE(test_lppool_2d_strides)
    SKIP;
CASE(test_lppool_3d_default)
    SKIP;
CASE(test_lrn)
    // no filter
CASE(test_lrn_default)
    // no filter
CASE(test_lstm_batchwise)
    SKIP;
CASE(test_lstm_defaults)
    SKIP;
CASE(test_lstm_with_initial_bias)
    SKIP;
CASE(test_lstm_with_peepholes)
    SKIP;
CASE(test_matmul_2d)
    // no filter
CASE(test_matmul_3d)
    // no filter
CASE(test_matmul_4d)
    // no filter
CASE(test_matmulinteger)
    SKIP;
CASE(test_max_example)
    SKIP;
CASE(test_max_float16)
    SKIP;
CASE(test_max_float32)
    SKIP;
CASE(test_max_float64)
    SKIP;
CASE(test_max_int16)
    SKIP;
CASE(test_max_int32)
    SKIP;
CASE(test_max_int64)
    SKIP;
CASE(test_max_int8)
    // no filter
CASE(test_max_one_input)
    SKIP;
CASE(test_max_two_inputs)
    SKIP;
CASE(test_max_uint16)
    SKIP;
CASE(test_max_uint32)
    SKIP;
CASE(test_max_uint64)
    SKIP;
CASE(test_max_uint8)
    SKIP;
CASE(test_maxpool_1d_default)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_maxpool_2d_ceil)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_maxpool_2d_ceil_output_size_reduce_by_one)
    SKIP;
CASE(test_maxpool_2d_default)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_maxpool_2d_dilations)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_maxpool_2d_pads)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_maxpool_2d_precomputed_pads)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_maxpool_2d_precomputed_same_upper)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_maxpool_2d_precomputed_strides)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_maxpool_2d_same_lower)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_maxpool_2d_same_upper)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_maxpool_2d_strides)
#if SKIP_SET_1
    SKIP_MYRIAD;
#endif
CASE(test_maxpool_2d_uint8)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_maxpool_3d_default)
#if SKIP_SET_1
    SKIP_NON_CPU;
#endif
CASE(test_maxpool_3d_dilations)
    SKIP;
CASE(test_maxpool_3d_dilations_use_ref_impl)
    SKIP;
CASE(test_maxpool_3d_dilations_use_ref_impl_large)
    SKIP;
CASE(test_maxpool_with_argmax_2d_precomputed_pads)
    SKIP;
CASE(test_maxpool_with_argmax_2d_precomputed_strides)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_maxunpool_export_with_output_shape)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_maxunpool_export_without_output_shape)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_mean_example)
    SKIP;
CASE(test_mean_one_input)
    SKIP;
CASE(test_mean_two_inputs)
    SKIP;
CASE(test_melweightmatrix)
    SKIP;
CASE(test_min_example)
    SKIP;
CASE(test_min_float16)
    SKIP;
CASE(test_min_float32)
    SKIP;
CASE(test_min_float64)
    SKIP;
CASE(test_min_int16)
    SKIP;
CASE(test_min_int32)
    SKIP;
CASE(test_min_int64)
    SKIP;
CASE(test_min_int8)
    SKIP;
CASE(test_min_one_input)
    SKIP;
CASE(test_min_two_inputs)
    SKIP;
CASE(test_min_uint16)
    SKIP;
CASE(test_min_uint32)
    SKIP;
CASE(test_min_uint64)
    SKIP;
CASE(test_min_uint8)
    SKIP;
CASE(test_mish)
    // no filter
CASE(test_mish_expanded)
    // no filter
CASE(test_mod_broadcast)
    SKIP;
CASE(test_mod_int64_fmod)
    SKIP;
CASE(test_mod_mixed_sign_float16)
    // no filter
    if (target == DNN_TARGET_OPENCL)
    {
        default_l1 = 0.0011;  // Expected: (normL1) <= (l1), actual: 0.00104141 vs 1e-05
        default_lInf = 0.0016;  // Expected: (normInf) <= (lInf), actual: 0.00156212 vs 0.0001
    }
CASE(test_mod_mixed_sign_float32)
    // no filter
    if (target == DNN_TARGET_OPENCL)
    {
        default_l1 = 0.0011;  // Expected: (normL1) <= (l1), actual: 0.00104141 vs 1e-05
        default_lInf = 0.0016;  // Expected: (normInf) <= (lInf), actual: 0.00156212 vs 0.0001
    }
CASE(test_mod_mixed_sign_float64)
    // no filter
    if (target == DNN_TARGET_OPENCL)
    {
        default_l1 = 0.0011;  // Expected: (normL1) <= (l1), actual: 0.00104167 vs 1e-05
        default_lInf = 0.0016;  // Expected: (normInf) <= (lInf), actual: 0.00156251 vs 0.0001
    }
CASE(test_mod_mixed_sign_int16)
    SKIP;
CASE(test_mod_mixed_sign_int32)
    SKIP;
CASE(test_mod_mixed_sign_int64)
    SKIP;
CASE(test_mod_mixed_sign_int8)
    SKIP;
CASE(test_mod_uint16)
    SKIP;
CASE(test_mod_uint32)
    SKIP;
CASE(test_mod_uint64)
    SKIP;
CASE(test_mod_uint8)
    SKIP;
CASE(test_momentum)
    // no filter
CASE(test_momentum_multiple)
    // no filter
CASE(test_mul)
    if (target == DNN_TARGET_OPENCL)
    {
        default_l1 = 0.00024; // Expected: (normL1) <= (l1), actual: 0.00023824 vs 1e-05
        default_lInf = 0.0015; // Expected: (normInf) <= (lInf), actual: 0.00145674 vs 0.0001
    }
CASE(test_mul_bcast)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_mul_example)
    // no filter
CASE(test_mul_int16)
    SKIP;
CASE(test_mul_int8)
    SKIP;
CASE(test_mul_uint16)
    SKIP;
CASE(test_mul_uint32)
    SKIP;
CASE(test_mul_uint64)
    SKIP;
CASE(test_mul_uint8)
    SKIP;
CASE(test_mvn)
    // no filter
CASE(test_mvn_expanded)
    // no filter
CASE(test_mvn_expanded_ver18)
    SKIP;
CASE(test_neg)
    // no filter
CASE(test_neg_example)
    // no filter
CASE(test_nesterov_momentum)
    // no filter
CASE(test_nllloss_NC)
    SKIP;
CASE(test_nllloss_NC_expanded)
    SKIP;
CASE(test_nllloss_NCd1)
    SKIP;
CASE(test_nllloss_NCd1_expanded)
    SKIP;
CASE(test_nllloss_NCd1_ii)
    SKIP;
CASE(test_nllloss_NCd1_ii_expanded)
    SKIP;
CASE(test_nllloss_NCd1_mean_weight_negative_ii)
    SKIP;
CASE(test_nllloss_NCd1_mean_weight_negative_ii_expanded)
    SKIP;
CASE(test_nllloss_NCd1_weight)
    SKIP;
CASE(test_nllloss_NCd1_weight_expanded)
    SKIP;
CASE(test_nllloss_NCd1_weight_ii)
    SKIP;
CASE(test_nllloss_NCd1_weight_ii_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2)
    SKIP;
CASE(test_nllloss_NCd1d2_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2_no_weight_reduction_mean_ii)
    SKIP;
CASE(test_nllloss_NCd1d2_no_weight_reduction_mean_ii_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2_reduction_mean)
    SKIP;
CASE(test_nllloss_NCd1d2_reduction_mean_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2_reduction_sum)
    SKIP;
CASE(test_nllloss_NCd1d2_reduction_sum_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2_with_weight)
    SKIP;
CASE(test_nllloss_NCd1d2_with_weight_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2_with_weight_reduction_mean)
    SKIP;
CASE(test_nllloss_NCd1d2_with_weight_reduction_mean_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2_with_weight_reduction_sum)
    SKIP;
CASE(test_nllloss_NCd1d2_with_weight_reduction_sum_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2_with_weight_reduction_sum_ii)
    SKIP;
CASE(test_nllloss_NCd1d2_with_weight_reduction_sum_ii_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2d3_none_no_weight_negative_ii)
    SKIP;
CASE(test_nllloss_NCd1d2d3_none_no_weight_negative_ii_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2d3_sum_weight_high_ii)
    SKIP;
CASE(test_nllloss_NCd1d2d3_sum_weight_high_ii_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2d3d4d5_mean_weight)
    SKIP;
CASE(test_nllloss_NCd1d2d3d4d5_mean_weight_expanded)
    SKIP;
CASE(test_nllloss_NCd1d2d3d4d5_none_no_weight)
    SKIP;
CASE(test_nllloss_NCd1d2d3d4d5_none_no_weight_expanded)
    SKIP;
CASE(test_nonmaxsuppression_center_point_box_format)
    SKIP;
CASE(test_nonmaxsuppression_flipped_coordinates)
    SKIP;
CASE(test_nonmaxsuppression_identical_boxes)
    SKIP;
CASE(test_nonmaxsuppression_limit_output_size)
    SKIP;
CASE(test_nonmaxsuppression_single_box)
    SKIP;
CASE(test_nonmaxsuppression_suppress_by_IOU)
    SKIP;
CASE(test_nonmaxsuppression_suppress_by_IOU_and_scores)
    SKIP;
CASE(test_nonmaxsuppression_two_batches)
    SKIP;
CASE(test_nonmaxsuppression_two_classes)
    SKIP;
CASE(test_nonzero_example)
    SKIP;
CASE(test_not_2d)
    // no filter
CASE(test_not_3d)
    // no filter
CASE(test_not_4d)
    // no filter
CASE(test_onehot_negative_indices)
    SKIP;
CASE(test_onehot_with_axis)
    SKIP;
CASE(test_onehot_with_negative_axis)
    SKIP;
CASE(test_onehot_without_axis)
    SKIP;
CASE(test_optional_get_element)
    // no filter
CASE(test_optional_get_element_sequence)
    // no filter
CASE(test_optional_has_element)
    // no filter
CASE(test_optional_has_element_empty)
    // no filter
CASE(test_or2d)
    // no filter
CASE(test_or3d)
    // no filter
CASE(test_or4d)
    // no filter
CASE(test_or_bcast3v1d)
    // no filter
CASE(test_or_bcast3v2d)
    // no filter
CASE(test_or_bcast4v2d)
    // no filter
CASE(test_or_bcast4v3d)
    // no filter
CASE(test_or_bcast4v4d)
    // no filter
CASE(test_pow)
    SKIP_OPENCL_FP16;
CASE(test_pow_bcast_array)
    // no filter
CASE(test_pow_bcast_scalar)
    // no filter
CASE(test_pow_example)
    // no filter
CASE(test_pow_types_float)
    SKIP;
CASE(test_pow_types_float32_int32)
    SKIP;
CASE(test_pow_types_float32_int64)
    SKIP;
CASE(test_pow_types_float32_uint32)
    SKIP;
CASE(test_pow_types_float32_uint64)
    SKIP;
CASE(test_pow_types_int)
    SKIP;
CASE(test_pow_types_int32_float32)
    SKIP;
CASE(test_pow_types_int32_int32)
    SKIP;
CASE(test_pow_types_int64_float32)
    SKIP;
CASE(test_pow_types_int64_int64)
    SKIP;
CASE(test_prelu_broadcast)
    SKIP;
CASE(test_prelu_example)
    SKIP;
CASE(test_prelu_broadcast_expanded)
    SKIP;
CASE(test_prelu_example_expanded)
    SKIP;
CASE(test_qlinearconv)
    SKIP;
CASE(test_qlinearmatmul_2D)
    SKIP;
CASE(test_qlinearmatmul_2D_int8_float16)
    SKIP;
CASE(test_qlinearmatmul_2D_int8_float32)
    SKIP;
CASE(test_qlinearmatmul_2D_uint8_float16)
    SKIP;
CASE(test_qlinearmatmul_2D_uint8_float32)
    SKIP;
CASE(test_qlinearmatmul_3D)
    SKIP;
CASE(test_qlinearmatmul_3D_int8_float16)
    SKIP;
CASE(test_qlinearmatmul_3D_int8_float32)
    SKIP;
CASE(test_qlinearmatmul_3D_uint8_float16)
    SKIP;
CASE(test_qlinearmatmul_3D_uint8_float32)
    SKIP;
CASE(test_quantizelinear)
    SKIP;
CASE(test_quantizelinear_axis)
    SKIP;
CASE(test_quantizelinear_blocked)
    SKIP;
CASE(test_quantizelinear_blocked_asymmetric)
    SKIP;
CASE(test_quantizelinear_blocked_symmetric)
    SKIP;
CASE(test_quantizelinear_e4m3fn)
    SKIP;
CASE(test_quantizelinear_e5m2)
    SKIP;
CASE(test_quantizelinear_int16)
    SKIP;
CASE(test_quantizelinear_int2)
    SKIP;
CASE(test_quantizelinear_int4)
    SKIP;
CASE(test_quantizelinear_uint16)
    SKIP;
CASE(test_quantizelinear_uint2)
    SKIP;
CASE(test_quantizelinear_uint4)
    SKIP;
CASE(test_range_bfloat16_type_positive_delta_expanded)
    SKIP;
CASE(test_range_float_type_positive_delta)
    SKIP;
CASE(test_range_float_type_positive_delta_expanded)
    // no filter
CASE(test_range_int32_type_negative_delta)
    SKIP;
CASE(test_range_int32_type_negative_delta_expanded)
    // no filter
CASE(test_reciprocal)
    // no filter
CASE(test_reciprocal_example)
    // no filter
CASE(test_reduce_l1_default_axes_keepdims_example)
    SKIP;
CASE(test_reduce_l1_default_axes_keepdims_random)
    SKIP;
CASE(test_reduce_l1_do_not_keepdims_example)
    SKIP;
CASE(test_reduce_l1_do_not_keepdims_random)
    SKIP;
CASE(test_reduce_l1_keep_dims_example)
    SKIP;
CASE(test_reduce_l1_keep_dims_random)
    SKIP;
CASE(test_reduce_l1_negative_axes_keep_dims_example)
    SKIP;
CASE(test_reduce_l1_negative_axes_keep_dims_random)
    SKIP;
CASE(test_reduce_l2_default_axes_keepdims_example)
#if SKIP_SET_1
    if (target == DNN_TARGET_MYRIAD)
        default_l1 = 0.01f;  // Expected: (normL1) <= (l1), actual: 0.00490189 vs 0.004)
#endif
CASE(test_reduce_l2_default_axes_keepdims_random)
    SKIP;
CASE(test_reduce_l2_do_not_keepdims_example)
    SKIP;
CASE(test_reduce_l2_do_not_keepdims_random)
    SKIP;
CASE(test_reduce_l2_keep_dims_example)
    SKIP;
CASE(test_reduce_l2_keep_dims_random)
    SKIP;
CASE(test_reduce_l2_negative_axes_keep_dims_example)
    SKIP;
CASE(test_reduce_l2_negative_axes_keep_dims_random)
    SKIP;
CASE(test_reduce_log_sum)
    SKIP;
CASE(test_reduce_log_sum_asc_axes)
    // no filter
CASE(test_reduce_log_sum_default)
    SKIP;
CASE(test_reduce_log_sum_desc_axes)
    SKIP;
CASE(test_reduce_log_sum_exp_default_axes_keepdims_example)
#if SKIP_SET_1
    if (target == DNN_TARGET_MYRIAD)
        default_l1 = 0.01f;  // Expected: (normL1) <= (l1), actual: 0.00671387 vs 0.004
#endif
CASE(test_reduce_log_sum_exp_default_axes_keepdims_random)
    SKIP;
CASE(test_reduce_log_sum_exp_do_not_keepdims_example)
    SKIP;
CASE(test_reduce_log_sum_exp_do_not_keepdims_random)
    SKIP;
CASE(test_reduce_log_sum_exp_keepdims_example)
    SKIP;
CASE(test_reduce_log_sum_exp_keepdims_random)
    SKIP;
CASE(test_reduce_log_sum_exp_negative_axes_keepdims_example)
    SKIP;
CASE(test_reduce_log_sum_exp_negative_axes_keepdims_random)
    SKIP;
CASE(test_reduce_log_sum_negative_axes)
    SKIP;
CASE(test_reduce_max_default_axes_keepdim_example)
    SKIP;
CASE(test_reduce_max_default_axes_keepdims_random)
    SKIP;
CASE(test_reduce_max_do_not_keepdims_example)
    SKIP;
CASE(test_reduce_max_do_not_keepdims_random)
    SKIP;
CASE(test_reduce_max_keepdims_example)
    SKIP;
CASE(test_reduce_max_keepdims_random)
    SKIP;
CASE(test_reduce_max_negative_axes_keepdims_example)
    SKIP;
CASE(test_reduce_max_negative_axes_keepdims_random)
    SKIP;
CASE(test_reduce_mean_default_axes_keepdims_example)
    SKIP;
CASE(test_reduce_mean_default_axes_keepdims_random)
    SKIP;
CASE(test_reduce_mean_do_not_keepdims_example)
    SKIP;
CASE(test_reduce_mean_do_not_keepdims_random)
    SKIP;
CASE(test_reduce_mean_keepdims_example)
    SKIP;
CASE(test_reduce_mean_keepdims_random)
    SKIP;
CASE(test_reduce_mean_negative_axes_keepdims_example)
    SKIP;
CASE(test_reduce_mean_negative_axes_keepdims_random)
    SKIP;
CASE(test_reduce_min_default_axes_keepdims_example)
    SKIP;
CASE(test_reduce_min_default_axes_keepdims_random)
    SKIP;
CASE(test_reduce_min_do_not_keepdims_example)
    SKIP;
CASE(test_reduce_min_do_not_keepdims_random)
    SKIP;
CASE(test_reduce_min_keepdims_example)
    SKIP;
CASE(test_reduce_min_keepdims_random)
    SKIP;
CASE(test_reduce_min_negative_axes_keepdims_example)
    SKIP;
CASE(test_reduce_min_negative_axes_keepdims_random)
    SKIP;
CASE(test_reduce_prod_default_axes_keepdims_example)
#if SKIP_SET_1
    SKIP_MYRIAD;  // accuracy (Expected: (normL1) <= (l1), actual: inf vs 0.004)
#endif
CASE(test_reduce_prod_default_axes_keepdims_random)
#if SKIP_SET_1
    if (target == DNN_TARGET_MYRIAD)
    {
        default_l1 = 5;  // Expected: (normL1) <= (l1), actual: 2.66211 vs 0.004  |ref| = 24621.337890625
        default_lInf = 5;  // Expected: (normInf) <= (lInf), actual: 2.66211 vs 0.02  |ref| = 24621.337890625
    }
#endif
CASE(test_reduce_prod_do_not_keepdims_example)
    SKIP;
CASE(test_reduce_prod_do_not_keepdims_random)
#if SKIP_SET_1
    if (target == DNN_TARGET_MYRIAD)
    {
        default_l1 = 0.01f;  // Expected: (normL1) <= (l1), actual: 0.00436729 vs 0.004
        default_lInf = 0.05f;  // Expected: (normInf) <= (lInf), actual: 0.0201836 vs 0.02
    }
#endif
CASE(test_reduce_prod_keepdims_example)
    SKIP;
CASE(test_reduce_prod_keepdims_random)
#if SKIP_SET_1
    if (target == DNN_TARGET_MYRIAD)
    {
        default_l1 = 0.01f;  // Expected: (normL1) <= (l1), actual: 0.00436729 vs 0.004
        default_lInf = 0.05f;  // Expected: (normInf) <= (lInf), actual: 0.0201836 vs 0.02
    }
#endif
#if INF_ENGINE_VER_MAJOR_EQ(2022010000)
    if (target == DNN_TARGET_OPENCL_FP16)
    {
        default_l1 = 0.01f;  // Expected: (normL1) <= (l1), actual: 0.00436729 vs 0.004
        default_lInf = 0.05f;  // Expected: (normInf) <= (lInf), actual: 0.0201836 vs 0.02
    }
#endif
CASE(test_reduce_prod_negative_axes_keepdims_example)
    SKIP;
CASE(test_reduce_prod_negative_axes_keepdims_random)
#if SKIP_SET_1
    if (target == DNN_TARGET_MYRIAD)
    {
        default_l1 = 0.01f;  // Expected: (normL1) <= (l1), actual: 0.00436729 vs 0.004
        default_lInf = 0.05f;  // Expected: (normInf) <= (lInf), actual: 0.0201836 vs 0.02
    }
#endif
#if INF_ENGINE_VER_MAJOR_EQ(2022010000)
    if (target == DNN_TARGET_OPENCL_FP16)
    {
        default_l1 = 0.01f;  // Expected: (normL1) <= (l1), actual: 0.00436729 vs 0.004
        default_lInf = 0.05f;  // Expected: (normInf) <= (lInf), actual: 0.0201836 vs 0.02
    }
#endif
CASE(test_reduce_l1_default_axes_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_l1_default_axes_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_l1_do_not_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_l1_do_not_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_l1_keep_dims_example_expanded)
    SKIP;
CASE(test_reduce_l1_keep_dims_random_expanded)
    SKIP;
CASE(test_reduce_l1_negative_axes_keep_dims_example_expanded)
    SKIP;
CASE(test_reduce_l1_negative_axes_keep_dims_random_expanded)
    SKIP;
CASE(test_reduce_log_sum_asc_axes_expanded)
    SKIP;
CASE(test_reduce_log_sum_default_expanded)
    SKIP;
CASE(test_reduce_log_sum_desc_axes_expanded)
    SKIP;
CASE(test_reduce_log_sum_negative_axes_expanded)
    SKIP;
CASE(test_reduce_max_bool_inputs)
    SKIP;
CASE(test_reduce_min_bool_inputs)
    SKIP;
CASE(test_reduce_sum_square_default_axes_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_sum_square_default_axes_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_sum_square_do_not_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_sum_square_do_not_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_sum_square_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_sum_square_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_sum_square_negative_axes_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_sum_square_negative_axes_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_sum_default_axes_keepdims_example)
    SKIP;
CASE(test_reduce_sum_default_axes_keepdims_random)
    // no filter
CASE(test_reduce_sum_do_not_keepdims_example)
    SKIP;
CASE(test_reduce_sum_do_not_keepdims_random)
    SKIP;
CASE(test_reduce_sum_empty_axes_input_noop_example)
    SKIP;
CASE(test_reduce_sum_empty_axes_input_noop_random)
    SKIP;
CASE(test_reduce_sum_keepdims_example)
    SKIP;
CASE(test_reduce_sum_keepdims_random)
    SKIP;
CASE(test_reduce_sum_negative_axes_keepdims_example)
    SKIP;
CASE(test_reduce_sum_negative_axes_keepdims_random)
    SKIP;
CASE(test_reduce_sum_square_default_axes_keepdims_example)
    // no filter
CASE(test_reduce_l2_default_axes_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_l2_default_axes_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_l2_do_not_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_l2_do_not_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_l2_keep_dims_example_expanded)
    SKIP;
CASE(test_reduce_l2_keep_dims_random_expanded)
    SKIP;
CASE(test_reduce_l2_negative_axes_keep_dims_example_expanded)
    SKIP;
CASE(test_reduce_l2_negative_axes_keep_dims_random_expanded)
    SKIP;
CASE(test_reduce_log_sum_exp_default_axes_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_log_sum_exp_default_axes_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_log_sum_exp_do_not_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_log_sum_exp_do_not_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_log_sum_exp_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_log_sum_exp_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_log_sum_exp_negative_axes_keepdims_example_expanded)
    SKIP;
CASE(test_reduce_log_sum_exp_negative_axes_keepdims_random_expanded)
    SKIP;
CASE(test_reduce_sum_empty_axes_input_noop)
    SKIP;
CASE(test_reduce_l1_empty_set)
    SKIP;
CASE(test_reduce_l1_empty_set_expanded)
    SKIP;
CASE(test_reduce_l2_empty_set)
    SKIP;
CASE(test_reduce_l2_empty_set_expanded)
    SKIP;
CASE(test_reduce_log_sum_empty_set)
    SKIP;
CASE(test_reduce_log_sum_empty_set_expanded)
    SKIP;
CASE(test_reduce_log_sum_exp_empty_set)
    SKIP;
CASE(test_reduce_max_empty_set)
    SKIP;
CASE(test_reduce_min_empty_set)
    SKIP;
CASE(test_reduce_prod_empty_set)
    SKIP;
CASE(test_reduce_sum_empty_set)
    SKIP;
CASE(test_reduce_sum_empty_set_non_reduced_axis_zero)
    SKIP;
CASE(test_reduce_sum_square_empty_set)
    SKIP;
CASE(test_reduce_sum_square_empty_set_expanded)
    SKIP;
CASE(test_reduce_log_sum_exp_empty_set_expanded)
    SKIP;
CASE(test_reduce_sum_square_default_axes_keepdims_random)
#if SKIP_SET_1
    if (target == DNN_TARGET_MYRIAD)
        default_l1 = 0.05f;  // Expected: (normL1) <= (l1), actual: 0.0183411 vs 0.004
#endif
CASE(test_reduce_sum_square_do_not_keepdims_example)
    // no filter
CASE(test_reduce_sum_square_do_not_keepdims_random)
#if SKIP_SET_1
    if (target == DNN_TARGET_MYRIAD)
    {
        default_l1 = 0.05f;  // Expected: (normL1) <= (l1), actual: 0.010789 vs 0.004
        default_lInf = 0.05f;  // Expected: (normInf) <= (lInf), actual: 0.0290298 vs 0.02
    }
#endif
#if INF_ENGINE_VER_MAJOR_EQ(2022010000)
    if (target == DNN_TARGET_OPENCL_FP16)
    {
        default_l1 = 0.01f;  // Expected: (normL1) <= (l1), actual: 0.00723048 vs 0.004
        default_lInf = 0.05f;  // Expected: (normInf) <= (lInf), actual: 0.0201416 vs 0.02
    }
#endif
CASE(test_reduce_sum_square_keepdims_example)
    // no filter
CASE(test_reduce_sum_square_keepdims_random)
#if SKIP_SET_1
    if (target == DNN_TARGET_MYRIAD)
    {
        default_l1 = 0.05f;  // Expected: (normL1) <= (l1), actual: 0.010789 vs 0.004
        default_lInf = 0.05f;  // Expected: (normInf) <= (lInf), actual: 0.0290298 vs 0.02
    }
#endif
#if INF_ENGINE_VER_MAJOR_EQ(2022010000)
    if (target == DNN_TARGET_OPENCL_FP16)
    {
        default_l1 = 0.05f;  // Expected: (normL1) <= (l1), actual: 0.010789 vs 0.004
        default_lInf = 0.05f;  // Expected: (normInf) <= (lInf), actual: 0.0290298 vs 0.02
    }
#endif
CASE(test_reduce_sum_square_negative_axes_keepdims_example)
    // no filter
CASE(test_reduce_sum_square_negative_axes_keepdims_random)
#if SKIP_SET_1
    if (target == DNN_TARGET_MYRIAD)
    {
        default_l1 = 0.05f;  // Expected: (normL1) <= (l1), actual: 0.010789 vs 0.004
        default_lInf = 0.05f;  // Expected: (normInf) <= (lInf), actual: 0.0290298 vs 0.02
    }
#endif
#if INF_ENGINE_VER_MAJOR_EQ(2022010000)
    if (target == DNN_TARGET_OPENCL_FP16)
    {
        default_l1 = 0.05f;  // Expected: (normL1) <= (l1), actual: 0.010789 vs 0.004
        default_lInf = 0.05f;  // Expected: (normInf) <= (lInf), actual: 0.0290298 vs 0.02
    }
#endif
CASE(test_reflect_pad)
    SKIP;
CASE(test_relu)
    // no filter
CASE(test_relu_expanded_ver18)
    SKIP;
CASE(test_reshape_allowzero_reordered)
    SKIP;
CASE(test_reshape_extended_dims)
    SKIP;
CASE(test_reshape_negative_dim)
    SKIP;
CASE(test_reshape_negative_extended_dims)
    SKIP;
CASE(test_reshape_one_dim)
    SKIP;
CASE(test_reshape_reduced_dims)
    SKIP;
CASE(test_reshape_reordered_all_dims)
    SKIP;
CASE(test_reshape_reordered_last_dims)
    SKIP;
CASE(test_reshape_zero_and_negative_dim)
    SKIP;
CASE(test_reshape_zero_dim)
    SKIP;
CASE(test_resize_downsample_scales_cubic)
    SKIP;
CASE(test_resize_downsample_scales_cubic_A_n0p5_exclude_outside)
    SKIP;
CASE(test_resize_downsample_scales_cubic_align_corners)
    SKIP;
CASE(test_resize_downsample_scales_cubic_antialias)
    SKIP;
CASE(test_resize_downsample_scales_linear)
    SKIP;
CASE(test_resize_downsample_scales_linear_align_corners)
    SKIP;
CASE(test_resize_downsample_scales_linear_antialias)
    SKIP;
CASE(test_resize_downsample_scales_nearest)
    SKIP;
CASE(test_resize_downsample_sizes_cubic)
    SKIP;
CASE(test_resize_downsample_sizes_cubic_antialias)
    SKIP;
CASE(test_resize_downsample_scales_linear_half_pixel_symmetric)
    SKIP;
CASE(test_resize_downsample_sizes_linear_pytorch_half_pixel)
    SKIP;
CASE(test_resize_downsample_sizes_nearest)
    SKIP;
CASE(test_resize_downsample_sizes_nearest_tf_half_pixel_for_nn)
    SKIP;
CASE(test_resize_tf_crop_and_resize)
    SKIP;
CASE(test_resize_tf_crop_and_resize_axes_2_3)
    SKIP;
CASE(test_resize_tf_crop_and_resize_axes_3_2)
    SKIP;
CASE(test_resize_tf_crop_and_resize_extrapolation_value)
    SKIP;
CASE(test_resize_upsample_scales_cubic)
    SKIP;
CASE(test_resize_upsample_scales_cubic_A_n0p5_exclude_outside)
    SKIP;
CASE(test_resize_upsample_scales_cubic_align_corners)
    SKIP;
CASE(test_resize_upsample_scales_cubic_asymmetric)
    SKIP;
CASE(test_resize_upsample_scales_linear_half_pixel_symmetric)
    SKIP;
CASE(test_resize_upsample_scales_nearest_axes_3_2)
    SKIP;
CASE(test_resize_upsample_sizes_nearest_axes_3_2)
    SKIP;
CASE(test_resize_upsample_sizes_nearest_not_larger)
    SKIP;
CASE(test_resize_upsample_sizes_nearest_not_smaller)
    SKIP;
CASE(test_resize_upsample_scales_linear)
    SKIP;
CASE(test_resize_downsample_sizes_linear_antialias)
    SKIP;
CASE(test_resize_downsample_sizes_nearest_not_larger)
    SKIP;
CASE(test_resize_downsample_sizes_nearest_not_smaller)
    SKIP;
CASE(test_resize_upsample_scales_linear_align_corners)
    SKIP;
CASE(test_resize_upsample_scales_nearest)
    SKIP;
CASE(test_resize_upsample_scales_nearest_axes_2_3)
    SKIP;
CASE(test_resize_upsample_sizes_cubic)
    SKIP;
CASE(test_resize_upsample_sizes_nearest)
    SKIP;
CASE(test_resize_upsample_sizes_nearest_axes_2_3)
    SKIP;
CASE(test_resize_upsample_sizes_nearest_ceil_half_pixel)
    SKIP;
CASE(test_resize_upsample_sizes_nearest_floor_align_corners)
    SKIP;
CASE(test_resize_upsample_sizes_nearest_round_prefer_ceil_asymmetric)
    SKIP;
CASE(test_reversesequence_batch)
    SKIP;
CASE(test_reversesequence_time)
    SKIP;
CASE(test_rnn_seq_length)
    SKIP;
CASE(test_roialign_aligned_false)
    SKIP;
CASE(test_roialign_aligned_true)
    SKIP;
CASE(test_roialign_mode_max)
    SKIP;
CASE(test_round)
    // no filter
CASE(test_rms_normalization_2d_axis0_expanded)
    SKIP;
CASE(test_rms_normalization_2d_axis1_expanded)
    SKIP;
CASE(test_rms_normalization_2d_axis_negative_1_expanded)
    SKIP;
CASE(test_rms_normalization_2d_axis_negative_2_expanded)
    SKIP;
CASE(test_rms_normalization_3d_axis0_epsilon_expanded)
    SKIP;
CASE(test_rms_normalization_3d_axis1_epsilon_expanded)
    SKIP;
CASE(test_rms_normalization_3d_axis2_epsilon_expanded)
    SKIP;
CASE(test_rms_normalization_3d_axis_negative_1_epsilon_expanded)
    SKIP;
CASE(test_rms_normalization_3d_axis_negative_2_epsilon_expanded)
    SKIP;
CASE(test_rms_normalization_3d_axis_negative_3_epsilon_expanded)
    SKIP;
CASE(test_rms_normalization_4d_axis0_expanded)
    SKIP;
CASE(test_rms_normalization_4d_axis1_expanded)
    SKIP;
CASE(test_rms_normalization_4d_axis2_expanded)
    SKIP;
CASE(test_rms_normalization_4d_axis3_expanded)
    SKIP;
CASE(test_rms_normalization_4d_axis_negative_1_expanded)
    SKIP;
CASE(test_rms_normalization_4d_axis_negative_2_expanded)
    SKIP;
CASE(test_rms_normalization_4d_axis_negative_3_expanded)
    SKIP;
CASE(test_rms_normalization_4d_axis_negative_4_expanded)
    SKIP;
CASE(test_rms_normalization_default_axis_expanded)
    SKIP;
CASE(test_scan9_multi_state)
    SKIP;
CASE(test_scan9_scalar)
    SKIP;
CASE(test_scan9_sum)
    SKIP;
CASE(test_scan_sum)
    // no filter
CASE(test_scatter_elements_with_axis)
    // no filter
CASE(test_scatter_elements_with_duplicate_indices)
    // no filter
CASE(test_scatter_elements_with_negative_indices)
    // no filter
CASE(test_scatter_elements_with_reduction_max)
    // no filter
CASE(test_scatter_elements_with_reduction_min)
    // no filter
CASE(test_scatter_elements_without_axis)
    // no filter
CASE(test_scatter_with_axis)
    // no filter
CASE(test_scatter_without_axis)
    // no filter
CASE(test_scatternd)
    // no filter
CASE(test_scatternd_add)
    // no filter
CASE(test_scatternd_max)
    // no filter
CASE(test_scatternd_min)
    // no filter
CASE(test_scatternd_multiply)
    // no filter
CASE(test_sce_NCd1_mean_weight_negative_ii)
    SKIP;
CASE(test_sce_NCd1_mean_weight_negative_ii_expanded)
    SKIP;
CASE(test_sce_NCd1_mean_weight_negative_ii_log_prob)
    SKIP;
CASE(test_sce_NCd1_mean_weight_negative_ii_log_prob_expanded)
    SKIP;
CASE(test_sce_NCd1d2d3_none_no_weight_negative_ii)
    SKIP;
CASE(test_sce_NCd1d2d3_none_no_weight_negative_ii_expanded)
    SKIP;
CASE(test_sce_NCd1d2d3_none_no_weight_negative_ii_log_prob)
    SKIP;
CASE(test_sce_NCd1d2d3_none_no_weight_negative_ii_log_prob_expanded)
    SKIP;
CASE(test_sce_NCd1d2d3_sum_weight_high_ii)
    SKIP;
CASE(test_sce_NCd1d2d3_sum_weight_high_ii_expanded)
    SKIP;
CASE(test_sce_NCd1d2d3_sum_weight_high_ii_log_prob)
    SKIP;
CASE(test_sce_NCd1d2d3_sum_weight_high_ii_log_prob_expanded)
    SKIP;
CASE(test_sce_NCd1d2d3d4d5_mean_weight)
    SKIP;
CASE(test_sce_NCd1d2d3d4d5_mean_weight_expanded)
    SKIP;
CASE(test_sce_NCd1d2d3d4d5_mean_weight_log_prob)
    SKIP;
CASE(test_sce_NCd1d2d3d4d5_mean_weight_log_prob_expanded)
    SKIP;
CASE(test_sce_NCd1d2d3d4d5_none_no_weight)
    SKIP;
CASE(test_sce_NCd1d2d3d4d5_none_no_weight_expanded)
    SKIP;
CASE(test_sce_NCd1d2d3d4d5_none_no_weight_log_prob)
    SKIP;
CASE(test_sce_NCd1d2d3d4d5_none_no_weight_log_prob_expanded)
    SKIP;
CASE(test_sce_mean)
    SKIP;
CASE(test_sce_mean_3d)
    SKIP;
CASE(test_sce_mean_3d_expanded)
    SKIP;
CASE(test_sce_mean_3d_log_prob)
    SKIP;
CASE(test_sce_mean_3d_log_prob_expanded)
    SKIP;
CASE(test_sce_mean_expanded)
    SKIP;
CASE(test_sce_mean_log_prob)
    SKIP;
CASE(test_sce_mean_log_prob_expanded)
    SKIP;
CASE(test_sce_mean_no_weight_ii)
    SKIP;
CASE(test_sce_mean_no_weight_ii_3d)
    SKIP;
CASE(test_sce_mean_no_weight_ii_3d_expanded)
    SKIP;
CASE(test_sce_mean_no_weight_ii_3d_log_prob)
    SKIP;
CASE(test_sce_mean_no_weight_ii_3d_log_prob_expanded)
    SKIP;
CASE(test_sce_mean_no_weight_ii_4d)
    SKIP;
CASE(test_sce_mean_no_weight_ii_4d_expanded)
    SKIP;
CASE(test_sce_mean_no_weight_ii_4d_log_prob)
    SKIP;
CASE(test_sce_mean_no_weight_ii_4d_log_prob_expanded)
    SKIP;
CASE(test_sce_mean_no_weight_ii_expanded)
    SKIP;
CASE(test_sce_mean_no_weight_ii_log_prob)
    SKIP;
CASE(test_sce_mean_no_weight_ii_log_prob_expanded)
    SKIP;
CASE(test_sce_mean_weight)
    SKIP;
CASE(test_sce_mean_weight_expanded)
    SKIP;
CASE(test_sce_mean_weight_ii)
    SKIP;
CASE(test_sce_mean_weight_ii_3d)
    SKIP;
CASE(test_sce_mean_weight_ii_3d_expanded)
    SKIP;
CASE(test_sce_mean_weight_ii_3d_log_prob)
    SKIP;
CASE(test_sce_mean_weight_ii_3d_log_prob_expanded)
    SKIP;
CASE(test_sce_mean_weight_ii_4d)
    SKIP;
CASE(test_sce_mean_weight_ii_4d_expanded)
    SKIP;
CASE(test_sce_mean_weight_ii_4d_log_prob)
    SKIP;
CASE(test_sce_mean_weight_ii_4d_log_prob_expanded)
    SKIP;
CASE(test_sce_mean_weight_ii_expanded)
    SKIP;
CASE(test_sce_mean_weight_ii_log_prob)
    SKIP;
CASE(test_sce_mean_weight_ii_log_prob_expanded)
    SKIP;
CASE(test_sce_mean_weight_log_prob)
    SKIP;
CASE(test_sce_mean_weight_log_prob_expanded)
    SKIP;
CASE(test_sce_none)
    SKIP;
CASE(test_sce_none_expanded)
    SKIP;
CASE(test_sce_none_log_prob)
    SKIP;
CASE(test_sce_none_log_prob_expanded)
    SKIP;
CASE(test_sce_none_weights)
    SKIP;
CASE(test_sce_none_weights_expanded)
    SKIP;
CASE(test_sce_none_weights_log_prob)
    SKIP;
CASE(test_sce_none_weights_log_prob_expanded)
    SKIP;
CASE(test_sce_sum)
    SKIP;
CASE(test_sce_sum_expanded)
    SKIP;
CASE(test_sce_sum_log_prob)
    SKIP;
CASE(test_sce_sum_log_prob_expanded)
    SKIP;
CASE(test_selu)
    // no filter
CASE(test_selu_default)
    // no filter
CASE(test_selu_default_expanded_ver18)
    SKIP;
CASE(test_selu_example)
    // no filter
CASE(test_selu_example_expanded_ver18)
    SKIP;
CASE(test_selu_expanded_ver18)
    SKIP;
CASE(test_sequence_insert_at_back)
    // no filter
CASE(test_sequence_insert_at_front)
    // no filter
CASE(test_shape)
    SKIP;
CASE(test_shape_clip_end)
    SKIP;
CASE(test_shape_clip_start)
    SKIP;
CASE(test_shape_end_1)
    SKIP;
CASE(test_shape_end_negative_1)
    SKIP;
CASE(test_shape_example)
    SKIP;
CASE(test_shape_start_1)
    SKIP;
CASE(test_shape_start_1_end_2)
    SKIP;
CASE(test_shape_start_1_end_negative_1)
    SKIP;
CASE(test_shape_start_greater_than_end)
    SKIP;
CASE(test_shape_start_negative_1)
    SKIP;
CASE(test_shrink_hard)
    // no filter
CASE(test_shrink_soft)
    // no filter
CASE(test_shrink_hard_expanded_ver18)
    SKIP;
CASE(test_shrink_soft_expanded_ver18)
    SKIP;
CASE(test_sigmoid)
    // no filter
CASE(test_sigmoid_example)
    // no filter
CASE(test_sign)
    // no filter
CASE(test_simple_rnn_batchwise)
    SKIP;
CASE(test_simple_rnn_defaults)
    SKIP;
CASE(test_simple_rnn_with_initial_bias)
    SKIP;
CASE(test_sin)
    // no filter
CASE(test_sin_example)
    // no filter
CASE(test_sinh)
    // no filter
CASE(test_sinh_example)
    // no filter
CASE(test_size)
    SKIP;
CASE(test_size_example)
    SKIP;
CASE(test_slice)
    SKIP;
CASE(test_slice_default_axes)
    SKIP;
CASE(test_slice_default_steps)
    SKIP;
CASE(test_slice_end_out_of_bounds)
    SKIP;
CASE(test_slice_neg)
    SKIP;
CASE(test_slice_neg_steps)
    SKIP;
CASE(test_slice_negative_axes)
    SKIP;
CASE(test_slice_start_out_of_bounds)
    SKIP;
CASE(test_softmax_axis_0)
#if SKIP_SET_1
    SKIP_OPENCL;
    SKIP_OPENCL_FP16;
#endif
CASE(test_softmax_axis_0_expanded)
#if SKIP_SET_1
    SKIP_OPENCL;
    SKIP_OPENCL_FP16;
#endif
CASE(test_softmax_axis_0_expanded_ver18)
    SKIP;
CASE(test_softmax_axis_1)
    // no filter
CASE(test_softmax_axis_1_expanded)
    // no filter
CASE(test_softmax_axis_1_expanded_ver18)
    SKIP;
CASE(test_softmax_axis_2)
    // no filter
CASE(test_softmax_axis_2_expanded)
    // no filter
CASE(test_softmax_axis_2_expanded_ver18)
    SKIP;
CASE(test_softmax_default_axis)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_softmax_default_axis_expanded)
    // no filter
CASE(test_softmax_default_axis_expanded_ver18)
    SKIP;
CASE(test_softmax_example)
    // no filter
CASE(test_softmax_example_expanded)
    // no filter
CASE(test_softmax_example_expanded_ver18)
    SKIP;
CASE(test_softmax_large_number)
#if SKIP_SET_1
    SKIP_OPENCL_FP16;
    SKIP_MYRIAD;
#endif
CASE(test_softmax_large_number_expanded)
#if SKIP_SET_1
    SKIP_OPENCL_FP16;
    SKIP_MYRIAD;
#endif
CASE(test_softmax_large_number_expanded_ver18)
    SKIP;
CASE(test_softmax_negative_axis)
    // no filter
CASE(test_softmax_negative_axis_expanded)
    // no filter
CASE(test_softmax_negative_axis_expanded_ver18)
    SKIP;
CASE(test_softplus)
    // no filter
CASE(test_softplus_example)
    // no filter
CASE(test_softplus_example_expanded_ver18)
    SKIP;
CASE(test_softplus_expanded_ver18)
    SKIP;
CASE(test_softsign)
    // no filter
CASE(test_softsign_example)
    // no filter
CASE(test_softsign_example_expanded_ver18)
    SKIP;
CASE(test_softsign_expanded_ver18)
    SKIP;
CASE(test_spacetodepth)
    // no filter
CASE(test_spacetodepth_example)
    // no filter
CASE(test_split_1d_uneven_split_opset18)
    SKIP;
CASE(test_split_2d_uneven_split_opset18)
    SKIP;
CASE(test_split_equal_parts_1d_opset13)
    SKIP;
CASE(test_split_equal_parts_1d_opset18)
    SKIP;
CASE(test_split_equal_parts_default_axis_opset13)
    SKIP;
CASE(test_split_equal_parts_default_axis_opset18)
    SKIP;
CASE(test_split_zero_size_splits)
    SKIP;
CASE(test_split_zero_size_splits_opset13)
    SKIP;
CASE(test_split_zero_size_splits_opset18)
    SKIP;
CASE(test_split_equal_parts_1d)
    SKIP;
CASE(test_split_equal_parts_2d)
    SKIP;
CASE(test_split_equal_parts_2d_opset13)
    SKIP;
CASE(test_split_equal_parts_default_axis)
    SKIP;
CASE(test_split_variable_parts_1d)
    SKIP;
CASE(test_split_variable_parts_1d_opset13)
    SKIP;
CASE(test_split_variable_parts_1d_opset18)
    SKIP;
CASE(test_split_variable_parts_2d)
    SKIP;
CASE(test_split_variable_parts_2d_opset13)
    SKIP;
CASE(test_split_variable_parts_2d_opset18)
    SKIP;
CASE(test_split_variable_parts_default_axis)
    SKIP;
CASE(test_split_variable_parts_default_axis_opset13)
    SKIP;
CASE(test_split_variable_parts_default_axis_opset18)
    SKIP;
CASE(test_split_zero_size_splits)
    // no filter
CASE(test_sqrt)
    // no filter
CASE(test_sqrt_example)
    // no filter
CASE(test_squeeze)
    SKIP;
CASE(test_squeeze_negative_axes)
    SKIP;
CASE(test_strnormalizer_export_monday_casesensintive_lower)
    // no filter
CASE(test_strnormalizer_export_monday_casesensintive_nochangecase)
    // no filter
CASE(test_strnormalizer_export_monday_casesensintive_upper)
    // no filter
CASE(test_strnormalizer_export_monday_empty_output)
    // no filter
CASE(test_strnormalizer_export_monday_insensintive_upper_twodim)
    // no filter
CASE(test_strnormalizer_nostopwords_nochangecase)
    // no filter
CASE(test_sub)
    // no filter
CASE(test_sub_int16)
    SKIP;
CASE(test_sub_int8)
    SKIP;
CASE(test_sub_uint16)
    SKIP;
CASE(test_sub_uint32)
    SKIP;
CASE(test_sub_uint64)
    SKIP;
CASE(test_sub_bcast)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_sub_example)
    // no filter
CASE(test_sub_uint8)
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_sum_example)
    // no filter
CASE(test_sum_one_input)
    // no filter
CASE(test_sum_two_inputs)
    // no filter
CASE(test_swish)
    SKIP;
CASE(test_swish_expanded)
    SKIP;
CASE(test_tan)
    // no filter
CASE(test_tan_example)
    // no filter
CASE(test_tanh)
    // no filter
CASE(test_tanh_example)
    // no filter
CASE(test_tfidfvectorizer_tf_batch_onlybigrams_skip0)
    // no filter
CASE(test_tfidfvectorizer_tf_batch_onlybigrams_skip5)
    // no filter
CASE(test_tfidfvectorizer_tf_batch_uniandbigrams_skip5)
    // no filter
CASE(test_tfidfvectorizer_tf_only_bigrams_skip0)
    // no filter
CASE(test_tfidfvectorizer_tf_onlybigrams_levelempty)
    // no filter
CASE(test_tfidfvectorizer_tf_onlybigrams_skip5)
    // no filter
CASE(test_tfidfvectorizer_tf_uniandbigrams_skip5)
    // no filter
CASE(test_thresholdedrelu)
    // no filter
CASE(test_thresholdedrelu_default)
    // no filter
CASE(test_thresholdedrelu_example)
    // no filter
CASE(test_thresholdedrelu_default_expanded_ver18)
    SKIP;
CASE(test_thresholdedrelu_example_expanded_ver18)
    SKIP;
CASE(test_thresholdedrelu_expanded_ver18)
    SKIP;
CASE(test_tile)
    SKIP;
CASE(test_tile_precomputed)
    SKIP;
CASE(test_top_k)
    SKIP;
CASE(test_top_k_negative_axis)
    SKIP;
CASE(test_top_k_same_values)
    SKIP;
CASE(test_top_k_same_values_2d)
    SKIP;
CASE(test_top_k_same_values_largest)
    SKIP;
CASE(test_top_k_smallest)
    SKIP;
CASE(test_top_k_uint64)
    SKIP;
CASE(test_training_dropout)
    // no filter
CASE(test_training_dropout_default)
    // no filter
CASE(test_training_dropout_default_mask)
    // no filter
CASE(test_training_dropout_mask)
    // no filter
CASE(test_training_dropout_zero_ratio)
    SKIP;
CASE(test_training_dropout_zero_ratio_mask)
    SKIP;
CASE(test_transpose_all_permutations_0)
    // no filter
CASE(test_transpose_all_permutations_1)
    // no filter
CASE(test_transpose_all_permutations_2)
    // no filter
CASE(test_transpose_all_permutations_3)
    // no filter
CASE(test_transpose_all_permutations_4)
    // no filter
CASE(test_transpose_all_permutations_5)
    // no filter
CASE(test_transpose_default)
    // no filter
CASE(test_tril)
    SKIP;
CASE(test_tril_neg)
    SKIP;
CASE(test_tril_one_row_neg)
    SKIP;
CASE(test_tril_out_neg)
    SKIP;
CASE(test_tril_out_pos)
    SKIP;
CASE(test_tril_pos)
    SKIP;
CASE(test_tril_square)
    SKIP;
CASE(test_tril_square_neg)
    SKIP;
CASE(test_tril_zero)
    SKIP;
CASE(test_triu)
    SKIP;
CASE(test_triu_neg)
    SKIP;
CASE(test_triu_one_row)
    SKIP;
CASE(test_triu_out_neg_out)
    SKIP;
CASE(test_triu_out_pos)
    SKIP;
CASE(test_triu_pos)
    SKIP;
CASE(test_triu_square)
    SKIP;
CASE(test_triu_square_neg)
    SKIP;
CASE(test_triu_zero)
    SKIP;
CASE(test_unique_length_1)
    SKIP;
CASE(test_unique_not_sorted_without_axis)
    SKIP;
CASE(test_unique_sorted_with_axis)
    SKIP;
CASE(test_unique_sorted_with_axis_3d)
    SKIP;
CASE(test_unique_sorted_with_negative_axis)
    SKIP;
CASE(test_unique_sorted_without_axis)
    SKIP;
CASE(test_unsqueeze_axis_0)
    SKIP;
CASE(test_unsqueeze_axis_1)
    SKIP;
CASE(test_unsqueeze_axis_2)
    SKIP;
CASE(test_unsqueeze_axis_3)
    SKIP;
CASE(test_unsqueeze_negative_axes)
    SKIP;
CASE(test_unsqueeze_three_axes)
    SKIP;
CASE(test_unsqueeze_two_axes)
    SKIP;
CASE(test_unsqueeze_unsorted_axes)
    SKIP;
CASE(test_upsample_nearest)
CASE(test_rotary_embedding)
    SKIP;
CASE(test_rotary_embedding_3d_input)
    SKIP;
CASE(test_rotary_embedding_3d_input_expanded)
    SKIP;
CASE(test_rotary_embedding_expanded)
    SKIP;
CASE(test_rotary_embedding_interleaved)
    SKIP;
CASE(test_rotary_embedding_interleaved_expanded)
    SKIP;
CASE(test_rotary_embedding_no_position_ids)
    SKIP;
CASE(test_rotary_embedding_no_position_ids_expanded)
    SKIP;
CASE(test_rotary_embedding_no_position_ids_interleaved)
    SKIP;
CASE(test_rotary_embedding_no_position_ids_interleaved_expanded)
    SKIP;
CASE(test_rotary_embedding_no_position_ids_rotary_dim)
    SKIP;
CASE(test_rotary_embedding_no_position_ids_rotary_dim_expanded)
    SKIP;
CASE(test_rotary_embedding_with_interleaved_rotary_dim)
    SKIP;
CASE(test_rotary_embedding_with_interleaved_rotary_dim_expanded)
    SKIP;
CASE(test_rotary_embedding_with_rotary_dim)
    SKIP;
CASE(test_rotary_embedding_with_rotary_dim_expanded)
    SKIP;
CASE(test_rms_normalization_2d_axis0)
    SKIP;
CASE(test_rms_normalization_2d_axis1)
    SKIP;
CASE(test_rms_normalization_2d_axis_negative_1)
    SKIP;
CASE(test_rms_normalization_2d_axis_negative_2)
    SKIP;
CASE(test_rms_normalization_3d_axis0_epsilon)
    SKIP;
CASE(test_rms_normalization_3d_axis1_epsilon)
    SKIP;
CASE(test_rms_normalization_3d_axis2_epsilon)
    SKIP;
CASE(test_rms_normalization_3d_axis_negative_1_epsilon)
    SKIP;
CASE(test_rms_normalization_3d_axis_negative_2_epsilon)
    SKIP;
CASE(test_rms_normalization_3d_axis_negative_3_epsilon)
    SKIP;
CASE(test_rms_normalization_4d_axis0)
    SKIP;
CASE(test_rms_normalization_4d_axis1)
    SKIP;
CASE(test_rms_normalization_4d_axis2)
    SKIP;
CASE(test_rms_normalization_4d_axis3)
    SKIP;
CASE(test_rms_normalization_4d_axis_negative_1)
    SKIP;
CASE(test_rms_normalization_4d_axis_negative_2)
    SKIP;
CASE(test_rms_normalization_4d_axis_negative_3)
    SKIP;
CASE(test_rms_normalization_4d_axis_negative_4)
    SKIP;
CASE(test_rms_normalization_default_axis)
    SKIP;
#if SKIP_SET_1
    SKIP;
#endif
CASE(test_where_example)
    // no filter
CASE(test_where_long_example)
    // no filter
CASE(test_wrap_pad)
    SKIP;
CASE(test_xor2d)
    // no filter
CASE(test_xor3d)
    // no filter
CASE(test_xor4d)
    // no filter
CASE(test_xor_bcast3v1d)
    // no filter
CASE(test_xor_bcast3v2d)
    // no filter
CASE(test_xor_bcast4v2d)
    // no filter
CASE(test_xor_bcast4v3d)
    // no filter
CASE(test_xor_bcast4v4d)
    // no filter
CASE(test_attention_3d)
    SKIP;
CASE(test_attention_3d_attn_mask)
    SKIP;
CASE(test_attention_3d_causal)
    SKIP;
CASE(test_attention_3d_diff_heads_sizes)
    SKIP;
CASE(test_attention_3d_diff_heads_sizes_attn_mask)
    SKIP;
CASE(test_attention_3d_diff_heads_sizes_causal)
    SKIP;
CASE(test_attention_3d_diff_heads_sizes_softcap)
    SKIP;
CASE(test_attention_3d_diff_heads_sizes_scaled)
    SKIP;
CASE(test_attention_3d_gqa)
    SKIP;
CASE(test_attention_3d_gqa_attn_mask)
    SKIP;
CASE(test_attention_3d_gqa_causal)
    SKIP;
CASE(test_attention_3d_gqa_scaled)
    SKIP;
CASE(test_attention_3d_gqa_softcap)
    SKIP;
CASE(test_attention_3d_scaled)
    SKIP;
CASE(test_attention_3d_softcap)
    SKIP;
CASE(test_attention_3d_transpose_verification)
    SKIP;
CASE(test_attention_4d)
    SKIP;
CASE(test_attention_4d_attn_mask)
    SKIP;
CASE(test_attention_4d_attn_mask_3d)
    SKIP;
CASE(test_attention_4d_attn_mask_3d_causal)
    SKIP;
CASE(test_attention_4d_attn_mask_4d)
    SKIP;
CASE(test_attention_4d_attn_mask_4d_causal)
    SKIP;
CASE(test_attention_4d_attn_mask_bool)
    SKIP;
CASE(test_attention_4d_attn_mask_bool_4d)
    SKIP;
CASE(test_attention_4d_causal)
    SKIP;
CASE(test_attention_4d_diff_heads_sizes)
    SKIP;
CASE(test_attention_4d_diff_heads_sizes_attn_mask)
    SKIP;
CASE(test_attention_4d_diff_heads_sizes_causal)
    SKIP;
CASE(test_attention_4d_diff_heads_sizes_scaled)
    SKIP;
CASE(test_attention_4d_diff_heads_sizes_softcap)
    SKIP;
CASE(test_attention_4d_gqa)
    SKIP;
CASE(test_attention_4d_gqa_attn_mask)
    SKIP;
CASE(test_attention_4d_gqa_causal)
    SKIP;
CASE(test_attention_4d_gqa_scaled)
    SKIP;
CASE(test_attention_4d_gqa_softcap)
    SKIP;
CASE(test_attention_4d_scaled)
    SKIP;
CASE(test_attention_4d_softcap)
    SKIP;
CASE(test_attention_4d_attn_mask_bool)
    SKIP;
CASE(test_attention_4d_attn_mask_bool_4d)
    SKIP;
CASE(test_attention_3d_expanded)
    SKIP;
CASE(test_attention_3d_attn_mask_expanded)
    SKIP;
CASE(test_attention_3d_diff_heads_sizes_attn_mask_expanded)
    SKIP;
CASE(test_attention_3d_scaled_expanded)
    SKIP;
CASE(test_attention_3d_gqa_attn_mask_expanded)
    SKIP;
CASE(test_attention_3d_diff_heads_sizes_expanded)
    SKIP;
CASE(test_attention_3d_transpose_verification_expanded)
    SKIP;
CASE(test_attention_3d_softcap_expanded)
    SKIP;
CASE(test_attention_3d_gqa_scaled_expanded)
    SKIP;
CASE(test_attention_3d_with_past_and_present_qk_matmul_softmax_expanded)
    SKIP;
CASE(test_attention_3d_with_past_and_present_qk_matmul_bias_expanded)
    SKIP;
CASE(test_attention_3d_with_past_and_present_qk_matmul_expanded)
    SKIP;
CASE(test_attention_3d_with_past_and_present_expanded)
    SKIP;
CASE(test_attention_3d_gqa_with_past_and_present_expanded)
    SKIP;
CASE(test_attention_3d_causal_expanded)
    SKIP;
CASE(test_attention_3d_diff_heads_sizes_causal_expanded)
    SKIP;
CASE(test_attention_3d_diff_heads_sizes_scaled_expanded)
    SKIP;
CASE(test_attention_3d_diff_heads_sizes_softcap_expanded)
    SKIP;
CASE(test_attention_3d_diff_heads_with_past_and_present)
    SKIP;
CASE(test_attention_3d_diff_heads_with_past_and_present_expanded)
    SKIP;
CASE(test_attention_3d_gqa_causal_expanded)
    SKIP;
CASE(test_attention_3d_gqa_expanded)
    SKIP;
CASE(test_attention_3d_gqa_softcap_expanded)
    SKIP;
CASE(test_attention_4d_attn_mask_3d_causal_expanded)
    SKIP;
CASE(test_attention_4d_attn_mask_3d_expanded)
    SKIP;
CASE(test_attention_4d_causal_expanded)
    SKIP;
CASE(test_attention_4d_diff_heads_sizes_attn_mask_expanded)
    SKIP;
CASE(test_attention_4d_diff_heads_mask4d_padded_kv_expanded)
    SKIP;
CASE(test_attention_4d_attn_mask_4d_causal_expanded)
    SKIP;
CASE(test_attention_4d_attn_mask_4d_expanded)
    SKIP;
CASE(test_attention_4d_attn_mask_bool_4d_expanded)
    SKIP;
CASE(test_attention_4d_attn_mask_bool_expanded)
    SKIP;
CASE(test_attention_4d_attn_mask_expanded)
    SKIP;
CASE(test_attention_4d_diff_heads_sizes_causal_expanded)
    SKIP;
CASE(test_attention_4d_diff_heads_sizes_expanded)
    SKIP;
CASE(test_attention_4d_diff_heads_sizes_scaled_expanded)
    SKIP;
CASE(test_attention_4d_diff_heads_sizes_softcap_expanded)
    SKIP;
CASE(test_attention_4d_expanded)
    SKIP;
CASE(test_attention_3d_gqa_with_past_and_present)
    SKIP;
CASE(test_attention_3d_with_past_and_present)
    SKIP;
CASE(test_attention_3d_with_past_and_present_qk_matmul)
    SKIP;
CASE(test_attention_3d_with_past_and_present_qk_matmul_bias)
    SKIP;
CASE(test_attention_3d_with_past_and_present_qk_matmul_softcap)
    SKIP;
CASE(test_attention_3d_with_past_and_present_qk_matmul_softcap_expanded)
    SKIP;
CASE(test_attention_4d_diff_heads_with_past_and_present)
    SKIP;
CASE(test_attention_4d_diff_heads_with_past_and_present_expanded)
    SKIP;
CASE(test_attention_4d_diff_heads_with_past_and_present_mask3d)
    SKIP;
CASE(test_attention_4d_diff_heads_with_past_and_present_mask3d_expanded)
    SKIP;
CASE(test_attention_4d_diff_heads_with_past_and_present_mask4d)
    SKIP;
CASE(test_attention_4d_diff_heads_with_past_and_present_mask4d_expanded)
    SKIP;
CASE(test_attention_4d_fp16_expanded)
    SKIP;
CASE(test_attention_4d_gqa_attn_mask_expanded)
    SKIP;
CASE(test_attention_4d_gqa_causal_expanded)
    SKIP;
CASE(test_attention_4d_gqa_expanded)
    SKIP;
CASE(test_attention_4d_gqa_scaled_expanded)
    SKIP;
CASE(test_attention_4d_gqa_softcap_expanded)
    SKIP;
CASE(test_attention_3d_with_past_and_present_qk_matmul_softmax)
    SKIP;
CASE(test_attention_4d_fp16)
    SKIP;
CASE(test_attention_4d_gqa_with_past_and_present)
    SKIP;
CASE(test_attention_4d_gqa_with_past_and_present_expanded)
    SKIP;
CASE(test_attention_4d_gqa_with_past_and_present_fp16)
    SKIP;
CASE(test_attention_4d_gqa_with_past_and_present_fp16_expanded)
    SKIP;
CASE(test_attention_4d_scaled_expanded)
    SKIP;
CASE(test_attention_4d_softcap_expanded)
    SKIP;
CASE(test_attention_4d_with_past_and_present)
    SKIP;
CASE(test_attention_4d_with_past_and_present_expanded)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul_bias)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal_expanded)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_expanded)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul_bias_4d_mask)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul_bias_4d_mask_causal)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul_bias_4d_mask_causal_expanded)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul_bias_4d_mask_expanded)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul_bias_expanded)
    SKIP;
CASE(test_attention_4d_with_past_and_present_qk_matmul_expanded)
    SKIP;
CASE(test_attention_4d_with_qk_matmul)
    SKIP;
CASE(test_attention_4d_with_qk_matmul_bias)
    SKIP;
CASE(test_attention_4d_with_qk_matmul_bias_expanded)
    SKIP;
CASE(test_attention_4d_with_qk_matmul_expanded)
    SKIP;
CASE(test_attention_4d_with_qk_matmul_softmax)
    SKIP;
CASE(test_attention_4d_with_qk_matmul_softmax_expanded)
    SKIP;
CASE(test_attention_4d_with_qk_matmul_softcap)
    SKIP;
CASE(test_attention_4d_with_qk_matmul_softcap_expanded)
    SKIP;

// ONNX 1.22 additions: unsupported on OpenVINO
CASE(test_dft_rfft)
    SKIP;
CASE(test_nonmaxsuppression_iou_threshold_boundary)
    SKIP;
CASE(test_attention_4d_softcap_neginf_mask_expanded)
    SKIP;
CASE(test_attention_4d_softcap_neginf_mask_poison_expanded)
    SKIP;
CASE(test_attention_4d_softcap_neginf_mask)
    SKIP;
CASE(test_attention_4d_softcap_neginf_mask_poison)
    SKIP;
CASE(test_causal_conv_with_state_b1_c1_degenerate_expanded)
    SKIP;
CASE(test_causal_conv_with_state_basic_expanded)
    SKIP;
CASE(test_causal_conv_with_state_decode_step_expanded)
    SKIP;
CASE(test_causal_conv_with_state_fp16_expanded)
    SKIP;
CASE(test_causal_conv_with_state_kernel_size_one_expanded)
    SKIP;
CASE(test_causal_conv_with_state_short_input_no_past_state_expanded)
    SKIP;
CASE(test_causal_conv_with_state_silu_expanded)
    SKIP;
CASE(test_causal_conv_with_state_silu_with_past_state_expanded)
    SKIP;
CASE(test_causal_conv_with_state_swish_alias_expanded)
    SKIP;
CASE(test_causal_conv_with_state_with_bias_and_past_state_expanded)
    SKIP;
CASE(test_causal_conv_with_state_with_bias_expanded)
    SKIP;
CASE(test_causal_conv_with_state_with_past_state_expanded)
    SKIP;
CASE(test_causal_conv_with_state_b1_c1_degenerate)
    SKIP;
CASE(test_causal_conv_with_state_basic)
    SKIP;
CASE(test_causal_conv_with_state_decode_step)
    SKIP;
CASE(test_causal_conv_with_state_fp16)
    SKIP;
CASE(test_causal_conv_with_state_kernel_size_one)
    SKIP;
CASE(test_causal_conv_with_state_short_input_no_past_state)
    SKIP;
CASE(test_causal_conv_with_state_silu)
    SKIP;
CASE(test_causal_conv_with_state_silu_fp16)
    SKIP;
CASE(test_causal_conv_with_state_silu_with_past_state)
    SKIP;
CASE(test_causal_conv_with_state_swish_alias)
    SKIP;
CASE(test_causal_conv_with_state_with_bias)
    SKIP;
CASE(test_causal_conv_with_state_with_bias_and_past_state)
    SKIP;
CASE(test_causal_conv_with_state_with_past_state)
    SKIP;
CASE(test_cumprod_1d)
    SKIP;
CASE(test_cumprod_1d_exclusive)
    SKIP;
CASE(test_cumprod_1d_int32_exclusive)
    SKIP;
CASE(test_cumprod_1d_reverse)
    SKIP;
CASE(test_cumprod_1d_reverse_exclusive)
    SKIP;
CASE(test_cumprod_2d_axis_0)
    SKIP;
CASE(test_cumprod_2d_axis_1)
    SKIP;
CASE(test_cumprod_2d_int32)
    SKIP;
CASE(test_cumprod_2d_negative_axis)
    SKIP;
CASE(test_flexattention_scaled_expanded_ver26)
    SKIP;
// FlexAttention op not supported by OpenVINO
CASE(test_flexattention)
    SKIP;
CASE(test_flexattention_causal_mask)
    SKIP;
CASE(test_flexattention_diff_head_sizes)
    SKIP;
CASE(test_flexattention_double)
    SKIP;
CASE(test_flexattention_fp16)
    SKIP;
CASE(test_flexattention_gqa)
    SKIP;
CASE(test_flexattention_prob_mod)
    SKIP;
CASE(test_flexattention_relative_positional)
    SKIP;
CASE(test_flexattention_scaled)
    SKIP;
CASE(test_flexattention_score_mod)
    SKIP;
CASE(test_flexattention_soft_cap)
    SKIP;
// FlexAttention (expanded) not supported by OpenVINO
CASE(test_flexattention_causal_mask_expanded_ver26)
    SKIP;
CASE(test_flexattention_diff_head_sizes_expanded_ver26)
    SKIP;
CASE(test_flexattention_double_expanded_ver26)
    SKIP;
CASE(test_flexattention_expanded_ver26)
    SKIP;
CASE(test_flexattention_fp16_expanded_ver26)
    SKIP;
CASE(test_flexattention_gqa_expanded_ver26)
    SKIP;
CASE(test_flexattention_prob_mod_expanded_ver26)
    SKIP;
CASE(test_flexattention_relative_positional_expanded_ver26)
    SKIP;
CASE(test_flexattention_score_mod_expanded_ver26)
    SKIP;
CASE(test_flexattention_soft_cap_expanded_ver26)
    SKIP;
// LinearAttention op not supported by OpenVINO
CASE(test_linear_attention_decode_step)
    SKIP;
CASE(test_linear_attention_delta)
    SKIP;
CASE(test_linear_attention_explicit_scale)
    SKIP;
CASE(test_linear_attention_fp16)
    SKIP;
CASE(test_linear_attention_gated)
    SKIP;
CASE(test_linear_attention_gated_delta)
    SKIP;
CASE(test_linear_attention_gated_delta_beta_scalar)
    SKIP;
CASE(test_linear_attention_gated_delta_gqa)
    SKIP;
CASE(test_linear_attention_gated_delta_mqa)
    SKIP;
CASE(test_linear_attention_gated_per_head_decay)
    SKIP;
CASE(test_linear_attention_linear)
    SKIP;
CASE(test_linear_attention_linear_t1_no_past)
    SKIP;
CASE(test_linear_attention_no_past_explicit_zeros)
    SKIP;
CASE(test_linear_attention_prefill_with_past)
    SKIP;
// LinearAttention (expanded) decomposes to Scan, not supported by OpenVINO
CASE(test_linear_attention_decode_step_expanded)
    SKIP;
CASE(test_linear_attention_delta_expanded)
    SKIP;
CASE(test_linear_attention_explicit_scale_expanded)
    SKIP;
CASE(test_linear_attention_fp16_expanded)
    SKIP;
CASE(test_linear_attention_gated_delta_beta_scalar_expanded)
    SKIP;
CASE(test_linear_attention_gated_delta_expanded)
    SKIP;
CASE(test_linear_attention_gated_delta_gqa_expanded)
    SKIP;
CASE(test_linear_attention_gated_delta_mqa_expanded)
    SKIP;
CASE(test_linear_attention_gated_expanded)
    SKIP;
CASE(test_linear_attention_gated_per_head_decay_expanded)
    SKIP;
CASE(test_linear_attention_linear_expanded)
    SKIP;
CASE(test_linear_attention_linear_t1_no_past_expanded)
    SKIP;
CASE(test_linear_attention_no_past_explicit_zeros_expanded)
    SKIP;
CASE(test_linear_attention_prefill_with_past_expanded)
    SKIP;
CASE(test_range_bfloat16_type_positive_delta)
    SKIP;
CASE(test_range_float16_type_positive_delta)
    SKIP;
CASE(test_range_float16_type_positive_delta_expanded)
    SKIP;
CASE(test_dft_rfft_opset19)
    SKIP;
CASE(test_div_int32_trunc)
    SKIP;
CASE(test_matmul_bcast)
    SKIP;
CASE(test_scatter_elements_with_reduction_mul)
    SKIP;
CASE(test_bitcast_2d_float32_to_int32)
    SKIP;
CASE(test_bitcast_bool_to_uint8)
    SKIP;
CASE(test_bitcast_float32_to_int32)
    SKIP;
CASE(test_bitcast_float64_to_int64)
    SKIP;
CASE(test_bitcast_int32_to_float32)
    SKIP;
CASE(test_bitcast_int64_to_float64)
    SKIP;
CASE(test_bitcast_int8_to_uint8)
    SKIP;
CASE(test_bitcast_scalar_float32_to_int32)
    SKIP;
CASE(test_bitcast_uint16_to_int16)
    SKIP;
CASE(test_bitcast_uint32_to_int32)
    SKIP;
CASE(test_matmul_1d_1d)
    SKIP;
CASE(test_matmul_1d_3d)
    SKIP;
CASE(test_matmul_4d_1d)
    SKIP;
CASE(test_dft_irfft)
    SKIP;
CASE(test_dft_irfft_opset19)
    SKIP;
CASE(test_tensorscatter)
    SKIP;
CASE(test_tensorscatter_3d)
    SKIP;
CASE(test_tensorscatter_circular)
    SKIP;
END_SWITCH()
#undef EOF_LABEL
#undef BEGIN_SWITCH
#undef CASE
#undef END_SWITCH
if (!filterApplied)
{
    ADD_FAILURE() << "OpenVINO backend: unknown test='" << name << "'. Update filter configuration";
}

#undef SKIP_TAGS
#undef SKIP_
#undef SKIP
#undef SKIP_CPU
#undef SKIP_NON_CPU
#undef SKIP_OPENCL
#undef SKIP_OPENCL_FP16
#undef SKIP_MYRIAD

#endif

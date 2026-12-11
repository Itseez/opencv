/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                        Intel License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of Intel Corporation may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "opencv2/ts/ocl_test.hpp"
#include "opencv2/ts/ts_gtest.h"
#include "test_precomp.hpp"

#include <chrono>
#include <future>
#include <thread>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace opencv_test { namespace {

class CV_ImgWarpBaseTest : public cvtest::ArrayTest
{
public:
    CV_ImgWarpBaseTest( bool warp_matrix );

protected:
    int read_params( const cv::FileStorage& fs );
    int prepare_test_case( int test_case_idx );
    void get_test_array_types_and_sizes( int test_case_idx, vector<vector<Size> >& sizes, vector<vector<int> >& types );
    void get_minmax_bounds( int i, int j, int type, Scalar& low, Scalar& high );
    void fill_array( int test_case_idx, int i, int j, Mat& arr );

    int interpolation;
    int max_interpolation;
    double spatial_scale_zoom, spatial_scale_decimate;
};


CV_ImgWarpBaseTest::CV_ImgWarpBaseTest( bool warp_matrix )
{
    test_array[INPUT].push_back(NULL);
    if( warp_matrix )
        test_array[INPUT].push_back(NULL);
    test_array[INPUT_OUTPUT].push_back(NULL);
    test_array[REF_INPUT_OUTPUT].push_back(NULL);
    max_interpolation = 5;
    interpolation = 0;
    element_wise_relative_error = false;
    spatial_scale_zoom = 0.01;
    spatial_scale_decimate = 0.005;
}


int CV_ImgWarpBaseTest::read_params( const cv::FileStorage& fs )
{
    int code = cvtest::ArrayTest::read_params( fs );
    return code;
}


void CV_ImgWarpBaseTest::get_minmax_bounds( int i, int j, int type, Scalar& low, Scalar& high )
{
    cvtest::ArrayTest::get_minmax_bounds( i, j, type, low, high );
    if( CV_MAT_DEPTH(type) == CV_32F )
    {
        low = Scalar::all(-10.);
        high = Scalar::all(10);
    }
}


void CV_ImgWarpBaseTest::get_test_array_types_and_sizes( int test_case_idx,
                                                vector<vector<Size> >& sizes, vector<vector<int> >& types )
{
    RNG& rng = ts->get_rng();
    int depth = cvtest::randInt(rng) % 3;
    int cn = cvtest::randInt(rng) % 3 + 1;
    cvtest::ArrayTest::get_test_array_types_and_sizes( test_case_idx, sizes, types );
    depth = depth == 0 ? CV_8U : depth == 1 ? CV_16U : CV_32F;

    types[INPUT][0] = types[INPUT_OUTPUT][0] = types[REF_INPUT_OUTPUT][0] = CV_MAKETYPE(depth, cn);
    if( test_array[INPUT].size() > 1 )
        types[INPUT][1] = cvtest::randInt(rng) & 1 ? CV_32FC1 : CV_64FC1;

    interpolation = cvtest::randInt(rng) % max_interpolation;
}


void CV_ImgWarpBaseTest::fill_array( int test_case_idx, int i, int j, Mat& arr )
{
    if( i != INPUT || j != 0 )
        cvtest::ArrayTest::fill_array( test_case_idx, i, j, arr );
}

int CV_ImgWarpBaseTest::prepare_test_case( int test_case_idx )
{
    int code = cvtest::ArrayTest::prepare_test_case( test_case_idx );
    Mat& img = test_mat[INPUT][0];
    int i, j, cols = img.cols;
    int type = img.type(), depth = CV_MAT_DEPTH(type), cn = CV_MAT_CN(type);
    double scale = depth == CV_16U ? 1000. : 255.*0.5;
    double space_scale = spatial_scale_decimate;
    vector<float> buffer(img.cols*cn);

    if( code <= 0 )
        return code;

    if( test_mat[INPUT_OUTPUT][0].cols >= img.cols &&
        test_mat[INPUT_OUTPUT][0].rows >= img.rows )
        space_scale = spatial_scale_zoom;

    for( i = 0; i < img.rows; i++ )
    {
        uchar* ptr = img.ptr(i);
        switch( cn )
        {
        case 1:
            for( j = 0; j < cols; j++ )
                buffer[j] = (float)((sin((i+1)*space_scale)*sin((j+1)*space_scale)+1.)*scale);
            break;
        case 2:
            for( j = 0; j < cols; j++ )
            {
                buffer[j*2] = (float)((sin((i+1)*space_scale)+1.)*scale);
                buffer[j*2+1] = (float)((sin((i+j)*space_scale)+1.)*scale);
            }
            break;
        case 3:
            for( j = 0; j < cols; j++ )
            {
                buffer[j*3] = (float)((sin((i+1)*space_scale)+1.)*scale);
                buffer[j*3+1] = (float)((sin(j*space_scale)+1.)*scale);
                buffer[j*3+2] = (float)((sin((i+j)*space_scale)+1.)*scale);
            }
            break;
        case 4:
            for( j = 0; j < cols; j++ )
            {
                buffer[j*4] = (float)((sin((i+1)*space_scale)+1.)*scale);
                buffer[j*4+1] = (float)((sin(j*space_scale)+1.)*scale);
                buffer[j*4+2] = (float)((sin((i+j)*space_scale)+1.)*scale);
                buffer[j*4+3] = (float)((sin((i-j)*space_scale)+1.)*scale);
            }
            break;
        default:
            CV_Assert(0);
        }

        /*switch( depth )
        {
        case CV_8U:
            for( j = 0; j < cols*cn; j++ )
                ptr[j] = (uchar)cvRound(buffer[j]);
            break;
        case CV_16U:
            for( j = 0; j < cols*cn; j++ )
                ((ushort*)ptr)[j] = (ushort)cvRound(buffer[j]);
            break;
        case CV_32F:
            for( j = 0; j < cols*cn; j++ )
                ((float*)ptr)[j] = (float)buffer[j];
            break;
        default:
            CV_Assert(0);
        }*/
        cv::Mat src(1, cols*cn, CV_32F, &buffer[0]);
        cv::Mat dst(1, cols*cn, depth, ptr);
        src.convertTo(dst, dst.type());
    }

    return code;
}

/////////////////////////

static void test_remap( const Mat& src, Mat& dst, const Mat& mapx, const Mat& mapy,
                        Mat* mask=0, int interpolation=cv::INTER_LINEAR )
{
    int x, y, k;
    int drows = dst.rows, dcols = dst.cols;
    int srows = src.rows, scols = src.cols;
    const uchar* sptr0 = src.ptr();
    int depth = src.depth(), cn = src.channels();
    int elem_size = (int)src.elemSize();
    int step = (int)(src.step / CV_ELEM_SIZE(depth));
    int delta;

    if( interpolation != cv::INTER_CUBIC )
    {
        delta = 0;
        scols -= 1; srows -= 1;
    }
    else
    {
        delta = 1;
        scols = MAX(scols - 3, 0);
        srows = MAX(srows - 3, 0);
    }

    int scols1 = MAX(scols - 2, 0);
    int srows1 = MAX(srows - 2, 0);

    if( mask )
        *mask = Scalar::all(0);

    for( y = 0; y < drows; y++ )
    {
        uchar* dptr = dst.ptr(y);
        const float* mx = mapx.ptr<float>(y);
        const float* my = mapy.ptr<float>(y);
        uchar* m = mask ? mask->ptr(y) : 0;

        for( x = 0; x < dcols; x++, dptr += elem_size )
        {
            float xs = mx[x];
            float ys = my[x];
            int ixs = cvFloor(xs);
            int iys = cvFloor(ys);

            if( (unsigned)(ixs - delta - 1) >= (unsigned)scols1 ||
                (unsigned)(iys - delta - 1) >= (unsigned)srows1 )
            {
                if( m )
                    m[x] = 1;
                if( (unsigned)(ixs - delta) >= (unsigned)scols ||
                    (unsigned)(iys - delta) >= (unsigned)srows )
                    continue;
            }

            xs -= ixs;
            ys -= iys;

            switch( depth )
            {
            case CV_8U:
                {
                const uchar* sptr = sptr0 + iys*step + ixs*cn;
                for( k = 0; k < cn; k++ )
                {
                    float v00 = sptr[k];
                    float v01 = sptr[cn + k];
                    float v10 = sptr[step + k];
                    float v11 = sptr[step + cn + k];

                    v00 = v00 + xs*(v01 - v00);
                    v10 = v10 + xs*(v11 - v10);
                    v00 = v00 + ys*(v10 - v00);
                    dptr[k] = (uchar)cvRound(v00);
                }
                }
                break;
            case CV_16U:
                {
                const ushort* sptr = (const ushort*)sptr0 + iys*step + ixs*cn;
                for( k = 0; k < cn; k++ )
                {
                    float v00 = sptr[k];
                    float v01 = sptr[cn + k];
                    float v10 = sptr[step + k];
                    float v11 = sptr[step + cn + k];

                    v00 = v00 + xs*(v01 - v00);
                    v10 = v10 + xs*(v11 - v10);
                    v00 = v00 + ys*(v10 - v00);
                    ((ushort*)dptr)[k] = (ushort)cvRound(v00);
                }
                }
                break;
            case CV_32F:
                {
                const float* sptr = (const float*)sptr0 + iys*step + ixs*cn;
                for( k = 0; k < cn; k++ )
                {
                    float v00 = sptr[k];
                    float v01 = sptr[cn + k];
                    float v10 = sptr[step + k];
                    float v11 = sptr[step + cn + k];

                    v00 = v00 + xs*(v01 - v00);
                    v10 = v10 + xs*(v11 - v10);
                    v00 = v00 + ys*(v10 - v00);
                    ((float*)dptr)[k] = (float)v00;
                }
                }
                break;
            default:
                CV_Assert(0);
            }
        }
    }
}

/////////////////////////

class CV_RemapTest : public CV_ImgWarpBaseTest
{
public:
    CV_RemapTest();

protected:
    void get_test_array_types_and_sizes( int test_case_idx, vector<vector<Size> >& sizes, vector<vector<int> >& types );
    void run_func();
    int prepare_test_case( int test_case_idx );
    void prepare_to_validation( int /*test_case_idx*/ );
    double get_success_error_level( int test_case_idx, int i, int j );
    void fill_array( int test_case_idx, int i, int j, Mat& arr );
};


CV_RemapTest::CV_RemapTest() : CV_ImgWarpBaseTest( false )
{
    //spatial_scale_zoom = spatial_scale_decimate;
    test_array[INPUT].push_back(NULL);
    test_array[INPUT].push_back(NULL);

    spatial_scale_decimate = spatial_scale_zoom;
}


void CV_RemapTest::get_test_array_types_and_sizes( int test_case_idx, vector<vector<Size> >& sizes, vector<vector<int> >& types )
{
    CV_ImgWarpBaseTest::get_test_array_types_and_sizes( test_case_idx, sizes, types );
    types[INPUT][1] = types[INPUT][2] = CV_32FC1;
    interpolation = cv::INTER_LINEAR;
}


void CV_RemapTest::fill_array( int test_case_idx, int i, int j, Mat& arr )
{
    if( i != INPUT )
        CV_ImgWarpBaseTest::fill_array( test_case_idx, i, j, arr );
}


void CV_RemapTest::run_func()
{
    cv::remap(test_mat[INPUT][0], test_mat[INPUT_OUTPUT][0],
              test_mat[INPUT][1], test_mat[INPUT][2], interpolation );
}


double CV_RemapTest::get_success_error_level( int /*test_case_idx*/, int /*i*/, int /*j*/ )
{
    int depth = test_mat[INPUT][0].depth();
    return depth == CV_8U ? 16 : depth == CV_16U ? 1024 : 5e-2;
}


int CV_RemapTest::prepare_test_case( int test_case_idx )
{
    RNG& rng = ts->get_rng();
    int code = CV_ImgWarpBaseTest::prepare_test_case( test_case_idx );
    const Mat& src = test_mat[INPUT][0];
    double a[9] = {0,0,0,0,0,0,0,0,1}, k[4];
    Mat _a( 3, 3, CV_64F, a );
    Mat _k( 4, 1, CV_64F, k );
    double sz = MAX(src.rows, src.cols);

    if( code <= 0 )
        return code;

    double aspect_ratio = cvtest::randReal(rng)*0.6 + 0.7;
    a[2] = (src.cols - 1)*0.5 + cvtest::randReal(rng)*10 - 5;
    a[5] = (src.rows - 1)*0.5 + cvtest::randReal(rng)*10 - 5;
    a[0] = sz/(0.9 - cvtest::randReal(rng)*0.6);
    a[4] = aspect_ratio*a[0];
    k[0] = cvtest::randReal(rng)*0.06 - 0.03;
    k[1] = cvtest::randReal(rng)*0.06 - 0.03;
    if( k[0]*k[1] > 0 )
        k[1] = -k[1];
    k[2] = cvtest::randReal(rng)*0.004 - 0.002;
    k[3] = cvtest::randReal(rng)*0.004 - 0.002;

    cvtest::initUndistortMap( _a, _k, Mat(), Mat(), test_mat[INPUT][1].size(), test_mat[INPUT][1], test_mat[INPUT][2], CV_32F );
    return code;
}


void CV_RemapTest::prepare_to_validation( int /*test_case_idx*/ )
{
    Mat& dst = test_mat[REF_INPUT_OUTPUT][0];
    Mat& dst0 = test_mat[INPUT_OUTPUT][0];
    Mat mask( dst.size(), CV_8U );
    test_remap(test_mat[INPUT][0], dst, test_mat[INPUT][1],
               test_mat[INPUT][2], &mask, interpolation );
    dst.setTo(Scalar::all(0), mask);
    dst0.setTo(Scalar::all(0), mask);
}

////////////////////////////// GetRectSubPix /////////////////////////////////

static void
test_getQuadrangeSubPix( const Mat& src, Mat& dst, double* a )
{
    int sstep = (int)(src.step / sizeof(float));
    int scols = src.cols, srows = src.rows;

    CV_Assert( src.depth() == CV_32F && src.type() == dst.type() );

    int cn = dst.channels();

    for( int y = 0; y < dst.rows; y++ )
        for( int x = 0; x < dst.cols; x++ )
        {
            float* d = dst.ptr<float>(y) + x*cn;
            float sx = (float)(a[0]*x + a[1]*y + a[2]);
            float sy = (float)(a[3]*x + a[4]*y + a[5]);
            int ix = cvFloor(sx), iy = cvFloor(sy);
            int dx = cn, dy = sstep;
            const float* s;
            sx -= ix; sy -= iy;

            if( (unsigned)ix >= (unsigned)(scols-1) )
                ix = ix < 0 ? 0 : scols - 1, sx = 0, dx = 0;
            if( (unsigned)iy >= (unsigned)(srows-1) )
                iy = iy < 0 ? 0 : srows - 1, sy = 0, dy = 0;

            s = src.ptr<float>(iy) + ix*cn;
            for( int k = 0; k < cn; k++, s++ )
            {
                float t0 = s[0] + sx*(s[dx] - s[0]);
                float t1 = s[dy] + sx*(s[dy + dx] - s[dy]);
                d[k] = t0 + sy*(t1 - t0);
            }
        }
}


class CV_GetRectSubPixTest : public CV_ImgWarpBaseTest
{
public:
    CV_GetRectSubPixTest();

protected:
    void get_test_array_types_and_sizes( int test_case_idx, vector<vector<Size> >& sizes, vector<vector<int> >& types );
    void run_func();
    int prepare_test_case( int test_case_idx );
    void prepare_to_validation( int /*test_case_idx*/ );
    double get_success_error_level( int test_case_idx, int i, int j );
    void fill_array( int test_case_idx, int i, int j, Mat& arr );

    Point2f center;
    bool test_cpp;
};


CV_GetRectSubPixTest::CV_GetRectSubPixTest() : CV_ImgWarpBaseTest( false )
{
    //spatial_scale_zoom = spatial_scale_decimate;
    spatial_scale_decimate = spatial_scale_zoom;
    test_cpp = false;
}


void CV_GetRectSubPixTest::get_test_array_types_and_sizes( int test_case_idx, vector<vector<Size> >& sizes, vector<vector<int> >& types )
{
    RNG& rng = ts->get_rng();
    CV_ImgWarpBaseTest::get_test_array_types_and_sizes( test_case_idx, sizes, types );
    int src_depth = cvtest::randInt(rng) % 2, dst_depth;
    int cn = cvtest::randInt(rng) % 2 ? 3 : 1;
    Size src_size, dst_size;

    dst_depth = src_depth = src_depth == 0 ? CV_8U : CV_32F;
    if( src_depth < CV_32F && cvtest::randInt(rng) % 2 )
        dst_depth = CV_32F;

    types[INPUT][0] = CV_MAKETYPE(src_depth,cn);
    types[INPUT_OUTPUT][0] = types[REF_INPUT_OUTPUT][0] = CV_MAKETYPE(dst_depth,cn);

    src_size = sizes[INPUT][0];
    dst_size.width = cvRound(sqrt(cvtest::randReal(rng)*src_size.width) + 1);
    dst_size.height = cvRound(sqrt(cvtest::randReal(rng)*src_size.height) + 1);
    dst_size.width = MIN(dst_size.width,src_size.width);
    dst_size.height = MIN(dst_size.width,src_size.height);
    sizes[INPUT_OUTPUT][0] = sizes[REF_INPUT_OUTPUT][0] = dst_size;

    center.x = (float)(cvtest::randReal(rng)*src_size.width);
    center.y = (float)(cvtest::randReal(rng)*src_size.height);
    interpolation = cv::INTER_LINEAR;

    test_cpp = (cvtest::randInt(rng) & 256) == 0;
}


void CV_GetRectSubPixTest::fill_array( int test_case_idx, int i, int j, Mat& arr )
{
    if( i != INPUT )
        CV_ImgWarpBaseTest::fill_array( test_case_idx, i, j, arr );
}


void CV_GetRectSubPixTest::run_func()
{
    cv::Mat _out = test_mat[INPUT_OUTPUT][0];
    cv::getRectSubPix(test_mat[INPUT][0], _out.size(), center, _out, _out.type());
}


double CV_GetRectSubPixTest::get_success_error_level( int /*test_case_idx*/, int /*i*/, int /*j*/ )
{
    int in_depth = test_mat[INPUT][0].depth();
    int out_depth = test_mat[INPUT_OUTPUT][0].depth();

    return in_depth >= CV_32F ? 1e-3 : out_depth >= CV_32F ? 1e-2 : 1;
}


int CV_GetRectSubPixTest::prepare_test_case( int test_case_idx )
{
    return CV_ImgWarpBaseTest::prepare_test_case( test_case_idx );
}


void CV_GetRectSubPixTest::prepare_to_validation( int /*test_case_idx*/ )
{
    Mat& src0 = test_mat[INPUT][0];
    Mat& dst0 = test_mat[REF_INPUT_OUTPUT][0];
    Mat src = src0, dst = dst0;
    int ftype = CV_MAKETYPE(CV_32F,src0.channels());
    double a[] = { 1, 0, center.x - dst.cols*0.5 + 0.5,
                   0, 1, center.y - dst.rows*0.5 + 0.5 };
    if( src.depth() != CV_32F )
        src0.convertTo(src, CV_32F);

    if( dst.depth() != CV_32F )
        dst.create(dst0.size(), ftype);

    test_getQuadrangeSubPix( src, dst, a );

    if( dst.data != dst0.data )
        dst.convertTo(dst0, dst0.depth());
}

////////////////////////////// resizeArea /////////////////////////////////

template <typename T>
static void check_resize_area(const Mat& expected, const Mat& actual, double tolerance = 1.0)
{
    ASSERT_EQ(actual.type(), expected.type());
    ASSERT_EQ(actual.size(), expected.size());

    Mat diff;
    absdiff(actual, expected, diff);

    Mat one_channel_diff = diff; //.reshape(1);

    Size dsize = actual.size();
    bool next = true;
    for (int dy = 0; dy < dsize.height && next; ++dy)
    {
        const T* eD = expected.ptr<T>(dy);
        const T* aD = actual.ptr<T>(dy);

        for (int dx = 0; dx < dsize.width && next; ++dx)
            if (fabs(static_cast<double>(aD[dx] - eD[dx])) > tolerance)
            {
                cvtest::TS::ptr()->printf(cvtest::TS::SUMMARY, "Inf norm: %f\n", static_cast<float>(cvtest::norm(actual, expected, NORM_INF)));
                cvtest::TS::ptr()->printf(cvtest::TS::SUMMARY, "Error in : (%d, %d)\n", dx, dy);

                const int radius = 3;
                int rmin = MAX(dy - radius, 0), rmax = MIN(dy + radius, dsize.height);
                int cmin = MAX(dx - radius, 0), cmax = MIN(dx + radius, dsize.width);

                std::cout << "Abs diff:" << std::endl << diff << std::endl;
                std::cout << "actual result:\n" << actual(Range(rmin, rmax), Range(cmin, cmax)) << std::endl;
                std::cout << "expected result:\n" << expected(Range(rmin, rmax), Range(cmin, cmax)) << std::endl;

                next = false;
            }
    }

    ASSERT_EQ(0, cvtest::norm(one_channel_diff, cv::NORM_INF));
}

TEST(Imgproc_resize_area, regression)
{
    static ushort input_data[16 * 16] = {
         90,  94,  80,   3, 231,   2, 186, 245, 188, 165,  10,  19, 201, 169,   8, 228,
         86,   5, 203, 120, 136, 185,  24,  94,  81, 150, 163, 137,  88, 105, 132, 132,
        236,  48, 250, 218,  19,  52,  54, 221, 159, 112,  45,  11, 152, 153, 112, 134,
         78, 133, 136,  83,  65,  76,  82, 250,   9, 235, 148,  26, 236, 179, 200,  50,
         99,  51, 103, 142, 201,  65, 176,  33,  49, 226, 177, 109,  46,  21,  67, 130,
         54, 125, 107, 154, 145,  51, 199, 189, 161, 142, 231, 240, 139, 162, 240,  22,
        231,  86,  79, 106,  92,  47, 146, 156,  36, 207,  71,  33,   2, 244, 221,  71,
         44, 127,  71, 177,  75, 126,  68, 119, 200, 129, 191, 251,   6, 236, 247,  6,
        133, 175,  56, 239, 147, 221, 243, 154, 242,  82, 106,  99,  77, 158,  60, 229,
          2,  42,  24, 174,  27, 198,  14, 204, 246, 251, 141,  31, 114, 163,  29, 147,
        121,  53,  74,  31, 147, 189,  42,  98, 202,  17, 228, 123, 209,  40,  77,  49,
        112, 203,  30,  12, 205,  25,  19, 106, 145, 185, 163, 201, 237, 223, 247,  38,
         33, 105, 243, 117,  92, 179, 204, 248, 160,  90,  73, 126,   2,  41, 213, 204,
          6, 124, 195, 201, 230, 187, 210, 167,  48,  79, 123, 159, 145, 218, 105, 209,
        240, 152, 136, 235, 235, 164, 157,  9,  152,  38,  27, 209, 120,  77, 238, 196,
        240, 233,  10, 241,  90,  67,  12, 79,    0,  43,  58,  27,  83, 199, 190, 182};

    static ushort expected_data[5 * 5] = {
        120, 100, 151, 101, 130,
        106, 115, 141, 130, 127,
         91, 136, 170, 114, 140,
        104, 122, 131, 147, 133,
        161, 163,  70, 107, 182
    };

    cv::Mat src(16, 16, CV_16UC1, input_data);
    cv::Mat expected(5, 5, CV_16UC1, expected_data);
    cv::Mat actual(expected.size(), expected.type());

    cv::resize(src, actual, cv::Size(), 0.3, 0.3, INTER_AREA);

    check_resize_area<ushort>(expected, actual, 1.0);
}

CV_ENUM(MultiChannelResizeInter, cv::INTER_LINEAR, cv::INTER_AREA);
typedef testing::TestWithParam<testing::tuple<MultiChannelResizeInter, int>> Imgproc_ResizeMultiChannel;

TEST_P(Imgproc_ResizeMultiChannel, smoke)
{
    int mode = get<0>(GetParam());
    int cn = get<1>(GetParam());

    cv::Mat src(64, 64, CV_8UC(cn));
    cv::randu(src, 0, 255);

    std::vector<cv::Mat> srcChannels;
    cv::split(src, srcChannels);

    cv::Size dsize = (mode == cv::INTER_LINEAR) ? cv::Size(32, 32) : cv::Size(31, 31);

    cv::Mat dstMulti;
    ASSERT_NO_THROW(cv::resize(src, dstMulti, dsize, 0, 0, mode));
    EXPECT_EQ(dstMulti.channels(), cn);
    EXPECT_EQ(dstMulti.size(), dsize);

    std::vector<cv::Mat> dstChannels(cn);
    for (int i = 0; i < cn; i++)
        cv::resize(srcChannels[i], dstChannels[i], dsize, 0, 0, mode);

    cv::Mat dstMerged;
    cv::merge(dstChannels, dstMerged);

    EXPECT_LE(cv::norm(dstMulti, dstMerged, cv::NORM_INF), 1)
        << "Multi-channel resize (cn=" << cn << ", mode=" << mode
        << ") does not match per-channel resize";
}

INSTANTIATE_TEST_CASE_P(/**/,
    Imgproc_ResizeMultiChannel,
        testing::Combine(
            testing::Values(cv::INTER_LINEAR, cv::INTER_AREA),
            testing::Values(5, 8, 9)));

TEST(Imgproc_resize_area, regression_half_round)
{
    static uchar input_data[32 * 32];
    for(int i = 0; i < 32 * 32; ++i)
        input_data[i] = (uchar)(i % 2 + 253 + i / (16 * 32));

    static uchar expected_data[16 * 16];
    for(int i = 0; i < 16 * 16; ++i)
        expected_data[i] = (uchar)(254 + i / (16 * 8));

    cv::Mat src(32, 32, CV_8UC1, input_data);
    cv::Mat expected(16, 16, CV_8UC1, expected_data);
    cv::Mat actual(expected.size(), expected.type());

    cv::resize(src, actual, cv::Size(), 0.5, 0.5, INTER_AREA);

    check_resize_area<uchar>(expected, actual, 0.5);
}

TEST(Imgproc_resize_area, regression_quarter_round)
{
    static uchar input_data[32 * 32];
    for(int i = 0; i < 32 * 32; ++i)
        input_data[i] = (uchar)(i % 2 + 253 + i / (16 * 32));

    static uchar expected_data[8 * 8];
    for(int i = 0; i < 8 * 8; ++i)
        expected_data[i] = 254;

    cv::Mat src(32, 32, CV_8UC1, input_data);
    cv::Mat expected(8, 8, CV_8UC1, expected_data);
    cv::Mat actual(expected.size(), expected.type());

    cv::resize(src, actual, cv::Size(), 0.25, 0.25, INTER_AREA);

    check_resize_area<uchar>(expected, actual, 0.5);
}

typedef tuple<int, int, int, int, bool> RemapRelativeParam;
typedef testing::TestWithParam<RemapRelativeParam> Imgproc_RemapRelative;

TEST_P(Imgproc_RemapRelative, validity)
{
    int srcType = CV_MAKE_TYPE(get<0>(GetParam()), get<1>(GetParam()));
    int interpolation = get<2>(GetParam());
    int borderType = get<3>(GetParam());
    bool useFixedPoint = get<4>(GetParam());

    const int nChannels = CV_MAT_CN(srcType);
    const cv::Size size(127, 61);
    cv::Mat data64FC1(1, size.area()*nChannels, CV_64FC1);
    data64FC1.forEach<double>([&](double& pixel, const int* position) {pixel = static_cast<double>(position[1]);});

    cv::Mat src;
    data64FC1.reshape(nChannels, size.height).convertTo(src, srcType);

    cv::Mat mapRelativeX32F(size, CV_32FC1);
    mapRelativeX32F.setTo(cv::Scalar::all(-0.25));

    cv::Mat mapRelativeY32F(size, CV_32FC1);
    mapRelativeY32F.setTo(cv::Scalar::all(-0.25));

    cv::Mat mapAbsoluteX32F = mapRelativeX32F.clone();
    mapAbsoluteX32F.forEach<float>([&](float& pixel, const int* position) {
        pixel += static_cast<float>(position[1]);
        });

    cv::Mat mapAbsoluteY32F = mapRelativeY32F.clone();
    mapAbsoluteY32F.forEach<float>([&](float& pixel, const int* position) {
        pixel += static_cast<float>(position[0]);
        });

    cv::Mat mapAbsoluteX16S;
    cv::Mat mapAbsoluteY16S;
    cv::Mat mapRelativeX16S;
    cv::Mat mapRelativeY16S;
    if (useFixedPoint)
    {
        const bool nninterpolation = (interpolation == cv::INTER_NEAREST) || (interpolation == cv::INTER_NEAREST_EXACT);
        cv::convertMaps(mapAbsoluteX32F, mapAbsoluteY32F, mapAbsoluteX16S, mapAbsoluteY16S, CV_16SC2, nninterpolation);
        cv::convertMaps(mapRelativeX32F, mapRelativeY32F, mapRelativeX16S, mapRelativeY16S, CV_16SC2, nninterpolation);
    }

    cv::Mat dstAbsolute;
    cv::Mat dstRelative;
    if (useFixedPoint)
    {
        cv::remap(src, dstAbsolute, mapAbsoluteX16S, mapAbsoluteY16S, interpolation, borderType);
        cv::remap(src, dstRelative, mapRelativeX16S, mapRelativeY16S, interpolation | WARP_RELATIVE_MAP, borderType);
    }
    else
    {
        cv::remap(src, dstAbsolute, mapAbsoluteX32F, mapAbsoluteY32F, interpolation, borderType);
        cv::remap(src, dstRelative, mapRelativeX32F, mapRelativeY32F, interpolation | WARP_RELATIVE_MAP, borderType);
    }

    EXPECT_LE(cvtest::norm(dstAbsolute, dstRelative, NORM_INF), 1);
};

INSTANTIATE_TEST_CASE_P(ImgProc, Imgproc_RemapRelative, testing::Combine(
    testing::Values(CV_8U, CV_16U, CV_32F, CV_64F),
    testing::Values(1, 3, 4),
    testing::Values((int)INTER_NEAREST, (int)INTER_LINEAR, (int)INTER_CUBIC, (int)INTER_LANCZOS4),
    testing::Values((int)BORDER_CONSTANT, (int)BORDER_REPLICATE, (int)BORDER_WRAP, (int)BORDER_REFLECT, (int)BORDER_REFLECT_101),
    testing::Values(false, true)));

//////////////////////////////////////////////////////////////////////////

TEST(Imgproc_Remap, accuracy) { CV_RemapTest test; test.safe_run(); }
TEST(Imgproc_GetRectSubPix, accuracy) { CV_GetRectSubPixTest test; test.safe_run(); }

//////////////////////////////////////////////////////////////////////////

template <typename T, typename WT>
struct IntCast
{
    T operator() (WT val) const
    {
        return cv::saturate_cast<T>(val >> 2);
    }
};

template <typename T, typename WT>
struct FltCast
{
    T operator() (WT val) const
    {
        return cv::saturate_cast<T>(val * 0.25);
    }
};

template <typename T, typename WT, int one, typename CastOp>
void resizeArea(const cv::Mat & src, cv::Mat & dst)
{
    int cn = src.channels();
    CastOp castOp;

    for (int y = 0; y < dst.rows; ++y)
    {
        const T * sptr0 = src.ptr<T>(y << 1);
        const T * sptr1 = src.ptr<T>((y << 1) + 1);
        T * dptr = dst.ptr<T>(y);

        for (int x = 0; x < dst.cols * cn; x += cn)
        {
            int x1 = x << 1;

            for (int c = 0; c < cn; ++c)
            {
                WT sum = WT(sptr0[x1 + c]) + WT(sptr0[x1 + c + cn]);
                sum += WT(sptr1[x1 + c]) + WT(sptr1[x1 + c + cn]) + (WT)(one);

                dptr[x + c] = castOp(sum);
            }
        }
    }
}

TEST(Resize, Area_fractional_shared_rows)
{
    Mat storage(5, 7, CV_8UC3);
    Mat src = storage(Rect(1, 1, 3, 3));
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x)
            src.at<Vec3b>(y, x) = Vec3b(uchar(9 * y + 3 * x), uchar(3 * y + 9 * x), uchar(9 * (y + x)));

    Vec3b expectedPixels[] = {Vec3b(4, 4, 6), Vec3b(8, 16, 18), Vec3b(16, 8, 18), Vec3b(20, 20, 30)};
    const Mat expected(2, 2, CV_8UC3, expectedPixels);
    Mat dst;
    resize(src, dst, expected.size(), 0, 0, INTER_AREA);
    EXPECT_EQ(0.0, cv::norm(dst, expected, NORM_INF));
}

TEST(Resize, Area_half)
{
    const Size size(258, 130);
    int types[] = { CV_8UC1, CV_8UC4,
                    CV_16UC1, CV_16UC4,
                    CV_16SC1, CV_16SC3, CV_16SC4,
                    CV_32FC1, CV_32FC4 };

    cv::RNG rng(17);

    for (int i = 0, _size = sizeof(types) / sizeof(types[0]); i < _size; ++i)
    {
        int type = types[i], depth = CV_MAT_DEPTH(type), cn = CV_MAT_CN(type);
        const float eps = depth <= CV_32S ? 0 : 7e-5f;

        SCOPED_TRACE(depth);
        SCOPED_TRACE(cn);

        cv::Mat src(size, type), dst_actual(size.height >> 1, size.width >> 1, type),
            dst_reference(size.height >> 1, size.width >> 1, type);

        rng.fill(src, cv::RNG::UNIFORM, -1000, 1000, true);

        if (depth == CV_8U)
            resizeArea<uchar, ushort, 2, IntCast<uchar, ushort> >(src, dst_reference);
        else if (depth == CV_16U)
            resizeArea<ushort, uint, 2, IntCast<ushort, uint> >(src, dst_reference);
        else if (depth == CV_16S)
            resizeArea<short, int, 2, IntCast<short, int> >(src, dst_reference);
        else if (depth == CV_32F)
            resizeArea<float, float, 0, FltCast<float, float> >(src, dst_reference);
        else
            CV_Assert(0);

        cv::resize(src, dst_actual, dst_actual.size(), 0, 0, cv::INTER_AREA);

        ASSERT_GE(eps, cvtest::norm(dst_reference, dst_actual, cv::NORM_INF));
    }
}

TEST(Resize, Area_fractional_rounds_to_half)
{
    Mat src = Mat::zeros(12, 12, CV_8UC4);
    src.col(2).setTo(Scalar(0, 255, 0, 0));
    const double scale = 0.477582;
    Mat dst;

    // The third column contributes round(255 * (1 - 2 * scale)) = 11.
    cv::resize(src, dst, Size(), scale, 0.5, INTER_AREA);
    ASSERT_EQ(Size(6, 6), dst.size());
    EXPECT_EQ(11, dst.at<Vec4b>(0, 0)[1]);

    cv::resize(src.t(), dst, Size(), 0.5, scale, INTER_AREA);
    ASSERT_EQ(Size(6, 6), dst.size());
    EXPECT_EQ(11, dst.at<Vec4b>(0, 0)[1]);
}

// 8U INTER_AREA with integer scales other than 2x2: every output is the cell mean rounded as
// saturate_cast<uchar>(sum*(1.f/area)). Covers vector bodies and tails, the 16-bit column sums at
// 257 rows and spans around 1024 elements.
TEST(Resize, Area_integer_scale_8u)
{
    struct Case { int sx, sy, cn, dw, dh; bool saturated; } cases[] = {
        {4, 4, 1, 257, 3, false}, {4, 4, 3, 131, 3, false}, {4, 4, 4, 130, 3, false}, {4, 4, 2, 70, 2, false},
        {4, 4, 3, 5, 2, false}, {3, 3, 3, 99, 2, false}, {5, 5, 1, 201, 2, false}, {8, 8, 4, 67, 2, false},
        {3, 2, 1, 150, 2, false}, {1, 257, 1, 300, 1, true}, {1, 258, 1, 300, 1, true},
        {256, 1, 4, 3, 2, true}, {257, 1, 4, 3, 2, true}, {341, 1, 3, 3, 2, false}, {342, 1, 3, 3, 2, false},
        {100, 1, 3, 25, 1, false},
    };
    RNG& rng = theRNG();
    for (const Case& c : cases)
    {
        SCOPED_TRACE(cv::format("%dx%d cn=%d %dx%d", c.sx, c.sy, c.cn, c.dw, c.dh));
        const int type = CV_8UC(c.cn);
        Mat storage(c.dh*c.sy + 2, c.dw*c.sx + 5, type);
        Mat src = storage(Rect(1, 1, c.dw*c.sx, c.dh*c.sy));
        if (c.saturated)
            src.setTo(Scalar::all(255));
        else
            rng.fill(src, RNG::UNIFORM, 0, 256);

        Mat expected(c.dh, c.dw, type);
        const float scale = 1.f/(c.sx*c.sy);
        for (int y = 0; y < c.dh; y++)
            for (int x = 0; x < c.dw*c.cn; x++)
            {
                int sum = 0;
                for (int ky = 0; ky < c.sy; ky++)
                    for (int kx = 0; kx < c.sx; kx++)
                        sum += src.ptr<uchar>(y*c.sy + ky)[(x/c.cn*c.sx + kx)*c.cn + x%c.cn];
                expected.ptr<uchar>(y)[x] = saturate_cast<uchar>(sum*scale);
            }

        Mat dst;
        resize(src, dst, expected.size(), 0, 0, INTER_AREA);
        EXPECT_EQ(0, cvtest::norm(dst, expected, NORM_INF));
    }
}

TEST(Resize, lanczos4_regression_16192)
{
    Size src_size(11, 17);
    Size dst_size(11, 153);
    Mat src(src_size, CV_8UC3, Scalar::all(128));
    Mat dst(dst_size, CV_8UC3, Scalar::all(255));

    cv::resize(src, dst, dst_size, 0, 0, INTER_LANCZOS4);

    Mat expected(dst_size, CV_8UC3, Scalar::all(128));
    EXPECT_EQ(cvtest::norm(dst, expected, NORM_INF), 0) << dst(Rect(0,0,8,8));
}

TEST(Resize, nearest_regression_15075)
{
    const int C = 5;
    const int i1 = 5, j1 = 5;
    Size src_size(12, 12);
    Size dst_size(11, 11);

    cv::Mat src = cv::Mat::zeros(src_size, CV_8UC(C)), dst;
    for (int j = 0; j < C; j++)
        src.col(i1).row(j1).data[j] = 1;

    cv::resize(src, dst, dst_size, 0, 0, INTER_NEAREST);
    EXPECT_EQ(C, cvtest::norm(dst, NORM_L1)) << src.size;
}

// Fixed-point INTER_LINEAR taps of a 2x upscale: sources s0, s1 with 11-bit weights a0, a1
static void linear2xUpTaps(int len, bool zeroBorderFrac, std::vector<Vec4i>& taps)
{
    taps.resize(len*2);
    for (int d = 0; d < len*2; d++)
    {
        float f = (d + 0.5f)*0.5f - 0.5f;
        int s = cvFloor(f);
        f -= s;
        if (zeroBorderFrac && (s < 0 || s >= len - 1))
            f = 0;
        const int s0 = std::min(std::max(s, 0), len - 1), s1 = std::min(std::max(s + 1, 0), len - 1);
        taps[d] = Vec4i(s0, s1, saturate_cast<short>((1.f - f)*2048), saturate_cast<short>(f*2048));
    }
}

TEST(Resize, Linear_2x_up_8u)
{
    const Size sizes[] = {Size(1, 1), Size(2, 3), Size(17, 5), Size(33, 4), Size(100, 7), Size(257, 3)};
    RNG& rng = theRNG();
    for (int cn = 1; cn <= 4; cn++)
        for (const Size& sz : sizes)
        {
            SCOPED_TRACE(cv::format("cn=%d %dx%d", cn, sz.width, sz.height));
            Mat storage(sz.height + 2, sz.width + 3, CV_8UC(cn));
            Mat src = storage(Rect(1, 1, sz.width, sz.height));
            rng.fill(src, RNG::UNIFORM, 0, 256);

            std::vector<Vec4i> tx, ty;
            linear2xUpTaps(sz.width, true, tx);
            linear2xUpTaps(sz.height, false, ty);
            Mat expected(sz.height*2, sz.width*2, CV_8UC(cn));
            for (int y = 0; y < expected.rows; y++)
                for (int x = 0; x < expected.cols; x++)
                    for (int c = 0; c < cn; c++)
                    {
                        int h[2];
                        for (int k = 0; k < 2; k++)
                        {
                            const uchar* S = src.ptr<uchar>(ty[y][k]);
                            h[k] = S[tx[x][0]*cn + c]*tx[x][2] + S[tx[x][1]*cn + c]*tx[x][3];
                        }
                        expected.ptr<uchar>(y)[x*cn + c] =
                            saturate_cast<uchar>((((ty[y][2]*(h[0] >> 4)) >> 16) + ((ty[y][3]*(h[1] >> 4)) >> 16) + 2) >> 2);
                    }

            // A batch of one skips the HAL, which may round differently.
            std::vector<Mat> srcs(1, src), dsts;
            resize(srcs, dsts, Size(), 2, 2, INTER_LINEAR);
            EXPECT_EQ(0, cvtest::norm(dsts[0], expected, NORM_INF));
        }
}

// Horizontal upscaling of 8UC1 (fx > 1) exercises the carotene NEON path
// (downsample_bilinear_8uc1, wr < 1) on ARM. The leftmost output column used
// to extrapolate because the negative sample coordinate produced an
// out-of-range interpolation weight. Compare against a double-precision
// bilinear reference; the first column must match like any other.
// Uses sizes where sw*fx is integral so only the horizontal-upscale path is
// under test (no dsize-rounding effects). On non-ARM builds this simply
// verifies the scalar path stays correct.
TEST(Resize, horizontal_upscale_left_edge_regression)
{
    RNG& rng = theRNG();
    const struct { int sw, sh; double fx, fy; } cases[] = {
        { 100, 100, 1.5, 0.5 },
        { 200, 100, 1.5, 0.5 },
        {  64,  64, 1.5, 1.0 },
        { 128,  96, 2.0, 0.5 },
    };

    for (const auto& c : cases)
    {
        SCOPED_TRACE(cv::format("%dx%d fx=%.1f fy=%.1f", c.sw, c.sh, c.fx, c.fy));
        Mat src(c.sh, c.sw, CV_8UC1);
        rng.fill(src, RNG::UNIFORM, 0, 256);

        Mat dst;
        cv::resize(src, dst, Size(), c.fx, c.fy, INTER_LINEAR);

        const double rx = (double)dst.cols / c.sw, ry = (double)dst.rows / c.sh;
        double maxdiff = 0;
        for (int dy = 0; dy < dst.rows; dy++)
        {
            double sy = (dy + 0.5) / ry - 0.5;
            int y0 = cvFloor(sy); double v = sy - y0;
            if (y0 < 0) { y0 = 0; v = 0; }
            if (y0 >= c.sh) { y0 = c.sh - 1; v = 0; }
            int y1 = std::min(y0 + 1, c.sh - 1);
            for (int dx = 0; dx < dst.cols; dx++)
            {
                double sx = (dx + 0.5) / rx - 0.5;
                int x0 = cvFloor(sx); double u = sx - x0;
                if (x0 < 0) { x0 = 0; u = 0; }
                if (x0 >= c.sw) { x0 = c.sw - 1; u = 0; }
                int x1 = std::min(x0 + 1, c.sw - 1);
                double ref = (1 - u) * (1 - v) * src.at<uchar>(y0, x0)
                           + u * (1 - v) * src.at<uchar>(y0, x1)
                           + (1 - u) * v * src.at<uchar>(y1, x0)
                           + u * v * src.at<uchar>(y1, x1);
                maxdiff = std::max(maxdiff, std::abs(ref - dst.at<uchar>(dy, dx)));
            }
        }
        // Allow small fixed-point rounding differences; the pre-fix carotene
        // bug produced first-column errors of ~100+.
        EXPECT_LE(maxdiff, 3.0);
    }
}

TEST(Imgproc_Warp, multichannel)
{
    static const int inter_types[] = {INTER_NEAREST, INTER_AREA, INTER_CUBIC,
                                      INTER_LANCZOS4, INTER_LINEAR};
    static const int inter_n = sizeof(inter_types) / sizeof(int);

    static const int border_types[] = {BORDER_CONSTANT, BORDER_DEFAULT,
                                       BORDER_REFLECT, BORDER_REPLICATE,
                                       BORDER_WRAP, BORDER_WRAP};
    static const int border_n = sizeof(border_types) / sizeof(int);

    RNG& rng = theRNG();
    for( int iter = 0; iter < 100; iter++ )
    {
        int inter = inter_types[rng.uniform(0, inter_n)];
        int border = border_types[rng.uniform(0, border_n)];
        int width = rng.uniform(3, 333);
        int height = rng.uniform(3, 333);
        int cn = rng.uniform(1, 15);
        Mat src(height, width, CV_8UC(cn)), dst;
        //randu(src, 0, 256);
        src.setTo(0.);

        Mat rot = getRotationMatrix2D(Point2f(0.f, 0.f), 1.0, 1.0);
        warpAffine(src, dst, rot, src.size(), inter, border);
        ASSERT_EQ(0.0, cvtest::norm(dst, NORM_INF));
        Mat rot2 = Mat::eye(3, 3, rot.type());
        rot.copyTo(rot2.rowRange(0, 2));
        warpPerspective(src, dst, rot2, src.size(), inter, border);
        ASSERT_EQ(0.0, cvtest::norm(dst, NORM_INF));
    }
}


TEST(Imgproc_Warp, regression_19566)  // valgrind should detect problem if any
{
    const Size imgSize(8192, 8);

    Mat inMat = Mat::zeros(imgSize, CV_8UC4);
    Mat outMat = Mat::zeros(imgSize, CV_8UC4);

    warpAffine(
        inMat,
        outMat,
        getRotationMatrix2D(Point2f(imgSize.width / 2.0f, imgSize.height / 2.0f), 45.0, 1.0),
        imgSize,
        INTER_LINEAR,
        cv::BORDER_CONSTANT,
        cv::Scalar(0.0, 0.0, 0.0, 255.0)
    );
}


TEST(Imgproc_Warp, regression_28554)
{
    const Size inSize(128, 128);
    const Size outSize(256, 256);

    Mat inMat = Mat::ones(inSize, CV_16S);
    Mat outMat = Mat(outSize, CV_16S);
    Mat coeffs = Mat::eye(2, 3, CV_64F);
    coeffs.at<double>(0, 2) = 64.;
    coeffs.at<double>(1, 2) = 64.;

    warpAffine(
        inMat,
        outMat,
        coeffs,
        outSize,
        INTER_NEAREST,
        cv::BORDER_CONSTANT,
        0.0
    );

    Mat reference = Mat::zeros(outSize, CV_16S);
    reference(cv::Rect(64, 64, 128, 128)) = 1;
    ASSERT_EQ(0.0, cvtest::norm(reference, outMat, NORM_INF));
}


TEST(Imgproc_GetAffineTransform, singularity)
{
    Point2f A_sample[3];
    A_sample[0] = Point2f(8.f, 9.f);
    A_sample[1] = Point2f(40.f, 41.f);
    A_sample[2] = Point2f(47.f, 48.f);
    Point2f B_sample[3];
    B_sample[0] = Point2f(7.37465f, 11.8295f);
    B_sample[1] = Point2f(15.0113f, 12.8994f);
    B_sample[2] = Point2f(38.9943f, 9.56297f);
    Mat trans = getAffineTransform(A_sample, B_sample);
    ASSERT_EQ(0.0, cvtest::norm(trans, NORM_INF));
}

TEST(Imgproc_Remap, DISABLED_memleak)
{
    Mat src;
    const int N = 400;
    src.create(N, N, CV_8U);
    randu(src, 0, 256);
    Mat map_x, map_y, dst;
    dst.create( src.size(), src.type() );
    map_x.create( src.size(), CV_32FC1 );
    map_y.create( src.size(), CV_32FC1 );
    randu(map_x, 0., N+0.);
    randu(map_y, 0., N+0.);

    for( int iter = 0; iter < 10000; iter++ )
    {
        if(iter % 100 == 0)
        {
            putchar('.');
            fflush(stdout);
        }
        remap(src, dst, map_x, map_y, INTER_LINEAR);
    }
}

TEST(Imgproc_warpPolar, identity)
{
    const int N = 33;
    Mat in(N, N, CV_8UC3, Scalar(255, 0, 0));
    in(cv::Rect(N / 3, N / 3, N / 3, N / 3)).setTo(Scalar::all(255));
    cv::blur(in, in, Size(5, 5));
    cv::blur(in, in, Size(5, 5));

    Mat src = in.clone();
    Mat dst;

    Rect roi = Rect(0, 0, in.cols - ((N + 19) / 20), in.rows);
    Point2f center = Point2f((N - 1) * 0.5f, (N - 1) * 0.5f);
    double radius = N * 0.5;
    int flags = WARP_FILL_OUTLIERS | INTER_LINEAR;
    // test linearPolar
    for (int ki = 1; ki <= 5; ki++)
    {
        warpPolar(src, dst, src.size(), center, radius, flags + WARP_POLAR_LINEAR + WARP_INVERSE_MAP);
        warpPolar(dst, src, src.size(), center, radius, flags + WARP_POLAR_LINEAR);

        double psnr = cv::PSNR(in(roi), src(roi));
        EXPECT_LE(25, psnr) << "iteration=" << ki;
    }
    // test logPolar
    src = in.clone();
    for (int ki = 1; ki <= 5; ki++)
    {
        warpPolar(src, dst, src.size(),center, radius, flags + WARP_POLAR_LOG + WARP_INVERSE_MAP );
        warpPolar(dst, src, src.size(),center, radius, flags + WARP_POLAR_LOG);

        double psnr = cv::PSNR(in(roi), src(roi));
        EXPECT_LE(25, psnr) << "iteration=" << ki;
    }

#if 0
    Mat all(N*2+2,N*2+2, src.type(), Scalar(0,0,255));
    in.copyTo(all(Rect(0,0,N,N)));
    src.copyTo(all(Rect(0,N+1,N,N)));
    src.copyTo(all(Rect(N+1,0,N,N)));
    dst.copyTo(all(Rect(N+1,N+1,N,N)));
    imwrite("linearPolar.png", all);
    imshow("input", in); imshow("result", dst); imshow("restore", src); imshow("all", all);
    cv::waitKey();
#endif
}

typedef testing::TestWithParam<int> Imgproc_warpPolar_Inverse;

// the inverse transform of a constant polar image has to be constant up to the angular seam
TEST_P(Imgproc_warpPolar_Inverse, angular_seam)
{
    const int interpolation = GetParam();
    const Mat polar(360, 100, CV_8UC1, Scalar::all(200));
    const Point2f center(100.f, 100.f);
    const double radius = 100;

    for (int fill = 0; fill < 2; fill++)
    {
        Mat dst;
        warpPolar(polar, dst, Size(201, 201), center, radius,
                  interpolation | WARP_POLAR_LINEAR | WARP_INVERSE_MAP | (fill ? (int)WARP_FILL_OUTLIERS : 0));

        // skip the centre and the outer rim, where the kernel leaves the source along the radius
        Mat mask = Mat::zeros(dst.size(), CV_8UC1);
        circle(mask, Point(100, 100), 90, Scalar(255), FILLED);
        circle(mask, Point(100, 100), 4, Scalar(0), FILLED);
        EXPECT_EQ(0, countNonZero((dst != 200) & mask)) << "fill outliers: " << fill;
    }
}

// a sub-matrix has to give the same result as its copy
TEST_P(Imgproc_warpPolar_Inverse, submatrix)
{
    const int interpolation = GetParam();
    Mat big(140, 140, CV_8UC1);
    theRNG().fill(big, RNG::UNIFORM, 0, 256);
    const Rect roi(20, 25, 100, 90);
    const int flags = interpolation | WARP_POLAR_LINEAR | WARP_INVERSE_MAP | WARP_FILL_OUTLIERS;

    Mat dst_roi, dst_copy;
    warpPolar(big(roi), dst_roi, Size(120, 120), Point2f(60.f, 60.f), 60, flags);
    warpPolar(big(roi).clone(), dst_copy, Size(120, 120), Point2f(60.f, 60.f), 60, flags);

    EXPECT_EQ(0, cvtest::norm(dst_roi, dst_copy, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Imgproc_warpPolar_Inverse,
                        testing::Values((int)INTER_NEAREST, (int)INTER_LINEAR, (int)INTER_CUBIC, (int)INTER_LANCZOS4));

TEST(Imgproc_Remap, issue_23562)
{
    cv::RNG rng(17);
    Mat_<float> mapx({3, 3}, {0, 1, 2, 0, 1, 2, 0, 1, 2});
    Mat_<float> mapy({3, 3}, {0, 0, 0, 1, 1, 1, 2, 2, 2});
    for (int cn = 1; cn <= 4; ++cn) {
        Mat src(3, 3, CV_32FC(cn));
        rng.fill(src, cv::RNG::UNIFORM, -1, 1);
        Mat dst = Mat::zeros(3, 3, CV_32FC(cn));
        Mat ref = src.clone();

        remap(src, dst, mapx, mapy, INTER_LINEAR, BORDER_TRANSPARENT);
        ASSERT_EQ(0.0, cvtest::norm(ref, dst, NORM_INF)) << "channels=" << cn;
    }

    mapx = Mat1f({3, 3}, {0, 1, 2, 0, 1, 2, 0, 1, 2});
    mapy = Mat1f({3, 3}, {0, 0, 0, 1, 1, 1, 2, 2, 1.5});
    for (int cn = 1; cn <= 4; ++cn) {
        Mat src = cv::Mat(3, 3, CV_32FC(cn));
        Mat dst = 10 * Mat::ones(3, 3, CV_32FC(cn));
        for(int y = 0; y < 3; ++y) {
            for(int x = 0; x < 3; ++x) {
                for(int k = 0; k < cn; ++k) {
                    src.ptr<float>(y,x)[k] = 10.f * y + x;
                }
            }
        }

        Mat ref = src.clone();
        for(int k = 0; k < cn; ++k) {
            ref.ptr<float>(2,2)[k] = (src.ptr<float>(1, 2)[k] + src.ptr<float>(2, 2)[k]) / 2.f;
        }

        remap(src, dst, mapx, mapy, INTER_LINEAR, BORDER_TRANSPARENT);
        ASSERT_EQ(0.0, cvtest::norm(ref, dst, NORM_INF)) << "channels=" << cn;
    }
}

typedef testing::TestWithParam<tuple<int, int> > Imgproc_RemapManyChannels;

TEST_P(Imgproc_RemapManyChannels, linear)
{
    RNG& rng = theRNG();
    const int channels = get<0>(GetParam());
    const int border = get<1>(GetParam());
    Mat storage(29, 41, CV_MAKETYPE(CV_32F, channels));
    rng.fill(storage, RNG::UNIFORM, -1.f, 1.f);
    Mat src = storage(Rect(2, 3, 35, 23));
    Mat mapx(19, 37, CV_32F), mapy(mapx.size(), CV_32F), fixed, fractions;
    rng.fill(mapx, RNG::UNIFORM, -2.f, 37.f);
    rng.fill(mapy, RNG::UNIFORM, -2.f, 25.f);
    convertMaps(mapx, mapy, fixed, fractions, CV_16SC2);
    Mat outputStorage(23, 43, src.type());
    outputStorage.reshape(1).setTo(0.17);
    Mat actual = outputStorage(Rect(3, 2, mapx.cols, mapx.rows));
    const Scalar fill(0.13, 0.29, -0.41, 0.53);
    remap(src, actual, fixed, fractions, INTER_LINEAR, border, fill);
    for (int channel = 0; channel < channels; ++channel)
    {
        Mat plane, expected(mapx.size(), CV_32F, Scalar(0.17)), result;
        extractChannel(src, plane, channel);
        remap(plane, expected, fixed, fractions, INTER_LINEAR, border, Scalar(fill[channel & 3]));
        extractChannel(actual, result, channel);
        EXPECT_LE(cvtest::norm(expected, result, NORM_INF), 2e-6) << "channel=" << channel;
    }
}

INSTANTIATE_TEST_CASE_P(ImgProc, Imgproc_RemapManyChannels, testing::Combine(
    testing::Values(5, 7, 9, 20, 31, 33, CV_CN_MAX),
    testing::Values((int)BORDER_CONSTANT, (int)BORDER_REPLICATE, (int)BORDER_REFLECT,
                    (int)BORDER_REFLECT_101, (int)BORDER_WRAP, (int)BORDER_TRANSPARENT)));

TEST(Imgproc_Remap, cubic_c1_border_transparent_preserves_edge_dst)
{
    Mat src(5, 5, CV_32FC1);
    randu(src, Scalar::all(-1), Scalar::all(1));

    Mat_<float> mapx(3, 3, -1.f);
    Mat_<float> mapy(3, 3, -1.f);
    Mat dst(3, 3, CV_32FC1, Scalar::all(123));
    Mat ref = dst.clone();

    remap(src, dst, mapx, mapy, INTER_CUBIC, BORDER_TRANSPARENT);
    ASSERT_EQ(0.0, cvtest::norm(ref, dst, NORM_INF));
}

TEST(Imgproc_Remap, bilinear_c1_16bit_fixed_map_sample_order)
{
    const Size srcSize(64, 16), dstSize(32, 8);
    const ushort fxy = (24 << INTER_BITS) | 8; // x = 1/4, y = 3/4

    Mat map1(dstSize, CV_16SC2), map2(dstSize, CV_16UC1, Scalar::all(fxy));
    for (int y = 0; y < dstSize.height; ++y)
    {
        for (int x = 0; x < dstSize.width; ++x)
            map1.at<Vec2s>(y, x) = Vec2s((short)(2 + x), (short)(2 + y));
    }

    for (int type : {CV_16SC1, CV_16UC1})
    {
        Mat src(srcSize, type), dst;
        for (int y = 0; y < src.rows; ++y)
        {
            for (int x = 0; x < src.cols; ++x)
            {
                const int value = y * 128 + x * 32 + (type == CV_16SC1 ? -2000 : 2000);
                if (type == CV_16SC1)
                    src.at<short>(y, x) = (short)value;
                else
                    src.at<ushort>(y, x) = (ushort)value;
            }
        }

        remap(src, dst, map1, map2, INTER_LINEAR);
        for (int y = 0; y < dst.rows; ++y)
        {
            for (int x = 0; x < dst.cols; ++x)
            {
                const Vec2s xy = map1.at<Vec2s>(y, x);
                const int expected = xy[1] * 128 + xy[0] * 32 + 104 +
                                     (type == CV_16SC1 ? -2000 : 2000);
                if (type == CV_16SC1)
                    EXPECT_EQ(expected, dst.at<short>(y, x));
                else
                    EXPECT_EQ(expected, dst.at<ushort>(y, x));
            }
        }
    }
}

typedef testing::TestWithParam<tuple<int, int, Size, int, int> > Imgproc_WarpManyChannels;

TEST_P(Imgproc_WarpManyChannels, cubic_lanczos_many_channels)
{
    RNG& rng = theRNG();
    const int depth = get<0>(GetParam());
    const int channels = get<1>(GetParam());
    const Size size = get<2>(GetParam());
    const int interpolation = get<3>(GetParam());
    const int border = get<4>(GetParam());
    SCOPED_TRACE(depth);
    SCOPED_TRACE(channels);
    SCOPED_TRACE(interpolation);
    SCOPED_TRACE(border);
    Mat storage(size.height + 4, size.width + 6, CV_MAKETYPE(depth, channels));
    const double low = depth == CV_16S ? -32768. : 0.;
    const double high = depth == CV_8U ? 256. : depth == CV_16U ? 65536. : depth == CV_16S ? 32768. : 64.;
    rng.fill(storage, RNG::UNIFORM, low, high);
    Mat src = storage(Rect(2, 1, size.width, size.height));
    const Size outputSize(11, 9);
    Mat affine = getRotationMatrix2D(Point2f(3.5f, 4.5f), 17., 1.1);
    Mat perspective = Mat::eye(3, 3, CV_64F);
    affine.copyTo(perspective.rowRange(0, 2));
    perspective.at<double>(2, 0) = 0.001;
    Mat mapx(outputSize, CV_32F), mapy(outputSize, CV_32F), fixed, fractions;
    rng.fill(mapx, RNG::UNIFORM, -5.f, float(size.width + 5));
    rng.fill(mapy, RNG::UNIFORM, -5.f, float(size.height + 5));
    convertMaps(mapx, mapy, fixed, fractions, CV_16SC2);
    const Scalar fill(3., 11., 29., 47.);
    for (int operation = 0; operation < 5; ++operation)
    {
        SCOPED_TRACE(operation);
        const auto warp = [&](const Mat& input, Mat& output, const Scalar& value) {
            if (operation == 0)
                warpAffine(input, output, affine, outputSize, interpolation | WARP_INVERSE_MAP, border, value);
            else if (operation == 1)
                warpPerspective(input, output, perspective, outputSize, interpolation, border, value);
            else if (operation == 2)
                remap(input, output, mapx, mapy, interpolation, border, value);
            else if (operation == 3)
                remap(input, output, fixed, fractions, interpolation, border, value);
            else
                remap(input, output, mapx, mapy, interpolation | WARP_RELATIVE_MAP, border, value);
        };
        Mat resultStorage(outputSize.height + 3, outputSize.width + 4, src.type());
        resultStorage.reshape(1).setTo(17.);
        Mat result = resultStorage(Rect(1, 2, outputSize.width, outputSize.height));
        warp(src, result, fill);
        for (int channel = 0; channel < channels; ++channel)
        {
            Mat plane, referenceInput, expected(outputSize, CV_MAKETYPE(depth, 2), Scalar::all(17.));
            extractChannel(src, plane, channel);
            const Mat planes[] = {plane, plane};
            merge(planes, 2, referenceInput);
            warp(referenceInput, expected, Scalar::all(fill[channel & 3]));
            Mat expectedPlane, actualPlane;
            extractChannel(expected, expectedPlane, 0);
            extractChannel(result, actualPlane, channel);
            const double tolerance = depth == CV_32F || depth == CV_64F ? 3e-5 : 1.;
            ASSERT_LE(cvtest::norm(expectedPlane, actualPlane, NORM_INF), tolerance) << "channel=" << channel;
        }
    }
}

INSTANTIATE_TEST_CASE_P(ImgProc, Imgproc_WarpManyChannels, testing::Combine(
    testing::Values(CV_8U, CV_16U, CV_16S, CV_32F, CV_64F),
    testing::Values(5, 9, 20, CV_CN_MAX),
    testing::Values(Size(1, 1), Size(17, 13)),
    testing::Values(INTER_CUBIC, INTER_LANCZOS4),
    testing::Values(BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101,
                    BORDER_WRAP, BORDER_TRANSPARENT)));

typedef testing::TestWithParam<tuple<int, int>> Imgproc_CubicTightChannelStorage;

TEST_P(Imgproc_CubicTightChannelStorage, cubic_tight_channel_storage)
{
    RNG& rng = theRNG();
    const int depth = get<0>(GetParam());
    const int channels = get<1>(GetParam());
    const size_t bytes = 4*4*channels*CV_ELEM_SIZE1(depth);
#if defined(__linux__) || defined(__APPLE__)
    // Place the final pixel against an inaccessible page to catch SIMD overreads.
    const long pageSize = sysconf(_SC_PAGESIZE);
    ASSERT_GE(pageSize, static_cast<long>(bytes));
    void* mapping = mmap(nullptr, 2*pageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    ASSERT_NE(MAP_FAILED, mapping);
    const Ptr<void> storage(mapping, [pageSize](void* address) { munmap(address, 2*pageSize); });
    uchar* boundary = static_cast<uchar*>(mapping) + pageSize;
    ASSERT_EQ(0, mprotect(boundary, pageSize, PROT_NONE));
    uchar* data = boundary - bytes;
#else
    std::vector<uchar> storage(bytes);
    uchar* data = storage.data();
#endif
    Mat src(4, 4, CV_MAKETYPE(depth, channels), data), result;
    rng.fill(src, RNG::UNIFORM, 0., 64.);
    Mat mapx(1, 1, CV_32F, Scalar(1.25)), mapy = mapx.clone();
    remap(src, result, mapx, mapy, INTER_CUBIC);
    for (int channel = 0; channel < channels; ++channel)
    {
        Mat plane, referenceInput, expected, actual;
        extractChannel(src, plane, channel);
        const Mat planes[] = {plane, plane};
        merge(planes, 2, referenceInput);
        remap(referenceInput, expected, mapx, mapy, INTER_CUBIC);
        extractChannel(expected, plane, 0);
        extractChannel(result, actual, channel);
        EXPECT_LE(cvtest::norm(plane, actual, NORM_INF), 1.) << "channel=" << channel;
    }
}

INSTANTIATE_TEST_CASE_P(ImgProc, Imgproc_CubicTightChannelStorage, testing::Combine(
    testing::Values(CV_8U, CV_16U, CV_16S), testing::Values(5, 9, 20)));

typedef testing::TestWithParam<int> Imgproc_CubicChannelConsistency;

TEST_P(Imgproc_CubicChannelConsistency, single_tap)
{
    const int channels = GetParam();
    Mat src = Mat::zeros(4, 4, CV_MAKETYPE(CV_8U, channels));
    std::fill_n(src.ptr<uchar>(1) + channels, channels, uchar(68));
    const Mat map(1, 1, CV_32FC2, Scalar(1.25, 1.25));
    Mat dst;
    remap(src, dst, map, noArray(), INTER_CUBIC);

    // A single nonzero tap gives 68 * (225/256)^2, which rounds to 53.
    const Mat expected(1, channels, CV_8U, Scalar(53));
    EXPECT_EQ(0., cvtest::norm(expected, dst.reshape(1), NORM_INF));
}

TEST_P(Imgproc_CubicChannelConsistency, near_rounding_tie)
{
    const int channels = GetParam();
    const Mat_<uchar> plane({4, 4}, {66, 52, 87, 206,
                                   160, 249, 235, 41,
                                   35, 214, 37, 142,
                                   159, 242, 238, 226});
    Mat src, dst;
    merge(std::vector<Mat>(channels, plane), src);
    const Mat map(1, 1, CV_32FC2, Scalar(0x1.ce788p0, 0x1.de6fp0));
    remap(src, dst, map, noArray(), INTER_CUBIC);

    double lo, hi;
    minMaxLoc(dst.reshape(1), &lo, &hi);
    EXPECT_EQ(lo, hi);
}

INSTANTIATE_TEST_CASE_P(ImgProc, Imgproc_CubicChannelConsistency, testing::Values(5, 9, 12));

typedef testing::TestWithParam<int> Imgproc_CubicPeriodicCoordinates;

TEST_P(Imgproc_CubicPeriodicCoordinates, accuracy)
{
    const int type = GetParam();
    const float coordinates[] = {33.f, 33.25f, -33.f, -33.25f, 1048576.25f, -1048576.25f,
                                 2147483648.f, -2147483648.f, 1e10f, -1e10f,
                                 std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
    for (Size size : {Size(4, 3), Size(1, 1)})
    for (int border : {BORDER_WRAP, BORDER_REFLECT, BORDER_REFLECT_101})
    {
        SCOPED_TRACE(size);
        SCOPED_TRACE(border);
        Mat wide(size, CV_MAKETYPE(CV_32F, CV_MAT_CN(type))), src;
        for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x)
        for (int channel = 0; channel < wide.channels(); ++channel)
            wide.ptr<float>(y)[x*wide.channels() + channel] = float(y*8 + x + channel);
        wide.convertTo(src, CV_MAT_DEPTH(type));
        const auto reduce = [border](float coordinate, int length) {
            const int bigSize = std::max(length, 16);
            const float minCoord = float(-bigSize);
            const float maxCoord = float(bigSize*2);
            coordinate = std::clamp(coordinate, minCoord, maxCoord);
            if (length == 1)
                return 0.f;
            const double period = border == BORDER_WRAP ? double(length) :
                                  2.*(length - (border == BORDER_REFLECT_101));
            return float(std::fmod(double(coordinate), period));
        };
        for (float coordinate : coordinates)
        for (int axis = 0; axis < 2; ++axis)
        {
            SCOPED_TRACE(coordinate);
            SCOPED_TRACE(axis);
            const float x = axis == 0 ? coordinate : 1.25f;
            const float y = axis == 1 ? coordinate : 1.25f;
            Mat mapx(1, 1, CV_32F, Scalar(x)), mapy(1, 1, CV_32F, Scalar(y));
            Mat expectedX(1, 1, CV_32F, Scalar(reduce(x, size.width)));
            Mat expectedY(1, 1, CV_32F, Scalar(reduce(y, size.height)));
            Mat expected;
            remap(src, expected, expectedX, expectedY, INTER_CUBIC, border);
            for (int operation = 0; operation < 3; ++operation)
            {
                SCOPED_TRACE(operation);
                Mat actual;
                if (operation == 0)
                    remap(src, actual, mapx, mapy, INTER_CUBIC, border);
                else if (operation == 1)
                {
                    Mat transform = Mat_<double>({2, 3}, {1., 0., x, 0., 1., y});
                    warpAffine(src, actual, transform, Size(1, 1), INTER_CUBIC | WARP_INVERSE_MAP, border);
                }
                else
                {
                    Mat transform = Mat_<double>({3, 3}, {1., 0., x, 0., 1., y, 0., 0., 1.});
                    warpPerspective(src, actual, transform, Size(1, 1), INTER_CUBIC | WARP_INVERSE_MAP, border);
                }
                EXPECT_LE(cvtest::norm(expected, actual, NORM_INF), 1e-5);
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(ImgProc, Imgproc_CubicPeriodicCoordinates, testing::Values(
    CV_8UC(5), CV_16UC(5), CV_16SC(5), CV_32FC(5), CV_64FC(5), CV_32FC(9),
    CV_16FC(1), CV_16FC(2), CV_16FC(3), CV_16FC(4), CV_16FC(5), CV_16FC(9)));

typedef testing::TestWithParam<int> Imgproc_CubicOutsideSource;

TEST_P(Imgproc_CubicOutsideSource, constant_and_transparent)
{
    const int type = GetParam();
    const int width = 33;
    Mat src(8, 8, type), result(1, width, type);
    src.reshape(1).setTo(64);
    if (CV_MAT_DEPTH(type) != CV_8U)
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        src.row(0).reshape(1).setTo(nan);
        src.col(0).reshape(1).setTo(nan);
    }

    for (float outside : {-2.75f, std::numeric_limits<float>::quiet_NaN()})
    for (bool mixed : {false, true})
    {
        SCOPED_TRACE(outside);
        SCOPED_TRACE(mixed);
        // Exercise whole SIMD batches and the final partial batch. At -2.75 the last
        // tap is at -1 along one axis. NaN must also produce a border sample.
        Mat mapx(1, width, CV_32F, Scalar(outside)), mapy(1, width, CV_32F, Scalar(4.25));
        for (int x = 1; x < width; x += 2)
        {
            mapx.at<float>(x) = 4.25f;
            mapy.at<float>(x) = outside;
        }
        if (mixed)
            mapx.at<float>(0) = 4.25f;

        for (int border : {BORDER_CONSTANT, BORDER_TRANSPARENT})
        {
            SCOPED_TRACE(border);
            for (int x = 0; x < width; ++x)
                result.col(x).reshape(1).setTo(17 + x);
            remap(src, result, mapx, mapy, INTER_CUBIC, border, Scalar::all(91));

            Mat values;
            result.reshape(1).convertTo(values, CV_64F);
            for (int x = 0; x < width; ++x)
            {
                const double expected = mixed && x == 0 ? 64. : (border == BORDER_CONSTANT ? 91. : 17. + x);
                for (int c = 0; c < result.channels(); ++c)
                    EXPECT_EQ(expected, values.at<double>(x*result.channels() + c)) << "x=" << x;
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(ImgProc, Imgproc_CubicOutsideSource,
                        testing::Values(CV_64FC1, CV_64FC(5), CV_32FC1, CV_8UC1));

TEST(Imgproc_Warp, cubic_nonfinite_coordinates)
{
    Mat src(4, 4, CV_32FC(5)), result(1, 3, CV_32FC(5));
    src.reshape(1).setTo(1.f);
    Mat mapx = Mat_<float>({1, 3}, {std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::infinity(),
                                   -std::numeric_limits<float>::infinity()});
    Mat mapy(1, 3, CV_32F, Scalar(1.25));
    result.reshape(1).setTo(0.75);
    remap(src, result, mapx, mapy, INTER_CUBIC, BORDER_TRANSPARENT);
    Mat expected(result.size(), result.type());
    expected.reshape(1).setTo(0.75);
    EXPECT_EQ(cvtest::norm(expected, result, NORM_INF), 0.);
    remap(src, result, mapx, mapy, INTER_CUBIC, BORDER_CONSTANT, Scalar::all(0.25));
    expected.reshape(1).setTo(0.25);
    EXPECT_EQ(cvtest::norm(expected, result, NORM_INF), 0.);
}

TEST(Imgproc_Warp, float16_interpolation)
{
    RNG& rng = theRNG();
    for (int channels : {1, 2, 3, 4, 5, 9, 20, 33, CV_CN_MAX})
    for (Size size : {Size(1, 1), Size(71, 53)})
    for (int interpolation : {INTER_LINEAR, INTER_CUBIC, INTER_LANCZOS4})
    for (int border : {BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101,
                       BORDER_WRAP, BORDER_TRANSPARENT})
    {
        SCOPED_TRACE(channels);
        SCOPED_TRACE(interpolation);
        SCOPED_TRACE(border);
        Mat wideStorage(size.height + 3, size.width + 5, CV_MAKETYPE(CV_32F, channels)), storage;
        rng.fill(wideStorage, RNG::UNIFORM, -1.f, 1.f);
        wideStorage.convertTo(storage, CV_16F);
        Mat src = storage(Rect(2, 1, size.width, size.height)), wide;
        src.convertTo(wide, CV_32F);
        const Size outputSize(19, 13);
        Mat affine = getRotationMatrix2D(Point2f(7.5f, 5.5f), 17., 1.1);
        Mat perspective = Mat::eye(3, 3, CV_64F);
        affine.copyTo(perspective.rowRange(0, 2));
        perspective.at<double>(2, 0) = 0.001;
        Mat mapx(outputSize, CV_32F), mapy(outputSize, CV_32F), fixed, fractions, combined;
        rng.fill(mapx, RNG::UNIFORM, -2.f, float(size.width + 2));
        rng.fill(mapy, RNG::UNIFORM, -2.f, float(size.height + 2));
        // Far C1-C4 cubic coordinates use the periodic oracle above instead of the clamping float32 kernels.
        if (interpolation != INTER_CUBIC || channels > 4)
        {
            mapx.at<float>(0, 0) = 1370.25f;
            mapy.at<float>(0, 0) = -937.5f;
        }
        convertMaps(mapx, mapy, fixed, fractions, CV_16SC2);
        const Mat maps[] = {mapx, mapy};
        merge(maps, 2, combined);
        for (int operation = 0; operation < 7; ++operation)
        {
            SCOPED_TRACE(operation);
            const Scalar fill(0.125, 0.25, 0.5, 0.75);
            const auto warp = [&](const Mat& input, Mat& output, int borderMode) {
                if (operation <= 1)
                    warpAffine(input, output, affine, outputSize,
                               interpolation | (operation == 1 ? WARP_INVERSE_MAP : 0), borderMode, fill);
                else if (operation == 2)
                    warpPerspective(input, output, perspective, outputSize, interpolation, borderMode, fill);
                else if (operation == 3)
                    remap(input, output, mapx, mapy, interpolation, borderMode, fill);
                else if (operation == 4)
                    remap(input, output, fixed, fractions, interpolation, borderMode, fill);
                else if (operation == 5)
                    remap(input, output, combined, Mat(), interpolation, borderMode, fill);
                else
                    remap(input, output, mapx, mapy, interpolation | WARP_RELATIVE_MAP, borderMode, fill);
            };
            Mat resultStorage(outputSize.height + 2, outputSize.width + 4, src.type());
            resultStorage.reshape(1).setTo(0.125);
            Mat result = resultStorage(Rect(1, 1, outputSize.width, outputSize.height));
            Mat expected(outputSize, wide.type());
            expected.reshape(1).setTo(0.125);
            warp(src, result, border);
            warp(wide, expected, border);
            ASSERT_EQ(result.type(), src.type());
            Mat rounded, reference, actual;
            expected.convertTo(rounded, CV_16F);
            rounded.convertTo(reference, CV_32F);
            result.convertTo(actual, CV_32F);
            if (interpolation == INTER_LINEAR && border == BORDER_TRANSPARENT && operation != 4 &&
                (channels == 1 || channels == 3 || channels == 4))
            {
                // The float32 transparent fast-path issue is tracked in #29412; partial borders are tested separately.
                Mat interior(size, CV_32F, Scalar(0)), support;
                if (size.width > 2 && size.height > 2)
                    interior(Rect(1, 1, size.width - 2, size.height - 2)).setTo(1.f);
                warp(interior, support, BORDER_CONSTANT);
                Mat valid = support == 1.f;
                if (countNonZero(valid))
                    ASSERT_LE(cv::norm(actual, reference, NORM_INF, valid), 1./1024.);
            }
            else
                ASSERT_LE(cvtest::norm(actual, reference, NORM_INF), 1./1024.);
        }
        Mat unchanged;
        src.convertTo(unchanged, CV_32F);
        ASSERT_EQ(cvtest::norm(wide, unchanged, NORM_INF), 0.);
    }
}

TEST(Imgproc_Warp, float16_tight_channel_storage)
{
    for (int interpolation : {INTER_LINEAR, INTER_CUBIC, INTER_LANCZOS4})
    {
        const int side = interpolation == INTER_LANCZOS4 ? 8 : 4;
        const float coordinate = interpolation == INTER_LANCZOS4 ? 3.25f : interpolation == INTER_CUBIC ? 1.25f : 2.25f;
        std::vector<hfloat> storage(side*side*5), output(5);
        for (size_t i = 0; i < storage.size(); ++i)
            storage[i] = hfloat(float(i%137 + 1)/137.f);
        Mat src(side, side, CV_16FC(5), storage.data()), result(1, 1, CV_16FC(5), output.data());
        Mat mapx(1, 1, CV_32F, Scalar(coordinate)), mapy = mapx.clone();
        remap(src, result, mapx, mapy, interpolation);
        ASSERT_EQ(result.data, reinterpret_cast<uchar*>(output.data()));
        for (int channel = 0; channel < 5; ++channel)
        {
            Mat plane, referenceInput, expected, actual, reference;
            extractChannel(src, plane, channel);
            const Mat planes[] = {plane, plane};
            merge(planes, 2, referenceInput);
            remap(referenceInput, expected, mapx, mapy, interpolation);
            extractChannel(expected, plane, 0);
            plane.convertTo(reference, CV_32F);
            extractChannel(result, plane, channel);
            plane.convertTo(actual, CV_32F);
            EXPECT_LE(cvtest::norm(reference, actual, NORM_INF), 1./1024.);
        }
    }
}

typedef testing::TestWithParam<tuple<int, int>> Imgproc_RemapHalfRGB;

TEST_P(Imgproc_RemapHalfRGB, tight_footprint)
{
    const int interpolation = get<0>(GetParam());
    const int mapType = get<1>(GetParam());
    const int side = interpolation == INTER_LINEAR ? 2 : interpolation == INTER_CUBIC ? 4 : 8;
    const size_t samples = 3*side*side;
    std::vector<hfloat> source(samples);
    hfloat* pixels = source.data();
#if defined(__linux__) || defined(__APPLE__)
    const long pageSize = sysconf(_SC_PAGESIZE);
    ASSERT_GE(pageSize, static_cast<long>(samples*sizeof(hfloat)));
    void* mapping = mmap(nullptr, 2*pageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    ASSERT_NE(MAP_FAILED, mapping);
    const Ptr<void> storage(mapping, [pageSize](void* address) { munmap(address, 2*pageSize); });
    uchar* boundary = static_cast<uchar*>(mapping) + pageSize;
    ASSERT_EQ(0, mprotect(boundary, pageSize, PROT_NONE));
    pixels = reinterpret_cast<hfloat*>(boundary) - samples;
#endif

    // The source is exactly one footprint and its final row ends at the guard page.
    for (size_t i = 0; i < samples; ++i)
        pixels[i] = hfloat(float(4*(i/3) + i%3)/256.f);
    const Mat src(side, side, CV_16FC3, pixels);
    const int center = side/2 - 1;
    // Eight destinations also exercise the wide-load guard on this two-pixel RGB row.
    const int width = interpolation == INTER_LINEAR ? 8 : 1;
    const Mat mapX(1, width, CV_32F, Scalar(center + 0.25)), mapY(1, width, CV_32F, Scalar(center + 0.5));
    Mat map1 = mapX, map2 = mapY;
    if (mapType != CV_32FC1)
        convertMaps(mapX, mapY, map1, map2, mapType);

    std::vector<hfloat> output(3*width + 1, hfloat(23.f));
    Mat dst(1, width, CV_16FC3, output.data());
    remap(src, dst, map1, map2, interpolation);
    ASSERT_EQ(dst.data, reinterpret_cast<uchar*>(output.data()));
    EXPECT_EQ(23.f, float(output.back()));

    Mat wide, expected, rounded, actual;
    src.convertTo(wide, CV_32F);
    remap(wide, expected, map1, map2, interpolation);
    expected.convertTo(rounded, CV_16F);
    rounded.convertTo(expected, CV_32F);
    dst.convertTo(actual, CV_32F);
    EXPECT_LE(cvtest::norm(expected, actual, NORM_INF), 1./1024.);
}

INSTANTIATE_TEST_CASE_P(ImgProc, Imgproc_RemapHalfRGB,
                        testing::Combine(testing::Values(INTER_LINEAR, INTER_CUBIC, INTER_LANCZOS4),
                                         testing::Values(CV_32FC1, CV_32FC2, CV_16SC2)));

typedef testing::TestWithParam<tuple<int, int, int>> Imgproc_RemapHalfRGBBlocks;

TEST_P(Imgproc_RemapHalfRGBBlocks, mixed_footprints_and_tail)
{
    const int interpolation = get<0>(GetParam());
    const int mapType = get<1>(GetParam());
    const int border = get<2>(GetParam());
    Mat wider(13, 18, CV_32FC3), halfStorage;
    theRNG().fill(wider, RNG::UNIFORM, -1.f, 1.f);
    wider.convertTo(halfStorage, CV_16F);
    const Mat half = halfStorage(Rect(1, 2, 16, 10));
    Mat wide;
    half.convertTo(wide, CV_32F);

    const int width = 27;
    Mat mapX(1, width, CV_32F), mapY(1, width, CV_32F, Scalar(2.75));
    for (int x = 0; x < width; ++x)
        mapX.at<float>(x) = 1.25f + x%9;
    // Complete block, mixed block, right-edge block, then a three-pixel tail.
    mapX.at<float>(8) = -0.75f;
    mapX.at<float>(13) = mapType == CV_16SC2 ? -4.f : std::numeric_limits<float>::quiet_NaN();
    mapX.at<float>(21) = 14.25f;
    mapX.at<float>(26) = 15.25f;
    Mat map1 = mapX, map2 = mapY;
    if (mapType != CV_32FC1)
        convertMaps(mapX, mapY, map1, map2, mapType);

    Mat expected(1, width, CV_32FC3), result;
    theRNG().fill(expected, RNG::UNIFORM, -1.f, 1.f);
    expected.convertTo(result, CV_16F);
    // The legacy FP32 transparent linear path has different partial-border behavior.
    const Mat& referenceSource = interpolation == INTER_LINEAR && border == BORDER_TRANSPARENT ? half : wide;
    result.convertTo(expected, referenceSource.depth());
    const Scalar fill(0.25, -0.5, 0.75);
    remap(half, result, map1, map2, interpolation, border, fill);
    for (int x = 0; x < width; ++x)
    {
        const Rect one(x, 0, 1, 1);
        Mat dst = expected(one);
        remap(referenceSource, dst, map1(one), map2.empty() ? Mat() : map2(one), interpolation, border, fill);
    }

    Mat rounded, observed;
    expected.convertTo(rounded, CV_16F);
    rounded.convertTo(expected, CV_32F);
    result.convertTo(observed, CV_32F);
    EXPECT_LE(cvtest::norm(expected, observed, NORM_INF), 1./1024.);
}

INSTANTIATE_TEST_CASE_P(ImgProc, Imgproc_RemapHalfRGBBlocks,
                        testing::Combine(testing::Values(INTER_LINEAR, INTER_CUBIC),
                                         testing::Values(CV_32FC1, CV_32FC2, CV_16SC2),
                                         testing::Values(BORDER_CONSTANT, BORDER_TRANSPARENT)));

TEST(Imgproc_Remap, bilinear_half_rgb_fixed_relative_offsets)
{
    Mat wide(31, 275, CV_32FC3), half;
    theRNG().fill(wide, RNG::UNIFORM, -1.f, 1.f);
    wide.convertTo(half, CV_16F);
    half.convertTo(wide, CV_32F);

    const Size outputSize(273, 29);
    const Mat mapX(outputSize, CV_32F, Scalar(0.25)), mapY(outputSize, CV_32F, Scalar(0.5));
    Mat fixed, fractions, expected, actual;
    convertMaps(mapX, mapY, fixed, fractions, CV_16SC2);
    const int interpolation = INTER_LINEAR | WARP_RELATIVE_MAP;
    remap(wide, expected, fixed, fractions, interpolation);
    remap(half, actual, fixed, fractions, interpolation);
    Mat expectedHalf;
    expected.convertTo(expectedHalf, CV_16F);
    expectedHalf.convertTo(expected, CV_32F);
    Mat actualWide;
    actual.convertTo(actualWide, CV_32F);
    EXPECT_LE(cvtest::norm(expected, actualWide, NORM_INF), 1./1024.);
}

TEST(Imgproc_Warp, float16_linear_transparent)
{
    for (int channels : {1, 3, 4})
    {
        Mat wide(2, 2, CV_MAKETYPE(CV_32F, channels)), src;
        for (int row = 0; row < 2; ++row)
        for (int column = 0; column < 2; ++column)
        for (int channel = 0; channel < channels; ++channel)
            wide.ptr<float>(row, column)[channel] = float(1 + row*2 + column) + channel/8.f;
        wide.convertTo(src, CV_16F);
        Mat mapx = Mat_<float>({1, 5}, {0.5f, 1.5f, -0.5f, 2.f, 0.5f});
        Mat mapy = Mat_<float>({1, 5}, {0.5f, 0.5f, 0.f, 0.f, 1.5f});
        Mat dst(1, 5, src.type());
        dst.reshape(1).setTo(0.125);
        remap(src, dst, mapx, mapy, INTER_LINEAR, BORDER_TRANSPARENT);
        const float expected[] = {2.5f, 3.f, 0.125f, 0.125f, 3.5f};
        for (int column = 0; column < 5; ++column)
        for (int channel = 0; channel < channels; ++channel)
            EXPECT_EQ(float(dst.ptr<hfloat>(0, column)[channel]),
                      expected[column] + (column == 2 || column == 3 ? 0.f : channel/8.f));
        Mat uninitialized, center(1, 1, CV_32F, Scalar(0.5));
        remap(src, uninitialized, center, center, INTER_LINEAR, BORDER_TRANSPARENT);
        for (int channel = 0; channel < channels; ++channel)
            EXPECT_EQ(float(uninitialized.ptr<hfloat>()[channel]), 2.5f + channel/8.f);
    }
    Mat unit(1, 1, CV_16F, Scalar(1)), dst(1, 1, CV_16F, Scalar(0.125));
    Mat mapx(1, 1, CV_32F, Scalar(0.5)), mapy(1, 1, CV_32F, Scalar(0));
    remap(unit, dst, mapx, mapy, INTER_LINEAR, BORDER_TRANSPARENT);
    EXPECT_EQ(float(dst.at<hfloat>(0, 0)), 1.f);
}

TEST(Imgproc_Warp, float16_linear_extreme_coordinates)
{
    Mat wide = Mat_<float>({2, 3}, {1.f, 2.f, 4.f, 1.f, 2.f, 4.f}), src;
    wide.convertTo(src, CV_16F);
    Mat mapx = Mat_<float>({1, 9}, {1e7f, 1e7f + 1.f, -1e7f, -1e7f - 1.f, 1e10f,
                                   std::numeric_limits<float>::max(), std::numeric_limits<float>::infinity(),
                                   -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()});
    Mat mapy(mapx.size(), CV_32F, Scalar(0)), dst(mapx.size(), CV_16F);
    const float reflected[] = {2, 1, 4, 2, 2, 1, 1, 1, 1};
    const float reflected101[] = {1, 2, 1, 2, 1, 1, 1, 1, 1};
    const float wrapped[] = {2, 4, 4, 2, 2, 1, 1, 1, 1};
    const float replicated[] = {4, 4, 1, 1, 4, 4, 4, 1, 1};
    for (int border : {BORDER_CONSTANT, BORDER_TRANSPARENT, BORDER_REPLICATE,
                       BORDER_REFLECT, BORDER_REFLECT_101, BORDER_WRAP})
    {
        dst.setTo(0.75);
        remap(src, dst, mapx, mapy, INTER_LINEAR, border, Scalar(0.25));
        for (int column = 0; column < mapx.cols; ++column)
        {
            const float expected = border == BORDER_CONSTANT ? 0.25f : border == BORDER_TRANSPARENT ? 0.75f :
                                   border == BORDER_REPLICATE ? replicated[column] :
                                   border == BORDER_REFLECT ? reflected[column] :
                                   border == BORDER_REFLECT_101 ? reflected101[column] : wrapped[column];
            EXPECT_EQ(float(dst.at<hfloat>(0, column)), expected) << "border=" << border << " column=" << column;
        }
    }
    Mat matrix = Mat::eye(3, 3, CV_32F);
    matrix.row(2).setTo(0.f);
    warpPerspective(src, dst, matrix, mapx.size(), INTER_LINEAR | WARP_INVERSE_MAP, BORDER_CONSTANT, Scalar(0.25));
    for (int column = 0; column < dst.cols; ++column)
        EXPECT_EQ(float(dst.at<hfloat>(0, column)), 0.25f);
}

TEST(Imgproc_Warp, per_channel_border_values)
{
    RNG& rng = theRNG();
    for (int depth : {CV_8U, CV_16U, CV_16S, CV_32F, CV_64F, CV_16F})
    for (int channels : {1, 2, 3, 4, 5, 9, 20, CV_CN_MAX})
    for (int interpolation : {INTER_NEAREST, INTER_LINEAR, INTER_CUBIC, INTER_LANCZOS4})
    {
        if (depth == CV_16F && interpolation == INTER_NEAREST)
            continue;
        SCOPED_TRACE(depth);
        SCOPED_TRACE(channels);
        SCOPED_TRACE(interpolation);
        const bool floating = depth == CV_32F || depth == CV_64F || depth == CV_16F;
        Mat wide(17, 23, CV_MAKETYPE(CV_32F, channels)), storage;
        rng.fill(wide, RNG::UNIFORM, 0.f, floating ? 1.f : 255.f);
        wide.convertTo(storage, depth);
        Mat src = storage(Rect(2, 1, 17, 13));
        Mat valueStorage(channels, 2, CV_64F);
        for (int channel = 0; channel < channels; ++channel)
            valueStorage.at<double>(channel, 0) = floating ? channel/137. - 0.25 : channel*13. - 17.;
        Mat values = valueStorage.col(0);
        const Size outputSize(11, 9);
        Mat affine = getRotationMatrix2D(Point2f(3.5f, 4.5f), 17., 1.1);
        Mat perspective = Mat::eye(3, 3, CV_64F);
        affine.copyTo(perspective.rowRange(0, 2));
        perspective.at<double>(2, 0) = 0.001;
        Mat mapx(outputSize, CV_32F), mapy(outputSize, CV_32F), fixed, fractions;
        rng.fill(mapx, RNG::UNIFORM, -5.f, 22.f);
        rng.fill(mapy, RNG::UNIFORM, -5.f, 18.f);
        convertMaps(mapx, mapy, fixed, fractions, CV_16SC2, interpolation == INTER_NEAREST);
        for (int operation = 0; operation < 5; ++operation)
        {
            SCOPED_TRACE(operation);
            const Mat& firstMap = operation == 3 ? fixed : mapx;
            const Mat& secondMap = operation == 3 ? fractions : mapy;
            const int flags = interpolation | (operation == 4 ? WARP_RELATIVE_MAP : 0);
            // Fix the reference grid to avoid HAL float-map rounding differences.
            const bool fixedReference = channels > 4 && operation >= 2 &&
                                        (interpolation == INTER_NEAREST || interpolation == INTER_LINEAR);
            const Mat& referenceMap1 = fixedReference ? fixed : firstMap;
            const Mat& referenceMap2 = fixedReference ? fractions : secondMap;
            const auto scalarWarp = [&](const Mat& input, Mat& output, const Scalar& fill) {
                if (operation == 0)
                    warpAffine(input, output, affine, outputSize, interpolation | WARP_INVERSE_MAP, BORDER_CONSTANT, fill);
                else if (operation == 1)
                    warpPerspective(input, output, perspective, outputSize, interpolation, BORDER_CONSTANT, fill);
                else
                    remap(input, output, referenceMap1, referenceMap2, flags, BORDER_CONSTANT, fill);
            };
            Mat resultStorage(outputSize.height + 2, outputSize.width + 3, src.type());
            Mat result = resultStorage(Rect(1, 1, outputSize.width, outputSize.height));
            if (operation == 0)
                warpAffineWithBorderValues(src, result, affine, outputSize, values, interpolation | WARP_INVERSE_MAP);
            else if (operation == 1)
                warpPerspectiveWithBorderValues(src, result, perspective, outputSize, values, interpolation);
            else
                remapWithBorderValues(src, result, firstMap, secondMap, flags, values);
            if (channels <= 4)
            {
                Scalar fill;
                for (int channel = 0; channel < channels; ++channel)
                    fill[channel] = values.at<double>(channel);
                Mat expected;
                scalarWarp(src, expected, fill);
                Mat reference, actual;
                expected.convertTo(reference, CV_64F);
                result.convertTo(actual, CV_64F);
                EXPECT_EQ(cvtest::norm(reference, actual, NORM_INF), 0.);
            }
            else
                for (int channel = 0; channel < channels; ++channel)
                {
                    Mat plane, referenceInput, expected;
                    extractChannel(src, plane, channel);
                    const Mat planes[] = {plane, plane};
                    merge(planes, 2, referenceInput);
                    scalarWarp(referenceInput, expected, Scalar::all(values.at<double>(channel)));
                    Mat expectedPlane, actualPlane, reference, actual;
                    extractChannel(expected, expectedPlane, 0);
                    extractChannel(result, actualPlane, channel);
                    expectedPlane.convertTo(reference, CV_64F);
                    actualPlane.convertTo(actual, CV_64F);
                    const double tolerance = depth == CV_16F ? 1./1024. : floating ? 3e-5 : 1.;
                    ASSERT_LE(cvtest::norm(reference, actual, NORM_INF), tolerance) << "channel=" << channel;
                }
        }
    }
}

TEST(Imgproc_Warp, scalar_border_source_compatibility)
{
    Mat src(5, 7, CV_32FC3, Scalar::all(1)), dst;
    Mat affine = Mat_<float>({2, 3}, {1, 0, 137, 0, 1, 137});
    Mat perspective = Mat::eye(3, 3, CV_32F);
    affine.copyTo(perspective.rowRange(0, 2));
    Mat mapx(src.size(), CV_32F, Scalar(-137)), mapy = mapx.clone();
    Mat expected(src.size(), src.type(), Scalar(0.5));
    warpAffine(src, dst, affine, src.size(), INTER_LINEAR, BORDER_CONSTANT, 0.5);
    EXPECT_EQ(cvtest::norm(expected, dst, NORM_INF), 0.);
    warpPerspective(src, dst, perspective, src.size(), INTER_LINEAR, BORDER_CONSTANT, 0.5);
    EXPECT_EQ(cvtest::norm(expected, dst, NORM_INF), 0.);
    remap(src, dst, mapx, mapy, INTER_LINEAR, BORDER_CONSTANT, 0.5);
    EXPECT_EQ(cvtest::norm(expected, dst, NORM_INF), 0.);
    warpAffine(src, dst, affine, src.size(), INTER_LINEAR, BORDER_CONSTANT, 0);
    EXPECT_EQ(cvtest::norm(dst, NORM_INF), 0.);
    warpPerspective(src, dst, perspective, src.size(), INTER_LINEAR, BORDER_CONSTANT, {});
    EXPECT_EQ(cvtest::norm(dst, NORM_INF), 0.);
    remap(src, dst, mapx, mapy, INTER_LINEAR, BORDER_CONSTANT, {});
    EXPECT_EQ(cvtest::norm(dst, NORM_INF), 0.);
}

TEST(Imgproc_Warp, border_values_validation)
{
    Mat src(5, 7, CV_32FC(20)), dst;
    Mat affine = Mat::eye(2, 3, CV_32F), perspective = Mat::eye(3, 3, CV_32F);
    Mat mapx(src.size(), CV_32F, Scalar(0)), mapy = mapx.clone();
    const Mat invalid[] = {Mat(), Mat(1, 19, CV_64F), Mat(2, 10, CV_64F), Mat(1, 10, CV_64FC2)};
    for (const Mat& values : invalid)
    {
        EXPECT_THROW(warpAffineWithBorderValues(src, dst, affine, src.size(), values), cv::Exception);
        EXPECT_THROW(warpPerspectiveWithBorderValues(src, dst, perspective, src.size(), values), cv::Exception);
        EXPECT_THROW(remapWithBorderValues(src, dst, mapx, mapy, INTER_LINEAR, values), cv::Exception);
    }
}

TEST(Imgproc_Warp, border_values_with_isolated_flag)
{
    Mat src(3, 4, CV_8UC(9)), dst, expected;
    src.reshape(1).setTo(0);
    const Mat values = Mat_<double>({1, 9}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    values.reshape(9).convertTo(expected, CV_8U);
    const Mat affine = Mat_<float>({2, 3}, {1, 0, 137, 0, 1, 137});
    Mat perspective = Mat::eye(3, 3, CV_32F);
    affine.copyTo(perspective.rowRange(0, 2));
    const Mat map(1, 1, CV_32F, Scalar(-137));
    const int border = BORDER_CONSTANT | BORDER_ISOLATED;

    warpAffineWithBorderValues(src, dst, affine, Size(1, 1), values, INTER_LINEAR, border);
    EXPECT_EQ(cvtest::norm(expected, dst, NORM_INF), 0.);
    warpPerspectiveWithBorderValues(src, dst, perspective, Size(1, 1), values, INTER_LINEAR, border);
    EXPECT_EQ(cvtest::norm(expected, dst, NORM_INF), 0.);
    remapWithBorderValues(src, dst, map, map, INTER_LINEAR, values, border);
    EXPECT_EQ(cvtest::norm(expected, dst, NORM_INF), 0.);
}

TEST(Imgproc_Warp, border_values_nonconstant)
{
    RNG& rng = theRNG();
    Mat src(13, 17, CV_32FC(20)), values(1, 20, CV_64F);
    rng.fill(src, RNG::UNIFORM, 0.f, 1.f);
    rng.fill(values, RNG::UNIFORM, -1., 1.);
    Mat affine = getRotationMatrix2D(Point2f(7.5f, 5.5f), 17., 1.);
    Mat perspective = Mat::eye(3, 3, CV_64F);
    affine.copyTo(perspective.rowRange(0, 2));
    Mat mapx(src.size(), CV_32F), mapy(src.size(), CV_32F);
    rng.fill(mapx, RNG::UNIFORM, -5.f, 22.f);
    rng.fill(mapy, RNG::UNIFORM, -5.f, 18.f);
    for (int interpolation : {INTER_LINEAR, INTER_CUBIC})
    for (int border : {BORDER_REPLICATE, BORDER_REFLECT, BORDER_REFLECT_101, BORDER_WRAP, BORDER_TRANSPARENT})
    for (int operation = 0; operation < 3; ++operation)
    {
        Mat expected(src.size(), src.type()), result;
        expected.reshape(1).setTo(0.125);
        expected.copyTo(result);
        if (operation == 0)
        {
            warpAffine(src, expected, affine, src.size(), interpolation, border);
            warpAffineWithBorderValues(src, result, affine, src.size(), values, interpolation, border);
        }
        else if (operation == 1)
        {
            warpPerspective(src, expected, perspective, src.size(), interpolation, border);
            warpPerspectiveWithBorderValues(src, result, perspective, src.size(), values, interpolation, border);
        }
        else
        {
            remap(src, expected, mapx, mapy, interpolation, border);
            remapWithBorderValues(src, result, mapx, mapy, interpolation, values, border);
        }
        EXPECT_EQ(cvtest::norm(expected, result, NORM_INF), 0.);
    }
}

TEST(Imgproc_Warp, border_values_nan)
{
    Mat src(5, 7, CV_32FC(20)), values(1, 20, CV_64F), dst;
    src.reshape(1).setTo(0.);
    for (int channel = 0; channel < 20; ++channel)
        values.at<double>(channel) = channel == 5 || channel == 17 ? std::numeric_limits<double>::quiet_NaN()
                                                                 : channel*0.125;
    Mat affine = Mat_<float>({2, 3}, {1, 0, 137, 0, 1, 137});
    Mat perspective = Mat::eye(3, 3, CV_32F);
    affine.copyTo(perspective.rowRange(0, 2));
    Mat mapx(2, 3, CV_32F, Scalar(-137)), mapy = mapx.clone();
    for (int interpolation : {INTER_NEAREST, INTER_LINEAR, INTER_CUBIC, INTER_LANCZOS4})
    for (int operation = 0; operation < 3; ++operation)
    {
        if (operation == 0)
            warpAffineWithBorderValues(src, dst, affine, mapx.size(), values, interpolation);
        else if (operation == 1)
            warpPerspectiveWithBorderValues(src, dst, perspective, mapx.size(), values, interpolation);
        else
            remapWithBorderValues(src, dst, mapx, mapy, interpolation, values);
        for (int row = 0; row < dst.rows; ++row)
        for (int column = 0; column < dst.cols; ++column)
        for (int channel = 0; channel < 20; ++channel)
        {
            const float actual = dst.ptr<float>(row, column)[channel];
            if (channel == 5 || channel == 17)
                EXPECT_TRUE(std::isnan(actual));
            else
                EXPECT_EQ(actual, float(values.at<double>(channel)));
        }
    }
}

TEST(Imgproc_Remap, lanczos4_unsupported_depth)
{
    Mat_<float> mapx({2, 2}, {0, 1, 0, 1});
    Mat_<float> mapy({2, 2}, {0, 0, 1, 1});
    for (int depth : {CV_16BF, CV_Bool, CV_64U, CV_64S, CV_32U, CV_8F_E4M3FN, CV_8F_E4M3FNUZ})
    {
        Mat src(2, 2, CV_MAKETYPE(depth, 1), Scalar::all(0)), dst;
        EXPECT_THROW(remap(src, dst, mapx, mapy, INTER_LANCZOS4), cv::Exception) << "depth=" << depth;
        EXPECT_THROW(remap(src, dst, mapx, mapy, INTER_LANCZOS4 | WARP_RELATIVE_MAP), cv::Exception) << "depth=" << depth;
    }
}

typedef testing::TestWithParam<MatDepth> Imgproc_Warp_NearestNewDepths;

TEST_P(Imgproc_Warp_NearestNewDepths, accuracy)
{
    const int depth = GetParam();
    Mat_<float> mapx(9, 11), mapy(9, 11);
    randu(mapx, -3, 15);
    randu(mapy, -3, 12);
    Mat_<double> M({2, 3}, {0.9, 0.2, -2, -0.15, 1.1, 1.5});
    Mat_<double> P({3, 3}, {0.9, 0.2, -2, -0.15, 1.1, 1.5, 0.001, 0.002, 1});
    const Scalar border(2, 3, 4, 5);
    for (int cn = 1; cn <= 4; cn++)
    {
        // small integers: every depth stores them exactly, so the result must match CV_64F
        Mat src32s(10, 12, CV_32SC(cn)), src, src64;
        randu(src32s, 0, 6);
        src32s.convertTo(src, depth);
        src.convertTo(src64, CV_64F);
        for (int op = 0; op < 4; op++)
        {
            Mat dst, ref;
            if (op == 0)
            {
                remap(src, dst, mapx, mapy, INTER_NEAREST, BORDER_CONSTANT, border);
                remap(src64, ref, mapx, mapy, INTER_NEAREST, BORDER_CONSTANT, border);
            }
            else if (op == 1)
            {
                remap(src, dst, mapx, mapy, INTER_NEAREST | WARP_RELATIVE_MAP, BORDER_REFLECT_101);
                remap(src64, ref, mapx, mapy, INTER_NEAREST | WARP_RELATIVE_MAP, BORDER_REFLECT_101);
            }
            else if (op == 2)
            {
                warpAffine(src, dst, M, Size(11, 9), INTER_NEAREST, BORDER_CONSTANT, border);
                warpAffine(src64, ref, M, Size(11, 9), INTER_NEAREST, BORDER_CONSTANT, border);
            }
            else
            {
                warpPerspective(src, dst, P, Size(11, 9), INTER_NEAREST, BORDER_REPLICATE);
                warpPerspective(src64, ref, P, Size(11, 9), INTER_NEAREST, BORDER_REPLICATE);
            }
            ASSERT_EQ(src.type(), dst.type());
            // round the reference to the depth the same way (CV_Bool: non-zero becomes 1)
            Mat refd, ref64, dst64;
            ref.convertTo(refd, depth);
            refd.convertTo(ref64, CV_64F);
            dst.convertTo(dst64, CV_64F);
            EXPECT_EQ(0, cvtest::norm(ref64, dst64, NORM_INF)) << "cn=" << cn << " op=" << op;
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Imgproc_Warp_NearestNewDepths,
    testing::Values(CV_16F, CV_16BF, CV_Bool, CV_64U, CV_64S, CV_32U, CV_8F_E4M3FN, CV_8F_E4M3FNUZ));

// https://github.com/opencv/opencv/issues/29589
TEST(Imgproc_Warp, reject_nd_input)
{
    const int sz[] = {4, 3, 5, 3};
    Mat src(4, sz, CV_8UC1, Scalar::all(0)), dst;
    Mat_<float> mapx(3, 5, 0.f), mapy(3, 5, 0.f);
    Mat affine = Mat::eye(2, 3, CV_32F), perspective = Mat::eye(3, 3, CV_32F);

    EXPECT_THROW(remap(src, dst, mapx, mapy, INTER_NEAREST), cv::Exception);
    EXPECT_THROW(remap(src, dst, mapx, mapy, INTER_LINEAR), cv::Exception);
    EXPECT_THROW(warpAffine(src, dst, affine, Size(5, 3), INTER_NEAREST), cv::Exception);
    EXPECT_THROW(warpPerspective(src, dst, perspective, Size(5, 3), INTER_NEAREST), cv::Exception);
}

TEST(Imgproc_Resize, issue_26497)
{
    std::vector<float> vec = {0.f, 1.f, 2.f, 3.f};
    Mat A(vec), B;
    resize(A, B, Size(2,2), 0, 0, INTER_LINEAR);
    double minv = 0, maxv = 0;
    cvtest::minMaxIdx(B, &minv, &maxv, nullptr, nullptr, noArray());
    EXPECT_EQ(B.size(), Size(2, 2));
    EXPECT_LE(0., minv);
    EXPECT_LE(maxv, 3.);
}

TEST(Imgproc_getPerspectiveTransform, issue_26916)
{
    double src_data[] = {320, 512, 960, 512, 0, 1024, 1280, 1024};
    const Mat src_points(4, 2, CV_64FC1, src_data);

    double dst_data[] = {0, 0, 1280, 0, 0, 1024, 1280, 1024};
    const Mat dst_points(4, 2, CV_64FC1, dst_data);

    Mat src_points_f;
    src_points.convertTo(src_points_f, CV_32FC1);

    Mat dst_points_f;
    dst_points.convertTo(dst_points_f, CV_32FC1);

    Mat perspective_transform = getPerspectiveTransform(src_points_f, dst_points_f);
    EXPECT_NEAR(perspective_transform.at<double>(2, 2), 0, 1e-16);
    EXPECT_NEAR(cv::norm(perspective_transform), 1, 1e-14);

    const Mat ones = Mat::ones(4, 1, CV_64FC1);

    Mat homogeneous_src_points;
    hconcat(src_points, ones, homogeneous_src_points);

    Mat obtained_homogeneous_dst_points = (perspective_transform * homogeneous_src_points.t()).t();
    for (int row = 0; row < 4; ++row)
    {
        obtained_homogeneous_dst_points.row(row) /= obtained_homogeneous_dst_points.at<double>(row, 2);
    }

    Mat expected_homogeneous_dst_points;
    hconcat(dst_points, ones, expected_homogeneous_dst_points);

    EXPECT_MAT_NEAR(obtained_homogeneous_dst_points, expected_homogeneous_dst_points, 1e-10);
}

static void rotation2affine(float scale, float angle, float cx, float cy, float* M)
{
    // (x - cx)*cos(a) + (y - cy)*sin(a) + cx
    // -(x - cx)*sin(a) + (y - cy)*cos(a) + cy
    float ca = cosf(angle), sa = sinf(angle);
    M[0] = scale*ca; M[1] = scale*sa; M[2] = scale*(-cx*ca - cy*sa) + cx;
    M[3] = -scale*sa; M[4] = scale*ca; M[5] = scale*(cx*sa - cy*ca) + cy;
}

TEST(Imgproc_Warping, Bicubic64F) {
    // 1. Values exceeding INT_MAX: triggers UBSan float-cast-overflow if buftype is int
    {
        cv::Mat src(10, 10, CV_64FC1, cv::Scalar(1e100));
        cv::Mat dst;
        cv::Matx23f M(1.f, 0.f, 0.f, 0.f, 1.f, 0.f);
        EXPECT_NO_THROW(cv::warpAffine(src, dst, M, cv::Size(20, 20),
                                       cv::INTER_CUBIC, cv::BORDER_CONSTANT, cv::Scalar(0.0)));
        ASSERT_EQ(dst.type(), CV_64FC1);
        EXPECT_DOUBLE_EQ(dst.at<double>(5, 5), 1e100);
    }
    // 2. Fractional double values: ensures boundary pixels are not truncated to int
    {
        cv::Mat src(10, 10, CV_64FC1, cv::Scalar(1.5));
        cv::Mat dst;
        cv::Matx23f M(1.f, 0.f, 0.f, 0.f, 1.f, 0.f);
        cv::warpAffine(src, dst, M, cv::Size(20, 20),
                       cv::INTER_CUBIC, cv::BORDER_CONSTANT, cv::Scalar(1.5));
        ASSERT_EQ(dst.type(), CV_64FC1);
        // Boundary pixels (x=9, y=9) previously truncated (int)1.5 -> 1.0; now they preserve 1.5:
        EXPECT_DOUBLE_EQ(dst.at<double>(9, 9), 1.5);
    }
}

TEST(Imgproc_Warping, DISABLED_playground)
{
    int imgtype = CV_32F;
    int imgcn = 3;
    bool useOpenCL = true;

    auto ts = cvtest::TS::ptr();
    Mat img0 = imread(string(ts->get_data_path()) + "stereomatching/datasets/tsukuba/im2.png", 1), img1, img;
    int iangle = -1;
    int borderType = BORDER_CONSTANT;
    Scalar borderValue(0, 128, 0);

    double cvtscale = imgtype == CV_16U ? 256. : imgtype == CV_32F ? 1./255 : 1.;
    if (imgcn == 1) {
        cvtColor(img0, img1, COLOR_BGR2GRAY);
    } else if (imgcn == 4) {
        cvtColor(img0, img1, COLOR_BGR2BGRA);
    } else if (imgcn == 3) {
        img1 = img0;
    } else {
        CV_Assert(imgcn == 2);
        std::vector<Mat> ch;
        split(img0, ch);
        ch.pop_back();
        merge(ch, img1);
    }
    img1.convertTo(img, imgtype, cvtscale);
    Mat canvas0(img.size(), imgtype), canvas8;
    float cx = img.cols*0.5f, cy = img.rows*0.5f;
    if (img.depth() == CV_32F) {
        borderValue = Scalar(100*cvtscale, 0*cvtscale, 100*cvtscale);
    }
    UMat uimg, ucanvas;
    if (useOpenCL) {
        img.copyTo(uimg);
    }

    for(;;) {
        iangle = (iangle + 1) % (360*4);
        float angle = float(iangle*CV_PI/180.f*0.25f);
        float scale = float(1 + 0.2f*sin(angle));
        float Mdata[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        rotation2affine(scale, angle, cx, cy, Mdata);
        Mat M(2, 3, CV_32F, Mdata);

        double t0 = (double)getTickCount();
        if (!useOpenCL) {
            warpAffine(img, canvas0, M, canvas0.size(), INTER_CUBIC, borderType, borderValue);
        } else {
            warpAffine(uimg, ucanvas, M, uimg.size(), INTER_CUBIC, borderType, borderValue);
            ocl::finish();
        }
        t0 = (double)getTickCount() - t0;

        if (useOpenCL) {
            ucanvas.copyTo(canvas0);
        }
        canvas0.convertTo(canvas8, CV_8U, 1./cvtscale);
        if (canvas8.channels() == 2) {
            std::vector<Mat> ch;
            split(canvas8, ch);
            ch.push_back(Mat::zeros(canvas8.size(), CV_8U));
            merge(ch, canvas8);
        }
        printf("opencv time = %.1fms\n", t0*1000./getTickFrequency());
        imshow("result (opencv)", canvas8);
        int c = waitKey(1);
        if (c < 0)
            continue;
        if ((c & 255) == 27)
            break;
        if ((waitKey() & 255) == 27)
            break;
    }
}

TEST(Imgproc_Warping, infinite_loop)
{
    std::promise<void> promise;
    auto future = promise.get_future();

    std::thread worker([&promise]() {
        cv::Mat src(1, 10, CV_8UC1, cv::Scalar(128));
        cv::Mat dst;
        cv::Matx23f M(1.f, 0.f, 0.f, 0.f, 1.f, 0.f);

        cv::warpAffine(src, dst, M, cv::Size(10, 10), cv::INTER_CUBIC,
                       cv::BORDER_REFLECT_101);
        promise.set_value();
    });

    auto status = future.wait_for(std::chrono::seconds(1));
    if (status == std::future_status::ready) {
        worker.join();
    } else {
        worker.detach();
    }

    EXPECT_EQ(status, std::future_status::ready)
        << "cv::warpAffine hung in an infinite loop!";
}

TEST(Imgproc_Warping, interpolate_loop)
{
    // 1000x1000 destination image with out-of-bounds coordinates:
    cv::Mat src(2, 2, CV_8UC1, cv::Scalar(42));
    cv::Mat dst;
    // A perspective or affine transform mapping pixels to large coordinates:
    cv::Matx23d M(1, 0, 1e7, 0, 1, 1e7);
    cv::warpAffine(src, dst, M, cv::Size(50, 50), cv::INTER_NEAREST, cv::BORDER_REFLECT_101);
}

TEST(Imgproc_Warping, convertMaps_remap_warpPolar_validation)
{
    Mat emptySrc, dst;
    Mat map1(10, 10, CV_32FC1, Scalar(0)), map2(10, 10, CV_32FC1, Scalar(0));
    EXPECT_THROW(cv::remap(emptySrc, dst, map1, map2, INTER_LINEAR), cv::Exception);

    Mat mismatchedMap2(5, 5, CV_32FC1, Scalar(0));
    Mat dstm1, dstm2;
    EXPECT_THROW(cv::convertMaps(map1, mismatchedMap2, dstm1, dstm2, CV_16SC2), cv::Exception);

    EXPECT_THROW(cv::warpPolar(emptySrc, dst, Size(50, 50), Point2f(25, 25), 25, WARP_POLAR_LINEAR), cv::Exception);
    Mat src(10, 10, CV_8U, Scalar(0));
    EXPECT_THROW(cv::warpPolar(src, dst, Size(50, 50), Point2f(25, 25), 0, WARP_POLAR_LINEAR), cv::Exception);
    EXPECT_THROW(cv::warpPolar(src, dst, Size(50, 50), Point2f(25, 25), -5, WARP_POLAR_LINEAR), cv::Exception);

    // getRectSubPix: empty image returns empty patch; non-positive patchSize throws
    EXPECT_NO_THROW(cv::getRectSubPix(emptySrc, Size(3, 3), Point2f(1.f, 1.f), dst));
    EXPECT_TRUE(dst.empty());
    EXPECT_THROW(cv::getRectSubPix(src, Size(0, 3), Point2f(1.f, 1.f), dst), cv::Exception);
    EXPECT_THROW(cv::getRectSubPix(src, Size(3, 0), Point2f(1.f, 1.f), dst), cv::Exception);
    EXPECT_THROW(cv::getRectSubPix(src, Size(-1, 3), Point2f(1.f, 1.f), dst), cv::Exception);
    EXPECT_THROW(cv::getRectSubPix(src, Size(3, -1), Point2f(1.f, 1.f), dst), cv::Exception);
}

TEST(Imgproc_ConvertMaps, regression_22763)
{
    Mat base(16, 16, CV_32FC2, Scalar(0.0f, 0.0f));
    Mat src1 = base(Rect(1, 2, 3, 4));
    Mat src2, dst1, dst2;

    ASSERT_FALSE(src1.isContinuous());
    ASSERT_TRUE(src2.empty());

    convertMaps(src1, src2, dst1, dst2, CV_16SC2, false);

    EXPECT_EQ(src1.size(), dst1.size());
    EXPECT_EQ(CV_16SC2, dst1.type());
    EXPECT_EQ(src1.size(), dst2.size());
    EXPECT_EQ(CV_16UC1, dst2.type());
}

// https://github.com/opencv/opencv/issues/30301
typedef testing::TestWithParam<testing::tuple<int, int> > Imgproc_GetRectSubPix_Border;

TEST_P(Imgproc_GetRectSubPix_Border, regression_30301)
{
    const int depth = get<0>(GetParam()), ddepth = get<1>(GetParam());

    // The images are ROIs of a buffer filled with 250, so reads outside of them show up in the result
    const Rect rampRoi(8, 8, 4, 4), columnRoi(2, 2, 1, 4);
    Mat buf8u(20, 20, CV_8UC1, Scalar(250)), buf;
    for (int r = 0; r < 4; r++)
    {
        for (int c = 0; c < 4; c++)
            buf8u(rampRoi).at<uchar>(r, c) = (uchar)(r * 40 + c * 8);
        buf8u(columnRoi).at<uchar>(r, 0) = (uchar)(10 + r * 10);
    }
    buf8u.convertTo(buf, depth);

    const struct { Rect roi; Size size; Point2f center; std::vector<float> expected; } cases[] = {
        // the window crosses the top and the right edges
        { rampRoi, Size(3, 3), Point2f(3.f, 0.f), { 16, 24, 24, 16, 24, 24, 56, 64, 64 } },
        { columnRoi, Size(3, 3), Point2f(0.f, 0.f), { 10, 10, 10, 10, 10, 10, 20, 20, 20 } },
        // the window is to the left of the image
        { rampRoi, Size(1, 1), Point2f(-2.75f, 3.f), { 120 } },
    };
    for (const auto& tc : cases)
    {
        SCOPED_TRACE(cv::format("image=%dx%d center=(%g, %g)", tc.roi.width, tc.roi.height, tc.center.x, tc.center.y));
        Mat patch, patch32f;
        getRectSubPix(buf(tc.roi), tc.size, tc.center, patch, ddepth);
        patch.convertTo(patch32f, CV_32F);
        Mat expected = Mat(tc.expected).reshape(1, tc.size.height);
        EXPECT_LE(cvtest::norm(patch32f, expected, NORM_INF), 1e-3) << patch32f;
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Imgproc_GetRectSubPix_Border, testing::Values(
    testing::make_tuple(CV_8U, CV_8U), testing::make_tuple(CV_8U, CV_32F), testing::make_tuple(CV_32F, CV_32F)));

static void cubicCoeffsRef(double x, double* c)
{
    const double A = -0.75;
    c[0] = ((A*(x + 1) - 5*A)*(x + 1) + 8*A)*(x + 1) - 4*A;
    c[1] = ((A + 2)*x - (A + 3))*x*x + 1;
    c[2] = ((A + 2)*(1 - x) - (A + 3))*(1 - x)*(1 - x) + 1;
    c[3] = 1 - c[0] - c[1] - c[2];
}

// Every channel of the source holds independent random values, so swapping or mixing
// channels in the vectorized pixel fetch makes the result differ from the reference.
typedef testing::TestWithParam<testing::tuple<int, int> > Imgproc_Remap_Cubic8U;

TEST_P(Imgproc_Remap_Cubic8U, accuracy)
{
    const int cn = get<0>(GetParam());
    const int borderType = get<1>(GetParam());
    const Scalar borderValue(11, 22, 33, 44);
    const Size srcSize(37, 29), dstSize(53, 41);
    RNG& rng = theRNG();

    // a submatrix, so that the source step is larger than its row
    Mat srcBuf(srcSize.height + 4, srcSize.width + 6, CV_8UC(cn));
    rng.fill(srcBuf, RNG::UNIFORM, 0, 256);
    Mat src = srcBuf(Rect(3, 2, srcSize.width, srcSize.height));

    // Most rows meet the SIMD inlier condition (ix0 < width - 3, iy0 < height - 5) for every pixel,
    // so whole batches take the optimized path. Some rows stay inside the source but go below that
    // limit, which sends their batches to the generic path. In the other modes, some rows also cross
    // the border or lie entirely outside; with BORDER_TRANSPARENT the result there depends on the
    // SIMD batch a pixel falls into, so that mode skips them.
    const bool transparent = borderType == BORDER_TRANSPARENT;
    Mat mapx(dstSize, CV_32F), mapy(dstSize, CV_32F);
    rng.fill(mapx, RNG::UNIFORM, 1.f, srcSize.width - 2.01f);
    rng.fill(mapy, RNG::UNIFORM, 1.f, srcSize.height - 4.01f);
    for (int y = 2; y < dstSize.height; y += 6)
        rng.fill(mapy.row(y), RNG::UNIFORM, srcSize.height - 4.f, srcSize.height - 2.01f);
    if (!transparent)
    {
        for (int y = 1; y < dstSize.height; y += 5)
        {
            rng.fill(mapx.row(y), RNG::UNIFORM, -3.f, srcSize.width + 2.f);
            rng.fill(mapy.row(y), RNG::UNIFORM, -3.f, srcSize.height + 2.f);
        }
        for (int y = 3; y < dstSize.height; y += 7)
            mapy.row(y).setTo(Scalar(-100));
    }

    Mat dst0(dstSize, CV_8UC(cn));
    rng.fill(dst0, RNG::UNIFORM, 0, 256);
    Mat dst = dst0.clone();
    remap(src, dst, mapx, mapy, INTER_CUBIC, borderType, borderValue);

    Mat ref = dst0.clone();
    for (int y = 0; y < dstSize.height; y++)
    {
        for (int x = 0; x < dstSize.width; x++)
        {
            const float sx = mapx.at<float>(y, x), sy = mapy.at<float>(y, x);
            const int ix = cvFloor(sx) - 1, iy = cvFloor(sy) - 1;
            const bool allOutside = ix + 3 < 0 || ix >= srcSize.width || iy + 3 < 0 || iy >= srcSize.height;
            if (transparent && allOutside)
                continue;
            double wx[4], wy[4];
            cubicCoeffsRef(sx - cvFloor(sx), wx);
            cubicCoeffsRef(sy - cvFloor(sy), wy);
            for (int c = 0; c < cn; c++)
            {
                double sum = 0;
                for (int i = 0; i < 4; i++)
                {
                    for (int j = 0; j < 4; j++)
                    {
                        int yy = iy + i, xx = ix + j;
                        double v;
                        if ((unsigned)yy < (unsigned)srcSize.height && (unsigned)xx < (unsigned)srcSize.width)
                            v = src.ptr<uchar>(yy)[xx*cn + c];
                        else if (borderType == BORDER_REPLICATE)
                            v = src.ptr<uchar>(std::clamp(yy, 0, srcSize.height - 1))[std::clamp(xx, 0, srcSize.width - 1)*cn + c];
                        else
                            v = borderValue[c];
                        sum += wy[i]*wx[j]*v;
                    }
                }
                ref.ptr<uchar>(y)[x*cn + c] = saturate_cast<uchar>(sum);
            }
        }
    }

    EXPECT_LE(cvtest::norm(dst, ref, NORM_INF), 2);
}

INSTANTIATE_TEST_CASE_P(/**/, Imgproc_Remap_Cubic8U, testing::Combine(
    testing::Values(1, 3, 4),
    testing::Values((int)BORDER_CONSTANT, (int)BORDER_REPLICATE, (int)BORDER_TRANSPARENT)));


}} // namespace
/* End of file. */

// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"
#include "opencv2/core/utils/fp_control_utils.hpp"

#define CV_TEST_DXT_MUL_CONJ 8 /**< conjugate the second argument of cvMulSpectrums */

namespace opencv_test { namespace {

static Mat initDFTWave( int n, bool inv )
{
    int i;
    double angle = (inv ? 1 : -1)*CV_PI*2/n;
    Complexd wi, w1;
    Mat wave(1, n, CV_64FC2);
    Complexd* w = wave.ptr<Complexd>();

    w1.re = cos(angle);
    w1.im = sin(angle);
    w[0].re = wi.re = 1.;
    w[0].im = wi.im = 0.;

    for( i = 1; i < n; i++ )
    {
        double t = wi.re*w1.re - wi.im*w1.im;
        wi.im = wi.re*w1.im + wi.im*w1.re;
        wi.re = t;
        w[i] = wi;
    }

    return wave;
}


static void DFT_1D( const Mat& _src, Mat& _dst, int flags, const Mat& _wave=Mat())
{
    _dst.create(_src.size(), _src.type());
    int i, j, k, n = _dst.cols + _dst.rows - 1;
    Mat wave = _wave;
    double scale = (flags & DFT_SCALE) ? 1./n : 1.;
    size_t esz = _src.elemSize();
    size_t srcstep = esz, dststep = esz;
    const uchar* src0 = _src.ptr();
    uchar* dst0 = _dst.ptr();

    CV_Assert( _src.cols + _src.rows - 1 == n );

    if( wave.empty() )
        wave = initDFTWave( n, (flags & DFT_INVERSE) != 0 );

    const Complexd* w = wave.ptr<Complexd>();
    if( !_src.isContinuous() )
        srcstep = _src.step;
    if( !_dst.isContinuous() )
        dststep = _dst.step;

    if( _src.type() == CV_32FC2 )
    {
        for( i = 0; i < n; i++ )
        {
            Complexf* dst = (Complexf*)(dst0 + i*dststep);
            Complexd sum(0,0);
            int delta = i;
            k = 0;

            for( j = 0; j < n; j++ )
            {
                const Complexf* src = (const Complexf*)(src0 + j*srcstep);
                sum.re += src->re*w[k].re - src->im*w[k].im;
                sum.im += src->re*w[k].im + src->im*w[k].re;
                k += delta;
                k -= (k >= n ? n : 0);
            }

            dst->re = (float)(sum.re*scale);
            dst->im = (float)(sum.im*scale);
        }
    }
    else if( _src.type() == CV_64FC2 )
    {
        for( i = 0; i < n; i++ )
        {
            Complexd* dst = (Complexd*)(dst0 + i*dststep);
            Complexd sum(0,0);
            int delta = i;
            k = 0;

            for( j = 0; j < n; j++ )
            {
                const Complexd* src = (const Complexd*)(src0 + j*srcstep);
                sum.re += src->re*w[k].re - src->im*w[k].im;
                sum.im += src->re*w[k].im + src->im*w[k].re;
                k += delta;
                k -= (k >= n ? n : 0);
            }

            dst->re = sum.re*scale;
            dst->im = sum.im*scale;
        }
    }
    else
        CV_Error(cv::Error::StsUnsupportedFormat, "");
}


static void DFT_2D( const Mat& src, Mat& dst, int flags )
{
    const int cn = 2;
    int i;
    dst.create(src.size(), src.type());
    Mat tmp( src.cols, src.rows, src.type());
    Mat wave = initDFTWave( dst.cols, (flags & DFT_INVERSE) != 0 );

    // 1. row-wise transform
    for( i = 0; i < dst.rows; i++ )
    {
        Mat srci = src.row(i).reshape(cn, src.cols), dsti = tmp.col(i);
        DFT_1D(srci, dsti, flags, wave );
    }

    if( (flags & DFT_ROWS) == 0 )
    {
        if( dst.cols != dst.rows )
            wave = initDFTWave( dst.rows, (flags & DFT_INVERSE) != 0 );

        // 2. column-wise transform
        for( i = 0; i < dst.cols; i++ )
        {
            Mat srci = tmp.row(i).reshape(cn, tmp.cols), dsti = dst.col(i);
            DFT_1D(srci, dsti, flags, wave );
        }
    }
    else
        cvtest::transpose(tmp, dst);
}


static Mat initDCTWave( int n, bool inv )
{
    int i, k, m;
    double angle = CV_PI*0.5/n;
    Mat wave(n, n, CV_64F);

    double scale = sqrt(1./n);
    for( k = 0; k < n; k++ )
        wave.at<double>(0, k) = scale;
    scale *= sqrt(2.);
    // the angle is reduced exactly (period 4n) before the cosine, so only 4n distinct cosines are needed
    std::vector<double> cosTab(4*n);
    for( m = 0; m < 4*n; m++ )
        cosTab[m] = cos( angle*m );
    for( i = 1; i < n; i++ )
    {
        double* w = wave.ptr<double>(i);
        for( k = 0, m = i; k < n; k++ )   // m = i*(2k+1) mod 4n
        {
            w[k] = scale*cosTab[m];
            m += 2*i;
            if( m >= 4*n )
                m -= 4*n;
        }
    }

    if( inv )
        cv::transpose( wave, wave );

    return wave;
}


static void DCT_1D( const Mat& _src, Mat& _dst, int flags, const Mat& _wave=Mat() )
{
    _dst.create( _src.size(), _src.type() );
    int i, j, n = _dst.cols + _dst.rows - 1;
    Mat wave = _wave;
    int srcstep = 1, dststep = 1;
    double* w;

    CV_Assert( _src.cols + _src.rows - 1 == n);

    if( wave.empty() )
        wave = initDCTWave( n, (flags & DFT_INVERSE) != 0 );
    w = wave.ptr<double>();

    if( !_src.isContinuous() )
        srcstep = (int)(_src.step/_src.elemSize());
    if( !_dst.isContinuous() )
        dststep = (int)(_dst.step/_dst.elemSize());

    if( _src.type() == CV_32FC1 )
    {
        float *dst = _dst.ptr<float>();

        for( i = 0; i < n; i++, dst += dststep )
        {
            const float* src = _src.ptr<float>();
            double sum = 0;

            for( j = 0; j < n; j++, src += srcstep )
                sum += src[0]*w[j];
            w += n;
            dst[0] = (float)sum;
        }
    }
    else if( _src.type() == CV_64FC1 )
    {
        double *dst = _dst.ptr<double>();

        for( i = 0; i < n; i++, dst += dststep )
        {
            const double* src = _src.ptr<double>();
            double sum = 0;

            for( j = 0; j < n; j++, src += srcstep )
                sum += src[0]*w[j];
            w += n;
            dst[0] = sum;
        }
    }
    else
        CV_Assert(0);
}


static void DCT_2D( const Mat& src, Mat& dst, int flags )
{
    const int cn = 1;
    int i;
    dst.create( src.size(), src.type() );
    Mat tmp(dst.cols, dst.rows, dst.type() );
    Mat wave = initDCTWave( dst.cols, (flags & DCT_INVERSE) != 0 );

    // 1. row-wise transform
    for( i = 0; i < dst.rows; i++ )
    {
        Mat srci = src.row(i).reshape(cn, src.cols);
        Mat dsti = tmp.col(i);
        DCT_1D(srci, dsti, flags, wave);
    }

    if( (flags & DCT_ROWS) == 0 )
    {
        if( dst.cols != dst.rows )
            wave = initDCTWave( dst.rows, (flags & DCT_INVERSE) != 0 );

        // 2. column-wise transform
        for( i = 0; i < dst.cols; i++ )
        {
            Mat srci = tmp.row(i).reshape(cn, tmp.cols);
            Mat dsti = dst.col(i);
            DCT_1D( srci, dsti, flags, wave );
        }
    }
    else
        cvtest::transpose( tmp, dst );
}


static void convertFromCCS( const Mat& _src0, const Mat& _src1, Mat& _dst, int flags )
{
    if( _dst.rows > 1 && (_dst.cols > 1 || (flags & DFT_ROWS)) )
    {
        int i, count = _dst.rows, len = _dst.cols;
        bool is2d = (flags & DFT_ROWS) == 0;
        Mat src0row, src1row, dstrow;
        for( i = 0; i < count; i++ )
        {
            int j = !is2d || i == 0 ? i : count - i;
            src0row = _src0.row(i);
            src1row = _src1.row(j);
            dstrow = _dst.row(i);
            convertFromCCS( src0row, src1row, dstrow, 0 );
        }

        if( is2d )
        {
            src0row = _src0.col(0);
            dstrow = _dst.col(0);
            convertFromCCS( src0row, src0row, dstrow, 0 );
            if( (len & 1) == 0 )
            {
                src0row = _src0.col(_src0.cols - 1);
                dstrow = _dst.col(len/2);
                convertFromCCS( src0row, src0row, dstrow, 0 );
            }
        }
    }
    else
    {
        int i, n = _dst.cols + _dst.rows - 1, n2 = (n+1) >> 1;
        int cn = _src0.channels();
        int srcstep = cn, dststep = 1;

        if( !_dst.isContinuous() )
            dststep = (int)(_dst.step/_dst.elemSize());

        if( !_src0.isContinuous() )
            srcstep = (int)(_src0.step/_src0.elemSize1());

        if( _dst.depth() == CV_32F )
        {
            Complexf* dst = _dst.ptr<Complexf>();
            const float* src0 = _src0.ptr<float>();
            const float* src1 = _src1.ptr<float>();
            int delta0, delta1;

            dst->re = src0[0];
            dst->im = 0;

            if( (n & 1) == 0 )
            {
                dst[n2*dststep].re = src0[(cn == 1 ? n-1 : n2)*srcstep];
                dst[n2*dststep].im = 0;
            }

            delta0 = srcstep;
            delta1 = delta0 + (cn == 1 ? srcstep : 1);
            if( cn == 1 )
                srcstep *= 2;

            for( i = 1; i < n2; i++, delta0 += srcstep, delta1 += srcstep )
            {
                float t0 = src0[delta0];
                float t1 = src0[delta1];

                dst[i*dststep].re = t0;
                dst[i*dststep].im = t1;

                t0 = src1[delta0];
                t1 = -src1[delta1];

                dst[(n-i)*dststep].re = t0;
                dst[(n-i)*dststep].im = t1;
            }
        }
        else
        {
            Complexd* dst = _dst.ptr<Complexd>();
            const double* src0 = _src0.ptr<double>();
            const double* src1 = _src1.ptr<double>();
            int delta0, delta1;

            dst->re = src0[0];
            dst->im = 0;

            if( (n & 1) == 0 )
            {
                dst[n2*dststep].re = src0[(cn == 1 ? n-1 : n2)*srcstep];
                dst[n2*dststep].im = 0;
            }

            delta0 = srcstep;
            delta1 = delta0 + (cn == 1 ? srcstep : 1);
            if( cn == 1 )
                srcstep *= 2;

            for( i = 1; i < n2; i++, delta0 += srcstep, delta1 += srcstep )
            {
                double t0 = src0[delta0];
                double t1 = src0[delta1];

                dst[i*dststep].re = t0;
                dst[i*dststep].im = t1;

                t0 = src1[delta0];
                t1 = -src1[delta1];

                dst[(n-i)*dststep].re = t0;
                dst[(n-i)*dststep].im = t1;
            }
        }
    }
}


static void fixCCS( Mat& mat, int cols, int flags )
{
    int i, rows = mat.rows;
    int rows2 = (flags & DFT_ROWS) ? rows : rows/2 + 1, cols2 = cols/2 + 1;

    CV_Assert( cols2 == mat.cols );

    if( mat.type() == CV_32FC2 )
    {
        for( i = 0; i < rows2; i++ )
        {
            Complexf* row = mat.ptr<Complexf>(i);
            if( (flags & DFT_ROWS) || i == 0 || (i == rows2 - 1 && rows % 2 == 0) )
            {
                row[0].im = 0;
                if( cols % 2 == 0 )
                    row[cols2-1].im = 0;
            }
            else
            {
                Complexf* row2 = mat.ptr<Complexf>(rows-i);
                row2[0].re = row[0].re;
                row2[0].im = -row[0].im;

                if( cols % 2 == 0 )
                {
                    row2[cols2-1].re = row[cols2-1].re;
                    row2[cols2-1].im = -row[cols2-1].im;
                }
            }
        }
    }
    else if( mat.type() == CV_64FC2 )
    {
        for( i = 0; i < rows2; i++ )
        {
            Complexd* row = mat.ptr<Complexd>(i);
            if( (flags & DFT_ROWS) || i == 0 || (i == rows2 - 1 && rows % 2 == 0) )
            {
                row[0].im = 0;
                if( cols % 2 == 0 )
                    row[cols2-1].im = 0;
            }
            else
            {
                Complexd* row2 = mat.ptr<Complexd>(rows-i);
                row2[0].re = row[0].re;
                row2[0].im = -row[0].im;

                if( cols % 2 == 0 )
                {
                    row2[cols2-1].re = row[cols2-1].re;
                    row2[cols2-1].im = -row[cols2-1].im;
                }
            }
        }
    }
}

static void mulComplex( const Mat& src1, const Mat& src2, Mat& dst, int flags )
{
    dst.create(src1.rows, src1.cols, src1.type());
    int i, j, depth = src1.depth(), cols = src1.cols*2;

    CV_Assert( src1.size == src2.size && src1.type() == src2.type() &&
              (src1.type() == CV_32FC2 || src1.type() == CV_64FC2) );

    const Mat* src1_ = &src1;
    Mat src1_tmp;
    if (dst.data == src1.data)
    {
        src1_tmp = src1.clone();
        src1_ = &src1_tmp;
    }
    const Mat* src2_ = &src2;
    Mat src2_tmp;
    if (dst.data == src2.data)
    {
        src2_tmp = src2.clone();
        src2_ = &src2_tmp;
    }

    for( i = 0; i < dst.rows; i++ )
    {
        if( depth == CV_32F )
        {
            const float* a = src1_->ptr<float>(i);
            const float* b = src2_->ptr<float>(i);
            float* c = dst.ptr<float>(i);

            if( !(flags & CV_TEST_DXT_MUL_CONJ) )
                for( j = 0; j < cols; j += 2 )
                {
                    double re = (double)a[j]*(double)b[j] - (double)a[j+1]*(double)b[j+1];
                    double im = (double)a[j+1]*(double)b[j] + (double)a[j]*(double)b[j+1];

                    c[j] = (float)re;
                    c[j+1] = (float)im;
                }
            else
                for( j = 0; j < cols; j += 2 )
                {
                    double re = (double)a[j]*(double)b[j] + (double)a[j+1]*(double)b[j+1];
                    double im = (double)a[j+1]*(double)b[j] - (double)a[j]*(double)b[j+1];

                    c[j] = (float)re;
                    c[j+1] = (float)im;
                }
        }
        else
        {
            const double* a = src1_->ptr<double>(i);
            const double* b = src2_->ptr<double>(i);
            double* c = dst.ptr<double>(i);

            if( !(flags & CV_TEST_DXT_MUL_CONJ) )
                for( j = 0; j < cols; j += 2 )
                {
                    double re = a[j]*b[j] - a[j+1]*b[j+1];
                    double im = a[j+1]*b[j] + a[j]*b[j+1];

                    c[j] = re;
                    c[j+1] = im;
                }
            else
                for( j = 0; j < cols; j += 2 )
                {
                    double re = a[j]*b[j] + a[j+1]*b[j+1];
                    double im = a[j+1]*b[j] - a[j]*b[j+1];

                    c[j] = re;
                    c[j+1] = im;
                }
        }
    }
}

class CxCore_DXTBaseTest : public cvtest::ArrayTest
{
public:
    typedef cvtest::ArrayTest Base;
    CxCore_DXTBaseTest( bool _allow_complex=false, bool _allow_odd=false,
                        bool _spectrum_mode=false );
protected:
    void get_test_array_types_and_sizes( int test_case_idx, vector<vector<Size> >& sizes, vector<vector<int> >& types );
    int prepare_test_case( int test_case_idx );
    double get_success_error_level( int /*test_case_idx*/, int /*i*/, int /*j*/ );
    int flags; // transformation flags
    bool allow_complex; // whether input/output may be complex or not:
                        // true for DFT and MulSpectrums, false for DCT
    bool allow_odd;     // whether input/output may be have odd (!=1) dimensions:
                        // true for DFT and MulSpectrums, false for DCT
    bool spectrum_mode; // (2 complex/ccs inputs, 1 complex/ccs output):
                        // true for MulSpectrums, false for DFT and DCT
    bool inplace;       // inplace operation (set for each individual test case)
    bool temp_dst;      // use temporary destination (for real->ccs DFT and ccs MulSpectrums)
};


CxCore_DXTBaseTest::CxCore_DXTBaseTest( bool _allow_complex, bool _allow_odd, bool _spectrum_mode )
: Base(), flags(0), allow_complex(_allow_complex), allow_odd(_allow_odd),
spectrum_mode(_spectrum_mode), inplace(false), temp_dst(false)
{
    test_array[INPUT].push_back(NULL);
    if( spectrum_mode )
        test_array[INPUT].push_back(NULL);
    test_array[OUTPUT].push_back(NULL);
    test_array[REF_OUTPUT].push_back(NULL);
    test_array[TEMP].push_back(NULL);
    test_array[TEMP].push_back(NULL);

    max_log_array_size = 9;
    element_wise_relative_error = spectrum_mode;
}


void CxCore_DXTBaseTest::get_test_array_types_and_sizes( int test_case_idx,
                                                         vector<vector<Size> >& sizes,
                                                         vector<vector<int> >& types )
{
    RNG& rng = ts->get_rng();
    int bits = cvtest::randInt(rng);
    int depth = cvtest::randInt(rng)%2 + CV_32F;
    int cn = !allow_complex || !(bits & 256) ? 1 : 2;
    Size size;
    Base::get_test_array_types_and_sizes( test_case_idx, sizes, types );

    flags = bits & (cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_ROWS | CV_TEST_DXT_MUL_CONJ);
    if( spectrum_mode )
        flags &= ~cv::DFT_INVERSE;
    types[TEMP][0] = types[TEMP][1] = types[INPUT][0] =
    types[OUTPUT][0] = CV_MAKETYPE(depth, cn);
    size = sizes[INPUT][0];

    temp_dst = false;

    if( flags & cv::DFT_ROWS && (bits&1024) )
    {
        if( bits&16 )
            size.width = 1;
        else
            size.height = 1;
        flags &= ~cv::DFT_ROWS;
    }

    const int P2_MIN_SIZE = 32;
    if( ((bits >> 10) & 1) == 0 )
    {
        size.width = (size.width / P2_MIN_SIZE)*P2_MIN_SIZE;
        size.width = MAX(size.width, 1);
        size.height = (size.height / P2_MIN_SIZE)*P2_MIN_SIZE;
        size.height = MAX(size.height, 1);
    }

    if( !allow_odd )
    {
        if( size.width > 1 && (size.width&1) != 0 )
            size.width = (size.width + 1) & -2;

        if( size.height > 1 && (size.height&1) != 0 && !(flags & cv::DFT_ROWS) )
            size.height = (size.height + 1) & -2;
    }

    sizes[INPUT][0] = sizes[OUTPUT][0] = size;
    sizes[TEMP][0] = sizes[TEMP][1] = cv::Size(0,0);

    if( spectrum_mode )
    {
        if( cn == 1 )
        {
            types[OUTPUT][0] = CV_MAKETYPE(depth, 2);
            sizes[TEMP][0] = size;
        }
        sizes[INPUT][0] = sizes[INPUT][1] = size;
        types[INPUT][1] = types[INPUT][0];
    }
    else if( /*(cn == 2 && (bits&32)) ||*/ (cn == 1 && allow_complex) )
    {
        types[TEMP][0] = CV_MAKETYPE(depth, 2); // CV_??FC2
        sizes[TEMP][0] = size;
        size = cv::Size(size.width/2+1, size.height);

        if( flags & cv::DFT_INVERSE )
        {
            if( cn == 2 )
            {
                types[OUTPUT][0] = depth;
                sizes[INPUT][0] = size;
            }
            types[TEMP][1] = types[TEMP][0];
            sizes[TEMP][1] = sizes[TEMP][0];
        }
        else
        {
            if( allow_complex )
                types[OUTPUT][0] = CV_MAKETYPE(depth, 2);

            if( cn == 2 )
            {
                types[INPUT][0] = depth;
                types[TEMP][1] = types[TEMP][0];
                sizes[TEMP][1] = size;
            }
            else
            {
                types[TEMP][1] = depth;
                sizes[TEMP][1] = sizes[TEMP][0];
            }
            temp_dst = true;
        }
    }

    inplace = false;
    if( spectrum_mode ||
       (!temp_dst && types[INPUT][0] == types[OUTPUT][0]) ||
       (temp_dst && types[INPUT][0] == types[TEMP][1]) )
        inplace = (bits & 64) != 0;

    types[REF_OUTPUT][0] = types[OUTPUT][0];
    sizes[REF_OUTPUT][0] = sizes[OUTPUT][0];
}


double CxCore_DXTBaseTest::get_success_error_level( int test_case_idx, int i, int j )
{
    return Base::get_success_error_level( test_case_idx, i, j );
}


int CxCore_DXTBaseTest::prepare_test_case( int test_case_idx )
{
    int code = Base::prepare_test_case( test_case_idx );
    if( code > 0 )
    {
        int in_type = test_mat[INPUT][0].type();
        int out_type = test_mat[OUTPUT][0].type();

        if( CV_MAT_CN(in_type) == 2 && CV_MAT_CN(out_type) == 1 )
            fixCCS( test_mat[INPUT][0], test_mat[OUTPUT][0].cols, flags );

        if( inplace )
            cvtest::copy( test_mat[INPUT][test_case_idx & (int)spectrum_mode],
                     temp_dst ? test_mat[TEMP][1] :
                     in_type == out_type ? test_mat[OUTPUT][0] :
                     test_mat[TEMP][0] );
    }

    return code;
}


////////////////////// FFT ////////////////////////
class CxCore_DFTTest : public CxCore_DXTBaseTest
{
public:
    CxCore_DFTTest();
protected:
    void run_func();
    void prepare_to_validation( int test_case_idx );
    double get_success_error_level( int test_case_idx, int i, int j );
};

CxCore_DFTTest::CxCore_DFTTest() : CxCore_DXTBaseTest( true, true, false )
{
}

double CxCore_DFTTest::get_success_error_level( int test_case_idx, int i, int j )
{
    CV_Assert(i == OUTPUT);
    CV_Assert(j == 0);

    int depth = test_mat[i][j].depth();

    // NOTE: non-default threshold intorduced for ARMPL integration
    if (depth == CV_32F)
        return 1.5e-4;

    return CxCore_DXTBaseTest::get_success_error_level(test_case_idx, i, j);
}

void CxCore_DFTTest::run_func()
{
    Mat& dst = temp_dst ? test_mat[TEMP][1] : test_mat[OUTPUT][0];
    const Mat& src = inplace ? dst : test_mat[INPUT][0];

    if(!(flags & cv::DFT_INVERSE))
        cv::dft( src, dst, flags );
    else
        cv::idft(src, dst, flags & ~cv::DFT_INVERSE);
}


void CxCore_DFTTest::prepare_to_validation( int /*test_case_idx*/ )
{
    Mat& src = test_mat[INPUT][0];
    Mat& dst = test_mat[REF_OUTPUT][0];
    Mat* tmp_src = &src;
    Mat* tmp_dst = &dst;
    int src_cn = src.channels();
    int dst_cn = dst.channels();

    if( src_cn != 2 || dst_cn != 2 )
    {
        tmp_src = &test_mat[TEMP][0];

        if( !(flags & cv::DFT_INVERSE ) )
        {
            Mat& cvdft_dst = test_mat[TEMP][1];
            convertFromCCS( cvdft_dst, cvdft_dst,
                            test_mat[OUTPUT][0], flags );
            *tmp_src = Scalar::all(0);
            cvtest::insert( src, *tmp_src, 0 );
        }
        else
        {
            convertFromCCS( src, src, *tmp_src, flags );
            tmp_dst = &test_mat[TEMP][1];
        }
    }

    if( src.rows == 1 || (src.cols == 1 && !(flags & cv::DFT_ROWS)) )
        DFT_1D( *tmp_src, *tmp_dst, flags );
    else
        DFT_2D( *tmp_src, *tmp_dst, flags );

    if( tmp_dst != &dst )
        cvtest::extract( *tmp_dst, dst, 0 );
}

////////////////////// DCT ////////////////////////
class CxCore_DCTTest : public CxCore_DXTBaseTest
{
public:
    CxCore_DCTTest();
protected:
    void run_func();
    void prepare_to_validation( int test_case_idx );
#if defined(HAVE_ARMPL)
    double get_success_error_level( int test_case_idx, int i, int j ) CV_OVERRIDE;
#endif
};


CxCore_DCTTest::CxCore_DCTTest() : CxCore_DXTBaseTest( false, false, false )
{
}

#if defined(HAVE_ARMPL)
double CxCore_DCTTest::get_success_error_level(int, int i, int j)
{
    CV_Assert(i == OUTPUT);
    CV_Assert(j == 0);

    int depth = test_mat[i][j].depth();

    if (depth == CV_32F)
        return 1.67e-5;

    return 1e-12;
}
#endif

void CxCore_DCTTest::run_func()
{
    Mat& dst = test_mat[OUTPUT][0];
    const Mat& src = inplace ? dst : test_mat[INPUT][0];

    if(!(flags & cv::DFT_INVERSE))
        cv::dct( src, dst, flags );
    else
        cv::idct( src, dst, flags & ~cv::DFT_INVERSE);
}


void CxCore_DCTTest::prepare_to_validation( int /*test_case_idx*/ )
{
    const Mat& src = test_mat[INPUT][0];
    Mat& dst = test_mat[REF_OUTPUT][0];

    if( src.rows == 1 || (src.cols == 1 && !(flags & cv::DFT_ROWS)) )
        DCT_1D( src, dst, flags );
    else
        DCT_2D( src, dst, flags );
}


////////////////////// MulSpectrums ////////////////////////
class CxCore_MulSpectrumsTest : public CxCore_DXTBaseTest
{
public:
    CxCore_MulSpectrumsTest();
protected:
    void run_func();
    void prepare_to_validation( int test_case_idx );
    double get_success_error_level( int test_case_idx, int i, int j );
};


CxCore_MulSpectrumsTest::CxCore_MulSpectrumsTest() : CxCore_DXTBaseTest( true, true, true )
{
}

double CxCore_MulSpectrumsTest::get_success_error_level( int test_case_idx, int i, int j )
{
    CV_UNUSED(test_case_idx);
    CV_Assert(i == OUTPUT);
    CV_Assert(j == 0);
    const int elem_depth = test_mat[i][j].depth();
    CV_Assert(elem_depth == CV_32F || elem_depth == CV_64F);

    element_wise_relative_error = false;
    double maxInputValue = 1000; // ArrayTest::get_minmax_bounds
    double err = 8 * maxInputValue;  // result = A*B + C*D
    return (elem_depth == CV_32F ? FLT_EPSILON : DBL_EPSILON) * err;
}

void CxCore_MulSpectrumsTest::run_func()
{
    Mat& dst = !test_mat[TEMP].empty() && !test_mat[TEMP][0].empty() ?
        test_mat[TEMP][0] : test_mat[OUTPUT][0];
    Mat *src1 = &test_mat[INPUT][0], *src2 = &test_mat[INPUT][1];

    if( inplace )
    {
        if( ts->get_current_test_info()->test_case_idx & 1 )
            src2 = &dst;
        else
            src1 = &dst;
    }

    cv::mulSpectrums( *src1, *src2, dst, flags, (flags & CV_TEST_DXT_MUL_CONJ) != 0 );
}


void CxCore_MulSpectrumsTest::prepare_to_validation( int /*test_case_idx*/ )
{
    Mat* src1 = &test_mat[INPUT][0];
    Mat* src2 = &test_mat[INPUT][1];
    Mat& dst = test_mat[OUTPUT][0];
    Mat& dst0 = test_mat[REF_OUTPUT][0];
    int cn = src1->channels();

    if( cn == 1 )
    {
        convertFromCCS( *src1, *src1, dst, flags );
        convertFromCCS( *src2, *src2, dst0, flags );
        src1 = &dst;
        src2 = &dst0;
    }

    mulComplex( *src1, *src2, dst0, flags );
    if( cn == 1 )
    {
        Mat& temp = test_mat[TEMP][0];
        convertFromCCS( temp, temp, dst, flags );
    }
}

////////////////////// DivSpectrums ////////////////////////
class CV_DivSpectrumsTest : public cvtest::ArrayTest
{
public:
    CV_DivSpectrumsTest();
protected:
    void run_func();
    void get_test_array_types_and_sizes( int, vector<vector<Size> >& sizes, vector<vector<int> >& types );
    void prepare_to_validation( int test_case_idx );
    int flags;
};


CV_DivSpectrumsTest::CV_DivSpectrumsTest() : flags(0)
{
    // Allocate test matrices.
    test_array[INPUT].push_back(NULL);  // first input DFT as a CCS-packed array or complex matrix.
    test_array[INPUT].push_back(NULL);  // second input DFT as a CCS-packed array or complex matrix.
    test_array[OUTPUT].push_back(NULL);  // output DFT as a complex matrix.
    test_array[REF_OUTPUT].push_back(NULL);  // reference output DFT as a complex matrix.
    test_array[TEMP].push_back(NULL);  // first input DFT converted to a complex matrix.
    test_array[TEMP].push_back(NULL);  // second input DFT converted to a complex matrix.
    test_array[TEMP].push_back(NULL);  // output DFT as a CCV-packed array.
}

void CV_DivSpectrumsTest::get_test_array_types_and_sizes( int test_case_idx, vector<vector<Size> >& sizes, vector<vector<int> >& types )
{
    cvtest::ArrayTest::get_test_array_types_and_sizes(test_case_idx, sizes, types);
    RNG& rng = ts->get_rng();

    // Get the flag of the input.
    const int rand_int_flags = cvtest::randInt(rng);
    flags = rand_int_flags & (CV_TEST_DXT_MUL_CONJ | DFT_ROWS);

    // Get input type.
    const int rand_int_type = cvtest::randInt(rng);
    int type;

    if (rand_int_type % 4)
    {
        type = CV_32FC1;
    }
    else if (rand_int_type % 4 == 1)
    {
        type = CV_32FC2;
    }
    else if (rand_int_type % 4 == 2)
    {
        type = CV_64FC1;
    }
    else
    {
        type = CV_64FC2;
    }

    for( size_t i = 0; i < types.size(); i++ )
    {
        for( size_t j = 0; j < types[i].size(); j++ )
        {
            types[i][j] = type;
        }
    }

    // Inputs are CCS-packed arrays.  Prepare outputs and temporary inputs as complex matrices.
    if( type == CV_32FC1 || type == CV_64FC1 )
    {
        types[OUTPUT][0] += CV_DEPTH_MAX;
        types[REF_OUTPUT][0] += CV_DEPTH_MAX;
        types[TEMP][0] += CV_DEPTH_MAX;
        types[TEMP][1] += CV_DEPTH_MAX;
    }
}

/// Helper function to convert a ccs array of depth_t into a complex matrix.
template<typename depth_t>
static void convert_from_ccs_helper( const Mat& src0, const Mat& src1, Mat& dst )
{
    const int cn = src0.channels();
    int srcstep = cn;
    int dststep = 1;

    if( !dst.isContinuous() )
        dststep = (int)(dst.step/dst.elemSize());

    if( !src0.isContinuous() )
        srcstep = (int)(src0.step/src0.elemSize1());

    Complex<depth_t> *dst_data = dst.ptr<Complex<depth_t> >();
    const depth_t* src0_data = src0.ptr<depth_t>();
    const depth_t* src1_data = src1.ptr<depth_t>();
    dst_data->re = src0_data[0];
    dst_data->im = 0;
    const int n = dst.cols + dst.rows - 1;
    const int n2 = (n+1) >> 1;

    if( (n & 1) == 0 )
    {
        dst_data[n2*dststep].re = src0_data[(cn == 1 ? n-1 : n2)*srcstep];
        dst_data[n2*dststep].im = 0;
    }

    int delta0 = srcstep;
    int delta1 = delta0 + (cn == 1 ? srcstep : 1);

    if( cn == 1 )
        srcstep *= 2;

    for( int i = 1; i < n2; i++, delta0 += srcstep, delta1 += srcstep )
    {
        depth_t t0 = src0_data[delta0];
        depth_t t1 = src0_data[delta1];

        dst_data[i*dststep].re = t0;
        dst_data[i*dststep].im = t1;

        t0 = src1_data[delta0];
        t1 = -src1_data[delta1];

        dst_data[(n-i)*dststep].re = t0;
        dst_data[(n-i)*dststep].im = t1;
    }
}

/// Helper function to convert a ccs array into a complex matrix.
static void convert_from_ccs( const Mat& src0, const Mat& src1, Mat& dst, const int flags )
{
    if( dst.rows > 1 && (dst.cols > 1 || (flags & DFT_ROWS)) )
    {
        const int count = dst.rows;
        const int len = dst.cols;
        const bool is2d = (flags & DFT_ROWS) == 0;
        for( int i = 0; i < count; i++ )
        {
            const int j = !is2d || i == 0 ? i : count - i;
            const Mat& src0row = src0.row(i);
            const Mat& src1row = src1.row(j);
            Mat dstrow = dst.row(i);
            convert_from_ccs( src0row, src1row, dstrow, 0 );
        }

        if( is2d )
        {
            const Mat& src0row = src0.col(0);
            Mat dstrow = dst.col(0);
            convert_from_ccs( src0row, src0row, dstrow, 0 );

            if( (len & 1) == 0 )
            {
                const Mat& src0row_even = src0.col(src0.cols - 1);
                Mat dstrow_even = dst.col(len/2);
                convert_from_ccs( src0row_even, src0row_even, dstrow_even, 0 );
            }
        }
    }
    else
    {
        if( dst.depth() == CV_32F )
        {
            convert_from_ccs_helper<float>( src0, src1, dst );
        }
        else
        {
            convert_from_ccs_helper<double>( src0, src1, dst );
        }
    }
}

/// Helper function to compute complex number (nu_re + nu_im * i) / (de_re + de_im * i).
static std::pair<double, double> divide_complex_numbers( const double nu_re, const double nu_im,
                                                         const double de_re, const double de_im,
                                                         const bool conj_de )
{
    if ( conj_de )
    {
        return divide_complex_numbers( nu_re, nu_im, de_re, -de_im, false /* conj_de */ );
    }

    const double result_de = de_re * de_re + de_im * de_im + DBL_EPSILON;
    const double result_re = nu_re * de_re + nu_im * de_im;
    const double result_im = nu_re * (-de_im) + nu_im * de_re;
    return std::pair<double, double>(result_re / result_de, result_im / result_de);
}

/// Helper function to divide a DFT in src1 by a DFT in src2 with depths depth_t.  The DFTs are
/// complex matrices.
template <typename depth_t>
static void div_complex_helper( const Mat& src1, const Mat& src2, Mat& dst, int flags )
{
    CV_Assert( src1.size == src2.size && src1.type() == src2.type() );
    dst.create( src1.rows, src1.cols, src1.type() );
    const int cn = src1.channels();
    int cols = src1.cols * cn;

    for( int i = 0; i < dst.rows; i++ )
    {
        const depth_t *src1_data = src1.ptr<depth_t>(i);
        const depth_t *src2_data = src2.ptr<depth_t>(i);
        depth_t *dst_data = dst.ptr<depth_t>(i);
        for( int j = 0; j < cols; j += 2 )
        {
            std::pair<double, double> result =
            divide_complex_numbers( src1_data[j], src1_data[j + 1],
                                    src2_data[j], src2_data[j + 1],
                                    (flags & CV_TEST_DXT_MUL_CONJ) != 0 );
            dst_data[j] = (depth_t)result.first;
            dst_data[j + 1] = (depth_t)result.second;
        }
    }
}

/// Helper function to divide a DFT in src1 by a DFT in src2.  The DFTs are complex matrices.
static void div_complex( const Mat& src1, const Mat& src2, Mat& dst, const int flags )
{
    const int type = src1.type();
    CV_Assert( type == CV_32FC2 || type == CV_64FC2 );

    if ( src1.depth() == CV_32F )
    {
        return div_complex_helper<float>( src1, src2, dst, flags );
    }
    else
    {
        return div_complex_helper<double>( src1, src2, dst, flags );
    }
}

void CV_DivSpectrumsTest::prepare_to_validation( int /* test_case_idx */ )
{
    Mat &src1 = test_mat[INPUT][0];
    Mat &src2 = test_mat[INPUT][1];
    Mat &ref_dst = test_mat[REF_OUTPUT][0];
    const int cn = src1.channels();
    // Inputs are CCS-packed arrays.  Convert them to complex matrices and get the expected output
    // as a complex matrix.
    if( cn == 1 )
    {
        Mat &converted_src1 = test_mat[TEMP][0];
        Mat &converted_src2 = test_mat[TEMP][1];
        convert_from_ccs( src1, src1, converted_src1, flags );
        convert_from_ccs( src2, src2, converted_src2, flags );
        div_complex( converted_src1, converted_src2, ref_dst, flags );
    }
    // Inputs are complex matrices.  Get the expected output as a complex matrix.
    else
    {
        div_complex( src1, src2, ref_dst, flags );
    }
}

void CV_DivSpectrumsTest::run_func()
{
    const Mat &src1 = test_mat[INPUT][0];
    const Mat &src2 = test_mat[INPUT][1];
    const int cn = src1.channels();

    // Inputs are CCS-packed arrays.  Get the output as a CCS-packed array and convert it to a
    // complex matrix.
    if ( cn == 1 )
    {
        Mat &dst = test_mat[TEMP][2];
        cv::divSpectrums( src1, src2, dst, flags, (flags & CV_TEST_DXT_MUL_CONJ) != 0 );
        Mat &converted_dst = test_mat[OUTPUT][0];
        convert_from_ccs( dst, dst, converted_dst, flags );
    }
    // Inputs are complex matrices.  Get the output as a complex matrix.
    else
    {
        Mat &dst = test_mat[OUTPUT][0];
        cv::divSpectrums( src1, src2, dst, flags, (flags & CV_TEST_DXT_MUL_CONJ) != 0 );
    }
}

TEST(Core_DCT, accuracy) { CxCore_DCTTest test; test.safe_run(); }
TEST(Core_DFT, accuracy) { CxCore_DFTTest test; test.safe_run(); }
TEST(Core_MulSpectrums, accuracy) { CxCore_MulSpectrumsTest test; test.safe_run(); }
TEST(Core_DivSpectrums, accuracy) { CV_DivSpectrumsTest test; test.safe_run(); }


class Core_DFTComplexOutputTest : public cvtest::BaseTest
{
public:
    Core_DFTComplexOutputTest() {}
    ~Core_DFTComplexOutputTest() {}
protected:
    void run(int)
    {
        RNG& rng = theRNG();
        for( int i = 0; i < 10; i++ )
        {
            int m = rng.uniform(2, 11);
            int n = rng.uniform(2, 11);
            int depth = rng.uniform(0, 2) + CV_32F;
            Mat src8u(m, n, depth), src(m, n, depth), dst(m, n, CV_MAKETYPE(depth, 2));
            Mat z = Mat::zeros(m, n, depth), dstz;
            randu(src8u, Scalar::all(0), Scalar::all(10));
            src8u.convertTo(src, src.type());
            dst = Scalar::all(123);
            Mat mv[] = {src, z}, srcz;
            merge(mv, 2, srcz);
            dft(srcz, dstz);
            dft(src, dst, DFT_COMPLEX_OUTPUT);
            if (cvtest::norm(dst, dstz, NORM_INF) > 1e-3)
            {
                cout << "actual:\n" << dst << endl << endl;
                cout << "reference:\n" << dstz << endl << endl;
                CV_Error(cv::Error::StsError, "");
            }
        }
    }
};

TEST(Core_DFT, complex_output) { Core_DFTComplexOutputTest test; test.safe_run(); }

TEST(Core_DFT, complex_output2)
{
    for( int i = 0; i < 100; i++ )
    {
        int type = theRNG().uniform(0, 2) ? CV_64F : CV_32F;
        int m = theRNG().uniform(1, 10);
        int n = theRNG().uniform(1, 10);
        Mat x(m, n, type), out;
        randu(x, -1., 1.);
        dft(x, out, DFT_ROWS | DFT_COMPLEX_OUTPUT);
        double nrm = cvtest::norm(out, NORM_INF);
        double thresh = n*m*2;
        if( nrm > thresh )
        {
            cout << "x: " << x << endl;
            cout << "out: " << out << endl;
            ASSERT_LT(nrm, thresh);
        }
    }
}

class Core_DXTReverseTest : public cvtest::BaseTest
{
public:
    enum Mode
    {
        ModeDFT,
        ModeDCT
    };
    Core_DXTReverseTest(Mode m) : mode(m) {}
private:
    Mode mode;
protected:
    void run(int)
    {
        for (int i = 0; i < 3; ++i)
        {
            if (mode == ModeDCT && i != 0)
                continue;
            int flags = 0;
            int flags_inv = DFT_INVERSE | DFT_SCALE;
            int cn_in = 0;
            int cn_out = 0;
            switch (i)
            {
                case 0: cn_in = 1; cn_out = 1; break;
                case 1: cn_in = 1; cn_out = 2; flags |= DFT_COMPLEX_OUTPUT; flags_inv |= DFT_REAL_OUTPUT; break;
                case 2: cn_in = 2; cn_out = 2; break;
            };
            for (int j = 0; j < 100; ++j)
            {
                RNG& rng = ts->get_rng();
                int type = rng.uniform(0, 2) ? CV_64F : CV_32F;
                int m = rng.uniform(1, 10);
                int n = rng.uniform(1, 10);
                if (mode == ModeDCT)
                {
                    m *= 2;
                    n *= 2;
                }
                Mat one(m, n, CV_MAKETYPE(type, cn_in));
                cvtest::randUni(rng, one, Scalar::all(-1.), Scalar::all(1.));
                Mat out;
                Mat two;
                if (mode == ModeDFT)
                {
                    cv::dft(one, out, flags);
                    cv::dft(out, two, flags_inv);
                }
                else if (mode == ModeDCT)
                {
                    cv::dct(one, out, flags);
                    cv::dct(out, two, flags_inv);
                }
                if (out.channels() != cn_out || two.channels() != cn_in || cvtest::norm(one, two, NORM_INF) > 1e-5)
                {
                    cout << "Test #" << j + 1 << " - "
                        << "elements: " << m << " x " << n << ", "
                        << "channels: "
                        << one.channels() << " (" << cn_in << ")" << " -> "
                        << out.channels() << " (" << cn_out << ")" << " -> "
                        << two.channels() << " (" << cn_in << ")"
                        << endl;
                    cout << "signal:\n" << one << endl << endl;
                    cout << "spectrum:\n" << out << endl << endl;
                    cout << "inverse:\n" << two << endl << endl;
                    ts->set_failed_test_info(cvtest::TS::FAIL_INVALID_OUTPUT);
                    break;
                }
            }
        }
    }
};

TEST(Core_DFT, reverse) { Core_DXTReverseTest test(Core_DXTReverseTest::ModeDFT); test.safe_run(); }
TEST(Core_DCT, reverse) { Core_DXTReverseTest test(Core_DXTReverseTest::ModeDCT); test.safe_run(); }

//////////////////////// 1D size sweep against the naive references ////////////////////////
// Covers every 5-smooth length up to 2048 plus small, odd, prime and "awkward" lengths, so that
// all radices (2/4/8 first stage, 3, 5, generic odd), all stage modes and all packing variants
// (CCS even/odd, DFT_COMPLEX_OUTPUT, DFT_REAL_OUTPUT, DCT/IDCT rows and columns) are exercised.
// Comparisons are tolerance-based: |out - ref| <= c*(log2(n)+2)*eps(T)*max|ref|.

static std::vector<int> dxtSweepSizes()
{
    std::vector<int> sizes;
    for (int n = 1; n <= 2048; n++)
    {
        int m = n;
        while (m % 2 == 0) m /= 2;
        while (m % 3 == 0) m /= 3;
        while (m % 5 == 0) m /= 5;
        if (m == 1)
            sizes.push_back(n);
    }
    // odd and prime lengths (generic odd radix, r0 = 1/3/5 first stages, radix >= 127 tables)
    static const int extra[] = { 7, 11, 13, 14, 21, 22, 26, 49, 57, 77, 98, 121, 143, 154, 242, 257, 284, 338, 1001, 1009, 1136, 2018 };
    for (size_t i = 0; i < sizeof(extra)/sizeof(extra[0]); i++)
        sizes.push_back(extra[i]);
    return sizes;
}

static double dxtSweepThresh(int depth, int n)
{
    double eps = depth == CV_32F ? FLT_EPSILON : DBL_EPSILON;
    // a generic odd-radix stage accumulates O(radix) terms per output, so the largest prime
    // factor enters the error bound linearly
    int m = n, maxf = 1;
    for (int f = 2; f*f <= m; f++)
        while (m % f == 0) { m /= f; maxf = f; }
    maxf = std::max(maxf, m);
    return 32*eps*(std::log((double)n)/std::log(2.) + 2 + maxf/16.);
}

// max |a - b| relative to max |b|
static double dxtRelDiff(const Mat& a, const Mat& b)
{
    double maxb = cvtest::norm(b, NORM_INF);
    return cvtest::norm(a, b, NORM_INF)/std::max(maxb, 1e-300);
}

static Mat dxtRandom(RNG& rng, int rows, int cols, int type)
{
    Mat m(rows, cols, type);
    cvtest::randUni(rng, m, Scalar::all(-1.), Scalar::all(1.));
    return m;
}

class Core_DFT_PrimeFactors : public testing::TestWithParam<int>
{
    bool useIPP;
    int threads;
protected:
    void SetUp() CV_OVERRIDE
    {
        useIPP = cv::ipp::useIPP();
        threads = cv::getNumThreads();
        cv::ipp::setUseIPP(false);
    }
    void TearDown() CV_OVERRIDE
    {
        cv::ipp::setUseIPP(useIPP);
        cv::setNumThreads(threads);
    }
};

TEST_P(Core_DFT_PrimeFactors, complex_reference)
{
    const int depth = GetParam();
    RNG& rng = theRNG();
    const int sizes[] = { 127, 257, 1009, 4093, 127*64 };
    const int flag_sets[] = { 0, DFT_SCALE, DFT_INVERSE, DFT_INVERSE | DFT_SCALE };
    for (int n : sizes)
    {
        Mat src = dxtRandom(rng, 1, n, CV_MAKETYPE(depth, 2)), input;
        src.convertTo(input, CV_64F);
        double eps = depth == CV_32F ? FLT_EPSILON : DBL_EPSILON;
        double tolerance = 32*eps*(1 + std::log((double)n)/std::log(2.))*cvtest::norm(src, NORM_L2);
        for (int flags : flag_sets)
        {
            SCOPED_TRACE(cv::format("n=%d depth=%d flags=%d", n, depth, flags));
            Mat out, actual;
            cv::dft(src, out, flags);
            out.convertTo(actual, CV_64F);
            // Independent direct sums, with exact integer angle reduction rather
            // than a recurrence. Sample large transforms to keep the test bounded.
            for (int k = 0; k < n; k += n <= 257 ? 1 : std::max(1, n/17))
            {
                long double re = 0, im = 0;
                for (int j = 0; j < n; j++)
                {
                    long double angle = 2*std::acos(-1.L)*(((int64)j*k) % n)/n;
                    if (!(flags & DFT_INVERSE))
                        angle = -angle;
                    long double wr = std::cos(angle), wi = std::sin(angle);
                    Vec2d v = input.at<Vec2d>(0, j);
                    re += v[0]*wr - v[1]*wi;
                    im += v[0]*wi + v[1]*wr;
                }
                double scale = flags & DFT_SCALE ? 1./n : 1.;
                EXPECT_NEAR(actual.at<Vec2d>(0, k)[0], (double)(re*scale), tolerance*scale);
                EXPECT_NEAR(actual.at<Vec2d>(0, k)[1], (double)(im*scale), tolerance*scale);
            }
            Mat inplace = src.clone();
            cv::dft(inplace, inplace, flags);
            EXPECT_EQ(0, cvtest::norm(inplace, out, NORM_INF));
        }
    }
}

TEST_P(Core_DFT_PrimeFactors, real_packing)
{
    const int depth = GetParam();
    RNG& rng = theRNG();
    const int sizes[] = { 257, 2018, 4093 };
    double tolerance = depth == CV_32F ? 3e-5 : 5e-13;
    for (int n : sizes)
    {
        SCOPED_TRACE(cv::format("n=%d depth=%d", n, depth));
        Mat src = dxtRandom(rng, 1, n, depth), complex, packed, full, back;
        cv::dft(src, complex, DFT_COMPLEX_OUTPUT);
        cv::dft(src, packed);
        full.create(1, n, CV_MAKETYPE(depth, 2));
        convertFromCCS(packed, packed, full, 0);
        EXPECT_LE(dxtRelDiff(full, complex), tolerance);
        EXPECT_EQ(0, depth == CV_32F ? (double)complex.at<Vec2f>(0, 0)[1] : complex.at<Vec2d>(0, 0)[1]);
        cv::dft(complex, back, DFT_INVERSE | DFT_SCALE | DFT_REAL_OUTPUT);
        EXPECT_LE(dxtRelDiff(back, src), tolerance);
        cv::dft(packed, packed, DFT_INVERSE | DFT_SCALE);
        EXPECT_LE(dxtRelDiff(packed, src), tolerance);
        Mat column = src.t(), colout;
        cv::dft(column, colout, DFT_COMPLEX_OUTPUT);
        EXPECT_LE(dxtRelDiff(colout.t(), complex), tolerance);
    }
}

TEST_P(Core_DFT_PrimeFactors, dynamic_range)
{
    const int depth = GetParam();
    RNG& rng = theRNG();
    Mat unit = dxtRandom(rng, 1, 4093, CV_MAKETYPE(depth, 2)), expected;
    const double amplitudes[] = { depth == CV_32F ? 1e34 : 1e300,
                                  depth == CV_32F ? 1e-30 : 1e-280 };
    const int flag_sets[] = { 0, DFT_INVERSE | DFT_SCALE };
    for (int flags : flag_sets)
    {
        cv::dft(unit, expected, flags);
        expected.convertTo(expected, CV_64F);
        for (double amplitude : amplitudes)
        {
            SCOPED_TRACE(cv::format("depth=%d amplitude=%g flags=%d", depth, amplitude, flags));
            Mat src, out, normalized;
            unit.convertTo(src, -1, amplitude);
            cv::dft(src, out, flags);
            ASSERT_TRUE(cv::checkRange(out));
            out.convertTo(normalized, CV_64F, 1./amplitude);
            EXPECT_LE(dxtRelDiff(normalized, expected), depth == CV_32F ? 1e-5 : 1e-12);
        }
    }
}

TEST_P(Core_DFT_PrimeFactors, coherent_large_input)
{
    const int depth = GetParam(), n = 4093;
    Mat unit(1, n, CV_64FC2), src, expected, out, normalized;
    for (int j = 0; j < n; ++j)
    {
        double angle = CV_PI*(double)(((int64)j*j) % (2*(int64)n))/n;
        unit.at<Vec2d>(0, j) = Vec2d(std::cos(angle), std::sin(angle));
    }
    double amplitude = depth == CV_32F ? 1e35 : 1e305;
    cv::dft(unit, expected);
    unit.convertTo(src, depth, amplitude);
    cv::dft(src, out);
    ASSERT_TRUE(cv::checkRange(out));
    out.convertTo(normalized, CV_64F, 1./amplitude);
    EXPECT_LE(dxtRelDiff(normalized, expected), depth == CV_32F ? 2e-5 : 1e-12);
}

TEST_P(Core_DFT_PrimeFactors, subnormal_input)
{
    const int depth = GetParam(), n = 4093;
    cv::FPDenormalsIgnoreHintScope preserveSubnormals(false);
    const double minNormal = depth == CV_32F ? std::numeric_limits<float>::min() :
                                             std::numeric_limits<double>::min();
    Mat probe(1, 64, depth, Scalar::all(minNormal/2)), restored;
    cv::add(probe, probe, restored);
    if (countNonZero(restored != minNormal) != 0)
        throw SkipTestException("Subnormal arithmetic is flushed to zero on this platform");
    const int exponent = depth == CV_32F ?
        std::numeric_limits<float>::min_exponent - std::numeric_limits<float>::digits :
        std::numeric_limits<double>::min_exponent - std::numeric_limits<double>::digits;
    Mat unit(1, n, CV_64FC2), src(1, n, CV_MAKETYPE(depth, 2)), expected, out;
    for (int j = 0; j < 2*n; j++)
    {
        const double value = (j*13 % 11) - 5;
        unit.ptr<double>()[j] = value;
        if (depth == CV_32F)
            src.ptr<float>()[j] = std::ldexp((float)value, exponent);
        else
            src.ptr<double>()[j] = std::ldexp(value, exponent);
    }
    cv::dft(unit, expected);
    cv::dft(src, out);
    ASSERT_TRUE(cv::checkRange(out));
    for (int j = 0; j < 2*n; j++)
    {
        const double value = depth == CV_32F ? out.ptr<float>()[j] : out.ptr<double>()[j];
        // Compare in units of the smallest subnormal to include final quantization.
        EXPECT_NEAR(expected.ptr<double>()[j], std::ldexp(value, -exponent), 1.);
    }
}

TEST_P(Core_DFT_PrimeFactors, strided_parallel)
{
    const int depth = GetParam();
    RNG& rng = theRNG();
    const int flag_sets[] = { 0, DFT_ROWS };
    for (Size size : { Size(257, 131), Size(4093, 33) })
    {
        for (int cn : { 1, 2 })
        {
            Mat parent = dxtRandom(rng, size.height + 2, size.width + 3, CV_MAKETYPE(depth, cn));
            Mat src = parent(Rect(1, 1, size.width, size.height));
            for (int flags : flag_sets)
            {
                SCOPED_TRACE(cv::format("size=%dx%d depth=%d cn=%d flags=%d",
                                       size.width, size.height, depth, cn, flags));
                Mat reference, outParent(parent.size(), parent.type());
                Mat out = outParent(Rect(1, 1, size.width, size.height)), back;
                cv::setNumThreads(1);
                cv::dft(src, reference, flags);
                cv::setNumThreads(4);
                cv::dft(src, out, flags);
                EXPECT_EQ(0, cvtest::norm(out, reference, NORM_INF));
                cv::dft(out, back, flags | DFT_INVERSE | DFT_SCALE);
                EXPECT_LE(dxtRelDiff(back, src), depth == CV_32F ? 5e-5 : 1e-12);
            }
            Mat padded = src.clone(), reference, out;
            int nonzero = size.height/2;
            padded.rowRange(nonzero, size.height).setTo(0);
            cv::dft(padded, reference);
            cv::dft(src, out, 0, nonzero);
            EXPECT_EQ(0, cvtest::norm(out, reference, NORM_INF));
        }
    }
}

TEST_P(Core_DFT_PrimeFactors, dct_plan_reuse)
{
    const int depth = GetParam();
    RNG& rng = theRNG();
    double tolerance = depth == CV_32F ? 3e-5 : 5e-13;
    const int flag_sets[] = { 0, DCT_INVERSE };
    for (int n : { 514, 2018 })
    {
        Mat src = dxtRandom(rng, 1, n, depth), reference, out;
        for (int flags : flag_sets)
        {
            DCT_1D(src, reference, flags);
            cv::dct(src, out, flags);
            EXPECT_LE(dxtRelDiff(out, reference), tolerance);
        }
    }
    // The same DCT plan is rebuilt for the row and column passes.
    for (Size size : { Size(514, 256), Size(256, 514) })
    {
        Mat src = dxtRandom(rng, size.height, size.width, depth), out, back;
        cv::dct(src, out);
        cv::dct(out, back, DCT_INVERSE);
        EXPECT_LE(dxtRelDiff(back, src), tolerance);
        cv::dct(src, out, DCT_ROWS);
        cv::dct(out, out, DCT_ROWS | DCT_INVERSE);
        EXPECT_LE(dxtRelDiff(out, src), tolerance);
    }
}

INSTANTIATE_TEST_CASE_P(Core, Core_DFT_PrimeFactors, testing::Values(CV_32F, CV_64F));


TEST(Core_DFT, sweep_1d)
{
    RNG& rng = cvtest::TS::ptr()->get_rng();
    std::vector<int> sizes = dxtSweepSizes();
    for (size_t si = 0; si < sizes.size(); si++)
    {
        int n = sizes[si];
        for (int depth = CV_32F; depth <= CV_64F; depth += CV_64F - CV_32F)
        {
            double thresh = dxtSweepThresh(depth, n);
            for (int sc = 0; sc < 2; sc++)
            {
                int scale_flag = sc ? DFT_SCALE : 0;
                SCOPED_TRACE(cv::format("n=%d depth=%d scale=%d", n, depth, sc));

                // complex -> complex, forward and inverse, and the round trip
                Mat x = dxtRandom(rng, 1, n, CV_MAKETYPE(depth, 2)), ref, refF, out, back;
                DFT_1D(x, refF, scale_flag);
                cv::dft(x, out, scale_flag);
                EXPECT_LE(dxtRelDiff(out, refF), thresh) << "C2C forward";
                DFT_1D(x, ref, DFT_INVERSE | scale_flag);
                cv::dft(x, out, DFT_INVERSE | scale_flag);
                EXPECT_LE(dxtRelDiff(out, ref), thresh) << "C2C inverse";
                cv::dft(x, out, 0);
                cv::dft(out, back, DFT_INVERSE | DFT_SCALE);
                EXPECT_LE(dxtRelDiff(back, x), thresh) << "C2C round trip";

                // real -> CCS, real -> complex, and back
                Mat xr = dxtRandom(rng, 1, n, depth), xc(1, n, CV_MAKETYPE(depth, 2)), full;
                xc = Scalar::all(0);
                cvtest::insert(xr, xc, 0);
                DFT_1D(xc, ref, scale_flag);
                cv::dft(xr, out, scale_flag);
                ASSERT_EQ(out.type(), depth);
                full.create(1, n, CV_MAKETYPE(depth, 2));
                convertFromCCS(out, out, full, 0);
                EXPECT_LE(dxtRelDiff(full, ref), thresh) << "R2C (CCS)";
                cv::dft(xr, out, scale_flag | DFT_COMPLEX_OUTPUT);
                ASSERT_EQ(out.type(), CV_MAKETYPE(depth, 2));
                EXPECT_LE(dxtRelDiff(out, ref), thresh) << "R2C (complex output)";

                cv::dft(xr, out, 0);
                cv::dft(out, back, DFT_INVERSE | DFT_SCALE);            // CCS -> real
                ASSERT_EQ(back.type(), depth);
                EXPECT_LE(dxtRelDiff(back, xr), thresh) << "C2R (CCS input)";
                cv::dft(xr, out, DFT_COMPLEX_OUTPUT);
                cv::dft(out, back, DFT_INVERSE | DFT_SCALE | DFT_REAL_OUTPUT);   // complex -> real
                ASSERT_EQ(back.type(), depth);
                EXPECT_LE(dxtRelDiff(back, xr), thresh) << "C2R (complex input)";

                // in-place
                Mat y = x.clone();
                cv::dft(y, y, scale_flag);
                EXPECT_LE(dxtRelDiff(y, refF), thresh) << "C2C in-place";
                y = xr.clone();
                cv::dft(y, y, scale_flag);
                cv::dft(xr, out, scale_flag);
                EXPECT_LE(dxtRelDiff(y, out), thresh) << "R2C in-place";
                cv::dft(y, y, DFT_INVERSE | DFT_SCALE);
                if (!sc)
                {
                    EXPECT_LE(dxtRelDiff(y, xr), thresh) << "C2R in-place";
                }

                // column vectors; the reference values do not depend on the layout
                Mat xcol = x.t();
                cv::dft(xcol, out, scale_flag);
                EXPECT_LE(dxtRelDiff(out, refF.reshape(0, n)), thresh) << "C2C column";
            }
        }
    }
}

// several rows through one plan (DFT_ROWS): every row must match the 1D transform of that row
TEST(Core_DFT, sweep_rows)
{
    RNG& rng = cvtest::TS::ptr()->get_rng();
    static const int sizes[] = { 1, 2, 3, 4, 5, 6, 8, 12, 15, 16, 30, 64, 100, 128, 243, 256, 1000, 1024 };
    for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++)
    {
        int n = sizes[si], rows = 5;
        for (int depth = CV_32F; depth <= CV_64F; depth += CV_64F - CV_32F)
        {
            double thresh = dxtSweepThresh(depth, n);
            SCOPED_TRACE(cv::format("n=%d depth=%d", n, depth));
            for (int cn = 1; cn <= 2; cn++)
            {
                for (int inv = 0; inv < 2; inv++)
                {
                    int flags = DFT_ROWS | (inv ? DFT_INVERSE | DFT_SCALE : 0);
                    Mat x = dxtRandom(rng, rows, n, CV_MAKETYPE(depth, cn)), out, rowout;
                    cv::dft(x, out, flags);
                    for (int i = 0; i < rows; i++)
                    {
                        cv::dft(x.row(i), rowout, flags & ~DFT_ROWS);
                        EXPECT_LE(dxtRelDiff(out.row(i), rowout), thresh) << "cn=" << cn << " inv=" << inv << " row " << i;
                    }
                }
            }
        }
    }
}

TEST(Core_DCT, sweep_1d)
{
    RNG& rng = cvtest::TS::ptr()->get_rng();
    std::vector<int> sizes = dxtSweepSizes();
    for (size_t si = 0; si < sizes.size(); si++)
    {
        int n = sizes[si];
        if (n % 2 != 0)
            continue;   // cv::dct() supports even lengths only
        Mat waveF = initDCTWave(n, false), waveI = waveF.t();   // shared by both depths
        for (int depth = CV_32F; depth <= CV_64F; depth += CV_64F - CV_32F)
        {
            double thresh = dxtSweepThresh(depth, n);
            SCOPED_TRACE(cv::format("n=%d depth=%d", n, depth));
            Mat x = dxtRandom(rng, 1, n, depth), refF, refI, out, back;
            DCT_1D(x, refF, 0, waveF);
            cv::dct(x, out, 0);
            EXPECT_LE(dxtRelDiff(out, refF), thresh) << "DCT";
            DCT_1D(x, refI, DCT_INVERSE, waveI);
            cv::dct(x, out, DCT_INVERSE);
            EXPECT_LE(dxtRelDiff(out, refI), thresh) << "IDCT";
            cv::dct(x, out, 0);
            cv::dct(out, back, DCT_INVERSE);
            EXPECT_LE(dxtRelDiff(back, x), thresh) << "DCT round trip";

            // in-place
            Mat y = x.clone();
            cv::dct(y, y, 0);
            EXPECT_LE(dxtRelDiff(y, out), thresh) << "DCT in-place";

            // column vector (strided source/destination inside the engine); the reference values are the same
            Mat xcol = x.t();
            cv::dct(xcol, out, 0);
            EXPECT_LE(dxtRelDiff(out, refF.reshape(0, n)), thresh) << "DCT column";
            cv::dct(xcol, out, DCT_INVERSE);
            EXPECT_LE(dxtRelDiff(out, refI.reshape(0, n)), thresh) << "IDCT column";

            // rows batch
            Mat xm = dxtRandom(rng, 3, n, depth), outm, rowout;
            cv::dct(xm, outm, DCT_ROWS);
            for (int i = 0; i < 3; i++)
            {
                cv::dct(xm.row(i), rowout, 0);
                EXPECT_LE(dxtRelDiff(outm.row(i), rowout), thresh) << "DCT rows, row " << i;
            }
        }
    }
}

// large 2D / DFT_ROWS / DCT transforms go through the parallel path; they must match the
// single-threaded result (same plan, different workspaces)
TEST(Core_DFT, parallel_large)
{
    RNG& rng = cvtest::TS::ptr()->get_rng();
    int nthreads0 = getNumThreads();
    // the 2D sizes keep >= 2 stripes in every pass of dftParallelStripes (rows, column batches, DCT lines)
    static const int sizes[][2] = { {512, 512}, {350, 750}, {1, 1 << 20}, {1 << 18, 1}, {513, 1000} };
    for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++)
    {
        int rows = sizes[si][0], cols = sizes[si][1];
        for (int depth = CV_32F; depth <= CV_64F; depth += CV_64F - CV_32F)
        {
            double thresh = dxtSweepThresh(depth, std::max(rows, cols));
            for (int cn = 1; cn <= 2; cn++)
            {
                static const int flag_sets[] = { 0, DFT_ROWS, DFT_INVERSE | DFT_SCALE, DFT_COMPLEX_OUTPUT,
                                                 DFT_INVERSE | DFT_SCALE | DFT_REAL_OUTPUT };
                for (size_t fi = 0; fi < sizeof(flag_sets)/sizeof(flag_sets[0]); fi++)
                {
                    int flags = flag_sets[fi];
                    if ((flags & DFT_COMPLEX_OUTPUT) && cn != 1) continue;
                    if ((flags & DFT_REAL_OUTPUT) && cn != 2) continue;
                    SCOPED_TRACE(cv::format("%dx%d depth=%d cn=%d flags=%d", rows, cols, depth, cn, flags));
                    Mat x = dxtRandom(rng, rows, cols, CV_MAKETYPE(depth, cn)), ref, out;
                    if ((flags & DFT_INVERSE) && cn == 1)
                    {
                        Mat xr = dxtRandom(rng, rows, cols, depth);
                        cv::dft(xr, x, 0);   // a valid CCS spectrum
                    }
                    setNumThreads(1);
                    cv::dft(x, ref, flags);
                    setNumThreads(nthreads0);
                    cv::dft(x, out, flags);
                    EXPECT_LE(dxtRelDiff(out, ref), thresh);
                    if (cn == 1 && !(flags & (DFT_INVERSE | DFT_COMPLEX_OUTPUT)) && rows % 2 == 0 && cols % 2 == 0)
                    {
                        setNumThreads(1);
                        cv::dct(x, ref, flags & DFT_ROWS ? DCT_ROWS : 0);
                        setNumThreads(nthreads0);
                        cv::dct(x, out, flags & DFT_ROWS ? DCT_ROWS : 0);
                        EXPECT_LE(dxtRelDiff(out, ref), thresh) << "dct";
                    }
                }
            }
        }
    }
    setNumThreads(nthreads0);
}

// 2D transform with nonzero_rows (only the first rows of the input are non-zero; the rest is
// not read on the forward pass, and only the first rows of the output are needed on the inverse)
TEST(Core_DFT, nonzero_rows)
{
    RNG& rng = cvtest::TS::ptr()->get_rng();
    static const int sizes[][2] = { {8, 16}, {15, 20}, {32, 32}, {60, 100}, {128, 96} };
    for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++)
    {
        int rows = sizes[si][0], cols = sizes[si][1];
        for (int depth = CV_32F; depth <= CV_64F; depth += CV_64F - CV_32F)
        {
            double thresh = dxtSweepThresh(depth, rows*cols);
            SCOPED_TRACE(cv::format("%dx%d depth=%d", rows, cols, depth));
            for (int cn = 1; cn <= 2; cn++)
            {
                int nz = rows/2 + 1;
                Mat x = dxtRandom(rng, rows, cols, CV_MAKETYPE(depth, cn));
                x.rowRange(nz, rows) = Scalar::all(0);
                Mat ref, out;
                cv::dft(x, ref, 0);
                cv::dft(x, out, 0, nz);
                EXPECT_LE(dxtRelDiff(out, ref), thresh) << "forward, cn=" << cn;
                Mat back, backref;
                if (cn == 1)
                {
                    // real inverse (columns first, then rows): only the first nz output rows are computed
                    cv::dft(ref, backref, DFT_INVERSE | DFT_SCALE);
                    cv::dft(ref, back, DFT_INVERSE | DFT_SCALE, nz);
                    EXPECT_LE(dxtRelDiff(back.rowRange(0, nz), backref.rowRange(0, nz)), thresh) << "inverse, cn=" << cn;
                }
                else
                {
                    // complex inverse (rows first, then columns): nonzero_rows refers to the input rows
                    ref.rowRange(nz, rows) = Scalar::all(0);
                    cv::dft(ref, backref, DFT_INVERSE | DFT_SCALE);
                    cv::dft(ref, back, DFT_INVERSE | DFT_SCALE, nz);
                    EXPECT_LE(dxtRelDiff(back, backref), thresh) << "inverse, cn=" << cn;
                }
            }
        }
    }
}

}} // namespace

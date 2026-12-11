// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"

#ifdef HAVE_EIGEN
#include <Eigen/Core>
#include <Eigen/Dense>
#include "opencv2/core/quaternion.hpp"
#include "opencv2/core/affine.hpp"
#include "opencv2/core/eigen.hpp"
#endif

#include "opencv2/core/cuda.hpp"
#include "opencv2/core/bindings_utils.hpp"

#include <cstring>

namespace opencv_test { namespace {

typedef testing::TestWithParam<std::tuple<int, Size> > Core_Transpose_C3;

TEST_P(Core_Transpose_C3, accuracy)
{
    const int type = std::get<0>(GetParam());
    const Size size = std::get<1>(GetParam());
    const size_t element_size = CV_ELEM_SIZE(type);

    Mat src_storage(size.height + 2, size.width + 4, type);
    Mat dst_storage(size.width + 2, size.height + 4, type);
    for (size_t i = 0; i < src_storage.total() * element_size; ++i)
        src_storage.data[i] = static_cast<uchar>((i * 37 + 11) & 255);
    std::memset(dst_storage.data, 0xa5, dst_storage.total() * element_size);

    Mat src = src_storage(Rect(1, 1, size.width, size.height));
    Mat dst = dst_storage(Rect(1, 1, size.height, size.width));
    cv::transpose(src, dst);

    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x)
            ASSERT_EQ(0, std::memcmp(src.ptr(y) + x * element_size,
                                     dst.ptr(x) + y * element_size, element_size))
                << "type=" << type << " size=" << size << " x=" << x << " y=" << y;
    for (int y = 0; y < dst_storage.rows; ++y)
    {
        for (int x = 0; x < dst_storage.cols; ++x)
        {
            if (x == 0 || x > size.height || y == 0 || y > size.width)
            {
                for (size_t b = 0; b < element_size; ++b)
                    ASSERT_EQ(0xa5, dst_storage.ptr(y)[x * element_size + b]);
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_Transpose_C3,
    testing::Combine(
        testing::Values(CV_8UC3, CV_8UC(6), CV_16SC3, CV_16FC3, CV_8UC(12), CV_32FC3),
        testing::Values(Size(2, 3), Size(137, 5), Size(133, 4), Size(19, 11))
    )
);

class Core_ReduceTest : public cvtest::BaseTest
{
public:
    Core_ReduceTest() {}
protected:
    void run( int) CV_OVERRIDE;
    int checkOp( const Mat& src, int dstType, int opType, const Mat& opRes, int dim );
    int checkCase( int srcType, int dstType, int dim, Size sz );
    int checkDim( int dim, Size sz );
    int checkSize( Size sz );
};

template<class Type>
void testReduce( const Mat& src, Mat& sum, Mat& avg, Mat& max, Mat& min, Mat& sum2, int dim )
{
    CV_Assert( src.channels() == 1 );
    if( dim == 0 ) // row
    {
        sum.create( 1, src.cols, CV_64FC1 );
        max.create( 1, src.cols, CV_64FC1 );
        min.create( 1, src.cols, CV_64FC1 );
        sum2.create( 1, src.cols, CV_64FC1 );
    }
    else
    {
        sum.create( src.rows, 1, CV_64FC1 );
        max.create( src.rows, 1, CV_64FC1 );
        min.create( src.rows, 1, CV_64FC1 );
        sum2.create( src.rows, 1, CV_64FC1 );
    }
    sum.setTo(Scalar(0));
    max.setTo(Scalar(-DBL_MAX));
    min.setTo(Scalar(DBL_MAX));
    sum2.setTo(Scalar(0));

    const Mat_<Type>& src_ = src;
    Mat_<double>& sum_ = (Mat_<double>&)sum;
    Mat_<double>& min_ = (Mat_<double>&)min;
    Mat_<double>& max_ = (Mat_<double>&)max;
    Mat_<double>& sum2_ = (Mat_<double>&)sum2;

    if( dim == 0 )
    {
        for( int ri = 0; ri < src.rows; ri++ )
        {
            for( int ci = 0; ci < src.cols; ci++ )
            {
                sum_(0, ci) += src_(ri, ci);
                max_(0, ci) = std::max( max_(0, ci), (double)src_(ri, ci) );
                min_(0, ci) = std::min( min_(0, ci), (double)src_(ri, ci) );
                sum2_(0, ci) += ((double)src_(ri, ci))*((double)src_(ri, ci));
            }
        }
    }
    else
    {
        for( int ci = 0; ci < src.cols; ci++ )
        {
            for( int ri = 0; ri < src.rows; ri++ )
            {
                sum_(ri, 0) += src_(ri, ci);
                max_(ri, 0) = std::max( max_(ri, 0), (double)src_(ri, ci) );
                min_(ri, 0) = std::min( min_(ri, 0), (double)src_(ri, ci) );
                sum2_(ri, 0) += ((double)src_(ri, ci))*((double)src_(ri, ci));
            }
        }
    }
    sum.convertTo( avg, CV_64FC1 );
    avg = avg * (1.0 / (dim==0 ? (double)src.rows : (double)src.cols));
}

void getMatTypeStr( int type, string& str)
{
    str = type == CV_8UC1 ? "CV_8UC1" :
    type == CV_8SC1 ? "CV_8SC1" :
    type == CV_16UC1 ? "CV_16UC1" :
    type == CV_16SC1 ? "CV_16SC1" :
    type == CV_32SC1 ? "CV_32SC1" :
    type == CV_32FC1 ? "CV_32FC1" :
    type == CV_64FC1 ? "CV_64FC1" : "unsupported matrix type";
}

int Core_ReduceTest::checkOp( const Mat& src, int dstType, int opType, const Mat& opRes, int dim )
{
    int srcType = src.type();
    bool support = false;
    if( opType == REDUCE_SUM || opType == REDUCE_AVG || opType == REDUCE_SUM2 )
    {
        if( srcType == CV_8U && (dstType == CV_32S || dstType == CV_32F || dstType == CV_64F) )
            support = true;
        if( srcType == CV_8S && (dstType == CV_32S || dstType == CV_32F || dstType == CV_64F) )
            support = true;
        if( srcType == CV_32S && dstType == CV_64F )
            support = true;
        if( srcType == CV_16U && (dstType == CV_32F || dstType == CV_64F) )
            support = true;
        if( srcType == CV_16S && (dstType == CV_32F || dstType == CV_64F) )
            support = true;
        if( srcType == CV_32F && (dstType == CV_32F || dstType == CV_64F) )
            support = true;
        if( srcType == CV_64F && dstType == CV_64F)
            support = true;
    }
    else if( opType == REDUCE_MAX )
    {
        if( srcType == CV_8U && dstType == CV_8U )
            support = true;
        if( srcType == CV_8S && dstType == CV_8S )
            support = true;
        if( srcType == CV_16U && dstType == CV_16U )
            support = true;
        if( srcType == CV_16S && dstType == CV_16S )
            support = true;
        if( srcType == CV_32S && dstType == CV_32S )
            support = true;
        if( srcType == CV_32F && dstType == CV_32F )
            support = true;
        if( srcType == CV_64F && dstType == CV_64F )
            support = true;
    }
    else if( opType == REDUCE_MIN )
    {
        if( srcType == CV_8U && dstType == CV_8U)
            support = true;
        if( srcType == CV_8S && dstType == CV_8S )
            support = true;
        if( srcType == CV_16U && dstType == CV_16U )
            support = true;
        if( srcType == CV_16S && dstType == CV_16S )
            support = true;
        if( srcType == CV_32S && dstType == CV_32S )
            support = true;
        if( srcType == CV_32F && dstType == CV_32F)
            support = true;
        if( srcType == CV_64F && dstType == CV_64F)
            support = true;
    }
    if( !support )
        return cvtest::TS::OK;

    double eps = 0.0;
    if ( opType == REDUCE_SUM || opType == REDUCE_AVG || opType == REDUCE_SUM2 )
    {
        if ( dstType == CV_32F )
            eps = 1.e-5;
        else if( dstType == CV_64F )
            eps = 1.e-8;
        else if ( dstType == CV_32S )
            eps = 0.6;
    }

    CV_Assert( opRes.type() == CV_64FC1 );
    Mat _dst, dst, diff;
    cv::reduce( src, _dst, dim, opType, dstType );
    _dst.convertTo( dst, CV_64FC1 );

    absdiff( opRes,dst,diff );
    bool check = false;
    if (dstType == CV_32F || dstType == CV_64F)
        check = countNonZero(diff>eps*dst) > 0;
    else
        check = countNonZero(diff>eps) > 0;
    if( check )
    {
        char msg[100];
        const char* opTypeStr =
          opType == REDUCE_SUM ? "REDUCE_SUM" :
          opType == REDUCE_AVG ? "REDUCE_AVG" :
          opType == REDUCE_MAX ? "REDUCE_MAX" :
          opType == REDUCE_MIN ? "REDUCE_MIN" :
          opType == REDUCE_SUM2 ? "REDUCE_SUM2" :
          "unknown operation type";
        string srcTypeStr, dstTypeStr;
        getMatTypeStr( src.type(), srcTypeStr );
        getMatTypeStr( dstType, dstTypeStr );
        const char* dimStr = dim == 0 ? "ROWS" : "COLS";

        snprintf( msg, sizeof(msg), "bad accuracy with srcType = %s, dstType = %s, opType = %s, dim = %s",
                srcTypeStr.c_str(), dstTypeStr.c_str(), opTypeStr, dimStr );
        ts->printf( cvtest::TS::LOG, msg );
        return cvtest::TS::FAIL_BAD_ACCURACY;
    }
    return cvtest::TS::OK;
}

int Core_ReduceTest::checkCase( int srcType, int dstType, int dim, Size sz )
{
    int code = cvtest::TS::OK, tempCode;
    Mat src, sum, avg, max, min, sum2;

    src.create( sz, srcType );
    randu( src, Scalar(0), Scalar(100) );

    if( srcType == CV_8UC1 )
        testReduce<uchar>( src, sum, avg, max, min, sum2, dim );
    else if( srcType == CV_8SC1 )
        testReduce<char>( src, sum, avg, max, min, sum2, dim );
    else if( srcType == CV_16UC1 )
        testReduce<unsigned short int>( src, sum, avg, max, min, sum2, dim );
    else if( srcType == CV_16SC1 )
        testReduce<short int>( src, sum, avg, max, min, sum2, dim );
    else if( srcType == CV_32SC1 )
        testReduce<int>( src, sum, avg, max, min, sum2, dim );
    else if( srcType == CV_32FC1 )
        testReduce<float>( src, sum, avg, max, min, sum2, dim );
    else if( srcType == CV_64FC1 )
        testReduce<double>( src, sum, avg, max, min, sum2, dim );
    else
        CV_Assert( 0 );

    // 1. sum
    tempCode = checkOp( src, dstType, REDUCE_SUM, sum, dim );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    // 2. avg
    tempCode = checkOp( src, dstType, REDUCE_AVG, avg, dim );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    // 3. max
    tempCode = checkOp( src, dstType, REDUCE_MAX, max, dim );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    // 4. min
    tempCode = checkOp( src, dstType, REDUCE_MIN, min, dim );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    // 5. sum2
    tempCode = checkOp( src, dstType, REDUCE_SUM2, sum2, dim );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    return code;
}

int Core_ReduceTest::checkDim( int dim, Size sz )
{
    int code = cvtest::TS::OK, tempCode;

    // CV_8UC1
    tempCode = checkCase( CV_8UC1, CV_8UC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkCase( CV_8UC1, CV_32SC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkCase( CV_8UC1, CV_32FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkCase( CV_8UC1, CV_64FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    // CV_8SC1
    tempCode = checkCase( CV_8SC1, CV_8SC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkCase( CV_8SC1, CV_32SC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkCase( CV_8SC1, CV_32FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkCase( CV_8SC1, CV_64FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    // CV_32SC1
    tempCode = checkCase( CV_32SC1, CV_32SC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkCase( CV_32SC1, CV_64FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    // CV_16UC1
    tempCode = checkCase( CV_16UC1, CV_32FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkCase( CV_16UC1, CV_64FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    // CV_16SC1
    tempCode = checkCase( CV_16SC1, CV_32FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkCase( CV_16SC1, CV_64FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    // CV_32FC1
    tempCode = checkCase( CV_32FC1, CV_32FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkCase( CV_32FC1, CV_64FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    // CV_64FC1
    tempCode = checkCase( CV_64FC1, CV_64FC1, dim, sz );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    return code;
}

int Core_ReduceTest::checkSize( Size sz )
{
    int code = cvtest::TS::OK, tempCode;

    tempCode = checkDim( 0, sz ); // rows
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkDim( 1, sz ); // cols
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    return code;
}

void Core_ReduceTest::run( int )
{
    int code = cvtest::TS::OK, tempCode;

    tempCode = checkSize( Size(1,1) );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkSize( Size(1,100) );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkSize( Size(100,1) );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    tempCode = checkSize( Size(1000,500) );
    code = tempCode != cvtest::TS::OK ? tempCode : code;

    ts->set_failed_test_info( code );
}

TEST(Core_PCA, accuracy)
{
    const Size sz(200, 500);

    double diffPrjEps, diffBackPrjEps,
    prjEps, backPrjEps,
    evalEps, evecEps;
    int maxComponents = 100;
    double retainedVariance = 0.95;
    Mat rPoints(sz, CV_32FC1), rTestPoints(sz, CV_32FC1);
    RNG rng(12345);

    rng.fill( rPoints, RNG::UNIFORM, Scalar::all(0.0), Scalar::all(1.0) );
    rng.fill( rTestPoints, RNG::UNIFORM, Scalar::all(0.0), Scalar::all(1.0) );

    PCA rPCA( rPoints, Mat(), PCA::DATA_AS_ROW, maxComponents ), cPCA;

    // 1. check C++ PCA & ROW
    Mat rPrjTestPoints = rPCA.project( rTestPoints );
    Mat rBackPrjTestPoints = rPCA.backProject( rPrjTestPoints );

    Mat avg(1, sz.width, CV_32FC1 );
    cv::reduce( rPoints, avg, 0, REDUCE_AVG );
    Mat Q = rPoints - repeat( avg, rPoints.rows, 1 ), Qt = Q.t(), eval, evec;
    Q = Qt * Q;
    Q = Q /(float)rPoints.rows;

    eigen( Q, eval, evec );
    /*SVD svd(Q);
     evec = svd.vt;
     eval = svd.w;*/

    Mat subEval( maxComponents, 1, eval.type(), eval.ptr() ),
    subEvec( maxComponents, evec.cols, evec.type(), evec.ptr() );

    // check eigen()
    double eigenEps = 1e-4;
    double err;
    for(int i = 0; i < Q.rows; i++ )
    {
        Mat v = evec.row(i).t();
        Mat Qv = Q * v;

        Mat lv = eval.at<float>(i,0) * v;
        err = cvtest::norm(Qv, lv, NORM_L2 | NORM_RELATIVE);
        EXPECT_LE(err, eigenEps) << "bad accuracy of eigen(); i = " << i;
    }
    // check pca eigenvalues
    evalEps = 1e-5, evecEps = 5e-3;
    err = cvtest::norm(rPCA.eigenvalues, subEval, NORM_L2 | NORM_RELATIVE);
    EXPECT_LE(err , evalEps) << "pca.eigenvalues is incorrect (PCA::DATA_AS_ROW)";
    // check pca eigenvectors
    for(int i = 0; i < subEvec.rows; i++)
    {
        Mat r0 = rPCA.eigenvectors.row(i);
        Mat r1 = subEvec.row(i);
        // eigenvectors have normalized length, but both directions v and -v are valid
        double err1 = cvtest::norm(r0, r1, NORM_L2 | NORM_RELATIVE);
        double err2 = cvtest::norm(r0, -r1, NORM_L2 | NORM_RELATIVE);
        err = std::min(err1, err2);
        if (err > evecEps)
        {
            Mat tmp;
            absdiff(rPCA.eigenvectors, subEvec, tmp);
            double mval = 0; Point mloc;
            minMaxLoc(tmp, 0, &mval, 0, &mloc);

            EXPECT_LE(err, evecEps) << "pca.eigenvectors is incorrect (PCA::DATA_AS_ROW) at " << i << " "
                << cv::format("max diff is %g at (i=%d, j=%d) (%g vs %g)\n",
                        mval, mloc.y, mloc.x, rPCA.eigenvectors.at<float>(mloc.y, mloc.x),
                        subEvec.at<float>(mloc.y, mloc.x))
                << "r0=" << r0 << std::endl
                << "r1=" << r1 << std::endl
                << "err1=" << err1 << " err2=" << err2
            ;
        }
    }

    prjEps = 1.265, backPrjEps = 1.265;
    for( int i = 0; i < rTestPoints.rows; i++ )
    {
        // check pca project
        Mat subEvec_t = subEvec.t();
        Mat prj = rTestPoints.row(i) - avg; prj *= subEvec_t;
        err = cvtest::norm(rPrjTestPoints.row(i), prj, NORM_L2 | NORM_RELATIVE);
        if (err < prjEps)
        {
            EXPECT_LE(err, prjEps) << "bad accuracy of project() (PCA::DATA_AS_ROW)";
            continue;
        }
        // check pca backProject
        Mat backPrj = rPrjTestPoints.row(i) * subEvec + avg;
        err = cvtest::norm(rBackPrjTestPoints.row(i), backPrj, NORM_L2 | NORM_RELATIVE);
        if (err > backPrjEps)
        {
            EXPECT_LE(err, backPrjEps) << "bad accuracy of backProject() (PCA::DATA_AS_ROW)";
            continue;
        }
    }

    // 2. check C++ PCA & COL
    cPCA( rPoints.t(), Mat(), PCA::DATA_AS_COL, maxComponents );
    diffPrjEps = 1, diffBackPrjEps = 1;
    Mat ocvPrjTestPoints = cPCA.project(rTestPoints.t());
    err = cvtest::norm(cv::abs(ocvPrjTestPoints), cv::abs(rPrjTestPoints.t()), NORM_L2 | NORM_RELATIVE);
    ASSERT_LE(err, diffPrjEps) << "bad accuracy of project() (PCA::DATA_AS_COL)";
    err = cvtest::norm(cPCA.backProject(ocvPrjTestPoints), rBackPrjTestPoints.t(), NORM_L2 | NORM_RELATIVE);
    ASSERT_LE(err, diffBackPrjEps) << "bad accuracy of backProject() (PCA::DATA_AS_COL)";

    // 3. check C++ PCA w/retainedVariance
    cPCA( rPoints.t(), Mat(), PCA::DATA_AS_COL, retainedVariance );
    diffPrjEps = 1, diffBackPrjEps = 1;
    Mat rvPrjTestPoints = cPCA.project(rTestPoints.t());

    if( cPCA.eigenvectors.rows > maxComponents)
        err = cvtest::norm(cv::abs(rvPrjTestPoints.rowRange(0,maxComponents)), cv::abs(rPrjTestPoints.t()), NORM_L2 | NORM_RELATIVE);
    else
        err = cvtest::norm(cv::abs(rvPrjTestPoints), cv::abs(rPrjTestPoints.colRange(0,cPCA.eigenvectors.rows).t()), NORM_L2 | NORM_RELATIVE);

    ASSERT_LE(err, diffPrjEps) << "bad accuracy of project() (PCA::DATA_AS_COL); retainedVariance=" << retainedVariance;
    err = cvtest::norm(cPCA.backProject(rvPrjTestPoints), rBackPrjTestPoints.t(), NORM_L2 | NORM_RELATIVE);
    ASSERT_LE(err, diffBackPrjEps) << "bad accuracy of backProject() (PCA::DATA_AS_COL); retainedVariance=" << retainedVariance;

    // Test read and write
    const std::string filename = cv::tempfile("PCA_store.yml");
    FileStorage fs( filename, FileStorage::WRITE );
    rPCA.write( fs );
    fs.release();

    PCA lPCA;
    fs.open( filename, FileStorage::READ );
    lPCA.read( fs.root() );
    err = cvtest::norm(rPCA.eigenvectors, lPCA.eigenvectors, NORM_L2 | NORM_RELATIVE);
    EXPECT_LE(err, 0) << "bad accuracy of write/load functions (YML)";
    err = cvtest::norm(rPCA.eigenvalues, lPCA.eigenvalues, NORM_L2 | NORM_RELATIVE);
    EXPECT_LE(err, 0) << "bad accuracy of write/load functions (YML)";
    err = cvtest::norm(rPCA.mean, lPCA.mean, NORM_L2 | NORM_RELATIVE);
    EXPECT_LE(err, 0) << "bad accuracy of write/load functions (YML)";
    EXPECT_EQ(0, remove(filename.c_str()));
}

class Core_ArrayOpTest : public cvtest::BaseTest
{
public:
    Core_ArrayOpTest();
    ~Core_ArrayOpTest();
protected:
    void run(int) CV_OVERRIDE;
};


Core_ArrayOpTest::Core_ArrayOpTest()
{
}
Core_ArrayOpTest::~Core_ArrayOpTest() {}

static string idx2string(const int* idx, int dims)
{
    char buf[256];
    char* ptr = buf;
    for( int k = 0; k < dims; k++ )
    {
        snprintf(ptr, sizeof(buf) - (ptr - buf), "%4d ", idx[k]);
        ptr += strlen(ptr);
    }
    ptr[-1] = '\0';
    return string(buf);
}

static const int* string2idx(const string& s, int* idx, int dims)
{
    const char* ptr = s.c_str();
    for( int k = 0; k < dims; k++ )
    {
        int n = 0;
        sscanf(ptr, "%d%n", idx + k, &n);
        ptr += n;
    }
    return idx;
}

static double getValue(SparseMat& M, const int* idx, RNG& rng)
{
    int d = M.dims();
    size_t hv = 0, *phv = 0;
    if( (unsigned)rng % 2 )
    {
        hv = d == 2 ? M.hash(idx[0], idx[1]) :
        d == 3 ? M.hash(idx[0], idx[1], idx[2]) : M.hash(idx);
        phv = &hv;
    }

    const uchar* ptr = d == 2 ? M.ptr(idx[0], idx[1], false, phv) :
    d == 3 ? M.ptr(idx[0], idx[1], idx[2], false, phv) :
    M.ptr(idx, false, phv);
    return !ptr ? 0 : M.type() == CV_32F ? *(float*)ptr : M.type() == CV_64F ? *(double*)ptr : 0;
}

static void eraseValue(SparseMat& M, const int* idx, RNG& rng)
{
    int d = M.dims();
    size_t hv = 0, *phv = 0;
    if( (unsigned)rng % 2 )
    {
        hv = d == 2 ? M.hash(idx[0], idx[1]) :
        d == 3 ? M.hash(idx[0], idx[1], idx[2]) : M.hash(idx);
        phv = &hv;
    }

    if( d == 2 )
        M.erase(idx[0], idx[1], phv);
    else if( d == 3 )
        M.erase(idx[0], idx[1], idx[2], phv);
    else
        M.erase(idx, phv);
}

static void setValue(SparseMat& M, const int* idx, double value, RNG& rng)
{
    int d = M.dims();
    size_t hv = 0, *phv = 0;
    if( (unsigned)rng % 2 )
    {
        hv = d == 2 ? M.hash(idx[0], idx[1]) :
        d == 3 ? M.hash(idx[0], idx[1], idx[2]) : M.hash(idx);
        phv = &hv;
    }

    uchar* ptr = d == 2 ? M.ptr(idx[0], idx[1], true, phv) :
    d == 3 ? M.ptr(idx[0], idx[1], idx[2], true, phv) :
    M.ptr(idx, true, phv);
    if( M.type() == CV_32F )
        *(float*)ptr = (float)value;
    else if( M.type() == CV_64F )
        *(double*)ptr = value;
    else
        CV_Error(cv::Error::StsUnsupportedFormat, "");
}

#if defined(__GNUC__) && (__GNUC__ >= 11)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif

template<typename Pixel>
struct InitializerFunctor{
    /// Initializer for cv::Mat::forEach test
    void operator()(Pixel & pixel, const int * idx) const {
        pixel.x = idx[0];
        pixel.y = idx[1];
        pixel.z = idx[2];
    }
};

template<typename Pixel>
struct InitializerFunctor5D{
    /// Initializer for cv::Mat::forEach test (5 dimensional case)
    void operator()(Pixel & pixel, const int * idx) const {
        pixel[0] = idx[0];
        pixel[1] = idx[1];
        pixel[2] = idx[2];
        pixel[3] = idx[3];
        pixel[4] = idx[4];
    }
};

#if defined(__GNUC__) && (__GNUC__ == 11 || __GNUC__ == 12)
#pragma GCC diagnostic pop
#endif


template<typename Pixel>
struct EmptyFunctor
{
    void operator()(const Pixel &, const int *) const {}
};


void Core_ArrayOpTest::run( int /* start_from */)
{
    int errcount = 0;

    // test cv::Mat::forEach
    {
        const int dims[3] = { 101, 107, 7 };
        typedef cv::Point3i Pixel;

        cv::Mat a = cv::Mat::zeros(3, dims, CV_32SC3);
        InitializerFunctor<Pixel> initializer;

        a.forEach<Pixel>(initializer);

        uint64 total = 0;
        bool error_reported = false;
        for (int i0 = 0; i0 < dims[0]; ++i0) {
            for (int i1 = 0; i1 < dims[1]; ++i1) {
                for (int i2 = 0; i2 < dims[2]; ++i2) {
                    Pixel& pixel = a.at<Pixel>(i0, i1, i2);
                    if (pixel.x != i0 || pixel.y != i1 || pixel.z != i2) {
                        if (!error_reported) {
                            ts->printf(cvtest::TS::LOG, "forEach is not correct.\n"
                                "First error detected at (%d, %d, %d).\n", pixel.x, pixel.y, pixel.z);
                            error_reported = true;
                        }
                        errcount++;
                    }
                    total += pixel.x;
                    total += pixel.y;
                    total += pixel.z;
                }
            }
        }
        uint64 total2 = 0;
        for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); ++i) {
            total2 += ((dims[i] - 1) * dims[i] / 2) * dims[0] * dims[1] * dims[2] / dims[i];
        }
        if (total != total2) {
            ts->printf(cvtest::TS::LOG, "forEach is not correct because total is invalid.\n");
            errcount++;
        }
    }

    // test cv::Mat::forEach
    // with a matrix that has more dimensions than columns
    // See https://github.com/opencv/opencv/issues/8447
    {
        const int dims[5] = { 2, 2, 2, 2, 2 };
        typedef cv::Vec<int, 5> Pixel;

        cv::Mat a = cv::Mat::zeros(5, dims, CV_32SC(5));
        InitializerFunctor5D<Pixel> initializer;

        a.forEach<Pixel>(initializer);

        uint64 total = 0;
        bool error_reported = false;
        for (int i0 = 0; i0 < dims[0]; ++i0) {
            for (int i1 = 0; i1 < dims[1]; ++i1) {
                for (int i2 = 0; i2 < dims[2]; ++i2) {
                    for (int i3 = 0; i3 < dims[3]; ++i3) {
                        for (int i4 = 0; i4 < dims[4]; ++i4) {
                            const int i[5] = { i0, i1, i2, i3, i4 };
                            Pixel& pixel = a.at<Pixel>(i);
                            if (pixel[0] != i0 || pixel[1] != i1 || pixel[2] != i2 || pixel[3] != i3 || pixel[4] != i4) {
                                if (!error_reported) {
                                    ts->printf(cvtest::TS::LOG, "forEach is not correct.\n"
                                        "First error detected at position (%d, %d, %d, %d, %d), got value (%d, %d, %d, %d, %d).\n",
                                        i0, i1, i2, i3, i4,
                                        pixel[0], pixel[1], pixel[2], pixel[3], pixel[4]);
                                    error_reported = true;
                                }
                                errcount++;
                            }
                            total += pixel[0];
                            total += pixel[1];
                            total += pixel[2];
                            total += pixel[3];
                            total += pixel[4];
                        }
                    }
                }
            }
        }
        uint64 total2 = 0;
        for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); ++i) {
            total2 += ((dims[i] - 1) * dims[i] / 2) * dims[0] * dims[1] * dims[2] * dims[3] * dims[4] / dims[i];
        }
        if (total != total2) {
            ts->printf(cvtest::TS::LOG, "forEach is not correct because total is invalid.\n");
            errcount++;
        }
    }

    // test const cv::Mat::forEach
    {
        const Mat a(10, 10, CV_32SC3);
        Mat b(10, 10, CV_32SC3);
        const Mat & c = b;
        a.forEach<Point3i>(EmptyFunctor<Point3i>());
        b.forEach<Point3i>(EmptyFunctor<const Point3i>());
        c.forEach<Point3i>(EmptyFunctor<Point3i>());
        // tests compilation, no runtime check is needed
    }

    RNG rng;
    const int MAX_DIM = 5, MAX_DIM_SZ = 10;
    // sparse matrix operations
    for( int si = 0; si < 10; si++ )
    {
        int depth = (unsigned)rng % 2 == 0 ? CV_32F : CV_64F;
        int dims = ((unsigned)rng % MAX_DIM) + 1;
        int i, k, size[MAX_DIM]={0}, idx[MAX_DIM]={0};
        vector<string> all_idxs;
        vector<double> all_vals;
        vector<double> all_vals2;
        string sidx, min_sidx, max_sidx;
        double min_val=0, max_val=0;

        int p = 1;
        for( k = 0; k < dims; k++ )
        {
            size[k] = ((unsigned)rng % MAX_DIM_SZ) + 1;
            p *= size[k];
        }
        SparseMat M( dims, size, depth );
        map<string, double> M0;

        int nz0 = (unsigned)rng % std::max(p/5,10);
        nz0 = std::min(std::max(nz0, 1), p);
        all_vals.resize(nz0);
        all_vals2.resize(nz0);
        Mat_<double> _all_vals(all_vals), _all_vals2(all_vals2);
        rng.fill(_all_vals, RNG::UNIFORM, Scalar(-1000), Scalar(1000));
        if( depth == CV_32F )
        {
            Mat _all_vals_f;
            _all_vals.convertTo(_all_vals_f, CV_32F);
            _all_vals_f.convertTo(_all_vals, CV_64F);
        }
        _all_vals.convertTo(_all_vals2, _all_vals2.type(), 2);
        if( depth == CV_32F )
        {
            Mat _all_vals2_f;
            _all_vals2.convertTo(_all_vals2_f, CV_32F);
            _all_vals2_f.convertTo(_all_vals2, CV_64F);
        }

        minMaxLoc(_all_vals, &min_val, &max_val);
        double _norm0 = cv/*test*/::norm(_all_vals, NORM_INF);
        double _norm1 = cv/*test*/::norm(_all_vals, NORM_L1);
        double _norm2 = cv/*test*/::norm(_all_vals, NORM_L2);

        for( i = 0; i < nz0; i++ )
        {
            for(;;)
            {
                for( k = 0; k < dims; k++ )
                    idx[k] = (unsigned)rng % size[k];
                sidx = idx2string(idx, dims);
                if( M0.count(sidx) == 0 )
                    break;
            }
            all_idxs.push_back(sidx);
            M0[sidx] = all_vals[i];
            if( all_vals[i] == min_val )
                min_sidx = sidx;
            if( all_vals[i] == max_val )
                max_sidx = sidx;
            setValue(M, idx, all_vals[i], rng);
            double v = getValue(M, idx, rng);
            if( v != all_vals[i] )
            {
                ts->printf(cvtest::TS::LOG, "%d. immediately after SparseMat[%s]=%.20g the current value is %.20g\n",
                           i, sidx.c_str(), all_vals[i], v);
                errcount++;
                break;
            }
        }

        MatND Md;
        M.copyTo(Md);
        SparseMat M3; SparseMat(Md).convertTo(M3, Md.type(), 2);

        int nz1 = (int)M.nzcount(), nz2 = (int)M3.nzcount();
        double norm0 = cv/*test*/::norm(M, NORM_INF);
        double norm1 = cv/*test*/::norm(M, NORM_L1);
        double norm2 = cv/*test*/::norm(M, NORM_L2);
        double eps = depth == CV_32F ? FLT_EPSILON*100 : DBL_EPSILON*1000;

        if( nz1 != nz0 || nz2 != nz0)
        {
            errcount++;
            ts->printf(cvtest::TS::LOG, "%d: The number of non-zero elements before/after converting to/from dense matrix is not correct: %d/%d (while it should be %d)\n",
                       si, nz1, nz2, nz0 );
            break;
        }

        if( fabs(norm0 - _norm0) > fabs(_norm0)*eps ||
           fabs(norm1 - _norm1) > fabs(_norm1)*eps ||
           fabs(norm2 - _norm2) > fabs(_norm2)*eps )
        {
            errcount++;
            ts->printf(cvtest::TS::LOG, "%d: The norms are different: %.20g/%.20g/%.20g vs %.20g/%.20g/%.20g\n",
                       si, norm0, norm1, norm2, _norm0, _norm1, _norm2 );
            break;
        }

        int n = (unsigned)rng % std::max(p/5,10);
        n = std::min(std::max(n, 1), p) + nz0;

        for( i = 0; i < n; i++ )
        {
            double val1, val3, val0;
            if(i < nz0)
            {
                sidx = all_idxs[i];
                string2idx(sidx, idx, dims);
                val0 = all_vals[i];
            }
            else
            {
                for( k = 0; k < dims; k++ )
                    idx[k] = (unsigned)rng % size[k];
                sidx = idx2string(idx, dims);
                val0 = M0[sidx];
            }
            val1 = getValue(M, idx, rng);
            val3 = getValue(M3, idx, rng);

            if( val1 != val0 || fabs(val3 - val0*2) > fabs(val0*2)*FLT_EPSILON )
            {
                errcount++;
                ts->printf(cvtest::TS::LOG, "SparseMat M[%s] = %g/%g (while it should be %g)\n", sidx.c_str(), val1, val3, val0 );
                break;
            }
        }

        for( i = 0; i < n; i++ )
        {
            double val1;
            if(i < nz0)
            {
                sidx = all_idxs[i];
                string2idx(sidx, idx, dims);
            }
            else
            {
                for( k = 0; k < dims; k++ )
                    idx[k] = (unsigned)rng % size[k];
                sidx = idx2string(idx, dims);
            }
            eraseValue(M, idx, rng);
            val1 = getValue(M, idx, rng);
            if( val1 != 0 )
            {
                errcount++;
                ts->printf(cvtest::TS::LOG, "SparseMat: after deleting M[%s], it is = %g (while it should be 0)\n", sidx.c_str(), val1 );
                break;
            }
        }

        int nz = (int)M.nzcount();
        if( nz != 0 )
        {
            errcount++;
            ts->printf(cvtest::TS::LOG, "The number of non-zero elements after removing all the elements = %d (while it should be 0)\n", nz );
            break;
        }

        int idx1[MAX_DIM], idx2[MAX_DIM];
        double val1 = 0, val2 = 0;
        M3 = SparseMat(Md);
        cv::minMaxLoc(M3, &val1, &val2, idx1, idx2);
        string s1 = idx2string(idx1, dims), s2 = idx2string(idx2, dims);
        if( val1 != min_val || val2 != max_val || s1 != min_sidx || s2 != max_sidx )
        {
            errcount++;
            ts->printf(cvtest::TS::LOG, "%d. Sparse: The value and positions of minimum/maximum elements are different from the reference values and positions:\n\t"
                       "(%g, %g, %s, %s) vs (%g, %g, %s, %s)\n", si, val1, val2, s1.c_str(), s2.c_str(),
                       min_val, max_val, min_sidx.c_str(), max_sidx.c_str());
            break;
        }

        cv::minMaxIdx(Md, &val1, &val2, idx1, idx2);
        s1 = idx2string(idx1, dims), s2 = idx2string(idx2, dims);
        if( (min_val < 0 && (val1 != min_val || s1 != min_sidx)) ||
           (max_val > 0 && (val2 != max_val || s2 != max_sidx)) )
        {
            errcount++;
            ts->printf(cvtest::TS::LOG, "%d. Dense: The value and positions of minimum/maximum elements are different from the reference values and positions:\n\t"
                       "(%g, %g, %s, %s) vs (%g, %g, %s, %s)\n", si, val1, val2, s1.c_str(), s2.c_str(),
                       min_val, max_val, min_sidx.c_str(), max_sidx.c_str());
            break;
        }
    }

    ts->set_failed_test_info(errcount == 0 ? cvtest::TS::OK : cvtest::TS::FAIL_INVALID_OUTPUT);
}


template <class T>
int calcDiffElemCountImpl(const vector<Mat>& mv, const Mat& m)
{
    int diffElemCount = 0;
    const int mChannels = m.channels();
    for(int y = 0; y < m.rows; y++)
    {
        for(int x = 0; x < m.cols; x++)
        {
            const T* mElem = &m.at<T>(y, x*mChannels);
            size_t loc = 0;
            for(size_t i = 0; i < mv.size(); i++)
            {
                const size_t mvChannel = mv[i].channels();
                const T* mvElem = &mv[i].at<T>(y, x*(int)mvChannel);
                for(size_t li = 0; li < mvChannel; li++)
                    if(mElem[loc + li] != mvElem[li])
                        diffElemCount++;
                loc += mvChannel;
            }
            CV_Assert(loc == (size_t)mChannels);
        }
    }
    return diffElemCount;
}

static
int calcDiffElemCount(const vector<Mat>& mv, const Mat& m)
{
    int depth = m.depth();
    switch (depth)
    {
    case CV_8U:
        return calcDiffElemCountImpl<uchar>(mv, m);
    case CV_8S:
        return calcDiffElemCountImpl<char>(mv, m);
    case CV_16U:
        return calcDiffElemCountImpl<unsigned short>(mv, m);
    case CV_16S:
        return calcDiffElemCountImpl<short int>(mv, m);
    case CV_32S:
        return calcDiffElemCountImpl<int>(mv, m);
    case CV_32F:
        return calcDiffElemCountImpl<float>(mv, m);
    case CV_64F:
        return calcDiffElemCountImpl<double>(mv, m);
    }

    return INT_MAX;
}

class Core_MergeSplitBaseTest : public cvtest::BaseTest
{
protected:
    virtual int run_case(int depth, size_t channels, const Size& size, RNG& rng) = 0;

    virtual void run(int) CV_OVERRIDE
    {
        // m is Mat
        // mv is vector<Mat>
        const int minMSize = 1;
        const int maxMSize = 100;
        const size_t maxMvSize = 10;

        RNG& rng = theRNG();
        Size mSize(rng.uniform(minMSize, maxMSize), rng.uniform(minMSize, maxMSize));
        size_t mvSize = rng.uniform(1, maxMvSize);

        int res = cvtest::TS::OK;
        int curRes = run_case(CV_8U, mvSize, mSize, rng);
        res = curRes != cvtest::TS::OK ? curRes : res;

        curRes = run_case(CV_8S, mvSize, mSize, rng);
        res = curRes != cvtest::TS::OK ? curRes : res;

        curRes = run_case(CV_16U, mvSize, mSize, rng);
        res = curRes != cvtest::TS::OK ? curRes : res;

        curRes = run_case(CV_16S, mvSize, mSize, rng);
        res = curRes != cvtest::TS::OK ? curRes : res;

        curRes = run_case(CV_32S, mvSize, mSize, rng);
        res = curRes != cvtest::TS::OK ? curRes : res;

        curRes = run_case(CV_32F, mvSize, mSize, rng);
        res = curRes != cvtest::TS::OK ? curRes : res;

        curRes = run_case(CV_64F, mvSize, mSize, rng);
        res = curRes != cvtest::TS::OK ? curRes : res;

        ts->set_failed_test_info(res);
    }
};

class Core_MergeTest : public Core_MergeSplitBaseTest
{
public:
    Core_MergeTest() {}
    ~Core_MergeTest() {}

protected:
    virtual int run_case(int depth, size_t matCount, const Size& size, RNG& rng) CV_OVERRIDE
    {
        const int maxMatChannels = 10;

        vector<Mat> src(matCount);
        int channels = 0;
        for(size_t i = 0; i < src.size(); i++)
        {
            Mat m(size, CV_MAKETYPE(depth, rng.uniform(1,maxMatChannels)));
            rng.fill(m, RNG::UNIFORM, 0, 100, true);
            channels += m.channels();
            src[i] = m;
        }

        Mat dst;
        merge(src, dst);

        // check result
        std::stringstream commonLog;
        commonLog << "Depth " << depth << " :";
        if(dst.depth() != depth)
        {
            ts->printf(cvtest::TS::LOG, "%s incorrect depth of dst (%d instead of %d)\n",
                       commonLog.str().c_str(), dst.depth(), depth);
            return cvtest::TS::FAIL_INVALID_OUTPUT;
        }
        if(dst.size() != size)
        {
            ts->printf(cvtest::TS::LOG, "%s incorrect size of dst (%d x %d instead of %d x %d)\n",
                       commonLog.str().c_str(), dst.rows, dst.cols, size.height, size.width);
            return cvtest::TS::FAIL_INVALID_OUTPUT;
        }
        if(dst.channels() != channels)
        {
            ts->printf(cvtest::TS::LOG, "%s: incorrect channels count of dst (%d instead of %d)\n",
                       commonLog.str().c_str(), dst.channels(), channels);
            return cvtest::TS::FAIL_INVALID_OUTPUT;
        }

        int diffElemCount = calcDiffElemCount(src, dst);
        if(diffElemCount > 0)
        {
            ts->printf(cvtest::TS::LOG, "%s: there are incorrect elements in dst (part of them is %f)\n",
                       commonLog.str().c_str(), static_cast<float>(diffElemCount)/(channels*size.area()));
            return cvtest::TS::FAIL_INVALID_OUTPUT;
        }

        return cvtest::TS::OK;
    }
};

class Core_SplitTest : public Core_MergeSplitBaseTest
{
public:
    Core_SplitTest() {}
    ~Core_SplitTest() {}

protected:
    virtual int run_case(int depth, size_t channels, const Size& size, RNG& rng) CV_OVERRIDE
    {
        Mat src(size, CV_MAKETYPE(depth, (int)channels));
        rng.fill(src, RNG::UNIFORM, 0, 100, true);

        vector<Mat> dst;
        split(src, dst);

        // check result
        std::stringstream commonLog;
        commonLog << "Depth " << depth << " :";
        if(dst.size() != channels)
        {
            ts->printf(cvtest::TS::LOG, "%s incorrect count of matrices in dst (%d instead of %d)\n",
                       commonLog.str().c_str(), dst.size(), channels);
            return cvtest::TS::FAIL_INVALID_OUTPUT;
        }
        for(size_t i = 0; i < dst.size(); i++)
        {
            if(dst[i].size() != size)
            {
                ts->printf(cvtest::TS::LOG, "%s incorrect size of dst[%d] (%d x %d instead of %d x %d)\n",
                           commonLog.str().c_str(), i, dst[i].rows, dst[i].cols, size.height, size.width);
                return cvtest::TS::FAIL_INVALID_OUTPUT;
            }
            if(dst[i].depth() != depth)
            {
                ts->printf(cvtest::TS::LOG, "%s: incorrect depth of dst[%d] (%d instead of %d)\n",
                           commonLog.str().c_str(), i, dst[i].depth(), depth);
                return cvtest::TS::FAIL_INVALID_OUTPUT;
            }
            if(dst[i].channels() != 1)
            {
                ts->printf(cvtest::TS::LOG, "%s: incorrect channels count of dst[%d] (%d instead of %d)\n",
                           commonLog.str().c_str(), i, dst[i].channels(), 1);
                return cvtest::TS::FAIL_INVALID_OUTPUT;
            }
        }

        int diffElemCount = calcDiffElemCount(dst, src);
        if(diffElemCount > 0)
        {
            ts->printf(cvtest::TS::LOG, "%s: there are incorrect elements in dst (part of them is %f)\n",
                       commonLog.str().c_str(), static_cast<float>(diffElemCount)/(channels*size.area()));
            return cvtest::TS::FAIL_INVALID_OUTPUT;
        }

        return cvtest::TS::OK;
    }
};

TEST(Core_Reduce, accuracy) { Core_ReduceTest test; test.safe_run(); }

typedef testing::TestWithParam<testing::tuple<int, int, int> > Core_ReduceFP16;

TEST_P(Core_ReduceFP16, matches_widened_reference)
{
    const int channels = get<0>(GetParam());
    const int dim = get<1>(GetParam());
    const int op = get<2>(GetParam());
    Mat1f values(9, 11 * channels);
    for (int row = 0; row < values.rows; ++row)
        for (int col = 0; col < values.cols; ++col)
            values(row, col) = ((row * 11 + col) % 49 - 24) * 0.0625f;
    Mat storage;
    values.reshape(channels).convertTo(storage, CV_16F);
    Mat src = storage(Rect(1, 1, 9, 7));
    const bool extrema = op == REDUCE_MIN || op == REDUCE_MAX;
    const int dtype = extrema ? CV_16F : CV_64F;
    Mat dst, wide, expected;
    cv::reduce(src, dst, dim, op, dtype);
    src.convertTo(wide, CV_64F);
    cv::reduce(wide, expected, dim, op, CV_64F);
    ASSERT_EQ(dst.size(), expected.size());
    ASSERT_EQ(dst.type(), CV_MAKETYPE(dtype, channels));
    dst.convertTo(dst, CV_64F);
    EXPECT_LE(cvtest::norm(dst, expected, NORM_INF), 1e-12);
}

INSTANTIATE_TEST_CASE_P(/**/, Core_ReduceFP16,
                        testing::Combine(testing::Values(1, 3, 9), testing::Values(0, 1),
                                         testing::Values(REDUCE_SUM, REDUCE_AVG, REDUCE_SUM2, REDUCE_MIN, REDUCE_MAX)));

TEST(Core_Reduce, fp16_vector_keeps_matrix_output)
{
    const Mat1f values({4}, {1, 2, 3, 4});
    Mat src, dst;
    values.convertTo(src, CV_16F);
    ASSERT_EQ(src.dims, 1);
    cv::reduce(src, dst, 0, REDUCE_SUM, CV_32F);
    ASSERT_EQ(dst.dims, 2);
    ASSERT_EQ(dst.size(), Size(1, 1));
    ASSERT_EQ(dst.type(), CV_32F);
    EXPECT_EQ(dst.at<float>(0, 0), 10.f);
}

// Core_ReduceTest fills with randu(0, 100), so it never reaches the range where a 32-bit
// accumulator would overflow. CV_32S reduces through a double accumulator for that reason.
TEST(Core_Reduce, int32_accumulator_does_not_overflow)
{
    const int n = 64;
    for (int dim = 0; dim <= 1; dim++)
    {
        for (int v : {INT_MAX, INT_MIN})
        {
            SCOPED_TRACE(cv::format("dim=%d v=%d", dim, v));
            const cv::Mat src = dim == 0 ? cv::Mat(n, 1, CV_32SC1, cv::Scalar(v))
                                         : cv::Mat(1, n, CV_32SC1, cv::Scalar(v));
            cv::Mat res;

            cv::reduce(src, res, dim, cv::REDUCE_SUM, CV_64F);
            EXPECT_DOUBLE_EQ((double)v * n, res.at<double>(0, 0));

            cv::reduce(src, res, dim, cv::REDUCE_AVG, CV_64F);
            EXPECT_DOUBLE_EQ((double)v, res.at<double>(0, 0));

            cv::reduce(src, res, dim, cv::REDUCE_SUM2, CV_64F);
            EXPECT_DOUBLE_EQ((double)v * (double)v * n, res.at<double>(0, 0));

            cv::reduce(src, res, dim, cv::REDUCE_MAX, -1);
            EXPECT_EQ(v, res.at<int>(0, 0));
        }
    }
}

TEST(Core_Reduce, wide_sum_of_8bit_input)
{
    for (int value : {255, -128})
    {
        const int depth = value > 0 ? CV_8U : CV_8S;
        const int limit = value > 0 ? INT_MAX / value : INT_MIN / value;
        const cv::Mat row(1, limit + 1, depth, cv::Scalar(value));
        for (int n : {limit, limit + 1})
        {
            const double expected = static_cast<double>(n) * value;
            for (int dim : {0, 1})
            {
                SCOPED_TRACE(cv::format("value=%d n=%d dim=%d", value, n, dim));
                const cv::Mat src = row.colRange(0, n).reshape(1, dim == 0 ? n : 1);
                cv::Mat dst;
                cv::reduce(src, dst, dim, cv::REDUCE_SUM, CV_64F);
                EXPECT_EQ(expected, dst.at<double>(0, 0));
                cv::reduce(src, dst, dim, cv::REDUCE_SUM, CV_32F);
                EXPECT_EQ(static_cast<float>(expected), dst.at<float>(0, 0));
                if (n > limit)
                {
                    cv::reduce(src, dst, dim, cv::REDUCE_AVG, CV_32F);
                    EXPECT_EQ(static_cast<float>(value), dst.at<float>(0, 0));
                }
            }
        }
    }
}

TEST(Core_Reduce, int8_signed_extremes)
{
    for (int dim = 0; dim <= 1; dim++)
    {
        SCOPED_TRACE(cv::format("dim=%d", dim));
        const schar vals[4] = { -128, 127, -1, 0 };
        cv::Mat src = dim == 0 ? cv::Mat(4, 1, CV_8SC1) : cv::Mat(1, 4, CV_8SC1);
        for (int i = 0; i < 4; i++)
            src.ptr<schar>(dim == 0 ? i : 0)[dim == 0 ? 0 : i] = vals[i];
        cv::Mat res;

        cv::reduce(src, res, dim, cv::REDUCE_SUM, CV_32S);
        EXPECT_EQ(-2, res.at<int>(0, 0));

        cv::reduce(src, res, dim, cv::REDUCE_SUM2, CV_64F);
        EXPECT_DOUBLE_EQ(128.0 * 128 + 127.0 * 127 + 1.0, res.at<double>(0, 0));

        cv::reduce(src, res, dim, cv::REDUCE_MAX, -1);
        EXPECT_EQ(127, res.at<schar>(0, 0));

        cv::reduce(src, res, dim, cv::REDUCE_MIN, -1);
        EXPECT_EQ(-128, res.at<schar>(0, 0));
    }
}
TEST(Core_Array, basic_operations) { Core_ArrayOpTest test; test.safe_run(); }

TEST(Core_Merge, shape_operations) { Core_MergeTest test; test.safe_run(); }
TEST(Core_Split, shape_operations) { Core_SplitTest test; test.safe_run(); }

TEST(Core_Split, empty_std_array_output)
{
    std::array<Mat, 3> outputs = {
        Mat::ones(2, 2, CV_8U),
        Mat::ones(3, 1, CV_32F),
        Mat::eye(2, 3, CV_64F)
    };

    for( size_t i = 0; i < outputs.size(); i++ )
        ASSERT_FALSE(outputs[i].empty());

    EXPECT_NO_THROW(split(Mat(), outputs));

    EXPECT_EQ((size_t)3, outputs.size());
    for( size_t i = 0; i < outputs.size(); i++ )
        EXPECT_TRUE(outputs[i].empty());
}


TEST(Core_IOArray, submat_assignment)
{
    Mat1f A = Mat1f::zeros(2,2);
    Mat1f B = Mat1f::ones(1,3);

    EXPECT_THROW( B.colRange(0,3).copyTo(A.row(0)), cv::Exception );

    EXPECT_NO_THROW( B.colRange(0,2).copyTo(A.row(0)) );

    EXPECT_EQ( 1.0f, A(0,0) );
    EXPECT_EQ( 1.0f, A(0,1) );
}

void OutputArray_create1(OutputArray m) { m.create(1, 2, CV_32S); }
void OutputArray_create2(OutputArray m) { m.create(1, 3, CV_32F); }

TEST(Core_IOArray, submat_create)
{
    Mat1f A = Mat1f::zeros(2,2);

    EXPECT_THROW( OutputArray_create1(A.row(0)), cv::Exception );
    EXPECT_THROW( OutputArray_create2(A.row(0)), cv::Exception );
}

TEST(Core_Mat, issue4457_pass_null_ptr)
{
    ASSERT_ANY_THROW(cv::Mat mask(45, 45, CV_32F, 0));
}

TEST(Core_Mat, reshape_1942)
{
    cv::Mat A = cv::Mat_<float>({2, 3}, {3.4884074f, 1.4159607f, 0.78737736f,  2.3456569f, -0.88010466f, 0.3009364f});
    int cn = 0;
    ASSERT_NO_THROW(
        cv::Mat_<float> M = A.reshape(3);
        cn = M.channels();
    );
    ASSERT_EQ(1, cn);
}

static void check_ndim_shape(const cv::Mat &mat, int cn, int ndims, const int *sizes)
{
    EXPECT_EQ(mat.channels(), cn);
    EXPECT_EQ(mat.dims, ndims);

    if (mat.dims != ndims)
        return;

    for (int i = 0; i < ndims; i++)
        EXPECT_EQ(mat.size[i], sizes[i]);
}

TEST(Core_Mat, reshape_ndims_2)
{
    const cv::Mat A(8, 16, CV_8UC3);
    cv::Mat B;

    {
        int new_sizes_mask[] = { 0, 3, 4, 4 };
        int new_sizes_real[] = { 8, 3, 4, 4 };
        ASSERT_NO_THROW(B = A.reshape(1, 4, new_sizes_mask));
        check_ndim_shape(B, 1, 4, new_sizes_real);
    }
    {
        int new_sizes[] = { 16, 8 };
        ASSERT_NO_THROW(B = A.reshape(0, 2, new_sizes));
        check_ndim_shape(B, 3, 2, new_sizes);
        EXPECT_EQ(B.rows, new_sizes[0]);
        EXPECT_EQ(B.cols, new_sizes[1]);
    }
    {
        int new_sizes[] = { 2, 5, 1, 3 };
        cv::Mat A_sliced = A(cv::Range::all(), cv::Range(0, 15));
        ASSERT_ANY_THROW(A_sliced.reshape(4, 4, new_sizes));
    }
}

TEST(Core_Mat, reshape_ndims_4)
{
    const int sizes[] = { 2, 6, 4, 12 };
    const cv::Mat A(4, sizes, CV_8UC3);
    cv::Mat B;

    {
        int new_sizes_mask[] = { 0, 864 };
        int new_sizes_real[] = { 2, 864 };
        ASSERT_NO_THROW(B = A.reshape(1, 2, new_sizes_mask));
        check_ndim_shape(B, 1, 2, new_sizes_real);
        EXPECT_EQ(B.rows, new_sizes_real[0]);
        EXPECT_EQ(B.cols, new_sizes_real[1]);
    }
    {
        int new_sizes_mask[] = { 4, 0, 0, 2, 3 };
        int new_sizes_real[] = { 4, 6, 4, 2, 3 };
        ASSERT_NO_THROW(B = A.reshape(0, 5, new_sizes_mask));
        check_ndim_shape(B, 3, 5, new_sizes_real);
    }
    {
        int new_sizes_mask[] = { 1, 1 };
        ASSERT_ANY_THROW(A.reshape(0, 2, new_sizes_mask));
    }
    {
        int new_sizes_mask[] = { 4, 6, 3, 3, 0 };
        ASSERT_ANY_THROW(A.reshape(0, 5, new_sizes_mask));
    }
}

TEST(Core_Mat, reinterpret_Mat_8UC3_8SC3)
{
    cv::Mat A(8, 16, CV_8UC3, cv::Scalar(1, 2, 3));
    cv::Mat B = A.reinterpret(CV_8SC3);

    EXPECT_EQ(A.data, B.data);
    EXPECT_EQ(B.type(), CV_8SC3);
}

TEST(Core_Mat, reinterpret_Mat_8UC4_32FC1)
{
    cv::Mat A(8, 16, CV_8UC4, cv::Scalar(1, 2, 3, 4));
    cv::Mat B = A.reinterpret(CV_32FC1);

    EXPECT_EQ(A.data, B.data);
    EXPECT_EQ(B.type(), CV_32FC1);
}

TEST(Core_Mat, reinterpret_OutputArray_8UC3_8SC3) {
    cv::Mat A(8, 16, CV_8UC3, cv::Scalar(1, 2, 3));
    cv::OutputArray C(A);
    cv::Mat B = C.reinterpret(CV_8SC3);

    EXPECT_EQ(A.data, B.data);
    EXPECT_EQ(B.type(), CV_8SC3);
}

TEST(Core_Mat, reinterpret_OutputArray_8UC4_32FC1) {
    cv::Mat A(8, 16, CV_8UC4, cv::Scalar(1, 2, 3, 4));
    cv::OutputArray C(A);
    cv::Mat B = C.reinterpret(CV_32FC1);

    EXPECT_EQ(A.data, B.data);
    EXPECT_EQ(B.type(), CV_32FC1);
}

TEST(Core_Mat, push_back)
{
    Mat a = Mat_<float>({1, 2}, {3.4884074f, 1.4159607f});
    Mat b = Mat_<float>({1, 2}, {0.78737736f, 2.3456569f});

    a.push_back(b);

    ASSERT_EQ(2, a.cols);
    ASSERT_EQ(2, a.rows);

    ASSERT_FLOAT_EQ(3.4884074f, a.at<float>(0, 0));
    ASSERT_FLOAT_EQ(1.4159607f, a.at<float>(0, 1));
    ASSERT_FLOAT_EQ(0.78737736f, a.at<float>(1, 0));
    ASSERT_FLOAT_EQ(2.3456569f, a.at<float>(1, 1));

    Mat c = Mat_<float>({2, 2}, {-0.88010466f, 0.3009364f, 2.22399974f, -5.45933905f});

    ASSERT_EQ(c.rows, a.cols);

    a.push_back(c.t());

    ASSERT_EQ(2, a.cols);
    ASSERT_EQ(4, a.rows);

    ASSERT_FLOAT_EQ(3.4884074f, a.at<float>(0, 0));
    ASSERT_FLOAT_EQ(1.4159607f, a.at<float>(0, 1));
    ASSERT_FLOAT_EQ(0.78737736f, a.at<float>(1, 0));
    ASSERT_FLOAT_EQ(2.3456569f, a.at<float>(1, 1));
    ASSERT_FLOAT_EQ(-0.88010466f, a.at<float>(2, 0));
    ASSERT_FLOAT_EQ(2.22399974f, a.at<float>(2, 1));
    ASSERT_FLOAT_EQ(0.3009364f, a.at<float>(3, 0));
    ASSERT_FLOAT_EQ(-5.45933905f, a.at<float>(3, 1));

    a.push_back(Mat::ones(2, 2, CV_32FC1));

    ASSERT_EQ(6, a.rows);

    for(int row=4; row<a.rows; row++) {

        for(int col=0; col<a.cols; col++) {

            ASSERT_FLOAT_EQ(1.f, a.at<float>(row, col));
        }
    }
}

TEST(Core_Mat, copyToConvertTo_Empty)
{
    cv::Mat A(0, 0, CV_16SC2), B, C;
    A.copyTo(B);
    ASSERT_EQ(A.type(), B.type());
    A.convertTo(C, CV_32SC2);
    ASSERT_EQ(C.type(), CV_32SC2);
    cv::Mat D;
    A.convertTo(D, -1);
    ASSERT_EQ(D.type(), A.type());
    cv::Mat_<cv::Vec2f> E;
    A.convertTo(E, -1);
    ASSERT_EQ(E.type(), CV_32FC2);
}

// Regression test for https://github.com/opencv/opencv/issues/28343
// copyTo on empty fixed-type matrices should be a no-op and succeed
template <typename T> class Core_Mat_copyTo : public testing::Test {};
TYPED_TEST_CASE_P(Core_Mat_copyTo);

TYPED_TEST_P(Core_Mat_copyTo, EmptyFixedType)
{
    cv::Mat_<TypeParam> a;
    cv::Mat_<TypeParam> b;
    EXPECT_NO_THROW(a.copyTo(b));
    EXPECT_TRUE(b.empty());
    // Verify type is still consistent after copyTo
    EXPECT_EQ(b.type(), cv::traits::Type<TypeParam>::value);
}

REGISTER_TYPED_TEST_CASE_P(Core_Mat_copyTo, EmptyFixedType);
typedef ::testing::Types<uchar, schar, ushort, short, int, float, double> AllMatDepths;
INSTANTIATE_TYPED_TEST_CASE_P(CopyToTest, Core_Mat_copyTo, AllMatDepths);

TEST(Core_Mat, copyNx1ToVector)
{
    cv::Mat_<uchar> src({5, 1}, {1, 2, 3, 4, 5});
    cv::Mat_<uchar> ref_dst8;
    cv::Mat_<ushort> ref_dst16;
    std::vector<uchar> dst8;
    std::vector<ushort> dst16;

    src.copyTo(ref_dst8);
    src.copyTo(dst8);

    ASSERT_PRED_FORMAT2(cvtest::MatComparator(0, 0), ref_dst8, cv::Mat_<uchar>(dst8).reshape(1, 5));

    src.convertTo(ref_dst16, CV_16U);
    src.convertTo(dst16, CV_16U);

    ASSERT_PRED_FORMAT2(cvtest::MatComparator(0, 0), ref_dst16, cv::Mat_<ushort>(dst16).reshape(1, 5));
}

TEST(Core_Mat, copyMakeBoderUndefinedBehavior)
{
    Mat1b src(4, 4), dst;
    randu(src, Scalar(10), Scalar(100));
    // This could trigger a (signed int)*size_t operation which is undefined behavior.
    cv::copyMakeBorder(src, dst, 1, 1, 1, 1, cv::BORDER_REFLECT_101);
    EXPECT_EQ(0, cv::norm(src.row(1), dst(Rect(1,0,4,1))));
    EXPECT_EQ(0, cv::norm(src.row(2), dst(Rect(1,5,4,1))));
    EXPECT_EQ(0, cv::norm(src.col(1), dst(Rect(0,1,1,4))));
    EXPECT_EQ(0, cv::norm(src.col(2), dst(Rect(5,1,1,4))));
}

TEST(Core_Mat, zeros)
{
  // Should not fail during linkage.
  const int dims[] = {2, 2, 4};
  cv::Mat1f mat = cv::Mat1f::zeros(3, dims);
}

TEST(Core_Matx, fromMat_)
{
    Mat_<double> a = Mat_<double>({2, 2}, {10, 11, 12, 13});
    Matx22d b(a);
    ASSERT_EQ( cvtest::norm(a, b, NORM_INF), 0.);
}

TEST(Core_Matx, from_initializer_list)
{
    Mat_<double> a = Mat_<double>({2, 2}, {10, 11, 12, 13});
    Matx22d b = {10, 11, 12, 13};
    ASSERT_EQ( cvtest::norm(a, b, NORM_INF), 0.);
    Mat_<double> c({2, 2}, {10, 11, 12, 13});
    ASSERT_EQ( cvtest::norm(c, b, NORM_INF), 0.);
}

TEST(Core_Mat, regression_9507)
{
    cv::Mat m = Mat::zeros(5, 5, CV_8UC3);
    cv::Mat m2{m};
    EXPECT_EQ(25u, m2.total());
}

TEST(Core_Mat, extractChannel_inplace_29568)
{
    // https://github.com/opencv/opencv/issues/29568
    // extractChannel() must support in-place operation (dst aliasing src).
    Mat mat(3, 3, CV_8UC3, Scalar(1, 2, 3));
    ASSERT_NO_THROW(cv::extractChannel(mat, mat, 1));
    EXPECT_EQ(1, mat.channels());
    EXPECT_EQ(Size(3, 3), mat.size());
    EXPECT_EQ(0, cv::norm(mat, Mat(3, 3, CV_8UC1, Scalar(2)), NORM_INF));
}

// insertChannel and extractChannel on every depth: only the chosen channel changes
typedef testing::TestWithParam<std::tuple<perf::MatType, int> > Core_InsertExtractChannel;
TEST_P(Core_InsertExtractChannel, accuracy)
{
    const int depth = std::get<0>(GetParam());
    const int cn = std::get<1>(GetParam());

    for (int coi = 0; coi < cn; coi++)
    {
        Mat dst(5, 7, CV_MAKETYPE(depth, cn), Scalar::all(1));
        Mat channel(5, 7, depth, Scalar::all(0));

        insertChannel(channel, dst, coi);

        std::vector<Mat> planes;
        split(dst, planes);
        for (int c = 0; c < cn; c++)
        {
            Mat expected(5, 7, depth, Scalar::all(c == coi ? 0 : 1));
            EXPECT_EQ(0, cv::norm(planes[c], expected, NORM_INF)) << "coi=" << coi << " c=" << c;
        }

        Mat extracted;
        extractChannel(dst, extracted, coi);
        EXPECT_EQ(depth, extracted.type());
        EXPECT_EQ(0, cv::norm(extracted, channel, NORM_INF)) << "coi=" << coi;
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_InsertExtractChannel, testing::Combine(
    testing::Range(perf::MatType(CV_8U), perf::MatType(CV_DEPTH_CURR_MAX)),
    testing::Range(2, 5)));

TEST(Core_Mat, empty)
{
    // Should not crash.
    uint8_t data[2] = {0, 1};
    cv::Mat mat_nd(/*ndims=*/0, /*sizes=*/nullptr, CV_8UC1, /*data=*/data);
    cv::Mat1b mat(0, 0, /*data=*/data, /*steps=*/1);
    EXPECT_EQ(mat_nd.dims, 0);
    EXPECT_EQ(mat.dims, 2);
#if CV_VERSION_MAJOR < 5
    EXPECT_LE(mat_nd.total(), 0u);
    EXPECT_TRUE(mat_nd.empty());
#else
    EXPECT_LE(mat_nd.total(), 1u);
    EXPECT_FALSE(mat_nd.empty());
#endif
    EXPECT_EQ(mat.total(), 0u);
    EXPECT_TRUE(mat.empty());
}

TEST(Core_InputArray, empty)
{
    vector<vector<Point> > data;
    ASSERT_TRUE( _InputArray(data).empty() );
}

TEST(Core_InputArray, element_empty)
{
    Mat src = Mat::ones(2, 2, CV_8U);

    std::vector<Mat> mats(2);
    mats[1] = src;
    InputArray matInput(mats);
    EXPECT_TRUE(matInput.empty(0));
    EXPECT_FALSE(matInput.empty(1));

    std::vector<UMat> umats(2);
    src.copyTo(umats[1]);
    InputArray umatInput(umats);
    EXPECT_NO_THROW({ EXPECT_TRUE(umatInput.empty(0)); });
    EXPECT_NO_THROW({ EXPECT_FALSE(umatInput.empty(1)); });
}

TEST(Core_InputArray, convert_from_vector_over2GB)
{
    applyTestTag(CV_TEST_TAG_MEMORY_6GB);
    // empty buffer more than 2GB size
    std::vector<uint8_t> buf(size_t(INT_MAX) + 4096);
    EXPECT_ANY_THROW(auto work = _InputArray(buf));
}

TEST(Core_CopyMask, bug1918)
{
    Mat_<unsigned char> tmpSrc(100,100);
    tmpSrc = 124;
    Mat_<unsigned char> tmpMask(100,100);
    tmpMask = 255;
    Mat_<unsigned char> tmpDst(100,100);
    tmpDst = 2;
    tmpSrc.copyTo(tmpDst,tmpMask);
    ASSERT_EQ(sum(tmpDst)[0], 124*100*100);
}

TEST(Core_SVD, orthogonality)
{
    for( int i = 0; i < 2; i++ )
    {
        int type = i == 0 ? CV_32F : CV_64F;
        Mat mat_D(2, 2, type);
        mat_D.setTo(88.);
        Mat mat_U, mat_W;
        SVD::compute(mat_D, mat_W, mat_U, noArray(), SVD::FULL_UV);
        mat_U *= mat_U.t();
        ASSERT_LT(cvtest::norm(mat_U, Mat::eye(2, 2, type), NORM_INF), 1e-5);
    }
}


TEST(Core_SVD, dispatched_reconstruction)
{
    const int sizes[][2] = { {50, 7}, {7, 50}, {33, 5}, {5, 33}, {37, 37}, {17, 3} };
    const int nsizes = (int)(sizeof(sizes)/sizeof(sizes[0]));
    RNG& rng = theRNG();

    for( int t = 0; t < 2; t++ )
    {
        int type = t == 0 ? CV_32F : CV_64F;
        double tol = t == 0 ? 1e-4 : 1e-10;

        for( int s = 0; s < nsizes; s++ )
        {
            int rows = sizes[s][0], cols = sizes[s][1];
            int k = std::min(rows, cols);
            SCOPED_TRACE(cv::format("type=%d rows=%d cols=%d", type, rows, cols));

            Mat A(rows, cols, type);
            rng.fill(A, RNG::UNIFORM, -1, 1);

            Mat W, U, Vt;
            SVD::compute(A, W, U, Vt);

            ASSERT_EQ(W.rows, k);
            ASSERT_EQ(W.cols, 1);
            ASSERT_EQ(U.rows, rows);
            ASSERT_EQ(U.cols, k);
            ASSERT_EQ(Vt.rows, k);
            ASSERT_EQ(Vt.cols, cols);
            ASSERT_EQ(W.type(), type);

            // Singular values must be non-negative and sorted in descending order.
            Mat W64;
            W.convertTo(W64, CV_64F);
            for( int i = 0; i < k; i++ )
            {
                ASSERT_GE(W64.at<double>(i), 0.);
                if( i > 0 )
                {
                    ASSERT_GE(W64.at<double>(i-1), W64.at<double>(i));
                }
            }

            // A == U * diag(W) * Vt
            Mat recon = U * Mat::diag(W) * Vt;
            EXPECT_LE(cvtest::norm(A, recon, NORM_INF | NORM_RELATIVE), tol);

            // U and Vt have orthonormal rows/columns.
            EXPECT_LE(cvtest::norm(U.t() * U, Mat::eye(k, k, type), NORM_INF), tol);
            EXPECT_LE(cvtest::norm(Vt * Vt.t(), Mat::eye(k, k, type), NORM_INF), tol);

            // Single-precision singular values must agree with a double-precision reference.
            if( type == CV_32F )
            {
                Mat Ad, Wd;
                A.convertTo(Ad, CV_64F);
                SVD::compute(Ad, Wd);
                EXPECT_LE(cvtest::norm(Wd, W64, NORM_INF | NORM_RELATIVE), 1e-4);
            }
        }
    }
}


TEST(Core_SparseMat, footprint)
{
    int n = 1000000;
    int sz[] = { n, n };
    SparseMat m(2, sz, CV_64F);

    int nodeSize0 = (int)m.hdr->nodeSize;
    double dataSize0 = ((double)m.hdr->pool.size() + (double)m.hdr->hashtab.size()*sizeof(size_t))*1e-6;
    printf("before: node size=%d bytes, data size=%.0f Mbytes\n", nodeSize0, dataSize0);

    for (int i = 0; i < n; i++)
    {
        m.ref<double>(i, i) = 1;
    }

    double dataSize1 = ((double)m.hdr->pool.size() + (double)m.hdr->hashtab.size()*sizeof(size_t))*1e-6;
    double threshold = (n*nodeSize0*1.6 + n*2.*sizeof(size_t))*1e-6;
    printf("after: data size=%.0f Mbytes, threshold=%.0f MBytes\n", dataSize1, threshold);

    ASSERT_LE((int)m.hdr->nodeSize, 32);
    ASSERT_LE(dataSize1, threshold);
}


// Can't fix without dirty hacks or broken user code (PR #4159)
TEST(Core_Mat_vector, DISABLED_OutputArray_create_getMat)
{
    cv::Mat_<uchar> src_base({5, 1}, {1, 2, 3, 4, 5});
    std::vector<uchar> dst8;

    Mat src(src_base);
    OutputArray _dst(dst8);
    {
        _dst.create(src.rows, src.cols, src.type());
        Mat dst = _dst.getMat();
        EXPECT_EQ(src.dims, dst.dims);
        EXPECT_EQ(src.cols, dst.cols);
        EXPECT_EQ(src.rows, dst.rows);
    }
}

TEST(Core_Mat_vector, copyTo_roi_column)
{
    cv::Mat_<uchar> src_base({5, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    std::vector<uchar> dst1;

    Mat src_full(src_base);
    Mat src(src_full.col(0));
#if 0 // Can't fix without dirty hacks or broken user code (PR #4159)
    OutputArray _dst(dst1);
    {
        _dst.create(src.rows, src.cols, src.type());
        Mat dst = _dst.getMat();
        EXPECT_EQ(src.dims, dst.dims);
        EXPECT_EQ(src.cols, dst.cols);
        EXPECT_EQ(src.rows, dst.rows);
    }
#endif

    std::vector<uchar> dst2;
    src.copyTo(dst2);
    std::cout << "src = " << src << std::endl;
    std::cout << "dst = " << Mat(dst2) << std::endl;
    EXPECT_EQ((size_t)5, dst2.size());
    EXPECT_EQ(1, (int)dst2[0]);
    EXPECT_EQ(3, (int)dst2[1]);
    EXPECT_EQ(5, (int)dst2[2]);
    EXPECT_EQ(7, (int)dst2[3]);
    EXPECT_EQ(9, (int)dst2[4]);
}

TEST(Core_Mat_vector, copyTo_roi_row)
{
    cv::Mat_<uchar> src_base({2, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    std::vector<uchar> dst1;

    Mat src_full(src_base);
    Mat src(src_full.row(0));
    OutputArray _dst(dst1);
    {
        _dst.create(src.rows, src.cols, src.type());
        Mat dst = _dst.getMat();
        dst = dst.reshape(dst.channels(), dst.rows);
        EXPECT_EQ(src.dims, dst.dims);
        EXPECT_EQ(src.cols, dst.cols);
        EXPECT_EQ(src.rows, dst.rows);
    }

    std::vector<uchar> dst2;
    src.copyTo(dst2);
    std::cout << "src = " << src << std::endl;
    std::cout << "dst = " << Mat(dst2) << std::endl;
    EXPECT_EQ((size_t)5, dst2.size());
    EXPECT_EQ(1, (int)dst2[0]);
    EXPECT_EQ(2, (int)dst2[1]);
    EXPECT_EQ(3, (int)dst2[2]);
    EXPECT_EQ(4, (int)dst2[3]);
    EXPECT_EQ(5, (int)dst2[4]);
}

TEST(Mat, regression_5991)
{
    int sz[] = {2,3,2};
    Mat mat(3, sz, CV_32F, Scalar(1));
    ASSERT_NO_THROW(mat.convertTo(mat, CV_8U));
    EXPECT_EQ(sz[0], mat.size[0]);
    EXPECT_EQ(sz[1], mat.size[1]);
    EXPECT_EQ(sz[2], mat.size[2]);
    EXPECT_EQ(0, cvtest::norm(mat, Mat(3, sz, CV_8U, Scalar(1)), NORM_INF));
}

TEST(Mat, regression_9720)
{
    Mat mat(1, 1, CV_32FC1);
    mat.at<float>(0) = 1.f;
    const float a = 0.1f;
    Mat me1 = (Mat)(mat.mul((a / mat)));
    Mat me2 = (Mat)(mat.mul((Mat)(a / mat)));
    Mat me3 = (Mat)(mat.mul((a * mat)));
    Mat me4 = (Mat)(mat.mul((Mat)(a * mat)));
    EXPECT_EQ(me1.at<float>(0), me2.at<float>(0));
    EXPECT_EQ(me3.at<float>(0), me4.at<float>(0));
}

#ifdef OPENCV_TEST_BIGDATA
TEST(Mat, regression_6696_BigData_8Gb)
{
    int width = 60000;
    int height = 10000;

    Mat destImageBGR = Mat(height, width, CV_8UC3, Scalar(1, 2, 3, 0));
    Mat destImageA = Mat(height, width, CV_8UC1, Scalar::all(4));

    vector<Mat> planes;
    split(destImageBGR, planes);
    planes.push_back(destImageA);
    merge(planes, destImageBGR);

    EXPECT_EQ(1, destImageBGR.at<Vec4b>(0)[0]);
    EXPECT_EQ(2, destImageBGR.at<Vec4b>(0)[1]);
    EXPECT_EQ(3, destImageBGR.at<Vec4b>(0)[2]);
    EXPECT_EQ(4, destImageBGR.at<Vec4b>(0)[3]);

    EXPECT_EQ(1, destImageBGR.at<Vec4b>(height-1, width-1)[0]);
    EXPECT_EQ(2, destImageBGR.at<Vec4b>(height-1, width-1)[1]);
    EXPECT_EQ(3, destImageBGR.at<Vec4b>(height-1, width-1)[2]);
    EXPECT_EQ(4, destImageBGR.at<Vec4b>(height-1, width-1)[3]);
}
#endif

TEST(Reduce, regression_should_fail_bug_4594)
{
    cv::Mat src = cv::Mat::eye(4, 4, CV_8U);
    std::vector<int> dst;

    EXPECT_THROW(cv::reduce(src, dst, 0, REDUCE_MIN, CV_32S), cv::Exception);
    EXPECT_THROW(cv::reduce(src, dst, 0, REDUCE_MAX, CV_32S), cv::Exception);
    EXPECT_NO_THROW(cv::reduce(src, dst, 0, REDUCE_SUM, CV_32S));
    EXPECT_NO_THROW(cv::reduce(src, dst, 0, REDUCE_AVG, CV_32S));
    EXPECT_NO_THROW(cv::reduce(src, dst, 0, REDUCE_SUM2, CV_32S));
}

TEST(Mat, push_back_vector)
{
    cv::Mat result(1, 5, CV_32FC1);

    std::vector<float> vec1(result.cols + 1);
    std::vector<int> vec2(result.cols);

    EXPECT_THROW(result.push_back(vec1), cv::Exception);
    EXPECT_THROW(result.push_back(vec2), cv::Exception);

    vec1.resize(result.cols);

    for (int i = 0; i < 5; ++i)
        result.push_back(cv::Mat(vec1).reshape(1, 1));

    ASSERT_EQ(6, result.rows);
}

TEST(Mat, regression_5917_clone_empty)
{
    Mat cloned;
    Mat_<Point2f> source(5, 0);

    ASSERT_NO_THROW(cloned = source.clone());
}

TEST(Mat, regression_7873_mat_vector_initialize)
{
    std::vector<int> dims;
    dims.push_back(12);
    dims.push_back(3);
    dims.push_back(2);
    Mat multi_mat(dims, CV_32FC1, cv::Scalar(0));

    ASSERT_EQ(3, multi_mat.dims);
    ASSERT_EQ(12, multi_mat.size[0]);
    ASSERT_EQ(3, multi_mat.size[1]);
    ASSERT_EQ(2, multi_mat.size[2]);

    std::vector<Range> ranges;
    ranges.push_back(Range(1, 2));
    ranges.push_back(Range::all());
    ranges.push_back(Range::all());
    Mat sub_mat = multi_mat(ranges);

    ASSERT_EQ(3, sub_mat.dims);
    ASSERT_EQ(1, sub_mat.size[0]);
    ASSERT_EQ(3, sub_mat.size[1]);
    ASSERT_EQ(2, sub_mat.size[2]);
}

TEST(Mat, regression_10507_mat_setTo)
{
    Size sz(6, 4);
    Mat test_mask(sz, CV_8UC1, cv::Scalar::all(255));
    test_mask.at<uchar>(1,0) = 0;
    test_mask.at<uchar>(0,1) = 0;
    for (int cn = 1; cn <= 4; cn++)
    {
        cv::Mat A(sz, CV_MAKE_TYPE(CV_32F, cn), cv::Scalar::all(5));
        A.setTo(cv::Scalar::all(std::numeric_limits<float>::quiet_NaN()), test_mask);
        int nans = 0;
        for (int y = 0; y < A.rows; y++)
        {
            for (int x = 0; x < A.cols; x++)
            {
                for (int c = 0; c < cn; c++)
                {
                    float v = A.ptr<float>(y, x)[c];
                    nans += (v == v) ? 0 : 1;
                }
            }
        }
        EXPECT_EQ(nans, cn * (sz.area() - 2)) << "A=" << A << std::endl << "mask=" << test_mask << std::endl;
    }
}

TEST(Mat, setTo_uniform_byte_roi)
{
    typedef Vec<schar, 3> Pixel;
    Mat whole(4, 6, CV_8SC3, Scalar::all(99));
    const Rect bounds(1, 1, 4, 2);
    Mat roi = whole(bounds);

    roi.setTo(Matx<short, 1, 1>(-200));
    for (int y = 0; y < whole.rows; ++y)
    {
        for (int x = 0; x < whole.cols; ++x)
        {
            const Pixel expected = bounds.contains(Point(x, y)) ?
                Pixel(-128, -128, -128) : Pixel(99, 99, 99);
            EXPECT_EQ(expected, whole.at<Pixel>(y, x)) << Point(x, y);
        }
    }

    roi.setTo(Scalar(1, -2, 3));
    Mat mask = Mat::zeros(roi.size(), CV_8UC1);
    mask.at<uchar>(0, 1) = 255;
    roi.setTo(Scalar::all(-7), mask);
    for (int y = 0; y < roi.rows; ++y)
    {
        for (int x = 0; x < roi.cols; ++x)
        {
            const Pixel expected = mask.at<uchar>(y, x) ? Pixel(-7, -7, -7) : Pixel(1, -2, 3);
            EXPECT_EQ(expected, roi.at<Pixel>(y, x)) << Point(x, y);
        }
    }
}

TEST(Core_Mat_array, outputArray_create_getMat)
{
    cv::Mat_<uchar> src_base({5, 1}, {1, 2, 3, 4, 5});
    std::array<uchar, 5> dst8;

    Mat src(src_base);
    OutputArray _dst(dst8);

    {
        _dst.create(src.rows, src.cols, src.type());
        Mat dst = _dst.getMat();
        EXPECT_EQ(src.dims, dst.dims);
        EXPECT_EQ(src.cols, dst.cols);
        EXPECT_EQ(src.rows, dst.rows);
    }
}

TEST(Core_Mat_array, copyTo_roi_column)
{
    cv::Mat_<uchar> src_base({5, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});

    Mat src_full(src_base);
    Mat src(src_full.col(0));

    std::array<uchar, 5> dst1;
    src.copyTo(dst1);
    std::cout << "src = " << src << std::endl;
    std::cout << "dst = " << Mat(dst1) << std::endl;
    EXPECT_EQ((size_t)5, dst1.size());
    EXPECT_EQ(1, (int)dst1[0]);
    EXPECT_EQ(3, (int)dst1[1]);
    EXPECT_EQ(5, (int)dst1[2]);
    EXPECT_EQ(7, (int)dst1[3]);
    EXPECT_EQ(9, (int)dst1[4]);
}

TEST(Core_Mat_array, copyTo_roi_row)
{
    cv::Mat_<uchar> src_base({2, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    std::array<uchar, 5> dst1;

    Mat src_full(src_base);
    Mat src(src_full.row(0));
    OutputArray _dst(dst1);
    {
        _dst.create(5, 1, src.type());
        Mat dst = _dst.getMat();
        EXPECT_EQ(src.dims, dst.dims);
        EXPECT_EQ(1, dst.cols);
        EXPECT_EQ(5, dst.rows);
    }

    std::array<uchar, 5> dst2;
    src.copyTo(dst2);
    std::cout << "src = " << src << std::endl;
    std::cout << "dst = " << Mat(dst2) << std::endl;
    EXPECT_EQ(1, (int)dst2[0]);
    EXPECT_EQ(2, (int)dst2[1]);
    EXPECT_EQ(3, (int)dst2[2]);
    EXPECT_EQ(4, (int)dst2[3]);
    EXPECT_EQ(5, (int)dst2[4]);
}

typedef testing::TestWithParam< tuple<int, perf::MatType> > Core_Mat_arrays;

TEST_P(Core_Mat_arrays, SplitMerge)
{
    int cn =  get<0>(GetParam());
    int type =  get<1>(GetParam());
    std::vector<cv::Mat> src(cn);
    for (size_t i = 0; i < src.size(); ++i)
    {
        src[i] = Mat(10, 10, type, Scalar((double)(16 * (i + 1))));
    }

    Mat merged;
    merge(src, merged);

    std::vector<cv::Mat> dst(cn);
    split(merged, dst);

    for (size_t i = 0; i < dst.size(); ++i)
    {
        EXPECT_EQ(0, cvtest::norm(src[i], dst[i], NORM_INF));
    }
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Core_Mat_arrays, testing::Combine(
    testing::Range(1, 9),
    testing::Values(
        perf::MatType(CV_8U),
        perf::MatType(CV_16U),
        perf::MatType(CV_32S),
        perf::MatType(CV_64F),
        perf::MatType(CV_8F_E4M3FN),
        perf::MatType(CV_8F_E4M3FNUZ)
    )
)
);

typedef testing::TestWithParam<perf::MatType> Core_MixChannels_FP8;

TEST_P(Core_MixChannels_FP8, reverse_channels)
{
    Mat src, dst64f;
    Mat(4, 4, CV_64FC3, Scalar(1, 2, 0.5)).convertTo(src, GetParam());
    Mat dst(src.size(), src.type());

    int fromTo[] = { 0, 2, 1, 1, 2, 0 };  // reverse the channel order
    mixChannels(&src, 1, &dst, 1, fromTo, 3);

    dst.convertTo(dst64f, CV_64F);
    EXPECT_EQ(0, cvtest::norm(dst64f, Mat(4, 4, CV_64FC3, Scalar(0.5, 2, 1)), NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Core_MixChannels_FP8,
    testing::Values(perf::MatType(CV_8F_E4M3FN), perf::MatType(CV_8F_E4M3FNUZ)));

TEST(Mat, regression_8680)
{
   Mat_<Point2i> mat(3,1);
   ASSERT_EQ(mat.channels(), 2);
   mat.release();
   ASSERT_EQ(mat.channels(), 2);
}

TEST(Mat_, range_based_for)
{
    Mat_<uchar> img = Mat_<uchar>::zeros(3, 3);

    for(auto& pixel : img)
    {
        pixel = 1;
    }

    Mat_<uchar> ref(3, 3);
    ref.setTo(Scalar(1));
    ASSERT_DOUBLE_EQ(cvtest::norm(img, ref, NORM_INF), 0.);
}

TEST(Mat, from_initializer_list)
{
    Mat A({1.f, 2.f, 3.f});
    Mat_<float> B({3}, {1, 2, 3});
    Mat_<float> C({3}, {1,2,3});

    ASSERT_EQ(A.type(), CV_32F);
    ASSERT_DOUBLE_EQ(cvtest::norm(A, B, NORM_INF), 0.);
    ASSERT_DOUBLE_EQ(cvtest::norm(A, C, NORM_INF), 0.);
    ASSERT_DOUBLE_EQ(cvtest::norm(B, C, NORM_INF), 0.);

    auto D = Mat_<double>({2, 3}, {1, 2, 3, 4, 5, 6});
    EXPECT_EQ(2, D.rows);
    EXPECT_EQ(3, D.cols);

    double angle = 30, a = cos(angle*CV_PI/180), b = sin(angle*CV_PI/180);
    Mat R({2, 2}, {a, -b, b, a});
    ASSERT_EQ(CV_64FC1, R.type());
    ASSERT_EQ(cv::Size(2, 2), R.size());
}

TEST(Mat_, from_initializer_list)
{
    Mat_<float> A = {1, 2, 3};
    Mat_<float> B({3}, {1, 2, 3});
    Mat_<float> C({3}, {1,2,3});

    ASSERT_DOUBLE_EQ(cvtest::norm(A, B, NORM_INF), 0.);
    ASSERT_DOUBLE_EQ(cvtest::norm(A, C, NORM_INF), 0.);
    ASSERT_DOUBLE_EQ(cvtest::norm(B, C, NORM_INF), 0.);

    double angle = 30, a = cos(angle*CV_PI/180), b = sin(angle*CV_PI/180);
    Mat_<double> R({2, 2}, {a, -b, b, a});
    ASSERT_EQ(CV_64FC1, R.type());
    ASSERT_EQ(cv::Size(2, 2), R.size());
}


TEST(Mat, template_based_ptr)
{
    Mat mat = Mat_<float>({2, 2}, {11.0f, 22.0f, 33.0f, 44.0f});
    int idx[2] = {1, 0};
    ASSERT_FLOAT_EQ(33.0f, *(mat.ptr<float>(idx)));
    idx[0] = 1;
    idx[1] = 1;
    ASSERT_FLOAT_EQ(44.0f, *(mat.ptr<float>(idx)));
}

TEST(Mat_, template_based_ptr)
{
    Mat_<float> mat({2, 2, 1, 2}, {11.0f, 22.0f, 33.0f, 44.0f,
                                   55.0f, 66.0f, 77.0f, 88.0f});
    int idx[4] = {1, 0, 0, 1};
    ASSERT_FLOAT_EQ(66.0f, *(mat.ptr<float>(idx)));
}


BIGDATA_TEST(Mat, push_back_regression_4158)  // memory usage: ~10.6 Gb
{
    Mat result;

    Mat tail(100, 500000, CV_32FC2, Scalar(1, 2));

    tail.copyTo(result);
    for (int i = 1; i < 15; i++)
    {
        result.push_back(tail);
        std::cout << "i = " << i << "  result = " << result.size() << "   used = " << (uint64)result.total()*result.elemSize()*(1.0 / (1 << 20)) << " Mb"
            << "   allocated=" << (uint64)(result.datalimit - result.datastart)*(1.0 / (1 << 20)) << " Mb" << std::endl;
    }
    for (int i = 0; i < 15; i++)
    {
        Rect roi(0, tail.rows * i, tail.cols, tail.rows);
        int nz = countNonZero(result(roi).reshape(1) == 2);
        EXPECT_EQ(tail.total(), (size_t)nz) << "i=" << i;
    }
}


TEST(Core_Merge, hang_12171)
{
    Mat src1(4, 24, CV_8UC1, Scalar::all(1));
    Mat src2(4, 24, CV_8UC1, Scalar::all(2));
    Rect src_roi(0, 0, 23, 4);
    Mat src_channels[2] = { src1(src_roi), src2(src_roi) };
    Mat dst(4, 24, CV_8UC2, Scalar::all(5));
    Rect dst_roi(1, 0, 23, 4);
    cv::merge(src_channels, 2, dst(dst_roi));
    EXPECT_EQ(5, dst.ptr<uchar>()[0]);
    EXPECT_EQ(5, dst.ptr<uchar>()[1]);
    EXPECT_EQ(1, dst.ptr<uchar>()[2]);
    EXPECT_EQ(2, dst.ptr<uchar>()[3]);
    EXPECT_EQ(5, dst.ptr<uchar>(1)[0]);
    EXPECT_EQ(5, dst.ptr<uchar>(1)[1]);
    EXPECT_EQ(1, dst.ptr<uchar>(1)[2]);
    EXPECT_EQ(2, dst.ptr<uchar>(1)[3]);
}

TEST(Core_Split, hang_12171)
{
    Mat src(4, 24, CV_8UC2, Scalar(1,2,3,4));
    Rect src_roi(0, 0, 23, 4);
    Mat dst1(4, 24, CV_8UC1, Scalar::all(5));
    Mat dst2(4, 24, CV_8UC1, Scalar::all(10));
    Rect dst_roi(0, 0, 23, 4);
    Mat dst[2] = { dst1(dst_roi), dst2(dst_roi) };
    cv::split(src(src_roi), dst);
    EXPECT_EQ(1, dst1.ptr<uchar>()[0]);
    EXPECT_EQ(1, dst1.ptr<uchar>()[1]);
    EXPECT_EQ(2, dst2.ptr<uchar>()[0]);
    EXPECT_EQ(2, dst2.ptr<uchar>()[1]);
    EXPECT_EQ(1, dst1.ptr<uchar>(1)[0]);
    EXPECT_EQ(1, dst1.ptr<uchar>(1)[1]);
    EXPECT_EQ(2, dst2.ptr<uchar>(1)[0]);
    EXPECT_EQ(2, dst2.ptr<uchar>(1)[1]);
}

TEST(Core_Split, crash_12171)
{
    Mat src(4, 40, CV_8UC2, Scalar(1,2,3,4));
    Rect src_roi(0, 0, 39, 4);
    Mat dst1(4, 40, CV_8UC1, Scalar::all(5));
    Mat dst2(4, 40, CV_8UC1, Scalar::all(10));
    Rect dst_roi(0, 0, 39, 4);
    Mat dst[2] = { dst1(dst_roi), dst2(dst_roi) };
    cv::split(src(src_roi), dst);
    EXPECT_EQ(1, dst1.ptr<uchar>()[0]);
    EXPECT_EQ(1, dst1.ptr<uchar>()[1]);
    EXPECT_EQ(2, dst2.ptr<uchar>()[0]);
    EXPECT_EQ(2, dst2.ptr<uchar>()[1]);
    EXPECT_EQ(1, dst1.ptr<uchar>(1)[0]);
    EXPECT_EQ(1, dst1.ptr<uchar>(1)[1]);
    EXPECT_EQ(2, dst2.ptr<uchar>(1)[0]);
    EXPECT_EQ(2, dst2.ptr<uchar>(1)[1]);
}

TEST(Core_Merge, bug_13544)
{
    Mat src1(2, 2, CV_8UC3, Scalar::all(1));
    Mat src2(2, 2, CV_8UC3, Scalar::all(2));
    Mat src3(2, 2, CV_8UC3, Scalar::all(3));
    Mat src_arr[] = { src1, src2, src3 };
    Mat dst;
    merge(src_arr, 3, dst);
    ASSERT_EQ(9, dst.channels());  // Avoid memory access out of buffer
    EXPECT_EQ(3, (int)dst.ptr<uchar>(0)[6]);
    EXPECT_EQ(3, (int)dst.ptr<uchar>(0)[7]);
    EXPECT_EQ(3, (int)dst.ptr<uchar>(0)[8]);
    EXPECT_EQ(1, (int)dst.ptr<uchar>(1)[0]);
    EXPECT_EQ(1, (int)dst.ptr<uchar>(1)[1]);
    EXPECT_EQ(1, (int)dst.ptr<uchar>(1)[2]);
    EXPECT_EQ(2, (int)dst.ptr<uchar>(1)[3]);
    EXPECT_EQ(2, (int)dst.ptr<uchar>(1)[4]);
    EXPECT_EQ(2, (int)dst.ptr<uchar>(1)[5]);
    EXPECT_EQ(3, (int)dst.ptr<uchar>(1)[6]);
    EXPECT_EQ(3, (int)dst.ptr<uchar>(1)[7]);
    EXPECT_EQ(3, (int)dst.ptr<uchar>(1)[8]);
}

struct CustomType  // like cv::Keypoint
{
    Point2f pt;
    float size;
    float angle;
    float response;
    int octave;
    int class_id;
};

static void test_CustomType(InputArray src_, OutputArray dst_)
{
    Mat src = src_.getMat();
    ASSERT_EQ(sizeof(CustomType), src.elemSize());
    CV_CheckTypeEQ(src.type(), CV_MAKETYPE(CV_8U, sizeof(CustomType)), "");

    CustomType* kpt = NULL;
    {
        Mat dst = dst_.getMat();
        for (size_t i = 0; i < dst.total(); i++)
        {
            kpt = dst.ptr<CustomType>(0) + i;
            kpt->octave = (int)i;
        }
    }
    const int N = (int)src.total();
    dst_.create(1, N * 2, rawType<CustomType>());
    Mat dst = dst_.getMat();
    for (size_t i = N; i < dst.total(); i++)
    {
        kpt = dst.ptr<CustomType>(0) + i;
        kpt->octave = -(int)i;
    }
#if 0 // Compilation error
    CustomType& kpt = dst.at<CustomType>(0, 5);
#endif
}

TEST(Core_InputArray, support_CustomType)
{
    std::vector<CustomType> kp1(5);
    std::vector<CustomType> kp2(3);
    test_CustomType(rawIn(kp1), rawOut(kp2));
    ASSERT_EQ((size_t)10, kp2.size());
    for (int i = 0; i < 3; i++)
    {
        EXPECT_EQ(i, kp2[i].octave);
    }
    for (int i = 3; i < 5; i++)
    {
        EXPECT_EQ(0, kp2[i].octave);
    }
    for (int i = 5; i < 10; i++)
    {
        EXPECT_EQ(-i, kp2[i].octave);
    }
}


TEST(Core_InputArray, fetch_MatExpr)
{
    Mat a(Size(10, 5), CV_32FC1, 5);
    Mat b(Size(10, 5), CV_32FC1, 2);
    MatExpr expr = a * b.t();                    // gemm expression
    Mat dst;
    cv::add(expr, Scalar(1), dst);               // invoke gemm() here
    void* expr_data = expr.a.data;
    Mat result = expr;                           // should not call gemm() here again
    EXPECT_EQ(expr_data, result.data);           // expr data is reused
    EXPECT_EQ(dst.size(), result.size());
}


class TestInputArrayRangeChecking {
    static const char *kind2str(cv::_InputArray ia)
    {
        switch (ia.kind())
        {
        #define C(x) case cv::_InputArray::x: return #x
        C(MAT);
        C(UMAT);
        C(MATX);
        C(STD_VECTOR);
        C(NONE);
        C(STD_VECTOR_VECTOR);
        C(STD_BOOL_VECTOR);
        C(STD_VECTOR_MAT);
        C(STD_ARRAY_MAT);
        C(STD_VECTOR_UMAT);
        C(CUDA_GPU_MAT);
        C(STD_VECTOR_CUDA_GPU_MAT);
        #undef C
        default:
            return "<unsupported>";
        }
    }

    static void banner(cv::_InputArray ia, const char *label, const char *name)
    {
        std::cout << std::endl
                  << label << " = " << name << ", Kind: " << kind2str(ia)
                  << std::endl;
    }

    template<typename I, typename F>
    static void testA(I ia, F f, const char *mfname)
    {
        banner(ia, "f", mfname);
        EXPECT_THROW(f(ia, -1), cv::Exception)
            << "f(ia, " << -1 << ") should throw cv::Exception";
        for (int i = 0; i < int(ia.size()); i++)
        {
            EXPECT_NO_THROW(f(ia, i))
                << "f(ia, " << i << ") should not throw an exception";
        }
        EXPECT_THROW(f(ia, int(ia.size())), cv::Exception)
            << "f(ia, " << ia.size() << ") should throw cv::Exception";
    }

    template<typename I, typename F>
    static void testB(I ia, F f, const char *mfname)
    {
        banner(ia, "f", mfname);
        EXPECT_THROW(f(ia, -1), cv::Exception)
            << "f(ia, " << -1 << ") should throw cv::Exception";
        for (int i = 0; i < int(ia.size()); i++)
        {
            EXPECT_NO_THROW(f(ia, i))
                << "f(ia, " << i << ") should not throw an exception";
        }
        EXPECT_THROW(f(ia, int(ia.size())), cv::Exception)
            << "f(ia, " << ia.size() << ") should throw cv::Exception";
    }

    static void test_isContinuous()
    {
        auto f = [](cv::_InputArray ia, int i) { (void)ia.isContinuous(i); };

        cv::Mat M;
        cv::UMat uM;

        std::vector<cv::Mat> vec = {M, M};
        std::array<cv::Mat, 2> arr = {M, M};
        std::vector<cv::UMat> uvec = {uM, uM};

        testA(vec, f, "isContinuous");
        testA(arr, f, "isContinuous");
        testA(uvec, f, "isContinuous");
    }

    static void test_isSubmatrix()
    {
        auto f = [](cv::_InputArray ia, int i) { (void)ia.isSubmatrix(i); };

        cv::Mat M;
        cv::UMat uM;

        std::vector<cv::Mat> vec = {M, M};
        std::array<cv::Mat, 2> arr = {M, M};
        std::vector<cv::UMat> uvec = {uM, uM};

        testA(vec, f, "isSubmatrix");
        testA(arr, f, "isSubmatrix");
        testA(uvec, f, "isSubmatrix");
    }

    static void test_offset()
    {
        auto f = [](cv::_InputArray ia, int i) { return ia.offset(i); };

        cv::Mat M;
        cv::UMat uM;
        cv::cuda::GpuMat gM;

        std::vector<cv::Mat> vec = {M, M};
        std::array<cv::Mat, 2> arr = {M, M};
        std::vector<cv::UMat> uvec = {uM, uM};
        std::vector<cv::cuda::GpuMat> gvec = {gM, gM};

        testB(vec, f, "offset");
        testB(arr, f, "offset");
        testB(uvec, f, "offset");
        testB(gvec, f, "offset");
    }

    static void test_step()
    {
        auto f = [](cv::_InputArray ia, int i) { return ia.step(i); };

        cv::Mat M;
        cv::UMat uM;
        cv::cuda::GpuMat gM;

        std::vector<cv::Mat> vec = {M, M};
        std::array<cv::Mat, 2> arr = {M, M};
        std::vector<cv::UMat> uvec = {uM, uM};
        std::vector<cv::cuda::GpuMat> gvec = {gM, gM};

        testB(vec, f, "step");
        testB(arr, f, "step");
        testB(uvec, f, "step");
        testB(gvec, f, "step");
    }

public:
    static void run()
    {
        test_isContinuous();
        test_isSubmatrix();
        test_offset();
        test_step();
    }
};

TEST(Core_InputArray, range_checking)
{
    TestInputArrayRangeChecking::run();
}

TEST(Core_Vectors, issue_13078)
{
    float floats_[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    std::vector<float> floats(floats_, floats_ + 8);
    std::vector<int> ints(4);

    Mat m(4, 1, CV_32FC1, floats.data(), sizeof(floats[0]) * 2);

    m.convertTo(ints, CV_32S);

    ASSERT_EQ(1, ints[0]);
    ASSERT_EQ(3, ints[1]);
    ASSERT_EQ(5, ints[2]);
    ASSERT_EQ(7, ints[3]);
}

TEST(Core_Vectors, issue_13078_workaround)
{
    float floats_[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    std::vector<float> floats(floats_, floats_ + 8);
    std::vector<int> ints(4);

    Mat m(4, 1, CV_32FC1, floats.data(), sizeof(floats[0]) * 2);

    m.convertTo(Mat(ints), CV_32S);

    ASSERT_EQ(1, ints[0]);
    ASSERT_EQ(3, ints[1]);
    ASSERT_EQ(5, ints[2]);
    ASSERT_EQ(7, ints[3]);
}

TEST(Core_MatExpr, issue_13926)
{
    Mat M1 = Mat_<double>({4, 4}, {
            1, 2, 3, 4,
            5, 6, 7, 8,
            9, 10, 11, 12,
            13, 14, 15, 16
    });

    Matx44d M2(1, 2, 3, 4,
               5, 6, 7, 8,
               9, 10, 11, 12,
               13, 14, 15, 16);

    EXPECT_GE(1e-6, cvtest::norm(M1*M2, M1*M1, NORM_INF)) << Mat(M1*M2) << std::endl << Mat(M1*M1);
    EXPECT_GE(1e-6, cvtest::norm(M2*M1, M2*M2, NORM_INF)) << Mat(M2*M1) << std::endl << Mat(M2*M2);
}

TEST(Core_MatExpr, issue_16655)
{
    Mat a(Size(5, 5), CV_32FC3, Scalar::all(1));
    Mat b(Size(5, 5), CV_32FC3, Scalar::all(2));
    MatExpr ab_expr = a != b;
    Mat ab_mat = ab_expr;
    EXPECT_EQ(CV_8UC3, ab_expr.type())
        << "MatExpr: CV_8UC3 != " << typeToString(ab_expr.type());
    EXPECT_EQ(CV_8UC3, ab_mat.type())
        << "Mat: CV_8UC3 != " << typeToString(ab_mat.type());
}

TEST(Core_MatExpr, issue_16689)
{
    Mat a(Size(10, 5), CV_32FC1, 5);
    Mat b(Size(10, 5), CV_32FC1, 2);
    Mat bt(Size(5, 10), CV_32FC1, 3);
    {
        MatExpr r = a * bt;  // gemm
        EXPECT_EQ(Mat(r).size(), r.size()) << "[10x5] x [5x10] => [5x5]";
    }
    {
        MatExpr r = a * b.t();  // gemm
        EXPECT_EQ(Mat(r).size(), r.size()) << "[10x5] x [10x5].t() => [5x5]";
    }
    {
        MatExpr r = a.t() * b;  // gemm
        EXPECT_EQ(Mat(r).size(), r.size()) << "[10x5].t() x [10x5] => [10x10]";
    }
    {
        MatExpr r = a.t() * bt.t();  // gemm
        EXPECT_EQ(Mat(r).size(), r.size()) << "[10x5].t() x [5x10].t() => [10x10]";
    }
}

#ifdef HAVE_EIGEN
TEST(Core_Eigen, eigen2cv_check_Mat_type)
{
    Mat A(4, 4, CV_32FC1, Scalar::all(0));
    Eigen::MatrixXf eigen_A;
    cv2eigen(A, eigen_A);

    Mat_<float> f_mat;
    EXPECT_NO_THROW(eigen2cv(eigen_A, f_mat));
    EXPECT_EQ(CV_32FC1, f_mat.type());

    Mat_<double> d_mat;
    EXPECT_ANY_THROW(eigen2cv(eigen_A, d_mat));
    //EXPECT_EQ(CV_64FC1, d_mat.type());
}

TEST(Core_Eigen, cv2eigen_check_RowMajor)
{
    Mat A(3, 2, CV_32FC1, Scalar::all(0));
    A.at<float>(0,0) = 1.0;
    A.at<float>(0,1) = 2.0;
    A.at<float>(1,0) = 3.0;
    A.at<float>(1,1) = 4.0;
    A.at<float>(2,0) = 5.0;
    A.at<float>(2,1) = 6.0;

    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> eigen_A;
    EXPECT_NO_THROW(cv2eigen(A, eigen_A));

    ASSERT_EQ(1.0, eigen_A(0, 0));
    ASSERT_EQ(2.0, eigen_A(0, 1));
    ASSERT_EQ(3.0, eigen_A(1, 0));
    ASSERT_EQ(4.0, eigen_A(1, 1));
    ASSERT_EQ(5.0, eigen_A(2, 0));
    ASSERT_EQ(6.0, eigen_A(2, 1));
}

TEST(Core_Eigen, quaternion_conversion)
{
    // Test float version
    {
        cv::Quatf cv_q(1.0f, 2.0f, 3.0f, 4.0f);
        Eigen::Quaternionf eigen_q;
        cv2eigen(cv_q, eigen_q);
        EXPECT_FLOAT_EQ(cv_q.w, eigen_q.w());
        EXPECT_FLOAT_EQ(cv_q.x, eigen_q.x());
        EXPECT_FLOAT_EQ(cv_q.y, eigen_q.y());
        EXPECT_FLOAT_EQ(cv_q.z, eigen_q.z());

        cv::Quatf cv_q_back;
        eigen2cv(eigen_q, cv_q_back);
        EXPECT_FLOAT_EQ(cv_q.w, cv_q_back.w);
        EXPECT_FLOAT_EQ(cv_q.x, cv_q_back.x);
        EXPECT_FLOAT_EQ(cv_q.y, cv_q_back.y);
        EXPECT_FLOAT_EQ(cv_q.z, cv_q_back.z);
    }

    // Test double version
    {
        cv::Quatd cv_q(1.0, 2.0, 3.0, 4.0);
        Eigen::Quaterniond eigen_q;
        cv2eigen(cv_q, eigen_q);
        EXPECT_DOUBLE_EQ(cv_q.w, eigen_q.w());
        EXPECT_DOUBLE_EQ(cv_q.x, eigen_q.x());
        EXPECT_DOUBLE_EQ(cv_q.y, eigen_q.y());
        EXPECT_DOUBLE_EQ(cv_q.z, eigen_q.z());

        cv::Quatd cv_q_back;
        eigen2cv(eigen_q, cv_q_back);
        EXPECT_DOUBLE_EQ(cv_q.w, cv_q_back.w);
        EXPECT_DOUBLE_EQ(cv_q.x, cv_q_back.x);
        EXPECT_DOUBLE_EQ(cv_q.y, cv_q_back.y);
        EXPECT_DOUBLE_EQ(cv_q.z, cv_q_back.z);
    }
}

TEST(Core_Eigen, isometry_conversion)
{
    // Test float version
    {
        cv::Matx33f R = cv::Matx33f::eye();
        cv::Vec3f t(1.0f, 2.0f, 3.0f);
        cv::Affine3f cv_aff(R, t);

        Eigen::Transform<float, 3, Eigen::Isometry> eigen_iso;
        cv2eigen(cv_aff, eigen_iso);

        // Verify elements
        for (int i = 0; i < 4; ++i)
        {
            for (int j = 0; j < 4; ++j)
            {
                EXPECT_FLOAT_EQ(cv_aff.matrix(i, j), eigen_iso.matrix()(i, j));
            }
        }

        cv::Affine3f cv_aff_back;
        eigen2cv(eigen_iso, cv_aff_back);
        for (int i = 0; i < 4; ++i)
        {
            for (int j = 0; j < 4; ++j)
            {
                EXPECT_FLOAT_EQ(cv_aff.matrix(i, j), cv_aff_back.matrix(i, j));
            }
        }
    }

    // Test double version
    {
        cv::Matx33d R = cv::Matx33d::eye();
        cv::Vec3d t(1.0, 2.0, 3.0);
        cv::Affine3d cv_aff(R, t);

        Eigen::Transform<double, 3, Eigen::Isometry> eigen_iso;
        cv2eigen(cv_aff, eigen_iso);

        // Verify elements
        for (int i = 0; i < 4; ++i)
        {
            for (int j = 0; j < 4; ++j)
            {
                EXPECT_DOUBLE_EQ(cv_aff.matrix(i, j), eigen_iso.matrix()(i, j));
            }
        }

        cv::Affine3d cv_aff_back;
        eigen2cv(eigen_iso, cv_aff_back);
        for (int i = 0; i < 4; ++i)
        {
            for (int j = 0; j < 4; ++j)
            {
                EXPECT_DOUBLE_EQ(cv_aff.matrix(i, j), cv_aff_back.matrix(i, j));
            }
        }
    }
}
#endif // HAVE_EIGEN

#ifdef OPENCV_EIGEN_TENSOR_SUPPORT
TEST(Core_Eigen, cv2eigen_check_tensor_conversion)
{
    Mat A(2, 3, CV_32FC3);
    float value = 0;
    for(int row=0; row<A.rows; row++)
        for(int col=0; col<A.cols; col++)
            for(int ch=0; ch<A.channels(); ch++)
                A.at<Vec3f>(row,col)[ch] = value++;

    Eigen::Tensor<float, 3, Eigen::RowMajor> row_tensor;
    cv2eigen(A, row_tensor);

    float* mat_ptr = (float*)A.data;
    float* tensor_ptr = row_tensor.data();
    for (int i=0; i< row_tensor.size(); i++)
        ASSERT_FLOAT_EQ(mat_ptr[i], tensor_ptr[i]);

    Eigen::Tensor<float, 3, Eigen::ColMajor> col_tensor;
    cv2eigen(A, col_tensor);
    value = 0;
    for(int row=0; row<A.rows; row++)
        for(int col=0; col<A.cols; col++)
            for(int ch=0; ch<A.channels(); ch++)
                ASSERT_FLOAT_EQ(value++, col_tensor(row,col,ch));
}
#endif // OPENCV_EIGEN_TENSOR_SUPPORT

#ifdef OPENCV_EIGEN_TENSOR_SUPPORT
TEST(Core_Eigen, eigen2cv_check_tensor_conversion)
{
    Eigen::Tensor<float, 3, Eigen::RowMajor> row_tensor(2,3,3);
    Eigen::Tensor<float, 3, Eigen::ColMajor> col_tensor(2,3,3);
    float value = 0;
    for(int row=0; row<row_tensor.dimension(0); row++)
        for(int col=0; col<row_tensor.dimension(1); col++)
            for(int ch=0; ch<row_tensor.dimension(2); ch++)
            {
                row_tensor(row,col,ch) = value;
                col_tensor(row,col,ch) = value;
                value++;
            }

    Mat A;
    eigen2cv(row_tensor, A);

    float* tensor_ptr = row_tensor.data();
    float* mat_ptr = (float*)A.data;
    for (int i=0; i< row_tensor.size(); i++)
        ASSERT_FLOAT_EQ(tensor_ptr[i], mat_ptr[i]);

    Mat B;
    eigen2cv(col_tensor, B);

    value = 0;
    for(int row=0; row<B.rows; row++)
        for(int col=0; col<B.cols; col++)
            for(int ch=0; ch<B.channels(); ch++)
                ASSERT_FLOAT_EQ(value++, B.at<Vec3f>(row,col)[ch]);
}
#endif // OPENCV_EIGEN_TENSOR_SUPPORT

#ifdef OPENCV_EIGEN_TENSOR_SUPPORT
TEST(Core_Eigen, cv2eigen_tensormap_check_tensormap_access)
{
    float arr[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    Mat a_mat(2, 2, CV_32FC3, arr);
    Eigen::TensorMap<Eigen::Tensor<float, 3, Eigen::RowMajor>> a_tensor = cv2eigen_tensormap<float>(a_mat);

    for(int i=0; i<a_mat.rows; i++) {
        for (int j=0; j<a_mat.cols; j++) {
            for (int ch=0; ch<a_mat.channels(); ch++) {
                ASSERT_FLOAT_EQ(a_mat.at<Vec3f>(i,j)[ch], a_tensor(i,j,ch));
                ASSERT_EQ(&a_mat.at<Vec3f>(i,j)[ch], &a_tensor(i,j,ch));
            }
        }
    }
}
#endif // OPENCV_EIGEN_TENSOR_SUPPORT

TEST(Mat, regression_12943)  // memory usage: ~4.5 Gb
{
    applyTestTag(CV_TEST_TAG_MEMORY_6GB);

    const int width = 0x8000;
    const int height = 0x10001;

    cv::Mat src(height, width, CV_8UC1, Scalar::all(128));

    cv::Mat dst;
    cv::flip(src, dst, 0);
}

TEST(Mat, empty_iterator_16855)
{
    cv::Mat m;
    EXPECT_NO_THROW(m.begin<uchar>());
    EXPECT_NO_THROW(m.end<uchar>());
    EXPECT_TRUE(m.begin<uchar>() == m.end<uchar>());
}


TEST(Mat, regression_18473)
{
    std::vector<int> sizes(3);
    sizes[0] = 20;
    sizes[1] = 50;
    sizes[2] = 100;
#if 1  // with the fix
    std::vector<size_t> steps(2);
    steps[0] = 50*100*2;
    steps[1] = 100*2;
#else  // without the fix
    std::vector<size_t> steps(3);
    steps[0] = 50*100*2;
    steps[1] = 100*2;
    steps[2] = 2;
#endif
    std::vector<short> data(20*50*100, 0);  // 1Mb
    data[data.size() - 1] = 5;

    // param steps Array of ndims-1 steps
    Mat m(sizes, CV_16SC1, (void*)data.data(), (const size_t*)steps.data());

    ASSERT_FALSE(m.empty());
    EXPECT_EQ((int)5, (int)m.at<short>(19, 49, 99));
}

TEST(Mat0D, basic)
{
    Mat1b m1, m2(0, nullptr);
    ASSERT_EQ(0, m1.size().width);
    ASSERT_EQ(0, m1.size().height);
    ASSERT_EQ(1, m2.size().width);
    ASSERT_EQ(1, m2.size().height);
}

TEST(Mat1D, reserve_preserves_elements)
{
    int n = 3;
    Mat m(1, &n, CV_32S, Scalar(1));
    m.at<int>(1) = 2;
    m.reserve(100);
    ASSERT_EQ(1, m.dims);
    EXPECT_EQ(Size(3, 1), m.size());
    EXPECT_EQ(1, m.at<int>(0));
    EXPECT_EQ(2, m.at<int>(1));
    EXPECT_EQ(1, m.at<int>(2));
    EXPECT_FALSE(m.isSubmatrix());
    const uchar* data = m.data;
    m.reserve(50);
    EXPECT_EQ(data, m.data);
}

TEST(Mat1D, resize_growth_and_shrink)
{
    for (bool preallocate : {false, true})
    {
        SCOPED_TRACE(preallocate);
        int n = 3;
        Mat m(1, &n, CV_32SC2, Scalar(1, 2));
        if (preallocate)
            m.reserve(100);
        m.resize(20, Scalar(9, 8));
        ASSERT_EQ(1, m.dims);
        ASSERT_EQ(Size(20, 1), m.size());
        for (int i = 0; i < 20; ++i)
            EXPECT_EQ(i < 3 ? Vec2i(1, 2) : Vec2i(9, 8), m.at<Vec2i>(i));
        m.resize(2);
        EXPECT_EQ(Size(2, 1), m.size());
        m.resize(40);
        ASSERT_EQ(1, m.dims);
        EXPECT_EQ(Size(40, 1), m.size());
        EXPECT_EQ(Vec2i(1, 2), m.at<Vec2i>(1));
        m.resize(0);
        EXPECT_EQ(1, m.dims);
        EXPECT_TRUE(m.empty());
    }
}

TEST(Mat1D, push_back_and_pop_back)
{
    int n = 3;
    Mat m(1, &n, CV_32S, Scalar(1));
    n = 20;
    Mat tail(1, &n, CV_32S, Scalar(7));
    m.push_back(tail);
    ASSERT_EQ(1, m.dims);
    ASSERT_EQ(Size(23, 1), m.size());
    for (int i = 0; i < 23; ++i)
        EXPECT_EQ(i < 3 ? 1 : 7, m.at<int>(i));
    m.pop_back(20);
    EXPECT_EQ(Size(3, 1), m.size());
    EXPECT_EQ(1, m.at<int>(2));
    m.pop_back(3);
    EXPECT_EQ(1, m.dims);
    EXPECT_TRUE(m.empty());
}

TEST(Mat, size_operations_reject_submatrices)
{
    for (int dims = 1; dims <= 3; ++dims)
    {
        SCOPED_TRACE(dims);
        int sizes[] = {6, 4, 3};
        Mat parent(dims, sizes, CV_32S, Scalar(5));
        Range ranges[] = {Range(1, 4), Range::all(), Range::all()};
        Mat roi = parent(ranges);
        ASSERT_TRUE(roi.isSubmatrix());
        Mat original = roi.clone();
        const uchar* data = roi.data;
        const uchar* dataend = roi.dataend;
        const uchar* datalimit = roi.datalimit;
        const int flags = roi.flags;
        const std::vector<std::function<void(Mat&)> > operations = {
            [](Mat& m) { m.reserve(0); },
            [](Mat& m) { m.reserve(100); },
            [](Mat& m) { m.resize(3); },
            [](Mat& m) { m.resize(2); },
            [](Mat& m) { m.resize(100); },
            [](Mat& m) { m.resize(3, Scalar(9)); },
            [](Mat& m) { m.resize(2, Scalar(9)); },
            [](Mat& m) { m.resize(100, Scalar(9)); },
            [](Mat& m) { m.pop_back(0); },
            [](Mat& m) { m.pop_back(); },
            [](Mat& m) { m.push_back(Mat()); },
            [](Mat& m) { m.push_back(m.clone()); },
            [](Mat& m) { m.push_back(m); }
        };
        for (size_t i = 0; i < operations.size(); ++i)
        {
            SCOPED_TRACE(i);
            EXPECT_THROW(operations[i](roi), cv::Exception);
            EXPECT_EQ(data, roi.data);
            EXPECT_EQ(dataend, roi.dataend);
            EXPECT_EQ(datalimit, roi.datalimit);
            EXPECT_EQ(flags, roi.flags);
            EXPECT_EQ(original.size, roi.size);
            EXPECT_EQ(0., cvtest::norm(original, roi, NORM_INF));
            EXPECT_EQ(0., cvtest::norm(parent, Mat(dims, sizes, CV_32S, Scalar(5)), NORM_INF));
        }
    }
}

TEST(Mat, scalar_push_back_rejects_submatrix)
{
    Mat parent(6, 1, CV_32S, Scalar(5));
    Mat roi = parent.rowRange(1, 4);
    EXPECT_THROW(roi.push_back(7), cv::Exception);
    int value = 7;
    EXPECT_THROW(roi.push_back_(&value), cv::Exception);
    EXPECT_EQ(3, roi.rows);
    EXPECT_EQ(0., cvtest::norm(parent, Mat(6, 1, CV_32S, Scalar(5)), NORM_INF));
    int n = 6;
    Mat parent1D(1, &n, CV_32S, Scalar(5));
    Mat roi1D = parent1D.colRange(1, 4);
    EXPECT_THROW(roi1D.push_back(7), cv::Exception);
    EXPECT_EQ(Size(3, 1), roi1D.size());
    EXPECT_EQ(0., cvtest::norm(parent1D, Mat(1, &n, CV_32S, Scalar(5)), NORM_INF));
}

TEST(Mat, regular_size_operations_and_roi_source)
{
    for (int dims = 1; dims <= 3; ++dims)
    {
        SCOPED_TRACE(dims);
        int sizes[] = {3, 4, 2};
        Mat m(dims, sizes, CV_32S, Scalar(1));
        m.reserve(50);
        m.resize(5, Scalar(9));
        sizes[0] = 6;
        Mat parent(dims, sizes, CV_32S, Scalar(7));
        Range ranges[] = {Range(1, 3), Range::all(), Range::all()};
        Mat source = parent(ranges);
        ASSERT_TRUE(source.isSubmatrix());
        m.push_back(source);
        ASSERT_EQ(dims, m.dims);
        ASSERT_EQ(7, m.size[0]);
        size_t slice = m.total() / 7;
        for (size_t i = 0; i < m.total(); ++i)
            EXPECT_EQ(i < 3 * slice ? 1 : i < 5 * slice ? 9 : 7, m.ptr<int>()[i]);
        m.pop_back(2);
        m.resize(2);
        EXPECT_EQ(2, m.size[0]);
        EXPECT_EQ(dims, m.dims);
        EXPECT_FALSE(m.isSubmatrix());
    }
}

TEST(Mat1D, scalar_push_back)
{
    for (bool preallocate : {false, true})
    {
        SCOPED_TRACE(preallocate);
        int n = 3;
        Mat m(1, &n, CV_32SC2, Scalar(1, 2));
        if (preallocate)
            m.reserve(100);
        const uchar* data = m.data;
        m.push_back(Vec2i(7, 8));
        m.push_back(Vec2i(9, 10));
        ASSERT_EQ(1, m.dims);
        ASSERT_EQ(Size(5, 1), m.size());
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(Vec2i(1, 2), m.at<Vec2i>(i));
        EXPECT_EQ(Vec2i(7, 8), m.at<Vec2i>(3));
        EXPECT_EQ(Vec2i(9, 10), m.at<Vec2i>(4));
        if (preallocate)
            EXPECT_EQ(data, m.data);
        EXPECT_THROW(m.push_back(1), cv::Exception);
    }
    Mat column(3, 1, CV_32S, Scalar(1));
    column.push_back(7);
    EXPECT_EQ(4, column.rows);
    EXPECT_EQ(7, column.at<int>(3));
    Mat matrix(2, 3, CV_32S, Scalar(1));
    EXPECT_THROW(matrix.push_back(7), cv::Exception);
}

TEST(Core_InputOutputArray, clear_submatrix)
{
    for (int dims = 1; dims <= 3; ++dims)
    {
        SCOPED_TRACE(dims);
        int sizes[] = {6, 4, 3};
        Mat parent(dims, sizes, CV_32S, Scalar(5));
        Mat original = parent.clone();
        Range ranges[] = {Range(1, 4), Range::all(), Range::all()};
        Mat roi = parent(ranges);
        ASSERT_TRUE(roi.isSubmatrix());
        _OutputArray(roi).clear();
        EXPECT_TRUE(roi.empty());
        EXPECT_EQ(0., cvtest::norm(parent, original, NORM_INF));
    }
    Mat m(3, 1, CV_32S, Scalar(5));
    const uchar* data = m.data;
    _OutputArray(m).clear();
    EXPECT_TRUE(m.empty());
    EXPECT_EQ(data, m.data);
    m.push_back(7);
    EXPECT_EQ(7, m.at<int>(0));
}

TEST(Mat1D, basic)
{
    std::vector<int> sizes { 100 };
    Mat m1(sizes, CV_8UC1, Scalar::all(5));
    Mat m1_copy(sizes, CV_8UC1, Scalar::all(5));
    m1.at<uchar>(50) = 10;
    EXPECT_FALSE(m1.empty());
    ASSERT_EQ(1, m1.dims);
    ASSERT_EQ(1, m1.size.dims);  // hack map on .rows
    EXPECT_EQ(Size(100, 1), m1.size());

    {
        SCOPED_TRACE("clone");
        Mat m = m1.clone();
        EXPECT_EQ(1, m.dims);
        EXPECT_EQ(Size(100, 1), m.size());
    }

    {
        SCOPED_TRACE("colRange()");
        Mat m = m1.colRange(Range(10, 30));
        EXPECT_EQ(1, m.dims);
        EXPECT_EQ(Size(20, 1), m.size());
    }

    {
        SCOPED_TRACE("reshape(1, 1)");
        Mat m = m1.reshape(1, 1);
        EXPECT_EQ(2, m.dims);
        EXPECT_EQ(Size(100, 1), m.size());
    }

    {
        SCOPED_TRACE("reshape(1, 100)");
        Mat m = m1.reshape(1, 100);
        EXPECT_EQ(2, m.dims);
        EXPECT_EQ(Size(1, 100), m.size());
    }

    {
        SCOPED_TRACE("reshape(1, {10, 10}).reshape(1, {100})");
        std::vector<int> newsize={100};
        Mat m2 = m1.reshape(1, {10, 10});
        Mat m3 = m2.reshape(1, newsize);
        EXPECT_EQ(1, m3.dims);
        EXPECT_EQ(Size(100, 1), m3.size());
    }

    {
        SCOPED_TRACE("copyTo(std::vector<uchar>)");
        std::vector<uchar> dst;
        m1.copyTo(dst);
        EXPECT_EQ(100u, dst.size());
    }

    {
        SCOPED_TRACE("copyTo(row2D)");
        Mat m(5, 100, CV_8UC1, Scalar::all(0));
        const Mat row2D = m.row(2);
        EXPECT_NO_THROW(m1.copyTo(row2D));
        EXPECT_NO_THROW(row2D.copyTo(m1_copy));
    }

    {
        SCOPED_TRACE("convertTo(row2D)");
        Mat m(5, 100, CV_32FC1, Scalar::all(0));
        const Mat row2D = m.row(2);
        EXPECT_NO_THROW(m1.convertTo(row2D, CV_32FC1));
    }

    {
        SCOPED_TRACE("minMaxLoc");
        Point pt;
        minMaxLoc(m1, 0, 0, 0, &pt);
        EXPECT_EQ(0, pt.y);
        EXPECT_EQ(50, pt.x);
        minMaxLoc(m1_copy, 0, 0, 0, &pt);
        EXPECT_EQ(0, pt.y);
        EXPECT_EQ(50, pt.x);
    }
}

TEST(Mat1D, forEach_position)
{
    std::vector<int> sizes { 10 };
    Mat m(sizes, CV_32SC1, Scalar::all(-1));
    m.forEach<int>([](int& v, const int* position) { v = position[0]; });

    ASSERT_EQ(1, m.dims);
    for (int i = 0; i < 10; i++)
        EXPECT_EQ(i, m.at<int>(i));
}

TEST(Mat, ptrVecni_20044)
{
    Mat_<int> m({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    Vec2i idx(1,1);

    uchar *u = m.ptr(idx);
    EXPECT_EQ(int(6), *(int*)(u));
    const uchar *cu = m.ptr(idx);
    EXPECT_EQ(int(6), *(int*)(cu));

    int *i = m.ptr<int>(idx);
    EXPECT_EQ(int(6), *(i));
    const int *ci = m.ptr<int>(idx);
    EXPECT_EQ(int(6), *(ci));
}


TEST(Mat, VecMatx_4650)
{
  // Makes sure the following compiles.
  cv::Vec3b a;
  a = cv::Vec3b::ones();
  a = cv::Vec3b::zeros();
  a = cv::Vec3b::randn(0, 10);
  a = cv::Vec3b::randu(0, 10);
}


TEST(Mat, reverse_iterator_19967)
{
    // empty iterator (#16855)
    cv::Mat m_empty;
    EXPECT_NO_THROW(m_empty.rbegin<uchar>());
    EXPECT_NO_THROW(m_empty.rend<uchar>());
    EXPECT_TRUE(m_empty.rbegin<uchar>() == m_empty.rend<uchar>());

    // 1D test
    std::vector<uchar> data{0, 1, 2, 3};
    const std::vector<int> sizes_1d{4};

    //Base class
    cv::Mat m_1d(sizes_1d, CV_8U, data.data());
    auto mismatch_it_pair_1d = std::mismatch(data.rbegin(), data.rend(), m_1d.rbegin<uchar>());
    EXPECT_EQ(mismatch_it_pair_1d.first, data.rend());  // expect no mismatch
    EXPECT_EQ(mismatch_it_pair_1d.second, m_1d.rend<uchar>());

    //Templated derived class
    cv::Mat_<uchar> m_1d_t(static_cast<int>(sizes_1d.size()), sizes_1d.data(), data.data());
    auto mismatch_it_pair_1d_t = std::mismatch(data.rbegin(), data.rend(), m_1d_t.rbegin());
    EXPECT_EQ(mismatch_it_pair_1d_t.first, data.rend());  // expect no mismatch
    EXPECT_EQ(mismatch_it_pair_1d_t.second, m_1d_t.rend());


    // 2D test
    const std::vector<int> sizes_2d{2, 2};

    //Base class
    cv::Mat m_2d(sizes_2d, CV_8U, data.data());
    auto mismatch_it_pair_2d = std::mismatch(data.rbegin(), data.rend(), m_2d.rbegin<uchar>());
    EXPECT_EQ(mismatch_it_pair_2d.first, data.rend());
    EXPECT_EQ(mismatch_it_pair_2d.second, m_2d.rend<uchar>());

    //Templated derived class
    cv::Mat_<uchar> m_2d_t(static_cast<int>(sizes_2d.size()),sizes_2d.data(), data.data());
    auto mismatch_it_pair_2d_t = std::mismatch(data.rbegin(), data.rend(), m_2d_t.rbegin());
    EXPECT_EQ(mismatch_it_pair_2d_t.first, data.rend());
    EXPECT_EQ(mismatch_it_pair_2d_t.second, m_2d_t.rend());

    // 3D test
    std::vector<uchar> data_3d{0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int> sizes_3d{2, 2, 2};

    //Base class
    cv::Mat m_3d(sizes_3d, CV_8U, data_3d.data());
    auto mismatch_it_pair_3d = std::mismatch(data_3d.rbegin(), data_3d.rend(), m_3d.rbegin<uchar>());
    EXPECT_EQ(mismatch_it_pair_3d.first, data_3d.rend());
    EXPECT_EQ(mismatch_it_pair_3d.second, m_3d.rend<uchar>());

    //Templated derived class
    cv::Mat_<uchar> m_3d_t(static_cast<int>(sizes_3d.size()),sizes_3d.data(), data_3d.data());
    auto mismatch_it_pair_3d_t = std::mismatch(data_3d.rbegin(), data_3d.rend(), m_3d_t.rbegin());
    EXPECT_EQ(mismatch_it_pair_3d_t.first, data_3d.rend());
    EXPECT_EQ(mismatch_it_pair_3d_t.second, m_3d_t.rend());

    // const test base class
    const cv::Mat m_1d_const(sizes_1d, CV_8U, data.data());

    auto mismatch_it_pair_1d_const = std::mismatch(data.rbegin(), data.rend(), m_1d_const.rbegin<uchar>());
    EXPECT_EQ(mismatch_it_pair_1d_const.first, data.rend());  // expect no mismatch
    EXPECT_EQ(mismatch_it_pair_1d_const.second, m_1d_const.rend<uchar>());

    EXPECT_FALSE((std::is_assignable<decltype(m_1d_const.rend<uchar>()), uchar>::value)) << "Constness of const iterator violated.";
    EXPECT_FALSE((std::is_assignable<decltype(m_1d_const.rbegin<uchar>()), uchar>::value)) << "Constness of const iterator violated.";

    // const test templated dervied class
    const cv::Mat_<uchar> m_1d_const_t(static_cast<int>(sizes_1d.size()), sizes_1d.data(), data.data());

    auto mismatch_it_pair_1d_const_t = std::mismatch(data.rbegin(), data.rend(), m_1d_const_t.rbegin());
    EXPECT_EQ(mismatch_it_pair_1d_const_t.first, data.rend());  // expect no mismatch
    EXPECT_EQ(mismatch_it_pair_1d_const_t.second, m_1d_const_t.rend());

    EXPECT_FALSE((std::is_assignable<decltype(m_1d_const_t.rend()), uchar>::value)) << "Constness of const iterator violated.";
    EXPECT_FALSE((std::is_assignable<decltype(m_1d_const_t.rbegin()), uchar>::value)) << "Constness of const iterator violated.";

}

TEST(Mat, Recreate1DMatWithSameMeta)
{
    std::vector<int> dims = {100};
    auto depth = CV_8U;
    cv::Mat m(dims, depth);

    // By default m has dims: [1, 100]
    m.size.dims = m.dims = 1;

    EXPECT_NO_THROW(m.create(dims, depth));
}

TEST(InputArray, dumpEmpty)
{
    std::string s;
    s = cv::utils::dumpInputArray(noArray());
    EXPECT_EQ(s, "InputArray: noArray()");
    s = cv::utils::dumpInputArray(Mat());
    EXPECT_EQ(s, "InputArray: empty()=true kind=0x00010000 flags=0x01010000 total(-1)=0 dims(-1)=0 size(-1)=0x0 type(-1)=CV_8UC1");
}

TEST(Mat, regression_26322)
{
    cv::Mat1b mat;
    EXPECT_TRUE(mat.empty());
    EXPECT_EQ(0, (int)mat.total());

    cv::Mat mat2(mat.dims, mat.size.p, mat.type(), mat.data, mat.step.p);
    EXPECT_TRUE(mat2.empty());
    EXPECT_EQ(mat.cols, mat2.cols);
    EXPECT_EQ(mat.rows, mat2.rows);
    EXPECT_EQ(0, (int)(mat2.cols * mat2.rows * mat2.elemSize()));
    EXPECT_EQ(0, (int)mat2.total());

    // the new way of doing the same in 5.x
    cv::Mat mat3(mat.shape(), mat.type(), mat.data, mat.step.p);
    EXPECT_TRUE(mat3.empty());
    EXPECT_EQ(mat.cols, mat3.cols);
    EXPECT_EQ(mat.rows, mat3.rows);
    EXPECT_EQ(0, (int)(mat3.cols * mat3.rows * mat3.elemSize()));
    EXPECT_EQ(0, (int)mat3.total());
}

TEST(Mat, reshape_1d)
{
    std::vector<int> v = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    int newrows = 2;
    Mat m = Mat(v).reshape(0, newrows);

    EXPECT_EQ(m.dims, 2);
    EXPECT_EQ(m.type(), CV_32S);
    EXPECT_EQ(m.ptr<int>(), &v[0]);
    EXPECT_EQ(m.rows, newrows);
    EXPECT_EQ(m.total(), v.size());

    int sz[] = {(int)v.size()};
    Mat m1 = m.reshape(0, 1, sz);
    EXPECT_EQ(m1.dims, 1);
    EXPECT_EQ(m1.type(), CV_32S);
    EXPECT_EQ(m1.ptr<int>(), &v[0]);
    EXPECT_EQ(m1.rows, 1);
    EXPECT_EQ(m1.total(), v.size());

    int sz3d[] = {2, -1, 3};
    Mat m3 = m1.reshape(0, 3, sz3d);
    EXPECT_EQ(m3.dims, 3);
    EXPECT_EQ(m3.type(), CV_32S);
    EXPECT_EQ(m3.ptr<int>(), &v[0]);
    EXPECT_EQ(m3.size[0], 2);
    EXPECT_EQ(m3.size[1], 2);
    EXPECT_EQ(m3.size[2], 3);
    EXPECT_EQ(m3.total(), v.size());
}

TEST(UMat, reshape_1d)
{
    std::vector<int> v = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    UMat m_, m;
    int newrows = 2;
    Mat(v).copyTo(m_);
    m = m_.reshape(0, newrows);

    EXPECT_EQ(m.dims, 2);
    EXPECT_EQ(m.type(), CV_32S);
    EXPECT_EQ(m.u->handle, m_.u->handle);
    EXPECT_EQ(m.offset, m_.offset);
    EXPECT_EQ(m.rows, newrows);
    EXPECT_EQ(m.total(), v.size());

    int sz[] = {(int)v.size()};
    UMat m1 = m.reshape(0, 1, sz);
    EXPECT_EQ(m1.dims, 1);
    EXPECT_EQ(m1.type(), CV_32S);
    EXPECT_EQ(m.u->handle, m_.u->handle);
    EXPECT_EQ(m.offset, m_.offset);
    EXPECT_EQ(m1.rows, 1);
    EXPECT_EQ(m1.total(), v.size());

    int sz3d[] = {2, -1, 3};
    UMat m3 = m1.reshape(0, 3, sz3d);
    EXPECT_EQ(m3.dims, 3);
    EXPECT_EQ(m3.type(), CV_32S);
    EXPECT_EQ(m.u->handle, m_.u->handle);
    EXPECT_EQ(m.offset, m_.offset);
    EXPECT_EQ(m3.size[0], 2);
    EXPECT_EQ(m3.size[1], 2);
    EXPECT_EQ(m3.size[2], 3);
    EXPECT_EQ(m3.total(), v.size());
}

TEST(Mat, reshape_0d)
{
    int v = 1001;
    Mat m0d(0, nullptr, CV_32S, &v);

    EXPECT_EQ(m0d.dims, 0);
    EXPECT_EQ(m0d.type(), CV_32S);
    EXPECT_EQ(m0d.ptr<int>(), &v);
    EXPECT_EQ(m0d.rows, 1);
    EXPECT_EQ(m0d.total(), (size_t)1);
    EXPECT_EQ(m0d.empty(), false);

    int sz = 1;
    Mat m1d = m0d.reshape(0, 1, &sz);
    EXPECT_EQ(m1d.dims, 1);
    EXPECT_EQ(m1d.type(), CV_32S);
    EXPECT_EQ(m1d.ptr<int>(), &v);
    EXPECT_EQ(m1d.rows, 1);
    EXPECT_EQ(m1d.total(), (size_t)1);

    Mat m2d = m1d.reshape(0, 1);
    EXPECT_EQ(m2d.dims, 2);
    EXPECT_EQ(m2d.type(), CV_32S);
    EXPECT_EQ(m2d.ptr<int>(), &v);
    EXPECT_EQ(m2d.size(), Size(1, 1));
    EXPECT_EQ(m2d.total(), (size_t)1);

    Mat m0d_ = m2d.reshape(0, 0, nullptr);
    EXPECT_EQ(m0d_.dims, 0);
    EXPECT_EQ(m0d_.type(), CV_32S);
    EXPECT_EQ(m0d_.ptr<int>(), &v);
    EXPECT_EQ(m0d_.size(), Size(1, 1));
    EXPECT_EQ(m0d_.total(), (size_t)1);
    EXPECT_EQ(m0d_.empty(), false);
}

TEST(UMat, reshape_0d)
{
    int v = 1001;
    Mat m0dcpu(0, nullptr, CV_32S, &v);
    UMat m0d;
    m0dcpu.copyTo(m0d);

    EXPECT_EQ(m0d.dims, 0);
    EXPECT_EQ(m0d.type(), CV_32S);
    EXPECT_EQ(m0d.rows, 1);
    EXPECT_EQ(m0d.total(), (size_t)1);
    EXPECT_EQ(m0d.empty(), false);

    int sz = 1;
    UMat m1d = m0d.reshape(0, 1, &sz);
    EXPECT_EQ(m1d.dims, 1);
    EXPECT_EQ(m1d.type(), CV_32S);
    EXPECT_EQ(m1d.u->handle, m0d.u->handle);
    EXPECT_EQ(m1d.offset, m0d.offset);
    EXPECT_EQ(m1d.rows, 1);
    EXPECT_EQ(m1d.total(), (size_t)1);

    UMat m2d = m1d.reshape(0, 1);
    EXPECT_EQ(m2d.dims, 2);
    EXPECT_EQ(m2d.type(), CV_32S);
    EXPECT_EQ(m2d.u->handle, m0d.u->handle);
    EXPECT_EQ(m2d.offset, m0d.offset);
    EXPECT_EQ(m2d.size(), Size(1, 1));
    EXPECT_EQ(m2d.total(), (size_t)1);

    UMat m0d_ = m2d.reshape(0, 0, nullptr);
    EXPECT_EQ(m0d_.dims, 0);
    EXPECT_EQ(m0d_.type(), CV_32S);
    EXPECT_EQ(m0d_.u->handle, m0d.u->handle);
    EXPECT_EQ(m0d_.offset, m0d.offset);
    EXPECT_EQ(m0d_.size(), Size(1, 1));
    EXPECT_EQ(m0d_.total(), (size_t)1);
    EXPECT_EQ(m0d_.empty(), false);
}


TEST(Mat, reshape_empty)
{
    std::vector<int> v;
    int sz = 0;
    Mat m = Mat(v).reshape(0, 1, &sz);

    EXPECT_EQ(m.empty(), true);
    EXPECT_EQ(m.dims, 1);
    EXPECT_EQ(m.type(), CV_32S);
    EXPECT_EQ(m.ptr<int>(), nullptr);
    EXPECT_EQ(m.rows, 1);
    EXPECT_EQ(m.total(), (size_t)0);

    Mat m2d = m.reshape(0, 2); // let's make it 2x0

    EXPECT_EQ(m2d.empty(), true);
    EXPECT_EQ(m2d.dims, 2);
    EXPECT_EQ(m2d.type(), CV_32S);
    EXPECT_EQ(m2d.ptr<int>(), nullptr);
    EXPECT_EQ(m2d.rows, 2);
    EXPECT_EQ(m2d.total(), (size_t)0);

    int sz4[] = { 3, 7, 1, 0 };
    Mat m4d = m2d.reshape(0, 4, sz4); // let's make it 2x0

    EXPECT_EQ(m4d.empty(), true);
    EXPECT_EQ(m4d.dims, 4);
    EXPECT_EQ(m4d.type(), CV_32S);
    EXPECT_EQ(m4d.ptr<int>(), nullptr);
    EXPECT_EQ(m4d.size[0], 3);
    EXPECT_EQ(m4d.size[1], 7);
    EXPECT_EQ(m4d.size[2], 1);
    EXPECT_EQ(m4d.size[3], 0);
    EXPECT_EQ(m4d.total(), (size_t)0);
}

TEST(UMat, reshape_empty)
{
    std::vector<int> v;
    int sz = 0;
    UMat m_, m;
    Mat(v).copyTo(m_);
    m = m_.reshape(0, 1, &sz);

    EXPECT_EQ(m.empty(), true);
    EXPECT_EQ(m.dims, 1);
    EXPECT_EQ(m.type(), CV_32S);
    EXPECT_EQ(m.rows, 1);
    EXPECT_EQ(m.total(), (size_t)0);

    UMat m2d = m.reshape(0, 2); // let's make it 2x0

    EXPECT_EQ(m2d.empty(), true);
    EXPECT_EQ(m2d.dims, 2);
    EXPECT_EQ(m2d.type(), CV_32S);
    EXPECT_EQ(m2d.rows, 2);
    EXPECT_EQ(m2d.total(), (size_t)0);

    int sz4[] = { 3, 7, 1, 0 };
    UMat m4d = m2d.reshape(0, 4, sz4); // let's make it 2x0

    EXPECT_EQ(m4d.empty(), true);
    EXPECT_EQ(m4d.dims, 4);
    EXPECT_EQ(m4d.type(), CV_32S);
    EXPECT_EQ(m4d.size[0], 3);
    EXPECT_EQ(m4d.size[1], 7);
    EXPECT_EQ(m4d.size[2], 1);
    EXPECT_EQ(m4d.size[3], 0);
    EXPECT_EQ(m4d.total(), (size_t)0);
}

// see https://github.com/opencv/opencv/issues/27298
TEST(Mat, copyAt_regression27298)
{
    cv::Mat src(40/*height*/, 30/*width*/, CV_8UC1, Scalar(255));
    // Normal
    {
        cv::Mat dst(100, 100, CV_8UC1, Scalar(0));
        cv::Mat roi(dst, cv::Rect(0, 0, 30/*width*/, 40/*height*/));
        void* roiData = roi.data;
        EXPECT_NO_THROW(src.copyTo(roi));
        EXPECT_EQ(roi.data, roiData);
        EXPECT_EQ(countNonZero(roi), roi.size().width * roi.size().height) << roi;
    }
    {
        cv::Mat dst(100, 100, CV_8UC1, Scalar(0));
        cv::Mat roi(dst, cv::Rect(0, 0, 30/*width*/, 40/*height*/));
        void* roiData = roi.data;
        EXPECT_NO_THROW(src.copyAt(roi));
        EXPECT_EQ(roi.data, roiData);
        EXPECT_EQ(countNonZero(roi), roi.size().width * roi.size().height) << roi;
    }

    // Empty
    {
        cv::Mat roi; // empty
        EXPECT_NO_THROW(src.copyTo(roi));
        EXPECT_NE(roi.data, nullptr); // Allocated
        EXPECT_EQ(countNonZero(roi), roi.size().width * roi.size().height) << roi;
    }
    {
        cv::Mat roi; // empty
        EXPECT_ANY_THROW(src.copyAt(roi));
    }

    // Different Type
    {
        cv::Mat dst(100, 100, CV_16UC1, Scalar(0));
        cv::Mat roi(dst, cv::Rect(0, 0, 30/*width*/, 40/*height*/));
        void* roiData = roi.data;
        EXPECT_NO_THROW(src.copyTo(roi));
        EXPECT_NE(roi.data, roiData); // Reallocated
        EXPECT_EQ(countNonZero(roi), roi.size().width * roi.size().height) << roi;
    }
    {
        cv::Mat dst(100, 100, CV_16UC1, Scalar(0));
        cv::Mat roi(dst, cv::Rect(0, 0, 30/*width*/, 40/*height*/));
        EXPECT_ANY_THROW(src.copyAt(roi));
    }

    // Different Size
    {
        cv::Mat dst(100, 100, CV_8UC1, Scalar(0));
        cv::Mat roi(dst, cv::Rect(0, 0, 40/*width*/, 30/*height*/));
        void* roiData = roi.data;
        EXPECT_NO_THROW(src.copyTo(roi));
        EXPECT_NE(roi.data, roiData); // Reallocated
        EXPECT_EQ(countNonZero(roi), roi.size().width * roi.size().height) << roi;
    }
    {
        cv::Mat dst(100, 100, CV_8UC1, Scalar(0));
        cv::Mat roi(dst, cv::Rect(0, 0, 40/*width*/, 30/*height*/));
        EXPECT_ANY_THROW(src.copyAt(roi));
    }
}

TEST(Mat, issue_27080)
{
    const std::vector<int> src1 = {
        605100952,281728648,-950765003,-270340785,-799079584,-1622966965,
        -1717860046,-203390322,-1624721112,881300643,-1841646762,247438602,
        -1871047900,2119496294,-868027786,1408019766,-2070408066,1782683247};
    const std::vector<int> src2 = {
        1746441532,892162071,-61301557,-1851870915,-1183525195,693709865,
        1669181466,746688189,1883246439,-436799897,1428311842,-531665722,
        1634935494,-1926207121,360363535,701351235,-1113337985,40823006};
    const std::vector<int> src3 = {INT_MAX};
    const std::vector<int> src4 = {INT_MIN};
    EXPECT_EQ(cv::norm(src1, src2, NORM_L1), 32321818045.);
    EXPECT_EQ(cv::norm(src3, src4, NORM_L1), UINT_MAX);
}

template<typename _Tp, int cn> static void make_vector(std::vector<cv::Vec<_Tp, cn> >& v, int n)
{
    v.clear();
    v.resize(n);
    _Tp* data = &v[0][0];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < cn; j++) {
            int k = j % 4;
            int val = (k == 0 ? 1 : k == 1 ? -1 : k == 2 ? (i+1) : -(i+1))*(i+1);
            data[i*cn + j] = (_Tp)val;
        }
    }
}

TEST(Core_InputOutputArray, std_vector_vector)
{
    std::vector<Vec3s> vv0_s, vv1_s;
    std::vector<std::vector<short> > cn_s;
    make_vector(vv0_s, 100);

    split(vv0_s, cn_s);
    merge(cn_s, vv1_s);

    double err0 = cvtest::norm(vv0_s, vv1_s, NORM_INF);
    EXPECT_EQ(0, err0);

    _InputArray iarr_s(cn_s);
    _OutputArray oarr_s(cn_s);
    EXPECT_EQ(3u, iarr_s.total(-1));
    size_t narr = iarr_s.total(-1);
    for (size_t i = 0; i < narr; i++) {
        EXPECT_EQ(MatShape({int(cn_s[i].size())}), iarr_s.shape(int(i)));
    }
    size_t newsize_s = vv0_s.size()*2;
    oarr_s.create(Size((int)newsize_s, 1), CV_16S, 2);
    EXPECT_EQ(newsize_s, cn_s[2].size());
    cn_s[1].clear();
    EXPECT_EQ(true, oarr_s.empty(1));

    std::vector<Vec4d> vv0_d, vv1_d;
    std::vector<std::vector<double> > cn_d;
    make_vector(vv0_d, 1000);

    split(vv0_d, cn_d);
    merge(cn_d, vv1_d);

    double err1 = cvtest::norm(vv0_d, vv1_d, NORM_INF);
    EXPECT_EQ(0., err1);

    _InputArray iarr_d(cn_d);
    _OutputArray oarr_d(cn_d);
    EXPECT_EQ(4u, iarr_d.total(-1));
    size_t newsize_d = vv0_d.size()*3;
    oarr_d.create(Size((int)newsize_d, 1), CV_64F, 3);
    EXPECT_EQ(newsize_d, cn_d[3].size());
    cn_d[1].clear();
    EXPECT_EQ(true, oarr_d.empty(1));
    Mat m2 = oarr_d.getMat(2);

    double err2 = cvtest::norm(m2, Mat(cn_d[2]), NORM_INF);
    EXPECT_EQ(m2.ptr<double>(), &cn_d[2][0]);
    EXPECT_EQ(0., err2);
}

// fitSameSize carries the layout; MatShape::operator== ignores it, so layout and C are checked directly
TEST(Core_Mat, fitSameSize_keeps_layout)
{
    const MatShape blk({2, 2, 5, 5, 8}, DATA_LAYOUT_BLOCK, 12);
    Mat src;
    src.fit(blk, CV_32F);

    Mat m, om;
    UMat u, ou;
    m.fitSameSize(src, CV_32F);
    u.fitSameSize(src, CV_32F);
    _OutputArray(om).fitSameSize(src, CV_32F);
    _OutputArray(ou).fitSameSize(src, CV_32F);

    for (const MatShape& s : {m.shape(), u.shape(), om.shape(), ou.shape()})
    {
        EXPECT_EQ(blk, s);
        EXPECT_EQ(blk.layout, s.layout);
        EXPECT_EQ(blk.C, s.C);
    }
}

TEST(Mat, ScalarMul) {
    cv::Mat cv_mat_1x1_c3(1, 1, CV_32FC3, cv::Scalar(1, 2, 3));
    cv::Mat cv_mat_mul = cv_mat_1x1_c3.mul(cv::Scalar(2, 3, 4));
    ASSERT_EQ(cv_mat_mul.rows, 1);
    ASSERT_EQ(cv_mat_mul.cols, 1);
    ASSERT_EQ(cv_mat_mul.type(), CV_32FC3);
    ASSERT_EQ(cv_mat_mul.at<cv::Vec3f>(0, 0), cv::Vec3f(2, 6, 12));
}

// A negative size used to be accepted by Mat::create and by the Mat constructor that takes an array of sizes.
// The matrix then had no memory behind it, and the first function that wrote into it crashed.
TEST(Core_Mat, create_negative_size)
{
    const int sizes[][2] = { {-1, 4}, {4, -1}, {-3, -3} };
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++)
    {
        SCOPED_TRACE(cv::format("sizes %d x %d", sizes[i][0], sizes[i][1]));
        Mat m;
        EXPECT_THROW(m.create(2, sizes[i], CV_8UC1), cv::Exception);
        EXPECT_THROW(Mat tmp(2, sizes[i], CV_8UC1), cv::Exception);
        const int size1d[] = { std::min(sizes[i][0], sizes[i][1]) };   // the negative one
        EXPECT_THROW(m.create(1, size1d, CV_32FC1), cv::Exception);
    }

    // valid sizes still work, also after a failed call
    Mat m;
    const int sizeOk[] = { 3, 4 };
    EXPECT_NO_THROW(m.create(2, sizeOk, CV_8UC1));
    EXPECT_EQ(3, m.rows);
    EXPECT_EQ(4, m.cols);

    // a size of zero is still allowed
    const int sizeZero[] = { 0, 4 };
    EXPECT_NO_THROW(m.create(2, sizeZero, CV_8UC1));
    EXPECT_TRUE(m.empty());
}

TEST(Core_Mat, MultiChannelVecInitializer)
{
    Vec<float, 8> v8(1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f);
    Mat m8(10, 12, CV_32FC(8), v8);
    EXPECT_EQ(m8.rows, 10);
    EXPECT_EQ(m8.cols, 12);
    EXPECT_EQ(m8.channels(), 8);
    for (int r = 0; r < m8.rows; ++r)
    {
        for (int c = 0; c < m8.cols; ++c)
        {
            const Vec<float, 8>& val = m8.at<Vec<float, 8>>(r, c);
            for (int ch = 0; ch < 8; ++ch)
            {
                EXPECT_EQ(val[ch], v8[ch]);
            }
        }
    }

    Vec<double, 6> v6(10, 20, 30, 40, 50, 60);
    Mat m6(Size(8, 6), CV_64FC(6), v6);
    EXPECT_EQ(m6.rows, 6);
    EXPECT_EQ(m6.cols, 8);
    EXPECT_EQ(m6.channels(), 6);
    for (int r = 0; r < m6.rows; ++r)
    {
        for (int c = 0; c < m6.cols; ++c)
        {
            const Vec<double, 6>& val = m6.at<Vec<double, 6>>(r, c);
            for (int ch = 0; ch < 6; ++ch)
            {
                EXPECT_EQ(val[ch], v6[ch]);
            }
        }
    }

    int sz3[] = { 3, 4, 5 };
    Vec<int, 5> v5(1, 2, 3, 4, 5);
    Mat m5(3, sz3, CV_32SC(5), v5);
    EXPECT_EQ(m5.dims, 3);
    EXPECT_EQ(m5.channels(), 5);
    const int* p5 = m5.ptr<int>();
    size_t total5 = m5.total();
    for (size_t i = 0; i < total5; ++i)
    {
        for (int ch = 0; ch < 5; ++ch)
        {
            EXPECT_EQ(p5[i * 5 + ch], v5[ch]);
        }
    }

    Vec<float, 8> v8_b(0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f);
    Mat m8_b(5, 5, CV_32FC(8), v8_b);
    for (int r = 0; r < m8_b.rows; ++r)
    {
        for (int c = 0; c < m8_b.cols; ++c)
        {
            const Vec<float, 8>& val = m8_b.at<Vec<float, 8>>(r, c);
            for (int ch = 0; ch < 8; ++ch)
            {
                EXPECT_EQ(val[ch], 0.9f);
            }
        }
    }

    Vec<float, 6> v6_mismatch;
    EXPECT_THROW(Mat(10, 10, CV_32FC(8), v6_mismatch), cv::Exception);

    Mat m_scalar_flt(5, 5, CV_32FC1, Scalar_<float>(0.5f));
    EXPECT_EQ(m_scalar_flt.at<float>(0, 0), 0.5f);
}

TEST(Core_Mat, ScalarChannelsCheck)
{
    Mat m3(10, 10, CV_8UC3, Scalar(10, 20, 30));
    EXPECT_EQ(m3.channels(), 3);
    EXPECT_EQ(m3.at<Vec3b>(0, 0), Vec3b(10, 20, 30));

    EXPECT_THROW(Mat(100, 100, CV_32FC(8), Scalar(0.9)), cv::Exception);
    EXPECT_THROW(Mat(Size(10, 10), CV_32FC(8), Scalar(0.9)), cv::Exception);

    Mat m_assign(10, 10, CV_32FC(8));
    EXPECT_THROW(m_assign = Scalar(0.9), cv::Exception);

    Mat m8_zero(10, 10, CV_32FC(8), Scalar::all(0));
    EXPECT_EQ(m8_zero.channels(), 8);
    EXPECT_EQ((m8_zero.at<Vec<float, 8>>(0, 0)[0]), 0.f);

    Mat m8_assign(10, 10, CV_32FC(8));
    EXPECT_NO_THROW(m8_assign = Scalar(0));
    EXPECT_EQ((m8_assign.at<Vec<float, 8>>(0, 0)[0]), 0.f);

    Mat mz = Mat::zeros(10, 10, CV_32FC(8));
    EXPECT_EQ(mz.channels(), 8);
    for (int ch = 0; ch < 8; ++ch)
    {
        EXPECT_EQ((mz.at<Vec<float, 8>>(0, 0)[ch]), 0.f);
    }

    UMat um8(10, 10, CV_32FC(8));
    EXPECT_NO_THROW(um8 = Scalar(0));
    Mat um8_mat = um8.getMat(ACCESS_READ);
    EXPECT_EQ((um8_mat.at<Vec<float, 8>>(0, 0)[0]), 0.f);
    EXPECT_THROW(um8 = Scalar(0.9), cv::Exception);

    Mat m8u(4, 4, CV_8UC(8));
    EXPECT_NO_THROW(m8u = Scalar::all(0));
    EXPECT_THROW(m8u = Scalar::all(1), cv::Exception);
}

}} // namespace

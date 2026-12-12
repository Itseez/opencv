// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"
#include <iomanip>
#include <limits>
#include "ref_reduce_arg.impl.hpp"
#include <algorithm>

namespace opencv_test { namespace {

const int ARITHM_NTESTS = 1000;
const int ARITHM_RNG_SEED = -1;
const int ARITHM_MAX_CHANNELS = 4;
const int ARITHM_MAX_NDIMS = 4;
const int ARITHM_MAX_SIZE_LOG = 10;

// fp8 (E4M3) is excluded from the tolerance-checked element-wise pool: its 3-bit
// mantissa can't meet these tests' error bounds and out-of-range inputs overflow to
// NaN. fp8 conversion/arithmetic is covered directly in test_fp8.cpp.
static const _OutputArray::DepthMask DEPTH_MASK_ALL_NO_FP8 =
    _OutputArray::DepthMask(_OutputArray::DEPTH_MASK_ALL &
        ~((1 << CV_8F_E4M3FN) | (1 << CV_8F_E4M3FNUZ)));
static const _OutputArray::DepthMask DEPTH_MASK_ALL_BUT_8S_NO_FP8 =
    _OutputArray::DepthMask(DEPTH_MASK_ALL_NO_FP8 & ~_OutputArray::DEPTH_MASK_8S);

struct BaseElemWiseOp
{
    enum
    {
        FIX_ALPHA=1, FIX_BETA=2, FIX_GAMMA=4, REAL_GAMMA=8,
        SUPPORT_MASK=16, SCALAR_OUTPUT=32, SUPPORT_MULTICHANNELMASK=64,
        MIXED_TYPE=128
   };
    BaseElemWiseOp(int _ninputs, int _flags, double _alpha, double _beta,
                   Scalar _gamma=Scalar::all(0), int _context=1)
    : ninputs(_ninputs), flags(_flags), alpha(_alpha), beta(_beta), gamma(_gamma), context(_context) {}
    BaseElemWiseOp() { flags = 0; alpha = beta = 0; gamma = Scalar::all(0); ninputs = 0; context = 1; }
    virtual ~BaseElemWiseOp() {}
    virtual void op(const vector<Mat>&, Mat&, const Mat&) {}
    virtual void refop(const vector<Mat>&, Mat&, const Mat&) {}
    virtual void getValueRange(int depth, double& minval, double& maxval)
    {
        minval = depth < CV_32S ? cvtest::getMinVal(depth) : depth == CV_32S ? -1000000 : -1000.;
        maxval = depth < CV_32S ? cvtest::getMaxVal(depth) : depth == CV_32S ? 1000000 : 1000.;
    }

    virtual void getRandomSize(RNG& rng, vector<int>& size)
    {
        cvtest::randomSize(rng, 2, ARITHM_MAX_NDIMS, ARITHM_MAX_SIZE_LOG, size);
    }

    virtual int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, DEPTH_MASK_ALL_BUT_8S_NO_FP8, 1,
                                  ninputs > 1 ? ARITHM_MAX_CHANNELS : 4);
    }

    virtual double getMaxErr(int depth)
    {
        return depth < CV_32F || depth == CV_32U || depth == CV_64U || depth == CV_64S ? 1 :
               depth == CV_16F || depth == CV_16BF ? 1e-2 : depth == CV_32F ? 1e-5 : 1e-12;
    }
    virtual void generateScalars(int depth, RNG& rng)
    {
        const double m = 3.;

        if( !(flags & FIX_ALPHA) )
        {
            alpha = exp(rng.uniform(-0.5, 0.1)*m*2*CV_LOG2);
            alpha *= rng.uniform(0, 2) ? 1 : -1;
        }
        if( !(flags & FIX_BETA) )
        {
            beta = exp(rng.uniform(-0.5, 0.1)*m*2*CV_LOG2);
            beta *= rng.uniform(0, 2) ? 1 : -1;
        }

        if( !(flags & FIX_GAMMA) )
        {
            for( int i = 0; i < 4; i++ )
            {
                gamma[i] = exp(rng.uniform(-1, 6)*m*CV_LOG2);
                gamma[i] *= rng.uniform(0, 2) ? 1 : -1;
            }
            if( flags & REAL_GAMMA )
                gamma = Scalar::all(gamma[0]);
        }

        if( depth == CV_32F )
        {
            Mat fl, db;

            db = Mat(1, 1, CV_64F, &alpha);
            db.convertTo(fl, CV_32F);
            fl.convertTo(db, CV_64F);

            db = Mat(1, 1, CV_64F, &beta);
            db.convertTo(fl, CV_32F);
            fl.convertTo(db, CV_64F);

            db = Mat(1, 4, CV_64F, &gamma[0]);
            db.convertTo(fl, CV_32F);
            fl.convertTo(db, CV_64F);
        }
    }

    int ninputs;
    int flags;
    double alpha;
    double beta;
    Scalar gamma;
    int context;
};

static const _OutputArray::DepthMask baseArithmTypeMask =
    _OutputArray::DepthMask(
        _OutputArray::DEPTH_MASK_8U |
        _OutputArray::DEPTH_MASK_16U |
        _OutputArray::DEPTH_MASK_16S |
        _OutputArray::DEPTH_MASK_32S |
        _OutputArray::DEPTH_MASK_32F |
        _OutputArray::DEPTH_MASK_64F |
        _OutputArray::DEPTH_MASK_16F |
        _OutputArray::DEPTH_MASK_16BF |
        _OutputArray::DEPTH_MASK_32U |
        _OutputArray::DEPTH_MASK_64U |
        _OutputArray::DEPTH_MASK_64S );

struct BaseArithmOp : public BaseElemWiseOp
{
    BaseArithmOp(int _ninputs, int _flags, double _alpha, double _beta, Scalar _gamma=Scalar::all(0))
    : BaseElemWiseOp(_ninputs, _flags, _alpha, _beta, _gamma) {}

    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, baseArithmTypeMask, 1,
                                  ninputs > 1 ? ARITHM_MAX_CHANNELS : 4);
    }
};

struct BaseAddOp : public BaseArithmOp
{
    BaseAddOp(int _ninputs, int _flags, double _alpha, double _beta, Scalar _gamma=Scalar::all(0))
    : BaseArithmOp(_ninputs, _flags, _alpha, _beta, _gamma) {}

    void refop(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        int dstType = (flags & MIXED_TYPE) ? dst.type() : src[0].type();
        if( !mask.empty() )
        {
            Mat temp;
            cvtest::add(src[0], alpha, src.size() > 1 ? src[1] : Mat(), beta, gamma, temp, dstType);
            cvtest::copy(temp, dst, mask);
        }
        else
            cvtest::add(src[0], alpha, src.size() > 1 ? src[1] : Mat(), beta, gamma, dst, dstType);
    }

    double getMaxErr(int depth)
    {
        return depth == CV_16BF ? 1e-2 : depth == CV_16F ? 1e-3 : depth == CV_32F ? 1e-4 : depth == CV_64F ? 1e-12 : 2;
    }
};


struct AddOp : public BaseAddOp
{
    AddOp() : BaseAddOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cv::add(src[0], src[1], dst, mask, dtype);
    }
};


struct SubOp : public BaseAddOp
{
    SubOp() : BaseAddOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK, 1, -1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cv::subtract(src[0], src[1], dst, mask, dtype);
    }
};


struct AddSOp : public BaseAddOp
{
    AddSOp() : BaseAddOp(1, FIX_ALPHA+FIX_BETA+SUPPORT_MASK, 1, 0, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cv::add(src[0], gamma, dst, mask, dtype);
    }
};


struct SubRSOp : public BaseAddOp
{
    SubRSOp() : BaseAddOp(1, FIX_ALPHA+FIX_BETA+SUPPORT_MASK, -1, 0, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cv::subtract(gamma, src[0], dst, mask, dtype);
    }
};


struct ScaleAddOp : public BaseAddOp
{
    ScaleAddOp() : BaseAddOp(2, FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::scaleAdd(src[0], alpha, src[1], dst);
    }
    double getMaxErr(int depth)
    {
        return depth == CV_16BF ? 1e-2 : depth == CV_16F ? 1e-3 : depth == CV_32F ? 3e-5 : depth == CV_64F ? 1e-12 : 2;
    }
};


struct AddWeightedOp : public BaseAddOp
{
    AddWeightedOp() : BaseAddOp(2, REAL_GAMMA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cv::addWeighted(src[0], alpha, src[1], beta, gamma[0], dst, dtype);
    }
};

struct MulOp : public BaseArithmOp
{
    MulOp() : BaseArithmOp(2, FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    void getValueRange(int depth, double& minval, double& maxval)
    {
        minval = depth < CV_32S ? cvtest::getMinVal(depth) : depth == CV_32S ? -1000000 : -1000.;
        maxval = depth < CV_32S ? cvtest::getMaxVal(depth) : depth == CV_32S ? 1000000 : 1000.;
        minval = std::max(minval, -30000.);
        maxval = std::min(maxval, 30000.);
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cv::multiply(src[0], src[1], dst, alpha, dtype);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cvtest::multiply(src[0], src[1], dst, alpha, dtype);
    }
};

struct MulSOp : public BaseArithmOp
{
    MulSOp() : BaseArithmOp(1, FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    void getValueRange(int depth, double& minval, double& maxval)
    {
        minval = depth < CV_32S ? cvtest::getMinVal(depth) : depth == CV_32S ? -1000000 : -1000.;
        maxval = depth < CV_32S ? cvtest::getMaxVal(depth) : depth == CV_32S ? 1000000 : 1000.;
        minval = std::max(minval, -30000.);
        maxval = std::min(maxval, 30000.);
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cv::multiply(src[0], alpha, dst, /* scale */ 1.0, dtype);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cvtest::multiply(Mat(), src[0], dst, alpha, dtype);
    }
};

struct DivOp : public BaseArithmOp
{
    DivOp() : BaseArithmOp(2, FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cv::divide(src[0], src[1], dst, alpha, dtype);
        if (flags & MIXED_TYPE)
        {
            // div by zero result is implementation-defined
            // since it may involve conversions to/from intermediate format
            Mat zeroMask = src[1] == 0;
            dst.setTo(0, zeroMask);
        }
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cvtest::divide(src[0], src[1], dst, alpha, dtype);
    }
};

struct RecipOp : public BaseArithmOp
{
    RecipOp() : BaseArithmOp(1, FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cv::divide(alpha, src[0], dst, dtype);
        if (flags & MIXED_TYPE)
        {
            // div by zero result is implementation-defined
            // since it may involve conversions to/from intermediate format
            Mat zeroMask = src[0] == 0;
            dst.setTo(0, zeroMask);
        }
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        int dtype = (flags & MIXED_TYPE) ? dst.type() : -1;
        cvtest::divide(Mat(), src[0], dst, alpha, dtype);
    }
};

struct AbsDiffOp : public BaseAddOp
{
    AbsDiffOp() : BaseAddOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, -1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        absdiff(src[0], src[1], dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::add(src[0], 1, src[1], -1, Scalar::all(0), dst, src[0].type(), true);
    }
};

struct AbsDiffSOp : public BaseAddOp
{
    AbsDiffSOp() : BaseAddOp(1, FIX_ALPHA+FIX_BETA, 1, 0, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        absdiff(src[0], gamma, dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::add(src[0], 1, Mat(), 0, -gamma, dst, src[0].type(), true);
    }
};

struct LogicOp : public BaseElemWiseOp
{
    LogicOp(char _opcode) : BaseElemWiseOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK, 1, 1, Scalar::all(0)), opcode(_opcode) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        if( opcode == '&' )
            cv::bitwise_and(src[0], src[1], dst, mask);
        else if( opcode == '|' )
            cv::bitwise_or(src[0], src[1], dst, mask);
        else
            cv::bitwise_xor(src[0], src[1], dst, mask);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        Mat temp;
        if( !mask.empty() )
        {
            cvtest::logicOp(src[0], src[1], temp, opcode);
            cvtest::copy(temp, dst, mask);
        }
        else
            cvtest::logicOp(src[0], src[1], dst, opcode);
    }
    double getMaxErr(int)
    {
        return 0;
    }
    char opcode;
};

struct LogicSOp : public BaseElemWiseOp
{
    LogicSOp(char _opcode)
    : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+(_opcode != '~' ? SUPPORT_MASK : 0), 1, 1, Scalar::all(0)), opcode(_opcode) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        if( opcode == '&' )
            cv::bitwise_and(src[0], gamma, dst, mask);
        else if( opcode == '|' )
            cv::bitwise_or(src[0], gamma, dst, mask);
        else if( opcode == '^' )
            cv::bitwise_xor(src[0], gamma, dst, mask);
        else
            cv::bitwise_not(src[0], dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        Mat temp;
        if( !mask.empty() )
        {
            cvtest::logicOp(src[0], gamma, temp, opcode);
            cvtest::copy(temp, dst, mask);
        }
        else
            cvtest::logicOp(src[0], gamma, dst, opcode);
    }
    double getMaxErr(int)
    {
        return 0;
    }
    char opcode;
};

struct MinOp : public BaseArithmOp
{
    MinOp() : BaseArithmOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::min(src[0], src[1], dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::min(src[0], src[1], dst);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};

struct MaxOp : public BaseArithmOp
{
    MaxOp() : BaseArithmOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::max(src[0], src[1], dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::max(src[0], src[1], dst);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};

struct MinSOp : public BaseArithmOp
{
    MinSOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA+REAL_GAMMA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::min(src[0], gamma[0], dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::min(src[0], gamma[0], dst);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};

struct MaxSOp : public BaseArithmOp
{
    MaxSOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA+REAL_GAMMA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::max(src[0], gamma[0], dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::max(src[0], gamma[0], dst);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};

struct CmpOp : public BaseArithmOp
{
    CmpOp() : BaseArithmOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) { cmpop = 0; }
    void generateScalars(int depth, RNG& rng)
    {
        BaseElemWiseOp::generateScalars(depth, rng);
        cmpop = rng.uniform(0, 6);
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::compare(src[0], src[1], dst, cmpop);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::compare(src[0], src[1], dst, cmpop);
    }
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, baseArithmTypeMask, 1, 1);
    }

    double getMaxErr(int)
    {
        return 0;
    }
    int cmpop;
};

struct CmpSOp : public BaseArithmOp
{
    CmpSOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA+REAL_GAMMA, 1, 1, Scalar::all(0)) { cmpop = 0; }
    void generateScalars(int depth, RNG& rng)
    {
        BaseElemWiseOp::generateScalars(depth, rng);
        cmpop = rng.uniform(0, 6);
        if( depth != CV_16F && depth != CV_16BF && depth != CV_32F && depth != CV_64F )
            gamma[0] = cvRound(gamma[0]);
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::compare(src[0], gamma[0], dst, cmpop);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::compare(src[0], gamma[0], dst, cmpop);
    }
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, baseArithmTypeMask, 1, 1);
    }
    double getMaxErr(int)
    {
        return 0;
    }
    int cmpop;
};


struct CopyOp : public BaseElemWiseOp
{
    CopyOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK+SUPPORT_MULTICHANNELMASK, 1, 1, Scalar::all(0)) {  }
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        src[0].copyTo(dst, mask);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        cvtest::copy(src[0], dst, mask);
    }
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL, 1, ARITHM_MAX_CHANNELS);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};


struct SetOp : public BaseElemWiseOp
{
    SetOp() : BaseElemWiseOp(0, FIX_ALPHA+FIX_BETA+SUPPORT_MASK+SUPPORT_MULTICHANNELMASK, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>&, Mat& dst, const Mat& mask)
    {
        dst.setTo(gamma, mask);
    }
    void refop(const vector<Mat>&, Mat& dst, const Mat& mask)
    {
        cvtest::set(dst, gamma, mask);
    }
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL, 1, ARITHM_MAX_CHANNELS);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};

template<typename _Tp, typename _WTp=_Tp> static void
inRangeS_(const _Tp* src, const _WTp* a, const _WTp* b, uchar* dst, size_t total, int cn)
{
    size_t i;
    int c;
    for( i = 0; i < total; i++ )
    {
        _WTp val = (_WTp)src[i*cn];
        dst[i] = (a[0] <= val && val <= b[0]) ? uchar(255) : 0;
    }
    for( c = 1; c < cn; c++ )
    {
        for( i = 0; i < total; i++ )
        {
            _WTp val = (_WTp)src[i*cn + c];
            dst[i] = a[c] <= val && val <= b[c] ? dst[i] : 0;
        }
    }
}

template<typename _Tp, typename _WTp=_Tp> static void
inRange_(const _Tp* src, const _Tp* a, const _Tp* b,
         uchar* dst, size_t total, int cn)
{
    size_t i;
    int c;
    for( i = 0; i < total; i++ )
    {
        _Tp val = src[i*cn];
        dst[i] = a[i*cn] <= val && val <= b[i*cn] ? 255 : 0;
    }
    for( c = 1; c < cn; c++ )
    {
        for( i = 0; i < total; i++ )
        {
            _Tp val = src[i*cn + c];
            dst[i] = a[i*cn + c] <= val && val <= b[i*cn + c] ? dst[i] : 0;
        }
    }
}

namespace reference {

static void inRange(const Mat& src, const Mat& lb, const Mat& rb, Mat& dst)
{
    CV_Assert( src.type() == lb.type() && src.type() == rb.type() &&
              src.size == lb.size && src.size == rb.size );
    dst.create( src.size, CV_8U );
    const Mat *arrays[]={&src, &lb, &rb, &dst, 0};
    Mat planes[4];

    NAryMatIterator it(arrays, planes);
    size_t total = planes[0].total();
    size_t i, nplanes = it.nplanes;
    int depth = src.depth(), cn = src.channels();

    for( i = 0; i < nplanes; i++, ++it )
    {
        const uchar* sptr = planes[0].ptr();
        const uchar* aptr = planes[1].ptr();
        const uchar* bptr = planes[2].ptr();
        uchar* dptr = planes[3].ptr();

        switch( depth )
        {
        case CV_8U:
            inRange_((const uchar*)sptr, (const uchar*)aptr, (const uchar*)bptr, dptr, total, cn);
            break;
        case CV_8S:
            inRange_((const schar*)sptr, (const schar*)aptr, (const schar*)bptr, dptr, total, cn);
            break;
        case CV_16U:
            inRange_((const ushort*)sptr, (const ushort*)aptr, (const ushort*)bptr, dptr, total, cn);
            break;
        case CV_16S:
            inRange_((const short*)sptr, (const short*)aptr, (const short*)bptr, dptr, total, cn);
            break;
        case CV_32U:
            inRange_((const unsigned*)sptr, (const unsigned*)aptr, (const unsigned*)bptr, dptr, total, cn);
            break;
        case CV_32S:
            inRange_((const int*)sptr, (const int*)aptr, (const int*)bptr, dptr, total, cn);
            break;
        case CV_64U:
            inRange_((const uint64*)sptr, (const uint64*)aptr, (const uint64*)bptr, dptr, total, cn);
            break;
        case CV_64S:
            inRange_((const int64*)sptr, (const int64*)aptr, (const int64*)bptr, dptr, total, cn);
            break;
        case CV_32F:
            inRange_((const float*)sptr, (const float*)aptr, (const float*)bptr, dptr, total, cn);
            break;
        case CV_64F:
            inRange_((const double*)sptr, (const double*)aptr, (const double*)bptr, dptr, total, cn);
            break;
        case CV_16F:
            inRange_<cv::hfloat, float>((const cv::hfloat*)sptr, (const cv::hfloat*)aptr,
                                           (const cv::hfloat*)bptr, dptr, total, cn);
            break;
        case CV_16BF:
            inRange_<cv::bfloat, float>((const cv::bfloat*)sptr, (const cv::bfloat*)aptr,
                                            (const cv::bfloat*)bptr, dptr, total, cn);
            break;
        default:
            CV_Error(cv::Error::StsUnsupportedFormat, "");
        }
    }
}

static void inRangeS(const Mat& src, const Scalar& lb, const Scalar& rb, Mat& dst)
{
    dst.create( src.size, CV_8U );
    const Mat *arrays[]={&src, &dst, 0};
    Mat planes[2];

    NAryMatIterator it(arrays, planes);
    size_t total = planes[0].total();
    size_t i, nplanes = it.nplanes;
    int depth = src.depth(), cn = src.channels();
    union { double d[4]; float f[4]; int i[4]; unsigned u[4]; int64 L[4]; uint64 UL[4]; } lbuf, rbuf;
    int wtype = CV_MAKETYPE((depth <= CV_32S || depth == CV_32U || depth == CV_64S || depth == CV_64U ? CV_64F :
        depth == CV_16F || depth == CV_16BF || depth == CV_32F ? CV_32F : depth), cn);
    scalarToRawData(lb, lbuf.d, wtype, cn);
    scalarToRawData(rb, rbuf.d, wtype, cn);

    for( i = 0; i < nplanes; i++, ++it )
    {
        const uchar* sptr = planes[0].ptr();
        uchar* dptr = planes[1].ptr();

        switch( depth )
        {
        case CV_8U:
            inRangeS_<uchar, double>((const uchar*)sptr, lbuf.d, rbuf.d, dptr, total, cn);
            break;
        case CV_8S:
            inRangeS_<schar, double>((const schar*)sptr, lbuf.d, rbuf.d, dptr, total, cn);
            break;
        case CV_16U:
            inRangeS_<ushort, double>((const ushort*)sptr, lbuf.d, rbuf.d, dptr, total, cn);
            break;
        case CV_16S:
            inRangeS_<short, double>((const short*)sptr, lbuf.d, rbuf.d, dptr, total, cn);
            break;
        case CV_32U:
            inRangeS_<unsigned, double>((const unsigned*)sptr, lbuf.d, rbuf.d, dptr, total, cn);
            break;
        case CV_32S:
            inRangeS_<int, double>((const int*)sptr, lbuf.d, rbuf.d, dptr, total, cn);
            break;
        case CV_64U:
            inRangeS_<uint64, double>((const uint64*)sptr, lbuf.d, rbuf.d, dptr, total, cn);
            break;
        case CV_64S:
            inRangeS_<int64, double>((const int64*)sptr, lbuf.d, rbuf.d, dptr, total, cn);
            break;
        case CV_32F:
            inRangeS_((const float*)sptr, lbuf.f, rbuf.f, dptr, total, cn);
            break;
        case CV_64F:
            inRangeS_((const double*)sptr, lbuf.d, rbuf.d, dptr, total, cn);
            break;
        case CV_16F:
            inRangeS_((const cv::hfloat*)sptr, lbuf.f, rbuf.f, dptr, total, cn);
            break;
        case CV_16BF:
            inRangeS_((const cv::bfloat*)sptr, lbuf.f, rbuf.f, dptr, total, cn);
            break;
        default:
            CV_Error(cv::Error::StsUnsupportedFormat, "");
        }
    }
}

} // namespace
CVTEST_GUARD_SYMBOL(inRange)

struct InRangeSOp : public BaseArithmOp
{
    InRangeSOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::inRange(src[0], gamma, gamma1, dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        reference::inRangeS(src[0], gamma, gamma1, dst);
    }
    double getMaxErr(int)
    {
        return 0;
    }
    void generateScalars(int depth, RNG& rng)
    {
        BaseElemWiseOp::generateScalars(depth, rng);
        Scalar temp = gamma;
        BaseElemWiseOp::generateScalars(depth, rng);
        for( int i = 0; i < 4; i++ )
        {
            gamma1[i] = std::max(gamma[i], temp[i]);
            gamma[i] = std::min(gamma[i], temp[i]);
        }
    }
    Scalar gamma1;
};


struct InRangeOp : public BaseArithmOp
{
    InRangeOp() : BaseArithmOp(3, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        Mat lb, rb;
        cvtest::min(src[1], src[2], lb);
        cvtest::max(src[1], src[2], rb);

        cv::inRange(src[0], lb, rb, dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        Mat lb, rb;
        cvtest::min(src[1], src[2], lb);
        cvtest::max(src[1], src[2], rb);

        reference::inRange(src[0], lb, rb, dst);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};

namespace reference {

template<typename _Tp>
struct SoftType;

template<>
struct SoftType<float>
{
    typedef softfloat type;
};

template<>
struct SoftType<double>
{
    typedef softdouble type;
};


template <typename _Tp>
static void finiteMask_(const _Tp *src, uchar *dst, size_t total, int cn)
{
    for(size_t i = 0; i < total; i++ )
    {
        bool good = true;
        for (int c = 0; c < cn; c++)
        {
            _Tp val = src[i * cn + c];
            typename SoftType<_Tp>::type sval(val);

            good = good && !sval.isNaN() && !sval.isInf();
        }
        dst[i] = good ? 255 : 0;
    }
}

static void finiteMask(const Mat& src, Mat& dst)
{
    dst.create(src.size, CV_8UC1);

    const Mat *arrays[]={&src, &dst, 0};
    Mat planes[2];
    NAryMatIterator it(arrays, planes);
    size_t total = planes[0].total();
    size_t i, nplanes = it.nplanes;
    int depth = src.depth(), cn = src.channels();

    for( i = 0; i < nplanes; i++, ++it )
    {
        const uchar* sptr = planes[0].ptr();
        uchar* dptr = planes[1].ptr();

        switch( depth )
        {
        case CV_32F: finiteMask_<float >((const  float*)sptr, dptr, total, cn); break;
        case CV_64F: finiteMask_<double>((const double*)sptr, dptr, total, cn); break;
        }
    }
}
}


struct FiniteMaskOp : public BaseElemWiseOp
{
    FiniteMaskOp() : BaseElemWiseOp(1, 0, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::finiteMask(src[0], dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        reference::finiteMask(src[0], dst);
    }
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_FLT, 1, 4);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};


struct ConvertScaleOp : public BaseElemWiseOp
{
    ConvertScaleOp() : BaseElemWiseOp(1, FIX_BETA+REAL_GAMMA, 1, 1, Scalar::all(0)), ddepth(0) { }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        src[0].convertTo(dst, ddepth, alpha, gamma[0]);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::convert(src[0], dst, CV_MAKETYPE(ddepth, src[0].channels()), alpha, gamma[0]);
    }
    int getRandomType(RNG& rng)
    {
        int srctype = cvtest::randomType(rng, DEPTH_MASK_ALL_NO_FP8, 1, ARITHM_MAX_CHANNELS);
        ddepth = cvtest::randomType(rng, DEPTH_MASK_ALL_NO_FP8, 1, 1);
        return srctype;
    }
    double getMaxErr(int)
    {
        return ddepth <= CV_32S || ddepth == CV_32U || ddepth == CV_64U || ddepth == CV_64S ? 2 : ddepth == CV_64F ? 1e-12 : ddepth == CV_Bool ? 0 : ddepth == CV_16BF ? 1e-2 : 2e-3;
    }
    void generateScalars(int depth, RNG& rng)
    {
        if( rng.uniform(0, 2) )
            BaseElemWiseOp::generateScalars(depth, rng);
        else
        {
            alpha = 1;
            gamma = Scalar::all(0);
        }
    }
    int ddepth;
};

struct ConvertScaleFp16Op : public BaseElemWiseOp
{
    ConvertScaleFp16Op() : BaseElemWiseOp(1, FIX_BETA+REAL_GAMMA, 1, 1, Scalar::all(0)), nextRange(0) { }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        Mat m;
        if (src[0].depth() == CV_32F)
        {
            src[0].convertTo(m, CV_16F);
            m.convertTo(dst, CV_32F);
        }
        else
        {
            src[0].convertTo(m, CV_32F);
            m.convertTo(dst, CV_16F);
        }
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::copy(src[0], dst);
    }
    int getRandomType(RNG&)
    {
        // 0: FP32 -> FP16 -> FP32
        // 1: FP16 -> FP32 -> FP16
        int srctype = (nextRange & 1) == 0 ? CV_32F : CV_16F;
        return srctype;
    }
    void getValueRange(int, double& minval, double& maxval)
    {
        // 0: FP32 -> FP16 -> FP32
        // 1: FP16 -> FP32 -> FP16
        if( (nextRange & 1) == 0 )
        {
            // largest integer number that fp16 can express exactly
            maxval = 2048.f;
            minval = -maxval;
        }
        else
        {
            // 0: positive number range
            // 1: negative number range
            if( (nextRange & 2) == 0 )
            {
                minval = 0;      // 0x0000 +0
                maxval = 31744;  // 0x7C00 +Inf
            }
            else
            {
                minval = -32768; // 0x8000 -0
                maxval = -1024;  // 0xFC00 -Inf
            }
        }
    }
    double getMaxErr(int)
    {
        return 0.5f;
    }
    void generateScalars(int, RNG& rng)
    {
        nextRange = rng.next();
    }
    int nextRange;
};

struct ConvertScaleAbsOp : public BaseElemWiseOp
{
    ConvertScaleAbsOp() : BaseElemWiseOp(1, FIX_BETA+REAL_GAMMA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::convertScaleAbs(src[0], dst, alpha, gamma[0]);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::add(src[0], alpha, Mat(), 0, Scalar::all(gamma[0]), dst, CV_8UC(src[0].channels()), true);
    }
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, DEPTH_MASK_ALL_NO_FP8, 1,
            ninputs > 1 ? ARITHM_MAX_CHANNELS : 4);
    }
    double getMaxErr(int)
    {
        return 1;
    }
    void generateScalars(int depth, RNG& rng)
    {
        if( rng.uniform(0, 2) )
            BaseElemWiseOp::generateScalars(depth, rng);
        else
        {
            alpha = 1;
            gamma = Scalar::all(0);
        }
    }
};

namespace reference {

// does not support inplace operation
static void flip(const Mat& src, Mat& dst, int flipcode)
{
    CV_Assert(src.dims <= 2);
    dst.create(src.size, src.type());
    int i, j, k, esz = (int)src.elemSize(), width = src.cols*esz;

    for( i = 0; i < dst.rows; i++ )
    {
        const uchar* sptr = src.ptr(flipcode == 1 ? i : dst.rows - i - 1);
        uchar* dptr = dst.ptr(i);
        if( flipcode == 0 )
            memcpy(dptr, sptr, width);
        else
        {
            for( j = 0; j < width; j += esz )
                for( k = 0; k < esz; k++ )
                    dptr[j + k] = sptr[width - j - esz + k];
        }
    }
}

static void flip_inplace(Mat& dst, int flipcode)
{
    Mat m;
    m.create(dst.size(), dst.type());
    reference::flip(dst, m, flipcode);
    memcpy(dst.ptr<uchar>(), m.ptr<uchar>(), dst.total() * dst.elemSize());
}

static void rotate(const Mat& src, Mat& dst, int rotateMode)
{
    Mat tmp;
    switch (rotateMode)
    {
    case ROTATE_90_CLOCKWISE:
        cvtest::transpose(src, tmp);
        reference::flip(tmp, dst, 1);
        break;
    case ROTATE_180:
        reference::flip(src, dst, -1);
        break;
    case ROTATE_90_COUNTERCLOCKWISE:
        cvtest::transpose(src, tmp);
        reference::flip(tmp, dst, 0);
        break;
    default:
        break;
    }
}

static void setIdentity(Mat& dst, const Scalar& s)
{
    CV_Assert( dst.dims == 2 && dst.channels() <= 4 );
    double buf[4];
    scalarToRawData(s, buf, dst.type(), 0);
    int i, k, esz = (int)dst.elemSize(), width = dst.cols*esz;

    for( i = 0; i < dst.rows; i++ )
    {
        uchar* dptr = dst.ptr(i);
        memset( dptr, 0, width );
        if( i < dst.cols )
            for( k = 0; k < esz; k++ )
                dptr[i*esz + k] = ((uchar*)buf)[k];
    }
}

} // namespace

struct FlipOp : public BaseElemWiseOp
{
    FlipOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) { flipcode = 0; }
    void getRandomSize(RNG& rng, vector<int>& size)
    {
        cvtest::randomSize(rng, 2, 2, ARITHM_MAX_SIZE_LOG, size);
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::flip(src[0], dst, flipcode);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        reference::flip(src[0], dst, flipcode);
    }
    void generateScalars(int, RNG& rng)
    {
        flipcode = rng.uniform(0, 3) - 1;
    }
    double getMaxErr(int)
    {
        return 0;
    }
    int flipcode;
};

struct FlipInplaceOp : public BaseElemWiseOp
{
    FlipInplaceOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) { flipcode = 0; }
    void getRandomSize(RNG& rng, vector<int>& size)
    {
        cvtest::randomSize(rng, 2, 2, ARITHM_MAX_SIZE_LOG, size);
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        dst.create(src[0].size(), src[0].type());
        memcpy(dst.ptr<uchar>(), src[0].ptr<uchar>(), src[0].total() * src[0].elemSize());
        cv::flip(dst, dst, flipcode);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        dst.create(src[0].size(), src[0].type());
        memcpy(dst.ptr<uchar>(), src[0].ptr<uchar>(), src[0].total() * src[0].elemSize());
        reference::flip_inplace(dst, flipcode);
    }
    void generateScalars(int, RNG& rng)
    {
        flipcode = rng.uniform(0, 3) - 1;
    }
    double getMaxErr(int)
    {
        return 0;
    }
    int flipcode;
};

struct RotateOp : public BaseElemWiseOp
{
    RotateOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) { rotatecode = 0; }
    void getRandomSize(RNG& rng, vector<int>& size)
    {
        cvtest::randomSize(rng, 2, 2, ARITHM_MAX_SIZE_LOG, size);
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::rotate(src[0], dst, rotatecode);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        reference::rotate(src[0], dst, rotatecode);
    }
    void generateScalars(int, RNG& rng)
    {
        rotatecode = rng.uniform(0, 3);
    }
    double getMaxErr(int)
    {
        return 0;
    }
    int rotatecode;
};

struct TransposeOp : public BaseElemWiseOp
{
    TransposeOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    void getRandomSize(RNG& rng, vector<int>& size)
    {
        cvtest::randomSize(rng, 2, 2, ARITHM_MAX_SIZE_LOG, size);
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::transpose(src[0], dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::transpose(src[0], dst);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};

struct SetIdentityOp : public BaseElemWiseOp
{
    SetIdentityOp() : BaseElemWiseOp(0, FIX_ALPHA+FIX_BETA, 1, 1, Scalar::all(0)) {}
    void getRandomSize(RNG& rng, vector<int>& size)
    {
        cvtest::randomSize(rng, 2, 2, ARITHM_MAX_SIZE_LOG, size);
    }
    void op(const vector<Mat>&, Mat& dst, const Mat&)
    {
        cv::setIdentity(dst, gamma);
    }
    void refop(const vector<Mat>&, Mat& dst, const Mat&)
    {
        reference::setIdentity(dst, gamma);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};

struct SetZeroOp : public BaseElemWiseOp
{
    SetZeroOp() : BaseElemWiseOp(0, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    void op(const vector<Mat>&, Mat& dst, const Mat&)
    {
        dst = Scalar::all(0);
    }
    void refop(const vector<Mat>&, Mat& dst, const Mat&)
    {
        cvtest::set(dst, Scalar::all(0));
    }
    double getMaxErr(int)
    {
        return 0;
    }
};

namespace reference {
static void exp(const Mat& src, Mat& dst)
{
    dst.create( src.size, src.type() );
    const Mat *arrays[]={&src, &dst, 0};
    Mat planes[2];

    NAryMatIterator it(arrays, planes);
    size_t j, total = planes[0].total()*src.channels();
    size_t i, nplanes = it.nplanes;
    int depth = src.depth();

    for( i = 0; i < nplanes; i++, ++it )
    {
        const uchar* sptr = planes[0].ptr();
        uchar* dptr = planes[1].ptr();

        if( depth == CV_32F )
        {
            for( j = 0; j < total; j++ )
                ((float*)dptr)[j] = std::exp(((const float*)sptr)[j]);
        }
        else if( depth == CV_64F )
        {
            for( j = 0; j < total; j++ )
                ((double*)dptr)[j] = std::exp(((const double*)sptr)[j]);
        }
    }
}

static void log(const Mat& src, Mat& dst)
{
    dst.create( src.size, src.type() );
    const Mat *arrays[]={&src, &dst, 0};
    Mat planes[2];

    NAryMatIterator it(arrays, planes);
    size_t j, total = planes[0].total()*src.channels();
    size_t i, nplanes = it.nplanes;
    int depth = src.depth();

    for( i = 0; i < nplanes; i++, ++it )
    {
        const uchar* sptr = planes[0].ptr();
        uchar* dptr = planes[1].ptr();

        if( depth == CV_32F )
        {
            for( j = 0; j < total; j++ )
                ((float*)dptr)[j] = (float)std::log(fabs(((const float*)sptr)[j]));
        }
        else if( depth == CV_64F )
        {
            for( j = 0; j < total; j++ )
                ((double*)dptr)[j] = std::log(fabs(((const double*)sptr)[j]));
        }
    }
}

} // namespace

struct ExpOp : public BaseArithmOp
{
    ExpOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_FLT, 1, ARITHM_MAX_CHANNELS);
    }
    void getValueRange(int depth, double& minval, double& maxval)
    {
        maxval = depth == CV_32F ? 80 : 700;
        minval = -maxval;
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cv::exp(src[0], dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        reference::exp(src[0], dst);
    }
    double getMaxErr(int depth)
    {
        return depth == CV_32F ? 1e-5 : 1e-12;
    }
};


struct LogOp : public BaseArithmOp
{
    LogOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_FLT, 1, ARITHM_MAX_CHANNELS);
    }
    void getValueRange(int depth, double& minval, double& maxval)
    {
        maxval = depth == CV_32F ? 50 : 100;
        minval = -maxval;
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        Mat temp;
        reference::exp(src[0], temp);
        cv::log(temp, dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        Mat temp;
        reference::exp(src[0], temp);
        reference::log(temp, dst);
    }
    double getMaxErr(int depth)
    {
        return depth == CV_32F ? 1e-5 : 1e-12;
    }
};


namespace reference {
static void cartToPolar(const Mat& mx, const Mat& my, Mat& mmag, Mat& mangle, bool angleInDegrees)
{
    CV_Assert( (mx.type() == CV_32F || mx.type() == CV_64F) &&
              mx.type() == my.type() && mx.size == my.size );
    mmag.create( mx.size, mx.type() );
    mangle.create( mx.size, mx.type() );
    const Mat *arrays[]={&mx, &my, &mmag, &mangle, 0};
    Mat planes[4];

    NAryMatIterator it(arrays, planes);
    size_t j, total = planes[0].total();
    size_t i, nplanes = it.nplanes;
    int depth = mx.depth();
    double scale = angleInDegrees ? 180/CV_PI : 1;

    for( i = 0; i < nplanes; i++, ++it )
    {
        if( depth == CV_32F )
        {
            const float* xptr = planes[0].ptr<float>();
            const float* yptr = planes[1].ptr<float>();
            float* mptr = planes[2].ptr<float>();
            float* aptr = planes[3].ptr<float>();

            for( j = 0; j < total; j++ )
            {
                mptr[j] = std::sqrt(xptr[j]*xptr[j] + yptr[j]*yptr[j]);
                double a = atan2((double)yptr[j], (double)xptr[j]);
                if( a < 0 ) a += CV_PI*2;
                aptr[j] = (float)(a*scale);
            }
        }
        else
        {
            const double* xptr = planes[0].ptr<double>();
            const double* yptr = planes[1].ptr<double>();
            double* mptr = planes[2].ptr<double>();
            double* aptr = planes[3].ptr<double>();

            for( j = 0; j < total; j++ )
            {
                mptr[j] = std::sqrt(xptr[j]*xptr[j] + yptr[j]*yptr[j]);
                double a = atan2(yptr[j], xptr[j]);
                if( a < 0 ) a += CV_PI*2;
                aptr[j] = a*scale;
            }
        }
    }
}

} // namespace

struct CartToPolarToCartOp : public BaseArithmOp
{
    CartToPolarToCartOp() : BaseArithmOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0))
    {
        context = 3;
        angleInDegrees = true;
    }
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_FLT, 1, 1);
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        Mat mag, angle, x, y;

        cv::cartToPolar(src[0], src[1], mag, angle, angleInDegrees);
        cv::polarToCart(mag, angle, x, y, angleInDegrees);

        Mat msrc[] = {mag, angle, x, y};
        int pairs[] = {0, 0, 1, 1, 2, 2, 3, 3};
        dst.create(src[0].size, CV_MAKETYPE(src[0].depth(), 4));
        cv::mixChannels(msrc, 4, &dst, 1, pairs, 4);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        Mat mag, angle;
        reference::cartToPolar(src[0], src[1], mag, angle, angleInDegrees);
        Mat msrc[] = {mag, angle, src[0], src[1]};
        int pairs[] = {0, 0, 1, 1, 2, 2, 3, 3};
        dst.create(src[0].size, CV_MAKETYPE(src[0].depth(), 4));
        cv::mixChannels(msrc, 4, &dst, 1, pairs, 4);
    }
    void generateScalars(int, RNG& rng)
    {
        angleInDegrees = rng.uniform(0, 2) != 0;
    }
    double getMaxErr(int)
    {
        return 1e-3;
    }
    bool angleInDegrees;
};


struct MeanOp : public BaseArithmOp
{
    MeanOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK+SCALAR_OUTPUT, 1, 1, Scalar::all(0))
    {
        context = 3;
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        dst.create(1, 1, CV_64FC4);
        dst.at<Scalar>(0,0) = cv::mean(src[0], mask);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        dst.create(1, 1, CV_64FC4);
        dst.at<Scalar>(0,0) = cvtest::mean(src[0], mask);
    }
    double getMaxErr(int)
    {
        return 1e-5;
    }
};


struct SumOp : public BaseArithmOp
{
    SumOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SCALAR_OUTPUT, 1, 1, Scalar::all(0))
    {
        context = 3;
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        dst.create(1, 1, CV_64FC4);
        dst.at<Scalar>(0,0) = cv::sum(src[0]);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        dst.create(1, 1, CV_64FC4);
        dst.at<Scalar>(0,0) = cvtest::mean(src[0])*(double)src[0].total();
    }
    double getMaxErr(int depth)
    {
        return depth == CV_16F || depth == CV_16BF ? 1e-3 : 1e-5;
    }
};


struct CountNonZeroOp : public BaseArithmOp
{
    CountNonZeroOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SCALAR_OUTPUT+SUPPORT_MASK, 1, 1, Scalar::all(0))
    {}
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, baseArithmTypeMask, 1, 1);
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        Mat temp;
        src[0].copyTo(temp);
        if( !mask.empty() )
            temp.setTo(Scalar::all(0), mask);
        dst.create(1, 1, CV_32S);
        dst.at<int>(0,0) = cv::countNonZero(temp);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        Mat temp;
        cvtest::compare(src[0], 0, temp, CMP_NE);
        if( !mask.empty() )
            cvtest::set(temp, Scalar::all(0), mask);
        dst.create(1, 1, CV_32S);
        dst.at<int>(0,0) = saturate_cast<int>(cvtest::mean(temp)[0]/255*temp.total());
    }
    double getMaxErr(int)
    {
        return 0;
    }
};


struct MeanStdDevOp : public BaseArithmOp
{
    Scalar sqmeanRef;
    int cn;

    MeanStdDevOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK+SCALAR_OUTPUT, 1, 1, Scalar::all(0))
    {
        cn = 0;
        context = 7;
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        dst.create(1, 2, CV_64FC4);
        cv::meanStdDev(src[0], dst.at<Scalar>(0,0), dst.at<Scalar>(0,1), mask);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        Mat temp;
        cvtest::convert(src[0], temp, CV_64F);
        cvtest::multiply(temp, temp, temp);
        Scalar mean = cvtest::mean(src[0], mask);
        Scalar sqmean = cvtest::mean(temp, mask);

        sqmeanRef = sqmean;
        cn = temp.channels();

        for( int c = 0; c < 4; c++ )
            sqmean[c] = std::sqrt(std::max(sqmean[c] - mean[c]*mean[c], 0.));

        dst.create(1, 2, CV_64FC4);
        dst.at<Scalar>(0,0) = mean;
        dst.at<Scalar>(0,1) = sqmean;
    }
    double getMaxErr(int)
    {
        CV_Assert(cn > 0);
        double err = sqmeanRef[0];
        for(int i = 1; i < cn; ++i)
            err = std::max(err, sqmeanRef[i]);
        return 3e-7 * err;
    }
};


struct NormOp : public BaseArithmOp
{
    NormOp() : BaseArithmOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK+SCALAR_OUTPUT, 1, 1, Scalar::all(0))
    {
        context = 1;
        normType = 0;
    }
    int getRandomType(RNG& rng)
    {
        int type = cvtest::randomType(rng, baseArithmTypeMask, 1, 4);
        for(;;)
        {
            normType = rng.uniform(1, 8);
            if( normType == NORM_INF || normType == NORM_L1 ||
                normType == NORM_L2 || normType == NORM_L2SQR ||
                normType == NORM_HAMMING || normType == NORM_HAMMING2 )
                break;
        }
        if( normType == NORM_HAMMING || normType == NORM_HAMMING2 )
        {
            type = CV_8U;
        }
        return type;
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        dst.create(1, 2, CV_64FC1);
        dst.at<double>(0,0) = cv::norm(src[0], normType, mask);
        dst.at<double>(0,1) = cv::norm(src[0], src[1], normType, mask);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        dst.create(1, 2, CV_64FC1);
        dst.at<double>(0,0) = cvtest::norm(src[0], normType, mask);
        dst.at<double>(0,1) = cvtest::norm(src[0], src[1], normType, mask);
    }
    void generateScalars(int, RNG& /*rng*/)
    {
    }
    double getMaxErr(int depth)
    {
        return normType == NORM_INF && depth <= CV_32S ? 0 :
            depth == CV_16F || depth == CV_16BF ? 1e-5 : 1e-6;
    }
    int normType;
};


struct MinMaxLocOp : public BaseArithmOp
{
    MinMaxLocOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK+SCALAR_OUTPUT, 1, 1, Scalar::all(0))
    {
        context = ARITHM_MAX_NDIMS*2 + 2;
    }
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, baseArithmTypeMask, 1, 1);
    }
    void saveOutput(const vector<int>& minidx, const vector<int>& maxidx,
                    double minval, double maxval, Mat& dst)
    {
        int i, ndims = (int)minidx.size();
        dst.create(1, ndims*2 + 2, CV_64FC1);

        for( i = 0; i < ndims; i++ )
        {
            dst.at<double>(0,i) = minidx[i];
            dst.at<double>(0,i+ndims) = maxidx[i];
        }
        dst.at<double>(0,ndims*2) = minval;
        dst.at<double>(0,ndims*2+1) = maxval;
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        int ndims = src[0].dims;
        vector<int> minidx(ndims), maxidx(ndims);
        double minval=0, maxval=0;
        cv::minMaxIdx(src[0], &minval, &maxval, &minidx[0], &maxidx[0], mask);
        saveOutput(minidx, maxidx, minval, maxval, dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat& mask)
    {
        int ndims=src[0].dims;
        vector<int> minidx(ndims), maxidx(ndims);
        double minval=0, maxval=0;
        cvtest::minMaxLoc(src[0], &minval, &maxval, &minidx, &maxidx, mask);
        saveOutput(minidx, maxidx, minval, maxval, dst);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};

struct reduceArgMinMaxOp : public BaseArithmOp
{
    reduceArgMinMaxOp() : BaseArithmOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)),
                          isLast(false), isMax(false), axis(0)
    {
        context = ARITHM_MAX_NDIMS*2 + 2;
    }
    int getRandomType(RNG& rng) override
    {
        return cvtest::randomType(rng, baseArithmTypeMask, 1, 1);
    }
    void getRandomSize(RNG& rng, vector<int>& size) override
    {
        cvtest::randomSize(rng, 2, ARITHM_MAX_NDIMS, 6, size);
    }
    void generateScalars(int depth, RNG& rng) override
    {
        BaseElemWiseOp::generateScalars(depth, rng);
        isLast = (randInt(rng) % 2 == 0);
        isMax = (randInt(rng) % 2 == 0);
        axis = randInt(rng);
    }
    int getAxis(const Mat& src) const
    {
        int dims = src.dims;
        return static_cast<int>(axis % (2 * dims)) - dims; // [-dims; dims - 1]
    }
    void op(const vector<Mat>& src, Mat& dst, const Mat&) override
    {
        const Mat& inp = src[0];
        const int axis_ = getAxis(inp);
        if (isMax)
        {
            cv::reduceArgMax(inp, dst, axis_, isLast);
        }
        else
        {
            cv::reduceArgMin(inp, dst, axis_, isLast);
        }
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&) override
    {
        const Mat& inp = src[0];
        const int axis_ = getAxis(inp);

        if (!isLast && !isMax)
        {
            cvtest::MinMaxReducer<std::less>::reduce(inp, dst, axis_);
        }
        else if (!isLast && isMax)
        {
            cvtest::MinMaxReducer<std::greater>::reduce(inp, dst, axis_);
        }
        else if (isLast && !isMax)
        {
            cvtest::MinMaxReducer<std::less_equal>::reduce(inp, dst, axis_);
        }
        else
        {
            cvtest::MinMaxReducer<std::greater_equal>::reduce(inp, dst, axis_);
        }
    }

    bool isLast;
    bool isMax;
    uint32_t axis;
};


typedef Ptr<BaseElemWiseOp> ElemWiseOpPtr;
class ElemWiseTest : public ::testing::TestWithParam<ElemWiseOpPtr> {};

TEST_P(ElemWiseTest, accuracy)
{
    ElemWiseOpPtr op = GetParam();

    int testIdx = 0;
    RNG rng((uint64)ARITHM_RNG_SEED);
    for( testIdx = 0; testIdx < ARITHM_NTESTS; testIdx++ )
    {
        vector<int> size;
        op->getRandomSize(rng, size);
        int type = op->getRandomType(rng);
        int depth = CV_MAT_DEPTH(type);
        bool haveMask = ((op->flags & BaseElemWiseOp::SUPPORT_MASK) != 0
                || (op->flags & BaseElemWiseOp::SUPPORT_MULTICHANNELMASK) != 0) && rng.uniform(0, 4) == 0;

        double minval=0, maxval=0;
        op->getValueRange(depth, minval, maxval);
        int i, ninputs = op->ninputs;
        vector<Mat> src(ninputs);
        for( i = 0; i < ninputs; i++ )
            src[i] = cvtest::randomMat(rng, size, type, minval, maxval, true);
        Mat dst0, dst, mask;
        if( haveMask ) {
            bool multiChannelMask = (op->flags & BaseElemWiseOp::SUPPORT_MULTICHANNELMASK) != 0
                    && rng.uniform(0, 2) == 0;
            int masktype = CV_8UC(multiChannelMask ? CV_MAT_CN(type) : 1);
            mask = cvtest::randomMat(rng, size, masktype, 0, 2, true);
        }

        if( (haveMask || ninputs == 0) && !(op->flags & BaseElemWiseOp::SCALAR_OUTPUT))
        {
            dst0 = cvtest::randomMat(rng, size, type, minval, maxval, false);
            dst = cvtest::randomMat(rng, size, type, minval, maxval, true);
            cvtest::copy(dst, dst0);
        }
        op->generateScalars(depth, rng);

        /*printf("testIdx=%d, depth=%d, channels=%d, have_mask=%d\n", testIdx, depth, src[0].channels(), (int)haveMask);
        if (testIdx == 22)
            printf(">>>\n");*/

        op->refop(src, dst0, mask);
        op->op(src, dst, mask);

        double maxErr = op->getMaxErr(depth);

        ASSERT_PRED_FORMAT2(cvtest::MatComparator(maxErr, op->context), dst0, dst) << "\nsrc[0] ~ " <<
            cvtest::MatInfo(!src.empty() ? src[0] : Mat()) << "\ntestCase #" << testIdx << "\n";
    }
}


INSTANTIATE_TEST_CASE_P(Core_Copy, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new CopyOp)));
INSTANTIATE_TEST_CASE_P(Core_Set, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new SetOp)));
INSTANTIATE_TEST_CASE_P(Core_SetZero, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new SetZeroOp)));
INSTANTIATE_TEST_CASE_P(Core_ConvertScale, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new ConvertScaleOp)));
INSTANTIATE_TEST_CASE_P(Core_ConvertScaleFp16, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new ConvertScaleFp16Op)));
INSTANTIATE_TEST_CASE_P(Core_ConvertScaleAbs, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new ConvertScaleAbsOp)));

INSTANTIATE_TEST_CASE_P(Core_Add, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new AddOp)));
INSTANTIATE_TEST_CASE_P(Core_Sub, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new SubOp)));
INSTANTIATE_TEST_CASE_P(Core_AddS, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new AddSOp)));
INSTANTIATE_TEST_CASE_P(Core_SubRS, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new SubRSOp)));
INSTANTIATE_TEST_CASE_P(Core_ScaleAdd, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new ScaleAddOp)));
INSTANTIATE_TEST_CASE_P(Core_AddWeighted, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new AddWeightedOp)));
INSTANTIATE_TEST_CASE_P(Core_AbsDiff, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new AbsDiffOp)));


INSTANTIATE_TEST_CASE_P(Core_AbsDiffS, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new AbsDiffSOp)));

INSTANTIATE_TEST_CASE_P(Core_And, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new LogicOp('&'))));
INSTANTIATE_TEST_CASE_P(Core_AndS, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new LogicSOp('&'))));
INSTANTIATE_TEST_CASE_P(Core_Or, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new LogicOp('|'))));
INSTANTIATE_TEST_CASE_P(Core_OrS, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new LogicSOp('|'))));
INSTANTIATE_TEST_CASE_P(Core_Xor, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new LogicOp('^'))));
INSTANTIATE_TEST_CASE_P(Core_XorS, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new LogicSOp('^'))));
INSTANTIATE_TEST_CASE_P(Core_Not, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new LogicSOp('~'))));

INSTANTIATE_TEST_CASE_P(Core_Max, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new MaxOp)));
INSTANTIATE_TEST_CASE_P(Core_MaxS, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new MaxSOp)));
INSTANTIATE_TEST_CASE_P(Core_Min, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new MinOp)));
INSTANTIATE_TEST_CASE_P(Core_MinS, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new MinSOp)));

INSTANTIATE_TEST_CASE_P(Core_Mul, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new MulOp)));
INSTANTIATE_TEST_CASE_P(Core_Div, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new DivOp)));
INSTANTIATE_TEST_CASE_P(Core_Recip, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new RecipOp)));

INSTANTIATE_TEST_CASE_P(Core_Cmp, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new CmpOp)));
INSTANTIATE_TEST_CASE_P(Core_CmpS, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new CmpSOp)));

INSTANTIATE_TEST_CASE_P(Core_InRangeS, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new InRangeSOp)));
INSTANTIATE_TEST_CASE_P(Core_InRange, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new InRangeOp)));

INSTANTIATE_TEST_CASE_P(Core_FiniteMask, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new FiniteMaskOp)));

INSTANTIATE_TEST_CASE_P(Core_Flip, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new FlipOp)));
INSTANTIATE_TEST_CASE_P(Core_FlipInplace, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new FlipInplaceOp)));
INSTANTIATE_TEST_CASE_P(Core_Rotate, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new RotateOp)));
INSTANTIATE_TEST_CASE_P(Core_Transpose, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new TransposeOp)));
INSTANTIATE_TEST_CASE_P(Core_SetIdentity, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new SetIdentityOp)));

INSTANTIATE_TEST_CASE_P(Core_Exp, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new ExpOp)));
INSTANTIATE_TEST_CASE_P(Core_Log, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new LogOp)));

INSTANTIATE_TEST_CASE_P(Core_CountNonZero, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new CountNonZeroOp)));
INSTANTIATE_TEST_CASE_P(Core_Mean, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new MeanOp)));
INSTANTIATE_TEST_CASE_P(Core_MeanStdDev, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new MeanStdDevOp)));
INSTANTIATE_TEST_CASE_P(Core_Sum, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new SumOp)));
INSTANTIATE_TEST_CASE_P(Core_Norm, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new NormOp)));
INSTANTIATE_TEST_CASE_P(Core_MinMaxLoc, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new MinMaxLocOp)));
INSTANTIATE_TEST_CASE_P(Core_reduceArgMinMax, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new reduceArgMinMaxOp)));
INSTANTIATE_TEST_CASE_P(Core_CartToPolarToCart, ElemWiseTest, ::testing::Values(ElemWiseOpPtr(new CartToPolarToCartOp)));

// reduceArgMax / reduceArgMin on CV_Bool and the fp8 depths, which ElemWiseTest does not generate.
// Values: 1, -2, 3, 3, -2, 0, -1 (CV_Bool stores every non-zero value as 1).
typedef testing::TestWithParam<int> ReduceArgNewTypes;

TEST_P(ReduceArgNewTypes, accuracy)
{
    const int depth = GetParam();
    float v[] = { 1.f, -2.f, 3.f, 3.f, -2.f, 0.f, -1.f };
    Mat src;
    Mat(1, 7, CV_32F, v).convertTo(src, depth);

    // expected indices: first max, last max, first min, last min
    const int bool_idx[] = { 0, 6, 5, 5 };
    const int fp8_idx[]  = { 2, 3, 1, 4 };
    const int* expected = depth == CV_Bool ? bool_idx : fp8_idx;

    Mat idx;
    cv::reduceArgMax(src, idx, 1);
    EXPECT_EQ(expected[0], idx.at<int>(0));
    cv::reduceArgMax(src, idx, 1, true);
    EXPECT_EQ(expected[1], idx.at<int>(0));
    cv::reduceArgMin(src, idx, 1);
    EXPECT_EQ(expected[2], idx.at<int>(0));
    cv::reduceArgMin(src, idx, 1, true);
    EXPECT_EQ(expected[3], idx.at<int>(0));
}

INSTANTIATE_TEST_CASE_P(Core, ReduceArgNewTypes, testing::Values(CV_Bool, CV_8F_E4M3FN, CV_8F_E4M3FNUZ));

// bitwise_not and operator~ on CV_Bool are a logical NOT: 0 -> 1, non-zero -> 0 (not 255/254)
TEST(Core_Bitwise, not_bool)
{
    Mat src(1, 67, CV_Bool);   // wide enough for the SIMD loop, odd for the scalar tail
    for (int i = 0; i < src.cols; i++)
        src.at<uchar>(i) = (uchar)(i % 3 == 0);
    src.at<uchar>(3) = 255;    // a non-0/1 byte is still true, in the SIMD part...
    src.at<uchar>(66) = 255;   // ...and in the scalar tail

    Mat dst1, dst2 = ~src, dst3;
    cv::bitwise_not(src, dst1);
    UMat usrc = src.getUMat(ACCESS_READ), udst;
    cv::bitwise_not(usrc, udst);
    udst.copyTo(dst3);

    ASSERT_EQ(CV_Bool, dst1.type());
    ASSERT_EQ(CV_Bool, dst2.type());
    ASSERT_EQ(CV_Bool, dst3.type());
    for (int i = 0; i < src.cols; i++)
    {
        EXPECT_EQ(i % 3 != 0, dst1.at<uchar>(i)) << i;
        EXPECT_EQ(i % 3 != 0, dst2.at<uchar>(i)) << i;
        EXPECT_EQ(i % 3 != 0, dst3.at<uchar>(i)) << i;
    }
}

// Mixed Type Arithmetic Operations

typedef std::tuple<ElemWiseOpPtr, std::tuple<cvtest::MatDepth, cvtest::MatDepth>, int> SomeType;
class ArithmMixedTest : public ::testing::TestWithParam<SomeType> {};

TEST_P(ArithmMixedTest, accuracy)
{
    auto p = GetParam();
    ElemWiseOpPtr op = std::get<0>(p);
    int srcDepth = std::get<0>(std::get<1>(p));
    int dstDepth = std::get<1>(std::get<1>(p));
    int channels = std::get<2>(p);

    int srcType = CV_MAKETYPE(srcDepth, channels);
    int dstType = CV_MAKETYPE(dstDepth, channels);
    op->flags |= BaseElemWiseOp::MIXED_TYPE;
    int testIdx = 0;
    RNG rng((uint64)ARITHM_RNG_SEED);
    for( testIdx = 0; testIdx < ARITHM_NTESTS; testIdx++ )
    {
        vector<int> size;
        op->getRandomSize(rng, size);
        bool haveMask = ((op->flags & BaseElemWiseOp::SUPPORT_MASK) != 0) && rng.uniform(0, 4) == 0;

        double minval=0, maxval=0;
        op->getValueRange(srcDepth, minval, maxval);
        int ninputs = op->ninputs;
        vector<Mat> src(ninputs);
        for(int i = 0; i < ninputs; i++ )
            src[i] = cvtest::randomMat(rng, size, srcType, minval, maxval, true);
        Mat dst0, dst, mask;
        if( haveMask )
        {
            mask = cvtest::randomMat(rng, size, CV_8UC1, 0, 2, true);
        }

        dst = cvtest::randomMat(rng, size, dstType, minval, maxval, true);
        cvtest::copy(dst, dst0);   // creates a continuous dst0 holding dst's initial content

        op->generateScalars(dstDepth, rng);

        op->refop(src, dst0, mask);
        op->op(src, dst, mask);

        double maxErr = op->getMaxErr(dstDepth);
        ASSERT_PRED_FORMAT2(cvtest::MatComparator(maxErr, op->context), dst0, dst) << "\nsrc[0] ~ " <<
            cvtest::MatInfo(!src.empty() ? src[0] : Mat()) << "\ntestCase #" << testIdx << "\n";
    }
}


INSTANTIATE_TEST_CASE_P(Core_AddMixed, ArithmMixedTest,
                        ::testing::Combine(::testing::Values(ElemWiseOpPtr(new AddOp)),
                                           ::testing::Values(std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_16U},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_16S},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_32F},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_32F}),
                                           ::testing::Values(1, 3, 4)));
INSTANTIATE_TEST_CASE_P(Core_AddScalarMixed, ArithmMixedTest,
                        ::testing::Combine(::testing::Values(ElemWiseOpPtr(new AddSOp)),
                                           ::testing::Values(std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_16U},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_16S},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_32F},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_32F}),
                                           ::testing::Values(1, 3, 4)));
INSTANTIATE_TEST_CASE_P(Core_AddWeightedMixed, ArithmMixedTest,
                        ::testing::Combine(::testing::Values(ElemWiseOpPtr(new AddWeightedOp)),
                                           ::testing::Values(std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_16U},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_16S},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_32F},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_32F}),
                                           ::testing::Values(1, 3, 4)));
INSTANTIATE_TEST_CASE_P(Core_SubMixed, ArithmMixedTest,
                        ::testing::Combine(::testing::Values(ElemWiseOpPtr(new SubOp)),
                                           ::testing::Values(std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_16U},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_16S},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_32F},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_32F}),
                                           ::testing::Values(1, 3, 4)));
INSTANTIATE_TEST_CASE_P(Core_SubScalarMinusArgMixed, ArithmMixedTest,
                        ::testing::Combine(::testing::Values(ElemWiseOpPtr(new SubRSOp)),
                                           ::testing::Values(std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_16U},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_16S},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_32F},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_32F}),
                                           ::testing::Values(1, 3, 4)));
INSTANTIATE_TEST_CASE_P(Core_MulMixed, ArithmMixedTest,
                        ::testing::Combine(::testing::Values(ElemWiseOpPtr(new MulOp)),
                                           ::testing::Values(std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_16U},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_16S},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_32F},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_32F}),
                                           ::testing::Values(1, 3, 4)));
INSTANTIATE_TEST_CASE_P(Core_MulScalarMixed, ArithmMixedTest,
                        ::testing::Combine(::testing::Values(ElemWiseOpPtr(new MulSOp)),
                                           ::testing::Values(std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_16U},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_16S},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_32F},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_32F}),
                                           ::testing::Values(1, 3, 4)));
INSTANTIATE_TEST_CASE_P(Core_DivMixed, ArithmMixedTest,
                        ::testing::Combine(::testing::Values(ElemWiseOpPtr(new DivOp)),
                                           ::testing::Values(std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_16U},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_16S},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_32F},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_32F}),
                                           ::testing::Values(1, 3, 4)));
INSTANTIATE_TEST_CASE_P(Core_RecipMixed, ArithmMixedTest,
                        ::testing::Combine(::testing::Values(ElemWiseOpPtr(new RecipOp)),
                                           ::testing::Values(std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8U, CV_16U},
                                                             std::tuple<cvtest::MatDepth, cvtest::MatDepth>{CV_8S, CV_32F}),
                                           ::testing::Values(1, 3, 4)));

TEST(Core_ArithmMask, uninitialized)
{
    RNG& rng = theRNG();
    const int MAX_DIM=3;
    int sizes[MAX_DIM];
    for( int iter = 0; iter < 100; iter++ )
    {
        int dims = rng.uniform(1, MAX_DIM+1);
        int depth = rng.uniform(CV_8U, CV_64F+1);
        int cn = rng.uniform(1, 6);
        int type = CV_MAKETYPE(depth, cn);
        int op = rng.uniform(0, depth < CV_32F ? 5 : 2); // don't run binary operations between floating-point values
        int depth1 = op <= 1 ? CV_64F : depth;
        for (int k = 0; k < MAX_DIM; k++)
        {
            sizes[k] = k < dims ? rng.uniform(1, 30) : 0;
        }
        SCOPED_TRACE(cv::format("iter=%d dims=%d depth=%d cn=%d type=%d op=%d depth1=%d dims=[%d; %d; %d]",
                                 iter,   dims,   depth,   cn,   type,   op,   depth1, sizes[0], sizes[1], sizes[2]));

        Mat a(dims, sizes, type), a1;
        Mat b(dims, sizes, type), b1;
        Mat mask(dims, sizes, CV_8U);
        Mat mask1;
        Mat c, d;

        rng.fill(a, RNG::UNIFORM, 0, 100);
        rng.fill(b, RNG::UNIFORM, 0, 100);

        // [-2,2) range means that the each generated random number
        // will be one of -2, -1, 0, 1. Saturated to [0,255], it will become
        // 0, 0, 0, 1 => the mask will be filled by ~25%.
        rng.fill(mask, RNG::UNIFORM, -2, 2);

        a.convertTo(a1, depth1);
        b.convertTo(b1, depth1);
        // invert the mask
        cv::compare(mask, 0, mask1, CMP_EQ);
        a1.setTo(0, mask1);
        b1.setTo(0, mask1);

        if( op == 0 )
        {
            cv::add(a, b, c, mask);
            cv::add(a1, b1, d);
        }
        else if( op == 1 )
        {
            cv::subtract(a, b, c, mask);
            cv::subtract(a1, b1, d);
        }
        else if( op == 2 )
        {
            cv::bitwise_and(a, b, c, mask);
            cv::bitwise_and(a1, b1, d);
        }
        else if( op == 3 )
        {
            cv::bitwise_or(a, b, c, mask);
            cv::bitwise_or(a1, b1, d);
        }
        else if( op == 4 )
        {
            cv::bitwise_xor(a, b, c, mask);
            cv::bitwise_xor(a1, b1, d);
        }
        Mat d1;
        d.convertTo(d1, depth);
        EXPECT_LE(cvtest::norm(c, d1, NORM_INF), DBL_EPSILON);
    }

    Mat_<uchar> tmpSrc(100,100);
    tmpSrc = 124;
    Mat_<uchar> tmpMask(100,100);
    tmpMask = 255;
    Mat_<uchar> tmpDst(100,100);
    tmpDst = 2;
    tmpSrc.copyTo(tmpDst,tmpMask);
}

TEST(Multiply, FloatingPointRounding)
{
    cv::Mat src(1, 1, CV_8UC1, cv::Scalar::all(110)), dst;
    cv::Scalar s(147.286359696927, 1, 1 ,1);

    cv::multiply(src, s, dst, 1, CV_16U);
    // with CV_32F this produce result 16202
    ASSERT_EQ(dst.at<ushort>(0,0), 16201);
}

TEST(Core_Add, AddToColumnWhen3Rows)
{
    cv::Mat m1 = cv::Mat_<double>({3, 2}, {1, 2, 3, 4, 5, 6});
    m1.col(1) += 10;

    cv::Mat m2 = cv::Mat_<double>({3, 2}, {1, 12, 3, 14, 5, 16});
    cv::MatExpr diff = m1 - m2;
    int nz = countNonZero(diff);

    ASSERT_EQ(0, nz);
}

TEST(Core_Add, AddToColumnWhen4Rows)
{
    cv::Mat m1 = cv::Mat_<double>({4, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
    m1.col(1) += 10;

    cv::Mat m2 = cv::Mat_<double>({4, 2}, {1, 12, 3, 14, 5, 16, 7, 18});

    ASSERT_EQ(0, countNonZero(m1 - m2));
}

TEST(Core_round, CvRound)
{
    ASSERT_EQ(2, cvRound(2.0));
    ASSERT_EQ(2, cvRound(2.1));
    ASSERT_EQ(-2, cvRound(-2.1));
    ASSERT_EQ(3, cvRound(2.8));
    ASSERT_EQ(-3, cvRound(-2.8));
    ASSERT_EQ(2, cvRound(2.5));
    ASSERT_EQ(4, cvRound(3.5));
    ASSERT_EQ(-2, cvRound(-2.5));
    ASSERT_EQ(-4, cvRound(-3.5));
}


typedef testing::TestWithParam<Size> Mul1;

TEST_P(Mul1, One)
{
    Size size = GetParam();
    cv::Mat src(size, CV_32FC1, cv::Scalar::all(2)), dst,
            ref_dst(size, CV_32FC1, cv::Scalar::all(6));

    cv::multiply(3, src, dst);

    ASSERT_EQ(0, cvtest::norm(dst, ref_dst, cv::NORM_INF));
}

INSTANTIATE_TEST_CASE_P(Arithm, Mul1, testing::Values(Size(2, 2), Size(1, 1)));

class SubtractOutputMatNotEmpty : public testing::TestWithParam< tuple<cv::Size, perf::MatType, perf::MatDepth, bool> >
{
public:
    cv::Size size;
    int src_type;
    int dst_depth;
    bool fixed;

    void SetUp()
    {
        size = get<0>(GetParam());
        src_type = get<1>(GetParam());
        dst_depth = get<2>(GetParam());
        fixed = get<3>(GetParam());
    }
};

TEST_P(SubtractOutputMatNotEmpty, Mat_Mat)
{
    cv::Mat src1(size, src_type, cv::Scalar::all(16));
    cv::Mat src2(size, src_type, cv::Scalar::all(16));

    cv::Mat dst;

    if (!fixed)
    {
        cv::subtract(src1, src2, dst, cv::noArray(), dst_depth);
    }
    else
    {
        const cv::Mat fixed_dst(size, CV_MAKE_TYPE((dst_depth > 0 ? dst_depth : CV_16S), src1.channels()));
        cv::subtract(src1, src2, fixed_dst, cv::noArray(), dst_depth);
        dst = fixed_dst;
        dst_depth = fixed_dst.depth();
    }

    ASSERT_FALSE(dst.empty());
    ASSERT_EQ(src1.size(), dst.size());
    ASSERT_EQ(dst_depth > 0 ? dst_depth : src1.depth(), dst.depth());
    ASSERT_EQ(0, cv::countNonZero(dst.reshape(1)));
}

TEST_P(SubtractOutputMatNotEmpty, Mat_Mat_WithMask)
{
    cv::Mat src1(size, src_type, cv::Scalar::all(16));
    cv::Mat src2(size, src_type, cv::Scalar::all(16));
    cv::Mat mask(size, CV_8UC1, cv::Scalar::all(255));

    cv::Mat dst;

    if (!fixed)
    {
        cv::subtract(src1, src2, dst, mask, dst_depth);
    }
    else
    {
        const cv::Mat fixed_dst(size, CV_MAKE_TYPE((dst_depth > 0 ? dst_depth : CV_16S), src1.channels()));
        cv::subtract(src1, src2, fixed_dst, mask, dst_depth);
        dst = fixed_dst;
        dst_depth = fixed_dst.depth();
    }

    ASSERT_FALSE(dst.empty());
    ASSERT_EQ(src1.size(), dst.size());
    ASSERT_EQ(dst_depth > 0 ? dst_depth : src1.depth(), dst.depth());
    ASSERT_EQ(0, cv::countNonZero(dst.reshape(1)));
}

TEST_P(SubtractOutputMatNotEmpty, Mat_Mat_Expr)
{
    cv::Mat src1(size, src_type, cv::Scalar::all(16));
    cv::Mat src2(size, src_type, cv::Scalar::all(16));

    cv::Mat dst = src1 - src2;

    ASSERT_FALSE(dst.empty());
    ASSERT_EQ(src1.size(), dst.size());
    ASSERT_EQ(src1.depth(), dst.depth());
    ASSERT_EQ(0, cv::countNonZero(dst.reshape(1)));
}

TEST_P(SubtractOutputMatNotEmpty, Mat_Scalar)
{
    cv::Mat src(size, src_type, cv::Scalar::all(16));

    cv::Mat dst;

    if (!fixed)
    {
        cv::subtract(src, cv::Scalar::all(16), dst, cv::noArray(), dst_depth);
    }
    else
    {
        const cv::Mat fixed_dst(size, CV_MAKE_TYPE((dst_depth > 0 ? dst_depth : CV_16S), src.channels()));
        cv::subtract(src, cv::Scalar::all(16), fixed_dst, cv::noArray(), dst_depth);
        dst = fixed_dst;
        dst_depth = fixed_dst.depth();
    }

    ASSERT_FALSE(dst.empty());
    ASSERT_EQ(src.size(), dst.size());
    ASSERT_EQ(dst_depth > 0 ? dst_depth : src.depth(), dst.depth());
    ASSERT_EQ(0, cv::countNonZero(dst.reshape(1)));
}

TEST_P(SubtractOutputMatNotEmpty, Mat_Scalar_WithMask)
{
    cv::Mat src(size, src_type, cv::Scalar::all(16));
    cv::Mat mask(size, CV_8UC1, cv::Scalar::all(255));

    cv::Mat dst;

    if (!fixed)
    {
        cv::subtract(src, cv::Scalar::all(16), dst, mask, dst_depth);
    }
    else
    {
        const cv::Mat fixed_dst(size, CV_MAKE_TYPE((dst_depth > 0 ? dst_depth : CV_16S), src.channels()));
        cv::subtract(src, cv::Scalar::all(16), fixed_dst, mask, dst_depth);
        dst = fixed_dst;
        dst_depth = fixed_dst.depth();
    }

    ASSERT_FALSE(dst.empty());
    ASSERT_EQ(src.size(), dst.size());
    ASSERT_EQ(dst_depth > 0 ? dst_depth : src.depth(), dst.depth());
    ASSERT_EQ(0, cv::countNonZero(dst.reshape(1)));
}

TEST_P(SubtractOutputMatNotEmpty, Scalar_Mat)
{
    cv::Mat src(size, src_type, cv::Scalar::all(16));

    cv::Mat dst;

    if (!fixed)
    {
        cv::subtract(cv::Scalar::all(16), src, dst, cv::noArray(), dst_depth);
    }
    else
    {
        const cv::Mat fixed_dst(size, CV_MAKE_TYPE((dst_depth > 0 ? dst_depth : CV_16S), src.channels()));
        cv::subtract(cv::Scalar::all(16), src, fixed_dst, cv::noArray(), dst_depth);
        dst = fixed_dst;
        dst_depth = fixed_dst.depth();
    }

    ASSERT_FALSE(dst.empty());
    ASSERT_EQ(src.size(), dst.size());
    ASSERT_EQ(dst_depth > 0 ? dst_depth : src.depth(), dst.depth());
    ASSERT_EQ(0, cv::countNonZero(dst.reshape(1)));
}

TEST_P(SubtractOutputMatNotEmpty, Scalar_Mat_WithMask)
{
    cv::Mat src(size, src_type, cv::Scalar::all(16));
    cv::Mat mask(size, CV_8UC1, cv::Scalar::all(255));

    cv::Mat dst;

    if (!fixed)
    {
        cv::subtract(cv::Scalar::all(16), src, dst, mask, dst_depth);
    }
    else
    {
        const cv::Mat fixed_dst(size, CV_MAKE_TYPE((dst_depth > 0 ? dst_depth : CV_16S), src.channels()));
        cv::subtract(cv::Scalar::all(16), src, fixed_dst, mask, dst_depth);
        dst = fixed_dst;
        dst_depth = fixed_dst.depth();
    }

    ASSERT_FALSE(dst.empty());
    ASSERT_EQ(src.size(), dst.size());
    ASSERT_EQ(dst_depth > 0 ? dst_depth : src.depth(), dst.depth());
    ASSERT_EQ(0, cv::countNonZero(dst.reshape(1)));
}

TEST_P(SubtractOutputMatNotEmpty, Mat_Mat_3d)
{
    int dims[] = {5, size.height, size.width};

    cv::Mat src1(3, dims, src_type, cv::Scalar::all(16));
    cv::Mat src2(3, dims, src_type, cv::Scalar::all(16));

    cv::Mat dst;

    if (!fixed)
    {
        cv::subtract(src1, src2, dst, cv::noArray(), dst_depth);
    }
    else
    {
        const cv::Mat fixed_dst(3, dims, CV_MAKE_TYPE((dst_depth > 0 ? dst_depth : CV_16S), src1.channels()));
        cv::subtract(src1, src2, fixed_dst, cv::noArray(), dst_depth);
        dst = fixed_dst;
        dst_depth = fixed_dst.depth();
    }

    ASSERT_FALSE(dst.empty());
    ASSERT_EQ(src1.dims, dst.dims);
    ASSERT_EQ(src1.size, dst.size);
    ASSERT_EQ(dst_depth > 0 ? dst_depth : src1.depth(), dst.depth());
    ASSERT_EQ(0, cv::countNonZero(dst.reshape(1)));
}

INSTANTIATE_TEST_CASE_P(Arithm, SubtractOutputMatNotEmpty, testing::Combine(
    testing::Values(cv::Size(16, 16), cv::Size(13, 13), cv::Size(16, 13), cv::Size(13, 16)),
    testing::Values(perf::MatType(CV_8UC1), CV_8UC3, CV_8UC4, CV_16SC1, CV_16SC3),
    testing::Values(-1, CV_16S, CV_32S, CV_32F),
    testing::Bool()));

TEST(Core_FindNonZero, regression)
{
    Mat img(10, 10, CV_8U, Scalar::all(0));
    vector<Point> pts, pts2(5);
    findNonZero(img, pts);
    findNonZero(img, pts2);
    ASSERT_TRUE(pts.empty() && pts2.empty());

    RNG rng((uint64)-1);
    size_t nz = 0;
    for( int i = 0; i < 10; i++ )
    {
        int idx = rng.uniform(0, img.rows*img.cols);
        if( !img.data[idx] ) nz++;
        img.data[idx] = (uchar)rng.uniform(1, 256);
    }
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_8S );
    pts.clear();
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_16U );
    pts.resize(pts.size()*2);
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_16S );
    pts.resize(pts.size()*3);
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_32S );
    pts.resize(pts.size()*4);
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_32U );
    pts.resize(pts.size()*3);
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_64U );
    pts.resize(pts.size()*2);
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_64S );
    pts.resize(pts.size()*5);
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_16F );
    pts.resize(pts.size()*3);
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_16BF );
    pts.resize(pts.size()*4);
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_32F );
    pts.resize(pts.size()*5);
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_64F );
    pts.clear();
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);
}

TEST(Core_FindNonZero, fp8)
{
    // columns: +0, -0, 1, -2, NaN
    float vals[] = { 0.f, -0.f, 1.f, -2.f, std::numeric_limits<float>::quiet_NaN() };
    Mat src32f(1, 5, CV_32F, vals);
    std::vector<Point> expected = { Point(2, 0), Point(3, 0), Point(4, 0) };
    for (int depth : {CV_8F_E4M3FN, CV_8F_E4M3FNUZ})
    {
        Mat src;
        src32f.convertTo(src, depth);
        std::vector<Point> pts;
        findNonZero(src, pts);
        EXPECT_EQ(expected, pts) << depthToString(depth);
    }
}

// 127 columns: every row runs both the SIMD loop and the scalar tail
TEST(Core_FindNonZero, wide_rows_8u)
{
    Mat r(113, 127, CV_32FC1);
    theRNG().fill(r, RNG::UNIFORM, 0, 1);
    Mat src = r < 0.1;   // about 10% non-zero

    std::vector<Point> expected;
    for (int y = 0; y < src.rows; y++)
        for (int x = 0; x < src.cols; x++)
            if (src.at<uchar>(y, x) != 0)
                expected.push_back(Point(x, y));

    std::vector<Point> pts;
    findNonZero(src, pts);
    EXPECT_EQ(expected, pts);
}

TEST(Core_FindNonZero, mat_1d)
{
    int sz[] = {7};
    Mat src(1, sz, CV_8U, Scalar(0));
    src.at<uchar>(2) = 5;
    src.at<uchar>(6) = 1;

    std::vector<Point> pts;
    findNonZero(src, pts);

    std::vector<Point> expected = { Point(2, 0), Point(6, 0) };
    EXPECT_EQ(expected, pts);
}

TEST(Core_BoolVector, support)
{
    std::vector<bool> test;
    int i, n = 205;
    int nz = 0;
    test.resize(n);
    for( i = 0; i < n; i++ )
    {
        test[i] = theRNG().uniform(0, 2) != 0;
        nz += (int)test[i];
    }
    ASSERT_EQ( nz, countNonZero(test) );
    ASSERT_FLOAT_EQ((float)nz/n, (float)(cv::mean(test)[0]));
}

TEST(MinMaxLoc, Mat_UcharMax_Without_Loc)
{
    Mat_<uchar> mat(50, 50);
    uchar iMaxVal = std::numeric_limits<uchar>::max();
    mat.setTo(iMaxVal);

    double min, max;
    Point minLoc, maxLoc;

    minMaxLoc(mat, &min, &max, &minLoc, &maxLoc, Mat());

    ASSERT_EQ(iMaxVal, min);
    ASSERT_EQ(iMaxVal, max);

    ASSERT_EQ(Point(0, 0), minLoc);
    ASSERT_EQ(Point(0, 0), maxLoc);
}

TEST(MinMaxLoc, Mat_IntMax_Without_Mask)
{
    Mat_<int> mat(50, 50);
    int iMaxVal = std::numeric_limits<int>::max();
    mat.setTo(iMaxVal);

    double min, max;
    Point minLoc, maxLoc;

    minMaxLoc(mat, &min, &max, &minLoc, &maxLoc, Mat());

    ASSERT_EQ(iMaxVal, min);
    ASSERT_EQ(iMaxVal, max);

    ASSERT_EQ(Point(0, 0), minLoc);
    ASSERT_EQ(Point(0, 0), maxLoc);
}

TEST(Normalize, regression_5876_inplace_change_type)
{
    double initial_values[] = {1, 2, 5, 4, 3};
    float result_values[] = {0, 0.25, 1, 0.75, 0.5};
    Mat m(Size(5, 1), CV_64FC1, initial_values);
    Mat result(Size(5, 1), CV_32FC1, result_values);

    normalize(m, m, 1, 0, NORM_MINMAX, CV_32F);
    EXPECT_EQ(0, cvtest::norm(m, result, NORM_INF));
}

TEST(Normalize, regression_6125)
{
    float initial_values[] = {
        1888, 1692, 369, 263, 199,
        280, 326, 129, 143, 126,
        233, 221, 130, 126, 150,
        249, 575, 574, 63, 12
    };

    Mat src(Size(20, 1), CV_32F, initial_values);
    float min = 0., max = 400.;
    normalize(src, src, 0, 400, NORM_MINMAX, CV_32F);
    for(int i = 0; i < 20; i++)
    {
        EXPECT_GE(src.at<float>(i), min) << "Value should be >= 0";
        EXPECT_LE(src.at<float>(i), max) << "Value should be <= 400";
    }
}

TEST(MinMaxLoc, regression_4955_nans)
{
    cv::Mat one_mat(2, 2, CV_32F, cv::Scalar(1));
    cv::minMaxLoc(one_mat, NULL, NULL, NULL, NULL);

    cv::Mat nan_mat(2, 2, CV_32F, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    cv::minMaxLoc(nan_mat, NULL, NULL, NULL, NULL);
}

TEST(Subtract, scalarc1_matc3)
{
    int scalar = 255;
    cv::Mat srcImage(5, 5, CV_8UC3, cv::Scalar::all(5)), destImage;
    cv::subtract(scalar, srcImage, destImage);

    ASSERT_EQ(0, cv::norm(cv::Mat(5, 5, CV_8UC3, cv::Scalar::all(250)), destImage, cv::NORM_INF));
}

TEST(Subtract, scalarc4_matc4)
{
    cv::Scalar sc(255, 255, 255, 255);
    cv::Mat srcImage(5, 5, CV_8UC4, cv::Scalar::all(5)), destImage;
    cv::subtract(sc, srcImage, destImage);

    ASSERT_EQ(0, cv::norm(cv::Mat(5, 5, CV_8UC4, cv::Scalar::all(250)), destImage, cv::NORM_INF));
}

TEST(Compare, empty)
{
    cv::Mat temp, dst1, dst2;
    EXPECT_NO_THROW(cv::compare(temp, temp, dst1, cv::CMP_EQ));
    EXPECT_TRUE(dst1.empty());
    EXPECT_THROW(dst2 = temp > 5, cv::Exception);
}

TEST(Compare, regression_8999)
{
    // Issue #8999 predates broadcasting element-wise ops: comparing a 4x1 array against a 1x1 operand
    // used to throw (both look like a Scalar). It now broadcasts the 1x1 operand across the 4x1 array.
    Mat_<double> A({4,1}, {1, 3, 2, 4});
    Mat_<double> B({1,1}, {2});
    Mat C;
    cv::compare(A, B, C, CMP_LT);
    Mat expected = Mat_<uchar>({4,1}, {255, 0, 0, 0});   // A < 2
    EXPECT_EQ(0, cvtest::norm(C, expected, NORM_INF));
}

// A 4x1 CV_64FC1 Mat is classified as a bindings-style Scalar (isScalarArg). That must never
// happen against an operand of the same shape: such a pair is element-wise, as it is in 4.x.
TEST(Core_Arithm, same_shape_is_elementwise)
{
    // a continuous 4x1 CV_64F operand met by a non-continuous view of the same shape - a column of
    // a 4xN matrix of homogeneous points - used to broadcast the continuous side as a Scalar.
    Mat Pf(4, 10, CV_32F); randu(Pf, 10, 100);
    Mat cf = Pf.col(0), df;
    subtract(cf.clone(), cf, df);
    EXPECT_LT(cvtest::norm(df, NORM_INF), FLT_EPSILON);

    Mat Pd(4, 10, CV_64F); randu(Pd, 10, 100);
    Mat cd = Pd.col(0), dd;
    subtract(cd.clone(), cd, dd);
    EXPECT_LT(cvtest::norm(dd, NORM_INF), DBL_EPSILON);
    subtract(cd, cd.clone(), dd);                        // the other operand order too
    EXPECT_LT(cvtest::norm(dd, NORM_INF), DBL_EPSILON);

    Mat Ps(4, 10, CV_64S); randu(Ps, 10, 100);
    Mat cs = Ps.col(0), ds;
    subtract(cs.clone(), cs, ds);
    EXPECT_EQ(0, cvtest::norm(ds, NORM_INF));

    UMat UPd; Pd.copyTo(UPd);                            // UMat, same thing (CPU and OpenCL paths)
    UMat ucd = UPd.col(0), udd;
    subtract(ucd.clone(), ucd, udd);
    EXPECT_LT(cvtest::norm(udd.getMat(ACCESS_READ), NORM_INF), DBL_EPSILON);
}

// The flip side: a genuine Scalar partner keeps its per-channel semantics against a 4x1 CV_64FC1
// array - only the Mat/UMat side is ever demoted to an array operand.
TEST(Core_Arithm, scalar_vs_4x1_64F_array)
{
    Mat a = Mat_<double>({4, 1}, {10, 20, 30, 40}), d;
    Mat expected1 = Mat_<double>({4, 1}, {5, 15, 25, 35});     // every element minus Scalar::val[0]
    subtract(a, Scalar(5), d);
    EXPECT_EQ(0, cvtest::norm(d, expected1, NORM_INF));
    subtract(a, Scalar(5, 6, 7, 8), d);
    EXPECT_EQ(0, cvtest::norm(d, expected1, NORM_INF));
    subtract(a, Vec4d(5, 6, 7, 8), d);
    EXPECT_EQ(0, cvtest::norm(d, expected1, NORM_INF));
    d = a - Scalar(5);
    EXPECT_EQ(0, cvtest::norm(d, expected1, NORM_INF));

    Mat expected2 = Mat_<double>({4, 1}, {-5, -15, -25, -35});
    subtract(Scalar(5), a, d);
    EXPECT_EQ(0, cvtest::norm(d, expected2, NORM_INF));

    // and the bindings-style 4x1 CV_64F Scalar still broadcasts over a REAL array
    Mat img(2, 2, CV_8UC3, Scalar(100, 110, 120));
    subtract(img, Mat_<double>({4, 1}, {1, 2, 3, 4}), d);
    EXPECT_EQ(0, cvtest::norm(d, Mat(2, 2, CV_8UC3, Scalar(99, 108, 117)), NORM_INF));
}

TEST(Compare, regression_16F_do_not_crash)
{
    cv::Mat mat1(2, 2, CV_16F, cv::Scalar(1));
    cv::Mat mat2(2, 2, CV_16F, cv::Scalar(2));
    cv::Mat dst;
    EXPECT_NO_THROW(cv::compare(mat1, mat2, dst, cv::CMP_EQ));
}

TEST(Core_minMaxIdx, regression_9207_1)
{
    const int rows = 4;
    const int cols = 3;
    uchar mask_[rows*cols] = {
        255, 255, 255,
        255,   0, 255,
        0, 255, 255,
        0,   0, 255
    };
    uchar src_[rows*cols] = {
        1,   1,   1,
        1,   1,   1,
        2,   1,   1,
        2,   2,   1
    };
    Mat mask(Size(cols, rows), CV_8UC1, mask_);
    Mat src(Size(cols, rows), CV_8UC1, src_);
    double minVal = -0.0, maxVal = -0.0;
    int minIdx[2] = { -2, -2 }, maxIdx[2] = { -2, -2 };
    cv::minMaxIdx(src, &minVal, &maxVal, minIdx, maxIdx, mask);
    EXPECT_EQ(0, minIdx[0]);
    EXPECT_EQ(0, minIdx[1]);
    EXPECT_EQ(0, maxIdx[0]);
    EXPECT_EQ(0, maxIdx[1]);
}

class TransposeND : public testing::TestWithParam< tuple<std::vector<int>, perf::MatType> >
{
public:
    std::vector<int> m_shape;
    int m_type;

    void SetUp()
    {
        std::tie(m_shape, m_type) = GetParam();
    }
};


TEST_P(TransposeND, basic)
{
    Mat inp(m_shape, m_type);
    randu(inp, 0, 255);

    std::vector<int> order(m_shape.size());
    std::iota(order.begin(), order.end(), 0);
    auto transposer = [&order] (const std::vector<int>& id)
    {
        std::vector<int> ret(id.size());
        for (size_t i = 0; i < id.size(); ++i)
        {
            ret[i] = id[order[i]];
        }
        return ret;
    };
    auto advancer = [&inp] (std::vector<int>& id)
    {
        for (int j = static_cast<int>(id.size() - 1); j >= 0; --j)
        {
            ++id[j];
            if (id[j] != inp.size[j])
            {
                break;
            }
            id[j] = 0;
        }
    };

    do
    {
        Mat out;
        cv::transpose(inp, order, out);
        std::vector<int> id(order.size());
        for (size_t i = 0; i < inp.total(); ++i)
        {
            auto new_id = transposer(id);
            switch (inp.type())
            {
            case CV_8UC1:
                ASSERT_EQ(inp.at<uint8_t>(id.data()), out.at<uint8_t>(new_id.data()));
                break;
            case CV_32FC1:
                ASSERT_EQ(inp.at<float>(id.data()), out.at<float>(new_id.data()));
                break;
            default:
                FAIL() << "Unsupported type: " << inp.type();
            }
            advancer(id);
        }
    } while (std::next_permutation(order.begin(), order.end()));
}


INSTANTIATE_TEST_CASE_P(Arithm, TransposeND, testing::Combine(
    testing::Values(std::vector<int>{2, 3, 4}, std::vector<int>{5, 10}),
    testing::Values(perf::MatType(CV_8UC1), CV_32FC1)
));

class FlipND : public testing::TestWithParam< tuple<std::vector<int>, perf::MatType> >
{
public:
    std::vector<int> m_shape;
    int m_type;

    void SetUp()
    {
        std::tie(m_shape, m_type) = GetParam();
    }
};

TEST_P(FlipND, basic)
{
    Mat inp(m_shape, m_type);
    randu(inp, 0, 255);

    int ndim = static_cast<int>(m_shape.size());
    std::vector<int> axes(ndim*2); // [-shape, shape)
    std::iota(axes.begin(), axes.end(), -ndim);
    auto get_flipped_indices = [&inp, ndim] (size_t total, std::vector<int>& indices, int axis)
    {
        const int* shape = inp.size.p;
        size_t t = total, idx;
        for (int i = ndim - 1; i >= 0; --i)
        {
            idx = t / shape[i];
            indices[i] = int(t - idx * shape[i]);
            t = idx;
        }

        int _axis = (axis + ndim) % ndim;
        std::vector<int> flipped_indices = indices;
        flipped_indices[_axis] = shape[_axis] - 1 - indices[_axis];
        return flipped_indices;
    };

    for (size_t i = 0; i < axes.size(); ++i)
    {
        int axis = axes[i];
        Mat out;
        cv::flipND(inp, out, axis);
        // check values
        std::vector<int> indices(ndim, 0);
        for (size_t j = 0; j < inp.total(); ++j)
        {
            auto flipped_indices = get_flipped_indices(j, indices, axis);
            switch (inp.type())
            {
            case CV_8UC1:
                ASSERT_EQ(inp.at<uint8_t>(indices.data()), out.at<uint8_t>(flipped_indices.data()));
                break;
            case CV_32FC1:
                ASSERT_EQ(inp.at<float>(indices.data()), out.at<float>(flipped_indices.data()));
                break;
            default:
                FAIL() << "Unsupported type: " << inp.type();
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(Arithm, FlipND, testing::Combine(
    testing::Values(std::vector<int>{5, 10}, std::vector<int>{2, 3, 4}),
    testing::Values(perf::MatType(CV_8UC1), CV_32FC1)
));

TEST(BroadcastTo, basic) {
    std::vector<int> shape_src{2, 1};
    std::vector<int> data_src{1, 2};
    Mat src(static_cast<int>(shape_src.size()), shape_src.data(), CV_32SC1, data_src.data());

    auto get_index = [](const std::vector<int>& shape, size_t cnt) {
        std::vector<int> index(shape.size());
        size_t t = cnt;
        for (int i = static_cast<int>(shape.size() - 1); i >= 0; --i) {
            size_t idx = t / shape[i];
            index[i] = static_cast<int>(t - idx * shape[i]);
            t = idx;
        }
        return index;
    };

    auto fn_verify = [&get_index](const Mat& ref, const Mat& res) {
        // check type
        EXPECT_EQ(ref.type(), res.type());
        // check shape
        EXPECT_EQ(ref.dims, res.dims);
        for (int i = 0; i < ref.dims; ++i) {
            EXPECT_EQ(ref.size[i], res.size[i]);
        }
        // check value
        std::vector<int> shape{ref.size.p, ref.size.p + ref.dims};
        for (size_t i = 0; i < ref.total(); ++i) {
            auto index = get_index(shape, i);
            switch (ref.type()) {
                case CV_32SC1: {
                    ASSERT_EQ(ref.at<int>(index.data()), res.at<int>(index.data()));
                } break;
                case CV_8UC1: {
                    ASSERT_EQ(ref.at<uint8_t>(index.data()), res.at<uint8_t>(index.data()));
                } break;
                case CV_32FC1: {
                    ASSERT_EQ(ref.at<float>(index.data()), res.at<float>(index.data()));
                } break;
                default: FAIL() << "Unsupported type: " << ref.type();
            }
        }
    };

    {
        std::vector<int> shape{4, 2, 3};
        std::vector<int> data_ref{
            1, 1, 1, // [0, 0, :]
            2, 2, 2, // [0, 1, :]
            1, 1, 1, // [1, 0, :]
            2, 2, 2, // [1, 1, :]
            1, 1, 1, // [2, 0, :]
            2, 2, 2, // [2, 1, :]
            1, 1, 1, // [3, 0, :]
            2, 2, 2  // [3, 1, :]
        };
        Mat ref(static_cast<int>(shape.size()), shape.data(), src.type(), data_ref.data());
        Mat dst;
        broadcast(src, shape, dst);
        fn_verify(ref, dst);
    }

    {
        Mat _src;
        src.convertTo(_src, CV_8U);
        std::vector<int> shape{4, 2, 3};
        std::vector<uint8_t> data_ref{
            1, 1, 1, // [0, 0, :]
            2, 2, 2, // [0, 1, :]
            1, 1, 1, // [1, 0, :]
            2, 2, 2, // [1, 1, :]
            1, 1, 1, // [2, 0, :]
            2, 2, 2, // [2, 1, :]
            1, 1, 1, // [3, 0, :]
            2, 2, 2  // [3, 1, :]
        };
        Mat ref(static_cast<int>(shape.size()), shape.data(), _src.type(), data_ref.data());
        Mat dst;
        broadcast(_src, shape, dst);
        fn_verify(ref, dst);
    }

    {
        Mat _src;
        src.convertTo(_src, CV_32F);
        std::vector<int> shape{1, 1, 2, 1}; // {2, 1}
        std::vector<float> data_ref{
            1.f, // [0, 0, 0, 0]
            2.f, // [0, 0, 1, 0]
        };
        Mat ref(static_cast<int>(shape.size()), shape.data(), _src.type(), data_ref.data());
        Mat dst;
        broadcast(_src, shape, dst);
        fn_verify(ref, dst);
    }

    {
        std::vector<int> _shape_src{2, 3, 4};
        std::vector<float> _data_src{
            1.f, 2.f, 3.f, 4.f, // [0, 0, :]
            2.f, 3.f, 4.f, 5.f, // [0, 1, :]
            3.f, 4.f, 5.f, 6.f, // [0, 2, :]

            4.f, 5.f, 6.f, 7.f, // [1, 0, :]
            5.f, 6.f, 7.f, 8.f, // [1, 1, :]
            6.f, 7.f, 8.f, 9.f, // [1, 2, :]
        };
        Mat _src(static_cast<int>(_shape_src.size()), _shape_src.data(), CV_32FC1, _data_src.data());

        std::vector<int> shape{2, 1, 2, 3, 4};
        std::vector<float> data_ref{
            1.f, 2.f, 3.f, 4.f, // [0, 0, 0, 0, :]
            2.f, 3.f, 4.f, 5.f, // [0, 0, 0, 1, :]
            3.f, 4.f, 5.f, 6.f, // [0, 0, 0, 2, :]

            4.f, 5.f, 6.f, 7.f, // [0, 0, 1, 0, :]
            5.f, 6.f, 7.f, 8.f, // [0, 0, 1, 1, :]
            6.f, 7.f, 8.f, 9.f, // [0, 0, 1, 2, :]

            1.f, 2.f, 3.f, 4.f, // [1, 0, 0, 0, :]
            2.f, 3.f, 4.f, 5.f, // [1, 0, 0, 1, :]
            3.f, 4.f, 5.f, 6.f, // [1, 0, 0, 2, :]

            4.f, 5.f, 6.f, 7.f, // [1, 0, 1, 0, :]
            5.f, 6.f, 7.f, 8.f, // [1, 0, 1, 1, :]
            6.f, 7.f, 8.f, 9.f, // [1, 0, 1, 2, :]
        };
        Mat ref(static_cast<int>(shape.size()), shape.data(), _src.type(), data_ref.data());
        Mat dst;
        broadcast(_src, shape, dst);
        fn_verify(ref, dst);
    }

    {
        std::vector<int> shape{1, 0};
        std::vector<int> data;
        Mat zero_src(static_cast<int>(shape.size()), shape.data(), CV_32FC1, data.data());

        std::vector<int> target_shape{3, 0};
        Mat dst;

        broadcast(zero_src, target_shape, dst);

        EXPECT_EQ(dst.dims, 2);
        EXPECT_EQ(dst.size[0], 3);
        EXPECT_EQ(dst.size[1], 0);
        EXPECT_EQ(dst.total(), 0u);
    }

}

TEST(BroadcastTo, regression_dst_dp_zero_when_last_dim_is_one)
{
    std::vector<int> shape_src{10, 1, 1};
    std::vector<float> data_src(10);
    for (int i = 0; i < 10; ++i)
    {
        data_src[i] = static_cast<float>(i + 1);
    }
    Mat src(static_cast<int>(shape_src.size()), shape_src.data(), CV_32FC1, data_src.data());

    std::vector<int> shape_dst{10, 5, 1};
    Mat dst;

    // Regression for broadcast() path where the innermost destination dimension is 1
    // and flattened destination step can legitimately be 0.
    ASSERT_NO_THROW(broadcast(src, shape_dst, dst));

    EXPECT_EQ(dst.dims, 3);
    EXPECT_EQ(dst.size[0], 10);
    EXPECT_EQ(dst.size[1], 5);
    EXPECT_EQ(dst.size[2], 1);
    EXPECT_EQ(dst.type(), CV_32FC1);

    for (int i = 0; i < shape_dst[0]; ++i)
    {
        for (int j = 0; j < shape_dst[1]; ++j)
        {
            int idx[] = {i, j, 0};
            EXPECT_FLOAT_EQ(dst.at<float>(idx), static_cast<float>(i + 1));
        }
    }
}

TEST(Core_minMaxIdx, regression_9207_2)
{
    const int rows = 13;
    const int cols = 15;
    uchar mask_[rows*cols] = {
       0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0, 255,
       0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0, 255,
       0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0, 255,
       0, 255, 255, 255, 255,   0,   0,   0,   0,   0,   0,   0,   0,   0, 255,
     255,   0,   0,   0,   0, 255,   0,   0,   0,   0,   0,   0,   0,   0, 255,
     255,   0,   0,   0,   0,   0, 255,   0,   0,   0,   0,   0,   0, 255, 255,
     255,   0,   0,   0,   0,   0,   0, 255, 255,   0,   0, 255, 255, 255,   0,
     255,   0,   0,   0,   0,   0,   0,   0,   0, 255, 255, 255,   0, 255,   0,
     255,   0,   0,   0,   0,   0,   0, 255, 255,   0,   0,   0, 255, 255,   0,
     255,   0,   0,   0,   0,   0, 255,   0,   0,   0,   0,   0,   0, 255,   0,
     255,   0,   0,   0,   0, 255,   0,   0,   0,   0,   0,   0,   0,   0,   0,
       0, 255,   0,   0,   0, 255,   0,   0,   0,   0,   0,   0,   0,   0,   0,
       0, 255, 255, 255, 255,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0
    };
    uchar src_[15*13] = {
       5,   5,   5,   5,   5,   6,   5,   2,   0,   4,   6,   6,   4,   1,   0,
       6,   5,   4,   4,   5,   6,   6,   5,   2,   0,   4,   6,   5,   2,   0,
       3,   2,   1,   1,   2,   4,   6,   6,   4,   2,   3,   4,   4,   2,   0,
       1,   0,   0,   0,   0,   1,   4,   5,   4,   4,   4,   4,   3,   2,   0,
       0,   0,   0,   0,   0,   0,   2,   3,   4,   4,   4,   3,   2,   1,   0,
       0,   0,   0,   0,   0,   0,   0,   2,   3,   4,   3,   2,   1,   0,   0,
       0,   0,   0,   0,   0,   0,   0,   0,   0,   1,   1,   0,   0,   0,   1,
       0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1,
       0,   0,   0,   0,   0,   0,   0,   0,   0,   1,   1,   1,   0,   0,   1,
       0,   0,   0,   0,   0,   0,   0,   1,   2,   4,   3,   3,   1,   0,   1,
       0,   0,   0,   0,   0,   0,   1,   4,   5,   6,   5,   4,   3,   2,   0,
       1,   0,   0,   0,   0,   0,   3,   5,   5,   4,   3,   4,   4,   3,   0,
       2,   0,   0,   0,   0,   2,   5,   6,   5,   2,   2,   5,   4,   3,   0
    };
    Mat mask(Size(cols, rows), CV_8UC1, mask_);
    Mat src(Size(cols, rows), CV_8UC1, src_);
    double minVal = -0.0, maxVal = -0.0;
    int minIdx[2] = { -2, -2 }, maxIdx[2] = { -2, -2 };
    cv::minMaxIdx(src, &minVal, &maxVal, minIdx, maxIdx, mask);
    EXPECT_EQ(0, minIdx[0]);
    EXPECT_EQ(14, minIdx[1]);
    EXPECT_EQ(0, maxIdx[0]);
    EXPECT_EQ(14, maxIdx[1]);
}

TEST(Core_MinMaxIdx, MatND)
{
    const int shape[3] = {5,5,3};
    cv::Mat src = cv::Mat(3, shape, CV_8UC1);
    src.setTo(1);
    src.data[1] = 0;
    src.data[5*5*3-2] = 2;

    int minIdx[3];
    int maxIdx[3];
    double minVal, maxVal;

    cv::minMaxIdx(src, &minVal, &maxVal, minIdx, maxIdx);

    EXPECT_EQ(0, minVal);
    EXPECT_EQ(2, maxVal);

    EXPECT_EQ(0, minIdx[0]);
    EXPECT_EQ(0, minIdx[1]);
    EXPECT_EQ(1, minIdx[2]);

    EXPECT_EQ(4, maxIdx[0]);
    EXPECT_EQ(4, maxIdx[1]);
    EXPECT_EQ(1, maxIdx[2]);
}

TEST(Core_MinMaxIdx, Mat1D_second_index)
{
    const int sz = 5;
    Mat src(1, &sz, CV_32FC1, Scalar(0));
    src.at<float>(1) = -4.f;
    src.at<float>(3) = 9.f;

    int minIdx[2] = {77, 77}, maxIdx[2] = {77, 77};
    cv::minMaxIdx(src, NULL, NULL, minIdx, maxIdx);
    EXPECT_EQ(1, minIdx[0]); EXPECT_EQ(0, minIdx[1]);
    EXPECT_EQ(3, maxIdx[0]); EXPECT_EQ(0, maxIdx[1]);

    Mat mask(1, &sz, CV_8UC1, Scalar(0));
    Point minLoc, maxLoc;
    cv::minMaxLoc(src, NULL, NULL, &minLoc, &maxLoc, mask);
    EXPECT_EQ(Point(-1, -1), minLoc);
    EXPECT_EQ(Point(-1, -1), maxLoc);

    UMat usrc = src.getUMat(ACCESS_READ);
    int uminIdx[2] = {77, 77}, umaxIdx[2] = {77, 77};
    cv::minMaxIdx(usrc, NULL, NULL, uminIdx, umaxIdx);
    EXPECT_EQ(1, uminIdx[0]); EXPECT_EQ(0, uminIdx[1]);
    EXPECT_EQ(3, umaxIdx[0]); EXPECT_EQ(0, umaxIdx[1]);
}

TEST(Core_MinMaxIdx, empty_mask)
{
    const int depths[] = {CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F};
    for (int depth : depths)
    {
        SCOPED_TRACE(cv::format("depth=%d", depth));
        Mat src(4, 5, depth, Scalar(3)), mask(4, 5, CV_8U, Scalar(0));
        double minVal = -1, maxVal = -1;
        int minIdx[2] = {77, 77}, maxIdx[2] = {77, 77};
        cv::minMaxIdx(src, &minVal, &maxVal, minIdx, maxIdx, mask);
        EXPECT_EQ(0, minVal);
        EXPECT_EQ(0, maxVal);
        EXPECT_EQ(-1, minIdx[0]); EXPECT_EQ(-1, minIdx[1]);
        EXPECT_EQ(-1, maxIdx[0]); EXPECT_EQ(-1, maxIdx[1]);
    }

    // one depth per RVV helper: ReadTwice (CV_8U) and ReadOnce (CV_32F)
    const int sz[3] = {2, 3, 4};
    const int nd_depths[] = {CV_8U, CV_32F};
    for (int depth : nd_depths)
    {
        SCOPED_TRACE(cv::format("depth=%d", depth));
        Mat src(3, sz, depth, Scalar(3)), mask(3, sz, CV_8U, Scalar(0));
        int minIdx[3] = {77, 77, 77}, maxIdx[3] = {77, 77, 77};
        cv::minMaxIdx(src, NULL, NULL, minIdx, maxIdx, mask);
        for (int i = 0; i < 3; i++)
        {
            EXPECT_EQ(-1, minIdx[i]);
            EXPECT_EQ(-1, maxIdx[i]);
        }
    }
}

TEST(Core_MinMaxIdx, all_values_at_type_limit)
{
    const double inf = std::numeric_limits<double>::infinity();
    const struct { int depth; double v; } cases[] = {
        {CV_32S, INT_MAX}, {CV_32S, INT_MIN},
        {CV_32F, inf}, {CV_32F, -inf}, {CV_64F, inf}, {CV_64F, -inf}};
    for (const auto& c : cases)
    {
        SCOPED_TRACE(cv::format("depth=%d v=%g", c.depth, c.v));
        Mat src(2, 3, c.depth, Scalar(c.v));
        double minVal = 0, maxVal = 0;
        int minIdx[2] = {77, 77}, maxIdx[2] = {77, 77};
        cv::minMaxIdx(src, &minVal, &maxVal, minIdx, maxIdx);
        EXPECT_EQ(c.v, minVal);
        EXPECT_EQ(c.v, maxVal);
        EXPECT_EQ(0, minIdx[0]); EXPECT_EQ(0, minIdx[1]);
        EXPECT_EQ(0, maxIdx[0]); EXPECT_EQ(0, maxIdx[1]);
    }
}

TEST(Core_Set, regression_11044)
{
    Mat testFloat(Size(3, 3), CV_32FC1);
    Mat testDouble(Size(3, 3), CV_64FC1);

    testFloat.setTo(1);
    EXPECT_EQ(1, testFloat.at<float>(0,0));
    testFloat.setTo(std::numeric_limits<float>::infinity());
    EXPECT_EQ(std::numeric_limits<float>::infinity(), testFloat.at<float>(0, 0));
    testFloat.setTo(1);
    EXPECT_EQ(1, testFloat.at<float>(0, 0));
    testFloat.setTo(std::numeric_limits<double>::infinity());
    EXPECT_EQ(std::numeric_limits<float>::infinity(), testFloat.at<float>(0, 0));

    testDouble.setTo(1);
    EXPECT_EQ(1, testDouble.at<double>(0, 0));
    testDouble.setTo(std::numeric_limits<float>::infinity());
    EXPECT_EQ(std::numeric_limits<double>::infinity(), testDouble.at<double>(0, 0));
    testDouble.setTo(1);
    EXPECT_EQ(1, testDouble.at<double>(0, 0));
    testDouble.setTo(std::numeric_limits<double>::infinity());
    EXPECT_EQ(std::numeric_limits<double>::infinity(), testDouble.at<double>(0, 0));

    Mat testMask(Size(3, 3), CV_8UC1, Scalar(1));

    testFloat.setTo(1);
    EXPECT_EQ(1, testFloat.at<float>(0, 0));
    testFloat.setTo(std::numeric_limits<float>::infinity(), testMask);
    EXPECT_EQ(std::numeric_limits<float>::infinity(), testFloat.at<float>(0, 0));
    testFloat.setTo(1);
    EXPECT_EQ(1, testFloat.at<float>(0, 0));
    testFloat.setTo(std::numeric_limits<double>::infinity(), testMask);
    EXPECT_EQ(std::numeric_limits<float>::infinity(), testFloat.at<float>(0, 0));


    testDouble.setTo(1);
    EXPECT_EQ(1, testDouble.at<double>(0, 0));
    testDouble.setTo(std::numeric_limits<float>::infinity(), testMask);
    EXPECT_EQ(std::numeric_limits<double>::infinity(), testDouble.at<double>(0, 0));
    testDouble.setTo(1);
    EXPECT_EQ(1, testDouble.at<double>(0, 0));
    testDouble.setTo(std::numeric_limits<double>::infinity(), testMask);
    EXPECT_EQ(std::numeric_limits<double>::infinity(), testDouble.at<double>(0, 0));
}

TEST(Core_Norm, IPP_regression_NORM_L1_16UC3_small)
{
    int cn = 3;
    Size sz(9, 4);  // width < 16
    Mat a(sz, CV_MAKE_TYPE(CV_16U, cn), Scalar::all(1));
    Mat b(sz, CV_MAKE_TYPE(CV_16U, cn), Scalar::all(2));
    uchar mask_[9*4] = {
        255, 255, 255,   0, 255, 255,   0, 255,   0,
        0, 255,   0,   0, 255, 255, 255, 255,   0,
        0,   0,   0, 255,   0, 255,   0, 255, 255,
        0,   0, 255,   0, 255, 255, 255,   0, 255
    };
    Mat mask(sz, CV_8UC1, mask_);

    EXPECT_EQ((double)9*4*cn, cv::norm(a, b, NORM_L1)); // without mask, IPP works well
    EXPECT_EQ((double)20*cn, cv::norm(a, b, NORM_L1, mask));
}

TEST(Core_Norm, NORM_L2_8UC4)
{
    // Tests there is no integer overflow in norm computation for multiple channels.
    const int kSide = 100;
    cv::Mat4b a(kSide, kSide, cv::Scalar(255, 255, 255, 255));
    cv::Mat4b b = cv::Mat4b::zeros(kSide, kSide);
    const double kNorm = 2.*kSide*255.;
    EXPECT_EQ(kNorm, cv::norm(a, b, NORM_L2));
}

// cv_abs() must return the magnitude for every input, including the lowest value of each signed
// type, where the magnitude is not representable in that type and std::abs() is undefined.
TEST(Core_CvAbs, lowest_signed_values)
{
    EXPECT_EQ((unsigned)INT_MAX + 1u, cv_abs(INT_MIN));
    EXPECT_EQ((unsigned)INT_MAX,      cv_abs(INT_MAX));
    EXPECT_EQ(1u,                     cv_abs(-1));

    EXPECT_EQ((uint64)LLONG_MAX + 1ull, cv_abs((int64)LLONG_MIN));
    EXPECT_EQ((uint64)LLONG_MAX,        cv_abs((int64)LLONG_MAX));
    EXPECT_EQ(1ull,                     cv_abs((int64)-1));
}

// cv_absdiff() on int64 must return the exact distance, even when it does not fit in int64.
TEST(Core_CvAbsDiff, int64_full_range)
{
    EXPECT_EQ((uint64)ULLONG_MAX, cv_absdiff((int64)LLONG_MAX, (int64)LLONG_MIN));
    EXPECT_EQ((uint64)ULLONG_MAX, cv_absdiff((int64)LLONG_MIN, (int64)LLONG_MAX));
    EXPECT_EQ(3ull,               cv_absdiff((int64)-1, (int64)2));
}

// norm(a, b) on CV_64S must not overflow when |a - b| is larger than INT64_MAX.
TEST(Core_Norm, diff_64S_beyond_int64_range)
{
    for (int len : {1, 7, 64})
    {
        Mat a(1, len, CV_64S, Scalar(5e18));
        Mat b(1, len, CV_64S, Scalar(-5e18));
        Mat mask(1, len, CV_8U, Scalar(255));

        EXPECT_EQ(1e19,       cv::norm(a, b, NORM_INF))       << "length " << len;
        EXPECT_EQ(1e19,       cv::norm(a, b, NORM_INF, mask)) << "length " << len << ", masked";
        EXPECT_EQ(len * 1e19, cv::norm(a, b, NORM_L1))        << "length " << len;
        EXPECT_EQ(len * 1e19, cv::norm(a, b, NORM_L1, mask))  << "length " << len << ", masked";
    }
}

// An L1 norm is a sum of magnitudes: never negative, and never dependent on the array length.
// Checked over both signed integer depths, masked and unmasked, at lengths straddling the vector
// width so the body, the tail and the two together are covered.
typedef testing::TestWithParam< tuple<int, int64_t, int, bool> > Core_NormL1_Signed;

TEST_P(Core_NormL1_Signed, exact_and_non_negative)
{
    const int     depth  = get<0>(GetParam());
    const int64_t value  = get<1>(GetParam());
    const int     len    = get<2>(GetParam());
    const bool    masked = get<3>(GetParam());

    if (depth == CV_32S && (value < INT_MIN || value > INT_MAX))
        throw SkipTestException("value is out of int32 range");

    Mat src(1, len, depth);
    for (int i = 0; i < len; i++)
    {
        if (depth == CV_32S)
            src.ptr<int>(0)[i] = (int)value;
        else
            src.ptr<int64_t>(0)[i] = value;
    }
    Mat mask = masked ? Mat(1, len, CV_8U, Scalar(255)) : Mat();

    const double got = cv::norm(src, NORM_L1, mask);
    // |value| and the total are both below 2^53 for the values used here, so this is exact
    const double expected = (double)len * std::abs((double)value);

    EXPECT_GE(got, 0.0) << "an L1 norm cannot be negative";
    EXPECT_EQ(expected, got)
        << "depth " << depth << ", value " << value << ", length " << len
        << (masked ? ", masked" : "");
}

INSTANTIATE_TEST_CASE_P(/**/, Core_NormL1_Signed,
    testing::Combine(
        testing::Values(CV_32S, CV_64S),
        testing::Values((int64_t)INT_MIN, (int64_t)INT_MAX, (int64_t)16777217,
                        (int64_t)1073741825, (int64_t)-1073741825, (int64_t)1000,
                        -(1LL << 52), (1LL << 52)),
        testing::Values(1, 7, 8, 15, 16, 17, 33, 127),
        testing::Bool()));

// norm on the fp8 depths, compared with the same values in CV_32F
typedef testing::TestWithParam< tuple<int, int> > Core_Norm_FP8;

TEST_P(Core_Norm_FP8, accuracy)
{
    const int depth = get<0>(GetParam());
    const int normType = get<1>(GetParam());
    // every value is exact in both fp8 formats, but some differences are not (7 - 0.125 = 6.875)
    float va[] = { 1.f, -2.f, 3.5f, 0.5f, 7.f, -0.25f };
    float vb[] = { 0.25f, 1.f, -3.f, 0.5f, 0.125f, -6.f };
    uchar vm[] = { 1, 0, 1, 1, 1, 0 };
    Mat a32f(2, 3, CV_32F, va), b32f(2, 3, CV_32F, vb), mask(2, 3, CV_8U, vm), a, b;
    a32f.convertTo(a, depth);
    b32f.convertTo(b, depth);

    // EXPECT_DOUBLE_EQ: with IPP, the CV_32F NORM_L2SQR reference is computed as (NORM_L2)^2,
    // which can be off by 1 ulp
    EXPECT_DOUBLE_EQ(cv::norm(a32f, normType), cv::norm(a, normType));
    EXPECT_DOUBLE_EQ(cv::norm(a32f, b32f, normType), cv::norm(a, b, normType));
    EXPECT_DOUBLE_EQ(cv::norm(a32f, normType, mask), cv::norm(a, normType, mask));
}

INSTANTIATE_TEST_CASE_P(/**/, Core_Norm_FP8, testing::Combine(
    testing::Values(CV_8F_E4M3FN, CV_8F_E4M3FNUZ),
    testing::Values(NORM_INF, NORM_L1, NORM_L2, NORM_L2SQR)));

TEST(Core_Norm, NORM_L2SQR_16SC4_large)
{
    const int sizes[] = {1, 116, 40};
    Mat src(3, sizes, CV_16SC4, Scalar::all(16384));
    const double expected = static_cast<double>(src.total()) * src.channels() * 16384.0 * 16384.0;
    EXPECT_EQ(expected, cv::norm(src, NORM_L2SQR));
}

TEST(Core_Norm, NORM_L2SQR_16S_min_value)
{
    // (-32768)^2 + (-32768)^2 does not fit into int32
    for (int cn = 1; cn <= 4; cn++)
    {
        Mat src(4, 64, CV_16SC(cn), Scalar::all(SHRT_MIN));
        const double expected = static_cast<double>(src.total()) * cn * 32768.0 * 32768.0;
        EXPECT_EQ(expected, cv::norm(src, NORM_L2SQR)) << "cn=" << cn;
        EXPECT_EQ(std::sqrt(expected), cv::norm(src, NORM_L2)) << "cn=" << cn;
    }
}

TEST(Core_Norm, NORM_L2SQR_32S_min_value)
{
    // INT_MIN^2 + INT_MIN^2 does not fit into int64
    for (int cn = 1; cn <= 4; cn++)
    {
        Mat src(4, 64, CV_32SC(cn), Scalar::all(INT_MIN));
        const double expected = static_cast<double>(src.total()) * cn * 2147483648.0 * 2147483648.0;
        EXPECT_EQ(expected, cv::norm(src, NORM_L2SQR)) << "cn=" << cn;
        EXPECT_EQ(std::sqrt(expected), cv::norm(src, NORM_L2)) << "cn=" << cn;
    }
}

// sum and mean on the fp8 depths, compared with the same values in CV_32F
class Core_Sum_FP8 : public testing::TestWithParam< tuple<int, int, int> >
{
public:
    int len;
    Mat a32f, a;

    void SetUp()
    {
        const int depth = get<0>(GetParam());
        const int cn = get<1>(GetParam());
        len = get<2>(GetParam());
        const float vals[] = { 1.f, -2.f, 3.5f, 0.5f, 7.f, -0.25f };   // exact in both fp8 formats

        a32f.create(1, len, CV_MAKETYPE(CV_32F, cn));
        for (int i = 0; i < len * cn; i++)
            a32f.ptr<float>()[i] = vals[i % 6];
        a32f.convertTo(a, depth);
    }
};

TEST_P(Core_Sum_FP8, sum)
{
    EXPECT_EQ(cv::sum(a32f), cv::sum(a));
}

TEST_P(Core_Sum_FP8, mean)
{
    EXPECT_EQ(cv::mean(a32f), cv::mean(a));
}

TEST_P(Core_Sum_FP8, mean_mask)
{
    // every third element is left out, so the mean divides by the selected count
    Mat mask(1, len, CV_8U);
    for (int i = 0; i < len; i++)
        mask.at<uchar>(i) = i % 3 != 0;
    EXPECT_EQ(cv::mean(a32f, mask), cv::mean(a, mask));
}

// (1 << 15) + 1 needs a second block, so the float total gets moved to the result and reset
INSTANTIATE_TEST_CASE_P(/**/, Core_Sum_FP8, testing::Combine(
    testing::Values(CV_8F_E4M3FN, CV_8F_E4M3FNUZ),
    testing::Range(1, 5),
    testing::Values(37, (1 << 15) + 1)));

// cv::sum() returns doubles, so a CV_32U or CV_32S array whose total exceeds the 32-bit range must
// still come back exact. The scalar step of the accumulation adds four elements to each other in
// the source type before reaching the double accumulator, so large values used to wrap - silently
// for CV_32U, and as signed overflow for CV_32S (8 x INT_MAX came back as -8).
typedef testing::TestWithParam< tuple<int, int, int> > Core_SumWide;

TEST_P(Core_SumWide, no_32bit_wraparound)
{
    const int depth = get<0>(GetParam());
    const int cn    = get<1>(GetParam());
    const int len   = get<2>(GetParam());
    const double value = (depth == CV_32U) ? 4294967295.0 : 2147483647.0;

    Mat flat(1, len * cn, depth, Scalar(value));   // Scalar::all() caps at 4 channels
    Mat src = flat.reshape(cn);

    const Scalar got = cv::sum(src);
    const double expected = (double)len * value;
    for (int c = 0; c < cn; c++)
        EXPECT_DOUBLE_EQ(expected, got[c])
            << "depth " << depth << ", channels " << cn << ", length " << len << ", channel " << c;
}

INSTANTIATE_TEST_CASE_P(/**/, Core_SumWide,
    testing::Combine(
        testing::Values(CV_32U, CV_32S),
        testing::Values(1, 2, 3, 4),
        testing::Values(4, 127)));

// Floating-point sources with values far outside of the destination integer range must saturate,
// in the vector body as well as in the scalar tail (see cvRound(), saturate_cast<>).
template<typename ST, typename DT> static void checkConvertToOverflow(int sdepth, int ddepth)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double vals[] =
    {
        1e10, -1e10, 3e9, -3e9, 2147483647.5, -2147483648.5, inf, -inf, 65535.4, 65535.6, -1.5, 40000,
        200.5, 201.5, -200.5, 0, 1e30, -1e30, 2.5, 3.5, 4294967295., 1e19, 9223372036854775808., -9223372036854775808.
    };
    const int nvals = (int)(sizeof(vals)/sizeof(vals[0]));
    const int rows = 3, cols = 67;   // 67: not a multiple of any vector width => both the body and the tail are used
    Mat src(rows, cols, sdepth), ref(rows, cols, ddepth);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
        {
            ST v = (ST)vals[(r*cols + c) % nvals];
            src.at<ST>(r, c) = v;
            ref.at<DT>(r, c) = saturate_cast<DT>(v);
        }
    Mat dst;
    src.convertTo(dst, ddepth);
    ASSERT_EQ(ddepth, dst.depth());
    int nerrs = 0;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
        {
            double v = vals[(r*cols + c) % nvals];
            DT d = dst.at<DT>(r, c), rf = ref.at<DT>(r, c);
            bool ok = d == rf;
            // the extreme inputs (+-1e30, +-inf) must land on the type limits; for int <- float the
            // positive limit is platform-dependent (INT_MAX or 2147483520, see the cvRound() documentation)
            if (v >= 1e29)
            {
                if (sizeof(DT) == 4 && std::numeric_limits<DT>::is_signed && sizeof(ST) == 4)
                    ok = ok && (double)d >= 2147483520.;
                else
                    ok = ok && d == std::numeric_limits<DT>::max();
            }
            else if (v <= -1e29)
                ok = ok && d == std::numeric_limits<DT>::lowest();
            if (!ok && nerrs++ < 10)
                ADD_FAILURE() << "sdepth=" << sdepth << " ddepth=" << ddepth << " (" << r << "," << c << "): src=" << std::setprecision(17) << v
                              << " -> " << (double)d << ", expected " << (double)rf;
        }
    EXPECT_EQ(0, nerrs);
}

TEST(Core_ConvertTo, float_overflow_saturation)
{
    checkConvertToOverflow<float, uchar>(CV_32F, CV_8U);
    checkConvertToOverflow<float, schar>(CV_32F, CV_8S);
    checkConvertToOverflow<float, ushort>(CV_32F, CV_16U);
    checkConvertToOverflow<float, short>(CV_32F, CV_16S);
    checkConvertToOverflow<float, int>(CV_32F, CV_32S);
    checkConvertToOverflow<float, unsigned>(CV_32F, CV_32U);
    checkConvertToOverflow<float, int64>(CV_32F, CV_64S);
    checkConvertToOverflow<float, uint64>(CV_32F, CV_64U);
    checkConvertToOverflow<double, uchar>(CV_64F, CV_8U);
    checkConvertToOverflow<double, schar>(CV_64F, CV_8S);
    checkConvertToOverflow<double, ushort>(CV_64F, CV_16U);
    checkConvertToOverflow<double, short>(CV_64F, CV_16S);
    checkConvertToOverflow<double, int>(CV_64F, CV_32S);
    checkConvertToOverflow<double, unsigned>(CV_64F, CV_32U);
    checkConvertToOverflow<double, int64>(CV_64F, CV_64S);
    checkConvertToOverflow<double, uint64>(CV_64F, CV_64U);
}

// Narrowing a 64-bit or 32-bit-unsigned array must SATURATE, and identically at every dispatch
// level. The vectorized path narrows through a 32-bit intermediate, and v_pack() truncates at
// 64->32 (unlike the narrower widths, which saturate), so an unclamped value used to wrap before
// the final saturating step ever saw it - turning 4294967295 into 0 rather than 255. Only the
// vector loop was affected, so the single element result is the reference. 127 elements covers
// both the vector body and an odd tail.
typedef testing::TestWithParam< tuple<int, int, double> > Core_ConvertToSaturate;

TEST_P(Core_ConvertToSaturate, length_independent)
{
    const int srcDepth = get<0>(GetParam());
    const int dstDepth = get<1>(GetParam());
    const double value = get<2>(GetParam());
    const int N = 127;

    Mat one64(1, 1, CV_64F, Scalar(value));
    Mat one; one64.convertTo(one, srcDepth);
    Mat oneDst; one.convertTo(oneDst, dstDepth);
    Mat ref; oneDst.convertTo(ref, CV_64F);
    const double expected = ref.at<double>(0, 0);

    Mat src64(1, N, CV_64F, Scalar(value));
    Mat src; src64.convertTo(src, srcDepth);
    Mat dst; src.convertTo(dst, dstDepth);
    Mat got; dst.convertTo(got, CV_64F);

    for (int i = 0; i < N; i++)
        ASSERT_EQ(expected, got.at<double>(0, i)) << "index " << i;
}

INSTANTIATE_TEST_CASE_P(From32U, Core_ConvertToSaturate,
    testing::Combine(
        testing::Values(CV_32U),
        testing::Values(CV_8U, CV_8S, CV_16U, CV_16S, CV_32S),
        testing::Values(4294967295.0, 2147483648.0, 70000.0, 65536.0, 300.0)));

// The 64-bit sources additionally carry values at opposite ends of the 64-bit range: a clamp built
// on the 64-bit ordering compares gets those wrong at the SSE and NEON baselines, where v_gt is
// the sign of a subtraction that overflows. They are not crossed with the CV_32U source, where
// they would only exercise the double -> CV_32U conversion rather than the narrowing under test.
INSTANTIATE_TEST_CASE_P(From64, Core_ConvertToSaturate,
    testing::Combine(
        testing::Values(CV_64U, CV_64S),
        testing::Values(CV_8U, CV_8S, CV_16U, CV_16S, CV_32S),
        testing::Values(4294967295.0, 2147483648.0, 65536.0, 300.0,
                        -9223372036854775808.0, 9223372036854775807.0,
                        -2147483649.0, -2147483648.0, -1.0)));

// Converting from CV_32U must hold two properties, for every value and every array length:
//   - the result is never negative, because the source is unsigned;
//   - a destination that can represent the value exactly does so, which among the destinations
//     covered here means CV_64F.
// Both the plain and the scaled (alpha/beta) conversion paths are checked, since they are separate
// implementations. Lengths straddle the vector width so that the vectorized body, the scalar tail
// and the two together are all exercised.
typedef testing::TestWithParam< tuple<int, unsigned, int, bool> > Core_ConvertFrom32U;

TEST_P(Core_ConvertFrom32U, exact_and_unsigned)
{
    const int      dstDepth = get<0>(GetParam());
    const unsigned value    = get<1>(GetParam());
    const int      len      = get<2>(GetParam());
    const bool     scaled   = get<3>(GetParam());

    // alpha of exactly 1 with beta 0 is treated as "no scale" and routes to getConvertFunc(), so the
    // scaled arm has to use a real scale factor to reach getConvertScaleFunc() at all
    const double alpha = scaled ? 2.0 : 1.0;

    Mat src(1, len, CV_32U, Scalar(value));
    Mat dst;
    if (scaled)
        src.convertTo(dst, dstDepth, alpha, 0.0);
    else
        src.convertTo(dst, dstDepth);
    Mat got; dst.convertTo(got, CV_64F);

    for (int i = 0; i < len; i++)
    {
        SCOPED_TRACE(cv::format("dstDepth=%d value=%u len=%d scaled=%d i=%d",
                                dstDepth, value, len, (int)scaled, i));
        EXPECT_GE(got.at<double>(0, i), 0.0) << "an unsigned source cannot convert to a negative";
        if (dstDepth == CV_64F)
        {
            // alpha * value stays below 2^53 for every value used here, so this is exact
            EXPECT_EQ(alpha * (double)value, got.at<double>(0, i));
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_ConvertFrom32U,
    testing::Combine(
        testing::Values(CV_64F, CV_16BF, CV_16F, CV_32F),
        testing::Values(0u, 1u, 16777217u, 2147483647u, 2147483648u, 3000000000u, 4294967295u),
        testing::Values(1, 7, 8, 127),
        testing::Bool()));

// Converting from CV_64U must hold, for every value and every array length:
//   - the result is never negative, because the source is unsigned;
//   - an integer destination saturates at its own maximum rather than wrapping.
// CV_64U is the only unsigned depth whose whole range does not fit in the signed type of the same
// width, so it is the one where treating the bit pattern as signed goes unnoticed until the top bit
// is set. Lengths straddle the vector width so the body, the tail and the two together are covered.
typedef testing::TestWithParam< tuple<int, int> > Core_ConvertFrom64U;

TEST_P(Core_ConvertFrom64U, exact_and_unsigned)
{
    const int dstDepth = get<0>(GetParam());
    const int len      = get<1>(GetParam());
    const uint64_t vals[] = { 0ull, 1ull, (1ull << 62), (1ull << 63), (1ull << 63) + 1,
                              (1ull << 63) + 1025,   // rounds differently if the conversion rounds twice
                              0xFFFFFFFFFFFFFFFFull };

    for (uint64_t v : vals)
    {
        Mat src(1, len, CV_64U);
        for (int i = 0; i < len; i++)
            src.ptr<uint64_t>(0)[i] = v;
        Mat dst; src.convertTo(dst, dstDepth);

        for (int i = 0; i < len; i++)
        {
            SCOPED_TRACE(cv::format("dstDepth=%d value=%llu len=%d i=%d",
                                    dstDepth, (unsigned long long)v, len, i));
            switch (dstDepth)
            {
            case CV_64S:
                EXPECT_EQ(saturate_cast<int64_t>(v), dst.ptr<int64_t>(0)[i]);
                break;
            case CV_64F:
                EXPECT_EQ((double)v, dst.ptr<double>(0)[i]);
                break;
            case CV_32F:
                EXPECT_GE(dst.ptr<float>(0)[i], 0.0f);
                EXPECT_EQ((float)v, dst.ptr<float>(0)[i]);
                break;
            case CV_16F:
                EXPECT_GE((float)dst.ptr<hfloat>(0)[i], 0.0f);
                break;
            case CV_16BF:
                EXPECT_GE((float)dst.ptr<bfloat>(0)[i], 0.0f);
                break;
            default:
                break;
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_ConvertFrom64U,
    testing::Combine(
        testing::Values(CV_64S, CV_64F, CV_32F, CV_16F, CV_16BF),
        testing::Values(1, 7, 8, 127)));

// Converting floating-point depths to 64-bit integer depths (CV_64U, CV_64S) must preserve the full
// 64-bit destination range without truncating to 32 bits on the vector path, across lengths that
// straddle the vector width.
typedef testing::TestWithParam< tuple<int, int, int> > Core_ConvertTo64Int;

TEST_P(Core_ConvertTo64Int, preserves_range_across_lengths)
{
    const int srcDepth = get<0>(GetParam());
    const int dstDepth = get<1>(GetParam());
    const int len      = get<2>(GetParam());

    const double vals[] = { -4000000000.0, -2147483648.0, -1.0, 0.0, 1.0, 1000.0, 2147483647.0, 2147483648.0, 4000000000.0 };

    for (double v : vals)
    {
        Mat src(1, len, srcDepth, Scalar(v));
        Mat dst;
        src.convertTo(dst, dstDepth);

        for (int i = 0; i < len; i++)
        {
            SCOPED_TRACE(cv::format("srcDepth=%d dstDepth=%d value=%f len=%d i=%d",
                                    srcDepth, dstDepth, v, len, i));
            const float fv = static_cast<float>(v);
            if (dstDepth == CV_64U)
            {
                uint64_t expected = saturate_cast<uint64_t>(srcDepth == CV_16BF ? (float)(bfloat)fv : (float)(hfloat)fv);
                EXPECT_EQ(expected, dst.ptr<uint64_t>(0)[i]);
            }
            else // CV_64S
            {
                int64_t expected = saturate_cast<int64_t>(srcDepth == CV_16BF ? (float)(bfloat)fv : (float)(hfloat)fv);
                EXPECT_EQ(expected, dst.ptr<int64_t>(0)[i]);
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_ConvertTo64Int,
    testing::Combine(
        testing::Values(CV_16BF, CV_16F),
        testing::Values(CV_64U, CV_64S),
        testing::Values(1, 4, 7, 8, 9, 32, 127)));

// absdiff keeps the signed depth, so the result has to be the magnitude clamped into that depth:
// never negative, and saturating at the depth's maximum when |a - b| does not fit. Checked across
// the signed depths, at lengths straddling the vector width.
typedef testing::TestWithParam< tuple<int, int> > Core_AbsdiffSigned;

TEST_P(Core_AbsdiffSigned, saturates_and_is_non_negative)
{
    const int depth = get<0>(GetParam());
    const int len   = get<1>(GetParam());

    // the two extremes of the depth, whose difference overflows it
    double lo = 0, hi = 0;
    switch (depth)
    {
    case CV_8S:  lo = SCHAR_MIN; hi = SCHAR_MAX; break;
    case CV_16S: lo = SHRT_MIN;  hi = SHRT_MAX;  break;
    case CV_32S: lo = INT_MIN;   hi = INT_MAX;   break;
    case CV_64S: lo = (double)LLONG_MIN; hi = (double)LLONG_MAX; break;
    default: FAIL() << "unhandled depth";
    }

    const std::pair<double, double> pairs[] = { {lo, hi}, {lo, 0}, {hi, lo}, {-1, hi} };
    for (auto pr : pairs)
    {
        Mat a(1, len, depth, Scalar(pr.first)), b(1, len, depth, Scalar(pr.second));
        Mat d; cv::absdiff(a, b, d);
        ASSERT_EQ(depth, d.depth()) << "absdiff keeps the input depth";

        for (int i = 0; i < len; i++)
        {
            SCOPED_TRACE(cv::format("depth=%d a=%.17g b=%.17g len=%d i=%d",
                                    depth, pr.first, pr.second, len, i));
            const double got = (depth == CV_64S) ? (double)d.ptr<int64_t>(0)[i]
                             : (depth == CV_32S) ? (double)d.ptr<int>(0)[i]
                             : (depth == CV_16S) ? (double)d.ptr<short>(0)[i]
                                                 : (double)d.ptr<schar>(0)[i];
            EXPECT_GE(got, 0.0) << "an absolute difference cannot be negative";
            EXPECT_EQ(hi, got) << "|a - b| exceeds the depth, so it must saturate at its maximum";
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_AbsdiffSigned,
    testing::Combine(
        testing::Values(CV_8S, CV_16S, CV_32S, CV_64S),
        testing::Values(1, 7, 8, 127)));

// The mean of equal elements is that element, whatever the depth or the array length. For the
// 64-bit depths the sum feeding cv::mean accumulated in the source type, so four elements were
// added together before the double accumulator saw them, and large values wrapped - the mean of
// INT64_MAX came back as -1. meanStdDev, which accumulates in double, was already right, so the
// two disagreed on the same array. Lengths straddle the unrolled step.
typedef testing::TestWithParam<int> Core_MeanWide;

// Fills len elements with v, then checks mean() and meanStdDev() both return it exactly. The value
// is passed in its own type throughout: a double -> integer cast is undefined once the value leaves
// the integer's range, which would test the harness rather than the library.
template<typename T> static void checkMeanOf(int depth, int len, T v)
{
    Mat src(1, len, depth);
    for (int i = 0; i < len; i++)
        src.ptr<T>(0)[i] = v;

    SCOPED_TRACE(cv::format("depth=%d len=%d v=%.17g", depth, len, (double)v));
    EXPECT_EQ((double)v, cv::mean(src)[0]);
    // cv::sum shares the kernel changed here, so cover it directly rather than only through mean.
    EXPECT_DOUBLE_EQ((double)v * len, cv::sum(src)[0]);

    Scalar mu, sd;
    cv::meanStdDev(src, mu, sd);
    EXPECT_EQ((double)v, mu[0]) << "meanStdDev must agree with mean";
    EXPECT_EQ(0.0, sd[0])       << "equal elements have no deviation";
}

TEST_P(Core_MeanWide, equal_elements_give_that_element)
{
    const int len = GetParam();

    checkMeanOf<unsigned>(CV_32U, len, 0u);
    checkMeanOf<unsigned>(CV_32U, len, 2147483648u);
    checkMeanOf<unsigned>(CV_32U, len, UINT_MAX);

    checkMeanOf<int>(CV_32S, len, 0);
    checkMeanOf<int>(CV_32S, len, INT_MAX);
    checkMeanOf<int>(CV_32S, len, INT_MIN);

    checkMeanOf<uint64_t>(CV_64U, len, 0ull);
    checkMeanOf<uint64_t>(CV_64U, len, 1ull << 62);
    checkMeanOf<uint64_t>(CV_64U, len, 1ull << 63);
    checkMeanOf<uint64_t>(CV_64U, len, UINT64_MAX);

    checkMeanOf<int64_t>(CV_64S, len, 0ll);
    checkMeanOf<int64_t>(CV_64S, len, 1ll << 62);
    checkMeanOf<int64_t>(CV_64S, len, INT64_MAX);
    checkMeanOf<int64_t>(CV_64S, len, INT64_MIN);
}

INSTANTIATE_TEST_CASE_P(/**/, Core_MeanWide, testing::Values(1, 7, 8, 127));

TEST(Core_ConvertTo, regression_12121)
{
    {
        Mat src(4, 64, CV_32SC1, Scalar(-1));
        Mat dst;
        src.convertTo(dst, CV_8U);
        EXPECT_EQ(0, dst.at<uchar>(0, 0)) << "src=" << src.at<int>(0, 0);
    }

    {
        Mat src(4, 64, CV_32SC1, Scalar(INT_MIN));
        Mat dst;
        src.convertTo(dst, CV_8U);
        EXPECT_EQ(0, dst.at<uchar>(0, 0)) << "src=" << src.at<int>(0, 0);
    }

    {
        Mat src(4, 64, CV_32SC1, Scalar(INT_MIN + 32767));
        Mat dst;
        src.convertTo(dst, CV_8U);
        EXPECT_EQ(0, dst.at<uchar>(0, 0)) << "src=" << src.at<int>(0, 0);
    }

    {
        Mat src(4, 64, CV_32SC1, Scalar(INT_MIN + 32768));
        Mat dst;
        src.convertTo(dst, CV_8U);
        EXPECT_EQ(0, dst.at<uchar>(0, 0)) << "src=" << src.at<int>(0, 0);
    }

    {
        Mat src(4, 64, CV_32SC1, Scalar(32768));
        Mat dst;
        src.convertTo(dst, CV_8U);
        EXPECT_EQ(255, dst.at<uchar>(0, 0)) << "src=" << src.at<int>(0, 0);
    }

    {
        Mat src(4, 64, CV_32SC1, Scalar(INT_MIN));
        Mat dst;
        src.convertTo(dst, CV_16U);
        EXPECT_EQ(0, dst.at<ushort>(0, 0)) << "src=" << src.at<int>(0, 0);
    }

    {
        Mat src(4, 64, CV_32SC1, Scalar(INT_MIN + 32767));
        Mat dst;
        src.convertTo(dst, CV_16U);
        EXPECT_EQ(0, dst.at<ushort>(0, 0)) << "src=" << src.at<int>(0, 0);
    }

    {
        Mat src(4, 64, CV_32SC1, Scalar(INT_MIN + 32768));
        Mat dst;
        src.convertTo(dst, CV_16U);
        EXPECT_EQ(0, dst.at<ushort>(0, 0)) << "src=" << src.at<int>(0, 0);
    }

    {
        Mat src(4, 64, CV_32SC1, Scalar(65536));
        Mat dst;
        src.convertTo(dst, CV_16U);
        EXPECT_EQ(65535, dst.at<ushort>(0, 0)) << "src=" << src.at<int>(0, 0);
    }
}

// convertTo(CV_Bool) must treat -0.0 as zero for every floating-point depth
typedef testing::TestWithParam<perf::MatDepth> Core_ConvertTo_NegativeZeroToBool;

TEST_P(Core_ConvertTo_NegativeZeroToBool, accuracy)
{
    const int depth = GetParam();
    const float vals[] = { -0.f, 0.f, 1.f, -1.f, 0.5f, -0.5f };
    const uchar expected[] = { 0, 0, 1, 1, 1, 1 };
    Mat src32f(1, 6, CV_32F, (void*)vals);

    Mat src, dst;
    src32f.convertTo(src, depth);
    src.convertTo(dst, CV_Bool);
    ASSERT_EQ(CV_Bool, dst.type());
    for (int i = 0; i < 6; i++)
        EXPECT_EQ(expected[i], dst.at<uchar>(i)) << "i=" << i;
}

INSTANTIATE_TEST_CASE_P(/**/, Core_ConvertTo_NegativeZeroToBool,
    testing::Values(perf::MatDepth(CV_32F), CV_64F, CV_16F, CV_16BF, CV_8F_E4M3FN, CV_8F_E4M3FNUZ));

// cv::sum and cv::mean have had CV_8F kernels since those depths were added, but getSumSqrFunc
// held a null in both CV_8F slots, so cv::meanStdDev failed the CV_Assert(func != 0) on input
// the other two accepted. The lengths cross the 1 << 15 partial-sum block boundary, which is
// what exercises the matching blockSum flush in meanStdDev_.
typedef testing::TestWithParam< tuple<perf::MatDepth, int, int> > Core_MeanStdDev_FP8;

TEST_P(Core_MeanStdDev_FP8, matches_float_reference)
{
    const int depth = get<0>(GetParam());
    const int len   = get<1>(GetParam());
    const int cn    = get<2>(GetParam());
    SCOPED_TRACE(cv::format("len=%d cn=%d", len, cn));

    // every value is exactly representable in E4M3's 3-bit mantissa, so the CV_32F reference
    // holds the same numbers and any difference is accumulation, not rounding.
    const float pool[] = { 0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, -1.f, -2.5f, 4.f, 6.f };
    const int npool = (int)(sizeof(pool) / sizeof(pool[0]));

    cv::RNG& rng = cv::theRNG();
    Mat ref(1, len, CV_MAKETYPE(CV_32F, cn));
    Mat mask(1, len, CV_8U);
    for (int i = 0; i < len * cn; i++)
        ref.ptr<float>()[i] = pool[rng.uniform(0, npool)];
    for (int i = 0; i < len; i++)
        mask.data[i] = (uchar)(rng.uniform(0, 2) ? 255 : 0);

    Mat src;
    ref.convertTo(src, CV_MAKETYPE(depth, cn));

    // guard the premise: if the round trip is not exact the comparison below is meaningless
    Mat back;
    src.convertTo(back, CV_MAKETYPE(CV_32F, cn));
    ASSERT_EQ(0.0, cv::norm(ref, back, NORM_INF));

    Scalar m, s, mref, sref;
    ASSERT_NO_THROW(cv::meanStdDev(src, m, s));
    cv::meanStdDev(ref, mref, sref);
    for (int c = 0; c < cn; c++)
    {
        EXPECT_NEAR(mref[c], m[c], 1e-5) << "unmasked mean, channel " << c;
        EXPECT_NEAR(sref[c], s[c], 1e-5) << "unmasked stddev, channel " << c;
    }

    ASSERT_NO_THROW(cv::meanStdDev(src, m, s, mask));
    cv::meanStdDev(ref, mref, sref, mask);
    for (int c = 0; c < cn; c++)
    {
        EXPECT_NEAR(mref[c], m[c], 1e-5) << "masked mean, channel " << c;
        EXPECT_NEAR(sref[c], s[c], 1e-5) << "masked stddev, channel " << c;
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_MeanStdDev_FP8, testing::Combine(
    testing::Values(perf::MatDepth(CV_8F_E4M3FN), CV_8F_E4M3FNUZ),
    testing::Values(1, 7, 1000, (1 << 15) + 1),
    testing::Values(1, 2, 3, 4)));


TEST(Core_MeanStdDev, regression_multichannel)
{
    {
        uchar buf[] = { 1, 2, 3, 4, 5, 6, 7, 8,
                        3, 4, 5, 6, 7, 8, 9, 10 };
        double ref_buf[] = { 2., 3., 4., 5., 6., 7., 8., 9.,
                             1., 1., 1., 1., 1., 1., 1., 1. };
        Mat src(1, 2, CV_MAKETYPE(CV_8U, 8), buf);
        Mat ref_m(8, 1, CV_64FC1, ref_buf);
        Mat ref_sd(8, 1, CV_64FC1, ref_buf + 8);
        Mat dst_m, dst_sd;
        meanStdDev(src, dst_m, dst_sd);
        EXPECT_EQ(0, cv::norm(dst_m, ref_m, NORM_L1));
        EXPECT_EQ(0, cv::norm(dst_sd, ref_sd, NORM_L1));
    }
}

TEST(Core_MeanStdDev, bool_input)
{
    uchar src_buf[] = { 0, 1, 0, 255, 1, 0 };   // any non-zero byte means true
    Mat src(1, 6, CV_Bool, src_buf);

    EXPECT_EQ(0.5, cv::mean(src)[0]);

    Scalar m, sd;
    meanStdDev(src, m, sd);
    EXPECT_EQ(0.5, m[0]);
    EXPECT_EQ(0.5, sd[0]);

    Mat mask(1, 6, CV_8U, Scalar(1));
    EXPECT_THROW(cv::mean(src, mask), cv::Exception);
    EXPECT_THROW(meanStdDev(src, m, sd, mask), cv::Exception);
}

// Related issue : https://github.com/opencv/opencv/issues/26861
TEST(Core_MeanStdDevTest, LargeImage)
{
    applyTestTag(CV_TEST_TAG_VERYLONG);
    applyTestTag(CV_TEST_TAG_MEMORY_14GB);
    // (1<<16) * ((1<<15)+10) = ~2.147 billion
    cv::Mat largeImage = cv::Mat::ones((1 << 16), ((1 << 15) + 10), CV_8U);
    cv::Scalar mean, stddev;
    cv::meanStdDev(largeImage, mean, stddev);
    EXPECT_NEAR(mean[0], 1.0, 1e-5);
    EXPECT_NEAR(stddev[0], 0.0, 1e-5);
}

template <typename T> static inline
void testDivideInitData(Mat& src1, Mat& src2)
{
    CV_StaticAssert(std::numeric_limits<T>::is_integer, "");
    const static T src1_[] = {
         0,  0,  0,  0,
         8,  8,  8,  8,
        -8, -8, -8, -8
    };
    Mat(3, 4, traits::Type<T>::value, (void*)src1_).copyTo(src1);
    const static T src2_[] = {
        1, 2, 0, std::numeric_limits<T>::max(),
        1, 2, 0, std::numeric_limits<T>::max(),
        1, 2, 0, std::numeric_limits<T>::max(),
    };
    Mat(3, 4, traits::Type<T>::value, (void*)src2_).copyTo(src2);
}

template <typename T> static inline
void testDivideInitDataFloat(Mat& src1, Mat& src2)
{
    CV_StaticAssert(!std::numeric_limits<T>::is_integer, "");
    const static T src1_[] = {
         0,  0,  0,  0,
         8,  8,  8,  8,
        -8, -8, -8, -8
    };
    Mat(3, 4, traits::Type<T>::value, (void*)src1_).copyTo(src1);
    const static T src2_[] = {
        1, 2, 0, std::numeric_limits<T>::infinity(),
        1, 2, 0, std::numeric_limits<T>::infinity(),
        1, 2, 0, std::numeric_limits<T>::infinity(),
    };
    Mat(3, 4, traits::Type<T>::value, (void*)src2_).copyTo(src2);
}

template <> inline void testDivideInitData<float>(Mat& src1, Mat& src2) { testDivideInitDataFloat<float>(src1, src2); }
template <> inline void testDivideInitData<double>(Mat& src1, Mat& src2) { testDivideInitDataFloat<double>(src1, src2); }


template <typename T> static inline
void testDivideChecks(const Mat& dst)
{
    ASSERT_FALSE(dst.empty());
    CV_StaticAssert(std::numeric_limits<T>::is_integer, "");
    for (int y = 0; y < dst.rows; y++)
    {
        for (int x = 0; x < dst.cols; x++)
        {
            if ((x % 4) == 2)
            {
                EXPECT_EQ(0, dst.at<T>(y, x)) << "dst(" << y << ", " << x << ") = " << dst.at<T>(y, x);
            }
            else
            {
                EXPECT_TRUE(0 == cvIsNaN((double)dst.at<T>(y, x))) << "dst(" << y << ", " << x << ") = " << dst.at<T>(y, x);
                EXPECT_TRUE(0 == cvIsInf((double)dst.at<T>(y, x))) << "dst(" << y << ", " << x << ") = " << dst.at<T>(y, x);
            }
        }
    }
}

template <typename T> static inline
void testDivideChecksFP(const Mat& dst)
{
    ASSERT_FALSE(dst.empty());
    CV_StaticAssert(!std::numeric_limits<T>::is_integer, "");
    for (int y = 0; y < dst.rows; y++)
    {
        for (int x = 0; x < dst.cols; x++)
        {
            if ((y % 3) == 0 && (x % 4) == 2)
            {
                EXPECT_TRUE(cvIsNaN(dst.at<T>(y, x))) << "dst(" << y << ", " << x << ") = " << dst.at<T>(y, x);
            }
            else if ((x % 4) == 2)
            {
                EXPECT_TRUE(cvIsInf(dst.at<T>(y, x))) << "dst(" << y << ", " << x << ") = " << dst.at<T>(y, x);
            }
            else
            {
                EXPECT_FALSE(cvIsNaN(dst.at<T>(y, x))) << "dst(" << y << ", " << x << ") = " << dst.at<T>(y, x);
                EXPECT_FALSE(cvIsInf(dst.at<T>(y, x))) << "dst(" << y << ", " << x << ") = " << dst.at<T>(y, x);
            }
        }
    }
}

template <> inline void testDivideChecks<float>(const Mat& dst) { testDivideChecksFP<float>(dst); }
template <> inline void testDivideChecks<double>(const Mat& dst) { testDivideChecksFP<double>(dst); }


template <typename T> static inline
void testDivide(bool isUMat, double scale, bool largeSize, bool tailProcessing, bool roi)
{
    Mat src1, src2;
    testDivideInitData<T>(src1, src2);
    ASSERT_FALSE(src1.empty()); ASSERT_FALSE(src2.empty());

    if (largeSize)
    {
        repeat(src1.clone(), 1, 8, src1);
        repeat(src2.clone(), 1, 8, src2);
    }
    if (tailProcessing)
    {
        src1 = src1(Rect(0, 0, src1.cols - 1, src1.rows));
        src2 = src2(Rect(0, 0, src2.cols - 1, src2.rows));
    }
    if (!roi && tailProcessing)
    {
        src1 = src1.clone();
        src2 = src2.clone();
    }

    Mat dst;
    if (!isUMat)
    {
        cv::divide(src1, src2, dst, scale);
    }
    else
    {
        UMat usrc1, usrc2, udst;
        src1.copyTo(usrc1);
        src2.copyTo(usrc2);
        cv::divide(usrc1, usrc2, udst, scale);
        udst.copyTo(dst);
    }

    testDivideChecks<T>(dst);

    if (::testing::Test::HasFailure())
    {
        std::cout << "src1 = " << std::endl << src1 << std::endl;
        std::cout << "src2 = " << std::endl << src2 << std::endl;
        std::cout << "dst = " << std::endl << dst << std::endl;
    }
}

typedef tuple<bool, double, bool, bool, bool> DivideRulesParam;
typedef testing::TestWithParam<DivideRulesParam> Core_DivideRules;

TEST_P(Core_DivideRules, type_32s)
{
    DivideRulesParam param = GetParam();
    testDivide<int>(get<0>(param), get<1>(param), get<2>(param), get<3>(param), get<4>(param));
}
TEST_P(Core_DivideRules, type_16s)
{
    DivideRulesParam param = GetParam();
    testDivide<short>(get<0>(param), get<1>(param), get<2>(param), get<3>(param), get<4>(param));
}
TEST_P(Core_DivideRules, type_32f)
{
    DivideRulesParam param = GetParam();
    testDivide<float>(get<0>(param), get<1>(param), get<2>(param), get<3>(param), get<4>(param));
}
TEST_P(Core_DivideRules, type_64f)
{
    DivideRulesParam param = GetParam();
    testDivide<double>(get<0>(param), get<1>(param), get<2>(param), get<3>(param), get<4>(param));
}


INSTANTIATE_TEST_CASE_P(/* */, Core_DivideRules, testing::Combine(
/* isMat */     testing::Values(false),
/* scale */     testing::Values(1.0, 5.0),
/* largeSize */ testing::Bool(),
/* tail */      testing::Bool(),
/* roi */       testing::Bool()
));

INSTANTIATE_TEST_CASE_P(UMat, Core_DivideRules, testing::Combine(
/* isMat */     testing::Values(true),
/* scale */     testing::Values(1.0, 5.0),
/* largeSize */ testing::Bool(),
/* tail */      testing::Bool(),
/* roi */       testing::Bool()
));


TEST(Core_MinMaxIdx, rows_overflow)
{
    const int N = 65536 + 1;
    const int M = 1;
    {
        setRNGSeed(123);
        Mat m(N, M, CV_32FC1);
        randu(m, -100, 100);
        double minVal = 0, maxVal = 0;
        int minIdx[CV_MAX_DIM] = { 0 }, maxIdx[CV_MAX_DIM] = { 0 };
        cv::minMaxIdx(m, &minVal, &maxVal, minIdx, maxIdx);

        double minVal0 = 0, maxVal0 = 0;
        int minIdx0[CV_MAX_DIM] = { 0 }, maxIdx0[CV_MAX_DIM] = { 0 };
        cv::ipp::setUseIPP(false);
        cv::minMaxIdx(m, &minVal0, &maxVal0, minIdx0, maxIdx0);
        cv::ipp::setUseIPP(true);

        EXPECT_FALSE(fabs(minVal0 - minVal) > 1e-6 || fabs(maxVal0 - maxVal) > 1e-6) << "NxM=" << N << "x" << M <<
            "    min=" << minVal0 << " vs " <<  minVal <<
            "    max=" << maxVal0 << " vs " << maxVal;
    }
}

TEST(Core_Magnitude, regression_19506)
{
    for (int N = 1; N <= 64; ++N)
    {
        Mat a(1, N, CV_32FC1, Scalar::all(1e-20));
        Mat res;
        magnitude(a, a, res);
        EXPECT_LE(cvtest::norm(res, NORM_L1), 1e-15) << N;
    }
}

PARAM_TEST_CASE(Core_CartPolar_reverse, int, bool)
{
    int  depth;
    bool angleInDegrees;

    virtual void SetUp()
    {
        depth = GET_PARAM(0);
        angleInDegrees = GET_PARAM(1);
    }
};

TEST_P(Core_CartPolar_reverse, reverse)
{
    const int type = CV_MAKETYPE(depth, 1);
    cv::Mat A[2] = {cv::Mat(10, 10, type), cv::Mat(10, 10, type)};
    cv::Mat B[2], C[2];
    cv::UMat uA[2];
    cv::UMat uB[2];
    cv::UMat uC[2];

    for(int i = 0; i < 2; ++i)
    {
        cvtest::randUni(rng, A[i], Scalar::all(-1000), Scalar::all(1000));
        A[i].copyTo(uA[i]);
    }

    // Reverse
    cv::cartToPolar(A[0], A[1], B[0], B[1], angleInDegrees);
    cv::polarToCart(B[0], B[1], C[0], C[1], angleInDegrees);
    EXPECT_MAT_NEAR(A[0], C[0], 2);
    EXPECT_MAT_NEAR(A[1], C[1], 2);
}

INSTANTIATE_TEST_CASE_P(Core_CartPolar, Core_CartPolar_reverse,
    testing::Combine(
        testing::Values(CV_32F, CV_64F),
        testing::Values(false, true)
    )
);

PARAM_TEST_CASE(Core_CartToPolar_inplace, int, bool)
{
    int  depth;
    bool angleInDegrees;

    virtual void SetUp()
    {
        depth = GET_PARAM(0);
        angleInDegrees = GET_PARAM(1);
    }
};

TEST_P(Core_CartToPolar_inplace, inplace)
{
    const int type = CV_MAKETYPE(depth, 1);
    cv::Mat A[2] = {cv::Mat(10, 10, type), cv::Mat(10, 10, type)};
    cv::Mat B[2], C[2];
    cv::UMat uA[2];
    cv::UMat uB[2];
    cv::UMat uC[2];

    for(int i = 0; i < 2; ++i)
    {
        cvtest::randUni(rng, A[i], Scalar::all(-1000), Scalar::all(1000));
        A[i].copyTo(uA[i]);
    }

    // Inplace x<->mag y<->angle
    for(int i = 0; i < 2; ++i)
        A[i].copyTo(B[i]);
    cv::cartToPolar(A[0], A[1], C[0], C[1], angleInDegrees);
    cv::cartToPolar(B[0], B[1], B[0], B[1], angleInDegrees);
    EXPECT_MAT_NEAR(C[0], B[0], 2);
    EXPECT_MAT_NEAR(C[1], B[1], 2);

    // Inplace x<->angle y<->mag
    for(int i = 0; i < 2; ++i)
        A[i].copyTo(B[i]);
    cv::cartToPolar(A[0], A[1], C[0], C[1], angleInDegrees);
    cv::cartToPolar(B[0], B[1], B[1], B[0], angleInDegrees);
    EXPECT_MAT_NEAR(C[0], B[1], 2);
    EXPECT_MAT_NEAR(C[1], B[0], 2);

    // Inplace OCL x<->mag y<->angle
    for(int i = 0; i < 2; ++i)
        uA[i].copyTo(uB[i]);
    cv::cartToPolar(uA[0], uA[1], uC[0], uC[1], angleInDegrees);
    cv::cartToPolar(uB[0], uB[1], uB[0], uB[1], angleInDegrees);
    EXPECT_MAT_NEAR(uC[0], uB[0], 2);
    EXPECT_MAT_NEAR(uC[1], uB[1], 2);

    // Inplace OCL x<->angle y<->mag
    for(int i = 0; i < 2; ++i)
        uA[i].copyTo(uB[i]);
    cv::cartToPolar(uA[0], uA[1], uC[0], uC[1], angleInDegrees);
    cv::cartToPolar(uB[0], uB[1], uB[1], uB[0], angleInDegrees);
    EXPECT_MAT_NEAR(uC[0], uB[1], 2);
    EXPECT_MAT_NEAR(uC[1], uB[0], 2);
}

INSTANTIATE_TEST_CASE_P(Core_CartPolar, Core_CartToPolar_inplace,
    testing::Combine(
        testing::Values(CV_32F, CV_64F),
        testing::Values(false, true)
    )
);

typedef testing::TestWithParam<int> Core_CartToPolar_inplace_mag;

// only the magnitude overwrites an input, so the last elements must not be processed twice.
// CV_64F is not tested: it works on separate float buffers, so it can't hit this.
TEST_P(Core_CartToPolar_inplace_mag, accuracy)
{
    const int len = GetParam();
    cv::Mat x(1, len, CV_32F), y(1, len, CV_32F);
    cv::randu(x, cv::Scalar::all(-1000), cv::Scalar::all(1000));
    cv::randu(y, cv::Scalar::all(-1000), cv::Scalar::all(1000));

    cv::Mat expectedMag, expectedAngle;
    cv::cartToPolar(x, y, expectedMag, expectedAngle);

    // magnitude into x
    cv::Mat x1 = x.clone(), angle1;
    cv::cartToPolar(x1, y, x1, angle1);
    EXPECT_MAT_NEAR(expectedMag, x1, 1e-2);
    EXPECT_MAT_NEAR(expectedAngle, angle1, 1e-2);

    // magnitude into y
    cv::Mat y1 = y.clone(), angle2;
    cv::cartToPolar(x, y1, y1, angle2);
    EXPECT_MAT_NEAR(expectedMag, y1, 1e-2);
    EXPECT_MAT_NEAR(expectedAngle, angle2, 1e-2);
}

INSTANTIATE_TEST_CASE_P(Core_CartPolar, Core_CartToPolar_inplace_mag, testing::Range(1, 40));

PARAM_TEST_CASE(Core_PolarToCart_inplace, int, bool, bool)
{
    int  depth;
    bool angleInDegrees;
    bool implicitMagnitude;

    virtual void SetUp()
    {
        depth = GET_PARAM(0);
        angleInDegrees = GET_PARAM(1);
        implicitMagnitude = GET_PARAM(2);
    }
};

TEST_P(Core_PolarToCart_inplace, inplace)
{
    const int type = CV_MAKETYPE(depth, 1);
    cv::Mat A[2] = {cv::Mat(10, 10, type), cv::Mat(10, 10, type)};
    cv::Mat B[2], C[2];
    cv::UMat uA[2];
    cv::UMat uB[2];
    cv::UMat uC[2];

    for(int i = 0; i < 2; ++i)
    {
        cvtest::randUni(rng, A[i], Scalar::all(-1000), Scalar::all(1000));
        A[i].copyTo(uA[i]);
    }

    // Inplace OCL x<->mag y<->angle
    for(int i = 0; i < 2; ++i)
        A[i].copyTo(B[i]);
    cv::polarToCart(implicitMagnitude ? cv::noArray() : A[0], A[1], C[0], C[1], angleInDegrees);
    cv::polarToCart(implicitMagnitude ? cv::noArray() : B[0], B[1], B[0], B[1], angleInDegrees);
    EXPECT_MAT_NEAR(C[0], B[0], 2);
    EXPECT_MAT_NEAR(C[1], B[1], 2);

    // Inplace OCL x<->angle y<->mag
    for(int i = 0; i < 2; ++i)
        A[i].copyTo(B[i]);
    cv::polarToCart(implicitMagnitude ? cv::noArray() : A[0], A[1], C[0], C[1], angleInDegrees);
    cv::polarToCart(implicitMagnitude ? cv::noArray() : B[0], B[1], B[1], B[0], angleInDegrees);
    EXPECT_MAT_NEAR(C[0], B[1], 2);
    EXPECT_MAT_NEAR(C[1], B[0], 2);

    // Inplace OCL x<->mag y<->angle
    for(int i = 0; i < 2; ++i)
        uA[i].copyTo(uB[i]);
    cv::polarToCart(implicitMagnitude ? cv::noArray() : uA[0], uA[1], uC[0], uC[1], angleInDegrees);
    cv::polarToCart(implicitMagnitude ? cv::noArray() : uB[0], uB[1], uB[0], uB[1], angleInDegrees);
    EXPECT_MAT_NEAR(uC[0], uB[0], 2);
    EXPECT_MAT_NEAR(uC[1], uB[1], 2);

    // Inplace OCL x<->angle y<->mag
    for(int i = 0; i < 2; ++i)
        uA[i].copyTo(uB[i]);
    cv::polarToCart(implicitMagnitude ? cv::noArray() : uA[0], uA[1], uC[0], uC[1], angleInDegrees);
    cv::polarToCart(implicitMagnitude ? cv::noArray() : uB[0], uB[1], uB[1], uB[0], angleInDegrees);
    EXPECT_MAT_NEAR(uC[0], uB[1], 2);
    EXPECT_MAT_NEAR(uC[1], uB[0], 2);
}

INSTANTIATE_TEST_CASE_P(Core_CartPolar, Core_PolarToCart_inplace,
    testing::Combine(
        testing::Values(CV_32F, CV_64F),
        testing::Values(false, true),
        testing::Values(true, false)
    )
);

// Check different values for finiteMask()

template<typename _Tp>
_Tp randomNan(RNG& rng);

template<>
float randomNan(RNG& rng)
{
    uint32_t r = rng.next();
    Cv32suf v;
    v.u = r;
    // exp & set a bit to avoid zero mantissa
    v.u = v.u | 0x7f800001;
    return v.f;
}

template<>
double randomNan(RNG& rng)
{
    uint32_t r0 = rng.next();
    uint32_t r1 = rng.next();
    Cv64suf v;
    v.u = (uint64_t(r0) << 32) | uint64_t(r1);
    // exp &set a bit to avoid zero mantissa
    v.u = v.u | 0x7ff0000000000001;
    return v.f;
}

template<typename T>
Mat generateFiniteMaskData(int cn, RNG& rng)
{
    typedef typename reference::SoftType<T>::type SFT;

    SFT pinf = SFT::inf();
    SFT ninf = SFT::inf().setSign(true);

    const int len = 100;
    Mat_<T> plainData(1, cn*len);
    for(int i = 0; i < cn*len; i++)
    {
        int r = rng.uniform(0, 3);
        plainData(i) = r == 0 ? T(rng.uniform(0, 2) ? pinf : ninf) :
                       r == 1 ? randomNan<T>(rng) : T(0);
    }

    return Mat(plainData).reshape(cn);
}

typedef std::tuple<int, int> FiniteMaskFixtureParams;
class FiniteMaskFixture : public ::testing::TestWithParam<FiniteMaskFixtureParams> {};

TEST_P(FiniteMaskFixture, flags)
{
    auto p = GetParam();
    int depth = get<0>(p);
    int channels = get<1>(p);

    RNG rng((uint64)ARITHM_RNG_SEED);
    Mat data = (depth == CV_32F) ? generateFiniteMaskData<float >(channels, rng)
                  /* CV_64F */   : generateFiniteMaskData<double>(channels, rng);

    Mat nans, gtNans;
    cv::finiteMask(data, nans);
    reference::finiteMask(data, gtNans);

    EXPECT_MAT_NEAR(nans, gtNans, 0);
}

// Params are: depth, channels 1 to 4
INSTANTIATE_TEST_CASE_P(Core_FiniteMask, FiniteMaskFixture, ::testing::Combine(::testing::Values(CV_32F, CV_64F), ::testing::Range(1, 5)));


// finiteMask on every float depth, including CV_16F and CV_16BF: a pixel is finite if no channel is NaN or infinity
typedef testing::TestWithParam<std::tuple<int, int> > Core_FiniteMask_depths;

TEST_P(Core_FiniteMask_depths, accuracy)
{
    const int depth = get<0>(GetParam()), cn = get<1>(GetParam());
    Mat src64(3, 37, CV_64FC(cn));
    double* p = src64.ptr<double>();
    for (int i = 0; i < (int)src64.total() * cn; i++)
        p[i] = i % 11 == 0 ? NAN : i % 13 == 0 ? (i % 2 ? INFINITY : -INFINITY) : i - 50.0;

    Mat src, mask;
    src64.convertTo(src, depth);
    cv::finiteMask(src, mask);
    ASSERT_EQ(CV_8UC1, mask.type());

    for (int i = 0; i < (int)src64.total(); i++)
    {
        bool finite = true;
        for (int c = 0; c < cn; c++)
            finite = finite && std::isfinite(p[i * cn + c]);
        EXPECT_EQ(finite ? 255 : 0, mask.at<uchar>(i)) << i;
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_FiniteMask_depths,
    testing::Combine(testing::Values(CV_16F, CV_16BF, CV_32F, CV_64F), testing::Range(1, 5)));

// finiteMask on exact bit patterns at the edges of the exponent, on the SIMD loop and the scalar tail
typedef testing::TestWithParam<std::tuple<int, int> > Core_FiniteMask_bits;

TEST_P(Core_FiniteMask_bits, boundary_values)
{
    const int depth = std::get<0>(GetParam());
    const int cn = std::get<1>(GetParam());

    const struct { ushort f16, bf16; bool finite; } values[] =
    {
        { 0x0000, 0x0000, true  },  // +0
        { 0x8000, 0x8000, true  },  // -0
        { 0x0001, 0x0001, true  },  // smallest subnormal
        { 0x8001, 0x8001, true  },  // smallest negative subnormal
        { 0x03ff, 0x007f, true  },  // largest subnormal
        { 0x7bff, 0x7f7f, true  },  // largest finite
        { 0xfbff, 0xff7f, true  },  // largest negative finite
        { 0x7c00, 0x7f80, false },  // +inf
        { 0xfc00, 0xff80, false },  // -inf
        { 0x7c01, 0x7f81, false },  // signalling NaN
        { 0x7e00, 0x7fc0, false },  // quiet NaN
        { 0xfe00, 0xffc0, false },  // negative NaN
        { 0x7fff, 0x7fff, false },  // largest NaN
    };
    const int nvalues = (int)(sizeof(values) / sizeof(values[0]));

    // 111 pixels: wide enough for the SIMD loop, odd for the scalar tail
    Mat src(3, 37, CV_MAKETYPE(depth, cn), Scalar::all(0));
    ushort* p = src.ptr<ushort>();
    for (int i = 0; i < (int)src.total(); i++)
    {
        const ushort bits = depth == CV_16F ? values[i % nvalues].f16 : values[i % nvalues].bf16;
        p[i * cn + i % cn] = bits;  // one channel holds the value, the others stay 0
    }

    Mat mask;
    finiteMask(src, mask);

    for (int i = 0; i < (int)src.total(); i++)
        EXPECT_EQ(values[i % nvalues].finite ? 255 : 0, mask.at<uchar>(i)) << "pixel " << i;
}

INSTANTIATE_TEST_CASE_P(/**/, Core_FiniteMask_bits,
    testing::Combine(testing::Values(CV_16F, CV_16BF), testing::Range(1, 5)));

typedef testing::TestWithParam<std::tuple<int, int> > Core_FiniteMask_FP8;

TEST_P(Core_FiniteMask_FP8, all_byte_values)
{
    const int depth = std::get<0>(GetParam());
    const int cn = std::get<1>(GetParam());

    // 256 pixels covers every possible FP8 byte encoding and exercises both SIMD and scalar tail
    Mat src(1, 256, CV_MAKETYPE(depth, cn), Scalar::all(0));
    uchar* p = src.ptr<uchar>();
    for (int i = 0; i < 256; i++)
        p[i * cn + (i % cn)] = (uchar)i;

    Mat mask;
    cv::finiteMask(src, mask);
    ASSERT_EQ(CV_8UC1, mask.type());

    for (int i = 0; i < 256; i++)
    {
        const bool isNan = depth == CV_8F_E4M3FN ? ((i & 0x7f) == 0x7f) : (i == 0x80);
        EXPECT_EQ(isNan ? 0 : 255, mask.at<uchar>(i)) << "byte " << i;
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_FiniteMask_FP8,
    testing::Combine(testing::Values(CV_8F_E4M3FN, CV_8F_E4M3FNUZ), testing::Range(1, 5)));

///////////////////////////////////////////////////////////////////////////////////
typedef testing::TestWithParam<perf::MatDepth> NonZeroSupportedMatDepth;

TEST_P(NonZeroSupportedMatDepth, findNonZero)
{
    cv::Mat src = cv::Mat::zeros(16,16, CV_MAKETYPE(GetParam(), 1));
    vector<Point> pts;
    EXPECT_NO_THROW(findNonZero(src, pts));
}

TEST_P(NonZeroSupportedMatDepth, countNonZero)
{
    cv::Mat src = cv::Mat::zeros(16,16, CV_MAKETYPE(GetParam(), 1));
    EXPECT_NO_THROW(countNonZero(src));
}

TEST_P(NonZeroSupportedMatDepth, hasNonZero)
{
    cv::Mat src = cv::Mat::zeros(16,16, CV_MAKETYPE(GetParam(), 1));
    EXPECT_NO_THROW(hasNonZero(src));
}

INSTANTIATE_TEST_CASE_P(
    NonZero,
    NonZeroSupportedMatDepth,
    testing::Values(CV_16BF, CV_Bool, CV_64U, CV_64S, CV_32U)
);

typedef testing::TestWithParam<perf::MatDepth> NonZeroAccuracyNewTypes;

TEST_P(NonZeroAccuracyNewTypes, accuracy)
{
    const int depth = GetParam();
    const Size sz(123, 71);
    cv::Mat src = cv::Mat::zeros(sz, CV_MAKETYPE(depth, 1));

    std::vector<Point> expected_pts;
    const int total = sz.area();
    const int approx_nz = std::max(1, total / 17);
    std::vector<uchar> is_nz(total, 0);
    for (int n = 0; n < approx_nz; )
    {
        int idx = theRNG().uniform(0, total);
        if (is_nz[idx])
            continue;
        is_nz[idx] = 1;
        ++n;
    }

    auto setNonZero = [&](int y, int x)
    {
        switch(depth)
        {
            case CV_Bool: src.at<uchar>(y, x) = 1; break;
            case CV_16BF: src.at<uint16_t>(y, x) = 0x3F80; /* bf16(1.0f) */ break;
            case CV_32U:  src.at<uint32_t>(y, x) = 7u; break;
            case CV_64U:  src.at<uint64_t>(y, x) = 7ULL; break;
            case CV_64S:  src.at<int64_t>(y, x)  = -7LL; break;
            default: FAIL() << "Unexpected depth " << depth;
        }
    };

    int nz_ref = 0;
    for (int y = 0; y < sz.height; ++y)
        for (int x = 0; x < sz.width; ++x)
            if (is_nz[y*sz.width + x])
            {
                setNonZero(y, x);
                expected_pts.emplace_back(x, y);
                ++nz_ref;
            }

    EXPECT_EQ(nz_ref, cv::countNonZero(src));
    EXPECT_EQ(nz_ref > 0, cv::hasNonZero(src));
    cv::Mat zeros = cv::Mat::zeros(sz, src.type());
    EXPECT_FALSE(cv::hasNonZero(zeros));

    std::vector<Point> pts;
    cv::findNonZero(src, pts);
    ASSERT_EQ(expected_pts.size(), pts.size());
    for (size_t i = 0; i < pts.size(); ++i)
    {
        EXPECT_EQ(expected_pts[i].x, pts[i].x) << "i=" << i;
        EXPECT_EQ(expected_pts[i].y, pts[i].y) << "i=" << i;
    }
}

TEST(NonZeroAccuracyNewTypes_BF16, negative_zero_is_zero)
{
    const Size sz(64, 32);
    cv::Mat src(sz, CV_16BFC1);
    src.setTo(cv::Scalar::all(-0.0));
    EXPECT_EQ(0, cv::countNonZero(src));
    EXPECT_FALSE(cv::hasNonZero(src));
    std::vector<Point> pts;
    cv::findNonZero(src, pts);
    EXPECT_TRUE(pts.empty());
}

INSTANTIATE_TEST_CASE_P(
    NonZeroAcc,
    NonZeroAccuracyNewTypes,
    testing::Values(CV_16BF, CV_Bool, CV_64U, CV_64S, CV_32U)
);

///////////////////////////////////////////////////////////////////////////////////
typedef testing::TestWithParam<perf::MatDepth> MinMaxSupportedMatDepth;

TEST_P(MinMaxSupportedMatDepth, minMaxLoc)
{
    cv::Mat src = cv::Mat::zeros(16,16, CV_MAKETYPE(GetParam(), 1));
    double minV=0.0, maxV=0.0;
    Point minLoc, maxLoc;
    EXPECT_NO_THROW(cv::minMaxLoc(src, &minV, &maxV, &minLoc, &maxLoc));
}

TEST_P(MinMaxSupportedMatDepth, minMaxIdx)
{
    cv::Mat src = cv::Mat::zeros(16,16, CV_MAKETYPE(GetParam(), 1));
    double minV=0.0, maxV=0.0;
    int minIdx[2] = {0, 0};
    int maxIdx[2] = {0, 0};
    EXPECT_NO_THROW(cv::minMaxIdx(src, &minV, &maxV, minIdx, maxIdx));
}

INSTANTIATE_TEST_CASE_P(
    MinMaxLoc,
    MinMaxSupportedMatDepth,
    testing::Values(perf::MatDepth(CV_16F), CV_16BF, CV_Bool, CV_64U, CV_64S, CV_32U, CV_8F_E4M3FN, CV_8F_E4M3FNUZ)
);

typedef testing::TestWithParam<perf::MatDepth> MinMaxAccuracyNewTypes;

TEST_P(MinMaxAccuracyNewTypes, accuracy)
{
    const int depth = GetParam();
    const Size sz(173, 91);

    double fill_val = 0, min_val = 0, max_val = 0;
    Point min_pos(11, 7), max_pos(150, 80);
    ASSERT_TRUE(min_pos != max_pos);

    switch (depth)
    {
        case CV_Bool: fill_val = 0; min_val = 0; max_val = 1; break;
        case CV_16BF: fill_val = 1.5; min_val = -123.5; max_val = 4096.0; break;
        case CV_32U:  fill_val = 1000.0; min_val = 7.0;
                      max_val = (double)std::numeric_limits<uint32_t>::max() - 1.0; break;
        case CV_64U:  fill_val = 1e15; min_val = 0.0; max_val = 1e18; break;
        case CV_64S:  fill_val = 0.0; min_val = -1e17; max_val = 1e17; break;
        case CV_8F_E4M3FN:   fill_val = 1.5; min_val = -96.0; max_val = 448.0; break;
        case CV_8F_E4M3FNUZ: fill_val = 1.5; min_val = -96.0; max_val = 240.0; break;
        default: FAIL() << "Unexpected depth " << depth;
    }

    cv::Mat src(sz, CV_MAKETYPE(depth, 1));
    if (depth == CV_Bool) src.setTo(cv::Scalar::all(0));
    else src.setTo(cv::Scalar::all(fill_val));

    auto put = [&](Point p, double v)
    {
        switch(depth)
        {
            case CV_Bool: src.at<uchar>(p.y, p.x)    = (uchar)v; break;
            case CV_16BF: src.at<cv::bfloat>(p.y, p.x) = cv::bfloat((float)v); break;
            case CV_32U:  src.at<uint32_t>(p.y, p.x) = (uint32_t)v; break;
            case CV_64U:  src.at<uint64_t>(p.y, p.x) = (uint64_t)v; break;
            case CV_64S:  src.at<int64_t>(p.y, p.x)  = (int64_t)v; break;
            case CV_8F_E4M3FN:   src.at<cv::fp8_t>(p.y, p.x)  = cv::fp8_t((float)v); break;
            case CV_8F_E4M3FNUZ: src.at<cv::fp8a_t>(p.y, p.x) = cv::fp8a_t((float)v); break;
            default: FAIL() << "Unexpected depth " << depth;
        }
    };
    put(min_pos, min_val);
    put(max_pos, max_val);

    // minMaxLoc: 2D-only, returns Points.
    {
        double minV = 0, maxV = 0;
        Point minLoc(-1, -1), maxLoc(-1, -1);
        cv::minMaxLoc(src, &minV, &maxV, &minLoc, &maxLoc);
        EXPECT_NEAR(min_val, minV, 1e-5 * std::max(1.0, std::fabs(min_val)));
        EXPECT_NEAR(max_val, maxV, 1e-5 * std::max(1.0, std::fabs(max_val)));
        if (depth != CV_Bool)
        {
            EXPECT_EQ(min_pos, minLoc);
        }
        EXPECT_EQ(max_pos, maxLoc);
    }

    // minMaxIdx: same data, idx[] form (row, col).
    {
        double minV = 0, maxV = 0;
        int minIdx[2] = {-1, -1}, maxIdx[2] = {-1, -1};
        cv::minMaxIdx(src, &minV, &maxV, minIdx, maxIdx);
        EXPECT_NEAR(min_val, minV, 1e-5 * std::max(1.0, std::fabs(min_val)));
        EXPECT_NEAR(max_val, maxV, 1e-5 * std::max(1.0, std::fabs(max_val)));
        if (depth != CV_Bool)
        {
            EXPECT_EQ(min_pos.y, minIdx[0]);
            EXPECT_EQ(min_pos.x, minIdx[1]);
        }
        EXPECT_EQ(max_pos.y, maxIdx[0]);
        EXPECT_EQ(max_pos.x, maxIdx[1]);
    }
}

// Mask-aware accuracy: extreme values outside the mask must be ignored.
TEST_P(MinMaxAccuracyNewTypes, accuracy_with_mask)
{
    const int depth = GetParam();
    const Size sz(64, 48);
    cv::Mat src(sz, CV_MAKETYPE(depth, 1));
    cv::Mat mask = cv::Mat::zeros(sz, CV_8UC1);

    double fill_val = 0, masked_min = 0, masked_max = 0, outlier_min = 0, outlier_max = 0;
    Point min_pos(5, 5), max_pos(40, 30), outlier_min_pos(1, 1), outlier_max_pos(60, 45);

    switch (depth)
    {
        case CV_Bool:
            fill_val = 0; masked_min = 0; masked_max = 1;
            outlier_min = 0; outlier_max = 1; break;
        case CV_16BF:
            fill_val = 1.0; masked_min = -10.0; masked_max = 10.0;
            outlier_min = -1000.0; outlier_max = 1000.0; break;
        case CV_32U:
            fill_val = 100; masked_min = 1; masked_max = 1000;
            outlier_min = 0; outlier_max = (double)std::numeric_limits<uint32_t>::max(); break;
        case CV_64U:
            fill_val = 1e10; masked_min = 1.0; masked_max = 1e12;
            outlier_min = 0.0; outlier_max = 1e18; break;
        case CV_64S:
            fill_val = 0.0; masked_min = -1e10; masked_max = 1e10;
            outlier_min = -1e17; outlier_max = 1e17; break;
        case CV_8F_E4M3FN:
        case CV_8F_E4M3FNUZ:
            fill_val = 1.0; masked_min = -10.0; masked_max = 10.0;
            outlier_min = -200.0; outlier_max = 200.0; break;
        default: FAIL() << "Unexpected depth " << depth;
    }

    src.setTo(cv::Scalar::all(fill_val));

    auto put = [&](Point p, double v)
    {
        switch(depth)
        {
            case CV_Bool: src.at<uchar>(p.y, p.x)    = (uchar)v; break;
            case CV_16BF: src.at<cv::bfloat>(p.y, p.x) = cv::bfloat((float)v); break;
            case CV_32U:  src.at<uint32_t>(p.y, p.x) = (uint32_t)v; break;
            case CV_64U:  src.at<uint64_t>(p.y, p.x) = (uint64_t)v; break;
            case CV_64S:  src.at<int64_t>(p.y, p.x)  = (int64_t)v; break;
            case CV_8F_E4M3FN:   src.at<cv::fp8_t>(p.y, p.x)  = cv::fp8_t((float)v); break;
            case CV_8F_E4M3FNUZ: src.at<cv::fp8a_t>(p.y, p.x) = cv::fp8a_t((float)v); break;
            default: FAIL() << "Unexpected depth " << depth;
        }
    };
    put(min_pos, masked_min);
    put(max_pos, masked_max);
    put(outlier_min_pos, outlier_min);
    put(outlier_max_pos, outlier_max);

    mask.setTo(255);
    mask.at<uchar>(outlier_min_pos.y, outlier_min_pos.x) = 0;
    mask.at<uchar>(outlier_max_pos.y, outlier_max_pos.x) = 0;

    double minV = 0, maxV = 0;
    int minIdx[2] = {-1, -1}, maxIdx[2] = {-1, -1};
    cv::minMaxIdx(src, &minV, &maxV, minIdx, maxIdx, mask);

    EXPECT_NEAR(masked_min, minV, 1e-5 * std::max(1.0, std::fabs(masked_min)));
    EXPECT_NEAR(masked_max, maxV, 1e-5 * std::max(1.0, std::fabs(masked_max)));

    if (depth != CV_Bool)
    {
        EXPECT_EQ(min_pos.y, minIdx[0]);
        EXPECT_EQ(min_pos.x, minIdx[1]);
        EXPECT_EQ(max_pos.y, maxIdx[0]);
        EXPECT_EQ(max_pos.x, maxIdx[1]);
    }
}

INSTANTIATE_TEST_CASE_P(
    MinMaxAcc,
    MinMaxAccuracyNewTypes,
    testing::Values(CV_16BF, CV_Bool, CV_64U, CV_64S, CV_32U, CV_8F_E4M3FN, CV_8F_E4M3FNUZ)
);

typedef testing::TestWithParam<perf::MatDepth> LUTAccuracyNewDstTypes;

TEST_P(LUTAccuracyNewDstTypes, accuracy)
{
    const int dst_depth = GetParam();
    cv::Mat lut(1, 256, CV_MAKETYPE(dst_depth, 1));
    for (int i = 0; i < 256; ++i)
    {
        switch (dst_depth)
        {
            case CV_Bool: lut.at<uchar>(0, i)    = (uchar)(i & 1); break;
            case CV_16BF: lut.at<cv::bfloat>(0, i) = cv::bfloat((float)(i - 128) * 0.5f); break;
            case CV_32U:  lut.at<uint32_t>(0, i) = (uint32_t)i * 16777619u; break;
            case CV_64U:  lut.at<uint64_t>(0, i) = ((uint64_t)i << 56) | (uint64_t)i; break;
            case CV_64S:  lut.at<int64_t>(0, i)  = ((int64_t)i - 128) * 1000000000LL; break;
            case CV_8F_E4M3FN:   lut.at<cv::fp8_t>(0, i)  = cv::fp8_t((float)(i - 128) * 0.25f); break;
            case CV_8F_E4M3FNUZ: lut.at<cv::fp8a_t>(0, i) = cv::fp8a_t((float)(i - 128) * 0.25f); break;
            default: FAIL() << "Unexpected depth " << dst_depth;
        }
    }

    cv::Mat src(16, 16, CV_8UC1);
    for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x)
            src.at<uchar>(y, x) = (uchar)(y * 16 + x);

    cv::Mat dst;
    cv::LUT(src, lut, dst);
    ASSERT_EQ(dst.size(), src.size());
    ASSERT_EQ(dst.type(), CV_MAKETYPE(dst_depth, 1));

    for (int y = 0; y < 16; ++y)
    {
        for (int x = 0; x < 16; ++x)
        {
            int idx = src.at<uchar>(y, x);
            switch (dst_depth)
            {
                case CV_Bool:
                    EXPECT_EQ(lut.at<uchar>(0, idx), dst.at<uchar>(y, x)); break;
                case CV_16BF:
                    EXPECT_EQ(lut.at<uint16_t>(0, idx), dst.at<uint16_t>(y, x)); break;
                case CV_32U:
                    EXPECT_EQ(lut.at<uint32_t>(0, idx), dst.at<uint32_t>(y, x)); break;
                case CV_64U:
                    EXPECT_EQ(lut.at<uint64_t>(0, idx), dst.at<uint64_t>(y, x)); break;
                case CV_64S:
                    EXPECT_EQ(lut.at<int64_t>(0, idx),  dst.at<int64_t>(y, x)); break;
                case CV_8F_E4M3FN:
                case CV_8F_E4M3FNUZ:
                    EXPECT_EQ(lut.at<uchar>(0, idx), dst.at<uchar>(y, x)); break;
                default: FAIL() << "Unexpected depth " << dst_depth;
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(
    LUTAcc,
    LUTAccuracyNewDstTypes,
    testing::Values(CV_16BF, CV_Bool, CV_64U, CV_64S, CV_32U, CV_8F_E4M3FN, CV_8F_E4M3FNUZ)
);

CV_ENUM(LutIdxType, CV_8U, CV_8S, CV_16U, CV_16S)
CV_ENUM(LutMatType, CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F, CV_16F, CV_16BF, CV_Bool, CV_64U, CV_64S, CV_32U)

struct Core_LUT: public testing::TestWithParam< std::tuple<LutIdxType, LutMatType> >
{
    template<typename Ti, typename T, int ch, bool same_cn>
    cv::Mat referenceWithType(cv::Mat input, cv::Mat table)
    {
        cv::Mat ref(input.size(), CV_MAKE_TYPE(table.depth(), ch));
        for (int i = 0; i < input.rows; i++)
        {
            for (int j = 0; j < input.cols; j++)
            {
                if(ch == 1)
                {
                    ref.at<T>(i, j) = table.at<T>(input.at<Ti>(i, j));
                }
                else
                {
                    Vec<T, ch> val;
                    for (int k = 0; k < ch; k++)
                    {
                        if (same_cn)
                        {
                            val[k] = table.at<Vec<T, ch>>(input.at<Vec<Ti, ch>>(i, j)[k])[k];
                        }
                        else
                        {
                            val[k] = table.at<T>(input.at<Vec<Ti, ch>>(i, j)[k]);
                        }
                    }
                    ref.at<Vec<T, ch>>(i, j) = val;
                }
            }
        }
        return ref;
    }

    template<int ch = 1, bool same_cn = false>
    cv::Mat reference(cv::Mat input, cv::Mat table)
    {
        cv::Mat ret = cv::Mat();
        if ((input.depth() == CV_8U) || (input.depth() == CV_8S)) // Index type for LUT operation
        {
            switch(table.depth()) // Value type for LUT operation
            {
                case CV_8U:   ret = referenceWithType<uint8_t, uint8_t,  ch, same_cn>(input, table); break;
                case CV_8S:   ret = referenceWithType<uint8_t, int8_t,   ch, same_cn>(input, table); break;
                case CV_16U:  ret = referenceWithType<uint8_t, uint16_t, ch, same_cn>(input, table); break;
                case CV_16S:  ret = referenceWithType<uint8_t, int16_t,  ch, same_cn>(input, table); break;
                case CV_32S:  ret = referenceWithType<uint8_t, int32_t,  ch, same_cn>(input, table); break;
                case CV_32F:  ret = referenceWithType<uint8_t, float,    ch, same_cn>(input, table); break;
                case CV_64F:  ret = referenceWithType<uint8_t, double,   ch, same_cn>(input, table); break;
                case CV_16F:  ret = referenceWithType<uint8_t, uint16_t, ch, same_cn>(input, table); break;
                case CV_16BF: ret = referenceWithType<uint8_t, uint16_t, ch, same_cn>(input, table); break;
                case CV_Bool: ret = referenceWithType<uint8_t, uint8_t,  ch, same_cn>(input, table); break;
                case CV_64U:  ret = referenceWithType<uint8_t, uint64_t, ch, same_cn>(input, table); break;
                case CV_64S:  ret = referenceWithType<uint8_t, int64_t,  ch, same_cn>(input, table); break;
                case CV_32U:  ret = referenceWithType<uint8_t, uint32_t, ch, same_cn>(input, table); break;
                default:      ret = cv::Mat();                                                       break;
            }
        }
        else if ((input.depth() == CV_16U) || (input.depth() == CV_16S))
        {
            switch(table.depth()) // Value type for LUT operation
            {
                case CV_8U:   ret = referenceWithType<uint16_t, uint8_t,  ch, same_cn>(input, table); break;
                case CV_8S:   ret = referenceWithType<uint16_t, int8_t,   ch, same_cn>(input, table); break;
                case CV_16U:  ret = referenceWithType<uint16_t, uint16_t, ch, same_cn>(input, table); break;
                case CV_16S:  ret = referenceWithType<uint16_t, int16_t,  ch, same_cn>(input, table); break;
                case CV_32S:  ret = referenceWithType<uint16_t, int32_t,  ch, same_cn>(input, table); break;
                case CV_32F:  ret = referenceWithType<uint16_t, float,    ch, same_cn>(input, table); break;
                case CV_64F:  ret = referenceWithType<uint16_t, double,   ch, same_cn>(input, table); break;
                case CV_16F:  ret = referenceWithType<uint16_t, uint16_t, ch, same_cn>(input, table); break;
                case CV_16BF: ret = referenceWithType<uint16_t, uint16_t, ch, same_cn>(input, table); break;
                case CV_Bool: ret = referenceWithType<uint16_t, uint8_t,  ch, same_cn>(input, table); break;
                case CV_64U:  ret = referenceWithType<uint16_t, uint64_t, ch, same_cn>(input, table); break;
                case CV_64S:  ret = referenceWithType<uint16_t, int64_t,  ch, same_cn>(input, table); break;
                case CV_32U:  ret = referenceWithType<uint16_t, uint32_t, ch, same_cn>(input, table); break;
                default:      ret = cv::Mat();                                                        break;
            }
        }

        return ret;
    }
};

TEST_P(Core_LUT, accuracy)
{
    int idx_type = get<0>(GetParam());
    int value_type = get<1>(GetParam());

    ASSERT_TRUE((idx_type == CV_8U) || (idx_type == CV_8S) || (idx_type == CV_16U ) || (idx_type == CV_16S));
    const int tableSize = ((idx_type == CV_8U) || (idx_type == CV_8S)) ? 256: 65536;

    cv::Mat input(117, 113, CV_MAKE_TYPE(idx_type, 1));
    randu(input, getMinVal(idx_type), getMaxVal(idx_type));

    cv::Mat table(1, tableSize, CV_MAKE_TYPE(value_type, 1));
    randu(table, getMinVal(value_type), getMaxVal(value_type));

    cv::Mat output;
    ASSERT_NO_THROW(cv::LUT(input, table, output));
    ASSERT_FALSE(output.empty());

    cv::Mat gt = reference(input, table);
    ASSERT_FALSE(gt.empty());

    ASSERT_EQ(0, cv::norm(output, gt, cv::NORM_INF));
}

TEST_P(Core_LUT, accuracy_multi)
{
    int idx_type = get<0>(GetParam());
    int value_type = get<1>(GetParam());

    ASSERT_TRUE((idx_type == CV_8U) || (idx_type == CV_8S) || (idx_type == CV_16U) || (idx_type == CV_16S));
    const int tableSize = ((idx_type == CV_8U) || (idx_type == CV_8S) ) ? 256: 65536;

    cv::Mat input(117, 113, CV_MAKE_TYPE(idx_type, 3));
    randu(input, getMinVal(idx_type), getMaxVal(idx_type));

    cv::Mat table(1, tableSize, CV_MAKE_TYPE(value_type, 1));
    randu(table, getMinVal(value_type), getMaxVal(value_type));

    cv::Mat output;
    ASSERT_NO_THROW(cv::LUT(input, table, output));
    ASSERT_FALSE(output.empty());

    cv::Mat gt = reference<3>(input, table);
    ASSERT_FALSE(gt.empty());

    ASSERT_EQ(0, cv::norm(output, gt, cv::NORM_INF));
}

TEST_P(Core_LUT, accuracy_multi2)
{
    int idx_type = get<0>(GetParam());
    int value_type = get<1>(GetParam());

    ASSERT_TRUE((idx_type == CV_8U) || (idx_type == CV_8S) || (idx_type == CV_16U) || (idx_type == CV_16S));
    const int tableSize = ((idx_type == CV_8U) || (idx_type == CV_8S)) ? 256: 65536;

    cv::Mat input(117, 113, CV_MAKE_TYPE(idx_type, 3));
    randu(input, getMinVal(idx_type), getMaxVal(idx_type));

    cv::Mat table(1, tableSize, CV_MAKE_TYPE(value_type, 3));
    randu(table, getMinVal(value_type), getMaxVal(value_type));

    cv::Mat output;
    ASSERT_NO_THROW(cv::LUT(input, table, output));
    ASSERT_FALSE(output.empty());

    cv::Mat gt = reference<3, true>(input, table);
    ASSERT_FALSE(gt.empty());

    ASSERT_EQ(0, cv::norm(output, gt, cv::NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Core_LUT, testing::Combine( LutIdxType::all(), LutMatType::all()));

// A 0D Mat holds one element and has no rows. LUT must handle it, and the result stays 0D.
TEST(Core_LUT_0D, regression)
{
    uchar v8 = 7;
    const Mat src8(0, nullptr, CV_8U, &v8);
    Mat lut8(1, 256, CV_8U);
    for (int i = 0; i < 256; i++)
        lut8.at<uchar>(i) = (uchar)(255 - i);
    Mat dst8;
    ASSERT_NO_THROW(cv::LUT(src8, lut8, dst8));
    EXPECT_EQ(0, dst8.dims);
    EXPECT_EQ(CV_8U, dst8.type());
    EXPECT_EQ(255 - 7, (int)*dst8.ptr<uchar>());

    ushort v16 = 1000;
    const Mat src16(0, nullptr, CV_16U, &v16);
    Mat lut16(1, 65536, CV_16U);
    for (int i = 0; i < 65536; i++)
        lut16.at<ushort>(i) = (ushort)(65535 - i);
    Mat dst16;
    ASSERT_NO_THROW(cv::LUT(src16, lut16, dst16));
    EXPECT_EQ(0, dst16.dims);
    EXPECT_EQ(CV_16U, dst16.type());
    EXPECT_EQ(65535 - 1000, (int)*dst16.ptr<ushort>());
}

CV_ENUM(MaskType, CV_8U, CV_8S, CV_Bool)
typedef testing::TestWithParam<MaskType> Core_MaskTypeTest;

TEST_P(Core_MaskTypeTest, BasicArithm)
{
    int mask_type = GetParam();
    RNG& rng = theRNG();
    const int MAX_DIM=3;
    int sizes[MAX_DIM];
    for( int iter = 0; iter < 100; iter++ )
    {
        int dims = rng.uniform(1, MAX_DIM+1);
        int depth = rng.uniform(CV_8U, CV_64F+1);
        int cn = rng.uniform(1, 6);
        int type = CV_MAKETYPE(depth, cn);
        int op = rng.uniform(0, depth < CV_32F ? 5 : 2); // don't run binary operations between floating-point values
        int depth1 = op <= 1 ? CV_64F : depth;
        for (int k = 0; k < MAX_DIM; k++)
        {
            sizes[k] = k < dims ? rng.uniform(1, 30) : 0;
        }

        Mat a(dims, sizes, type), a1;
        Mat b(dims, sizes, type), b1;
        Mat mask(dims, sizes, mask_type);
        Mat mask1;
        Mat c, d;

        rng.fill(a, RNG::UNIFORM, 0, 100);
        rng.fill(b, RNG::UNIFORM, 0, 100);

        // [-2,2) range means that the each generated random number
        // will be one of -2, -1, 0, 1. Saturated to [0,255], it will become
        // 0, 0, 0, 1 => the mask will be filled by ~25%.
        rng.fill(mask, RNG::UNIFORM, -2, 2);

        a.convertTo(a1, depth1);
        b.convertTo(b1, depth1);
        // invert the mask
        cv::compare(mask, 0, mask1, CMP_EQ);
        a1.setTo(0, mask1);
        b1.setTo(0, mask1);

        if( op == 0 )
        {
            cv::add(a, b, c, mask);
            cv::add(a1, b1, d);
        }
        else if( op == 1 )
        {
            cv::subtract(a, b, c, mask);
            cv::subtract(a1, b1, d);
        }
        else if( op == 2 )
        {
            cv::bitwise_and(a, b, c, mask);
            cv::bitwise_and(a1, b1, d);
        }
        else if( op == 3 )
        {
            cv::bitwise_or(a, b, c, mask);
            cv::bitwise_or(a1, b1, d);
        }
        else if( op == 4 )
        {
            cv::bitwise_xor(a, b, c, mask);
            cv::bitwise_xor(a1, b1, d);
        }
        Mat d1;
        d.convertTo(d1, depth);
        EXPECT_LE(cvtest::norm(c, d1, NORM_INF), DBL_EPSILON);
    }
}

TEST_P(Core_MaskTypeTest, MinMaxIdx)
{
    int mask_type = GetParam();
    const int rows = 4;
    const int cols = 3;
    uchar mask_[rows*cols] = {
        255, 255, 1,
        255,   0, 255,
        0, 1, 255,
        0,   0, 255
    };
    uchar src_[rows*cols] = {
        1,   1,   1,
        1,   1,   1,
        2,   1,   1,
        2,   2,   1
    };
    Mat mask(Size(cols, rows), mask_type, mask_);
    Mat src(Size(cols, rows), CV_8UC1, src_);
    double minVal = -0.0, maxVal = -0.0;
    int minIdx[2] = { -2, -2 }, maxIdx[2] = { -2, -2 };
    cv::minMaxIdx(src, &minVal, &maxVal, minIdx, maxIdx, mask);
    EXPECT_EQ(0, minIdx[0]);
    EXPECT_EQ(0, minIdx[1]);
    EXPECT_EQ(0, maxIdx[0]);
    EXPECT_EQ(0, maxIdx[1]);
}

TEST_P(Core_MaskTypeTest, Norm)
{
    int mask_type = GetParam();
    int cn = 3;
    Size sz(9, 4);  // width < 16
    Mat a(sz, CV_MAKE_TYPE(CV_16U, cn), Scalar::all(1));
    Mat b(sz, CV_MAKE_TYPE(CV_16U, cn), Scalar::all(2));
    uchar mask_[9*4] = {
        255, 255, 255,   0, 1, 255,   0, 255,   0,
        0, 255,   0,   0, 255, 255, 255, 255,   0,
        0,   0,   0, 255,   0, 1,   0, 255, 255,
        0,   0, 255,   0, 255, 255, 1,   0, 255
    };
    Mat mask(sz, mask_type, mask_);

    EXPECT_EQ((double)9*4*cn, cv::norm(a, b, NORM_L1)); // without mask, IPP works well
    EXPECT_EQ((double)20*cn, cv::norm(a, b, NORM_L1, mask));
}

TEST_P(Core_MaskTypeTest, Mean)
{
    int mask_type = GetParam();
    Size sz(9, 4);
    Mat a(sz, CV_16UC1, Scalar::all(1));
    uchar mask_[9*4] = {
        255, 255, 255,   0, 1, 255,   0, 255,   0,
        0, 255,   0,   0, 255, 255, 255, 255,   0,
        0,   0,   0, 1,   0, 255,   0, 1, 255,
        0,   0, 255,   0, 255, 255, 255,   0, 255
    };
    Mat mask(sz, mask_type, mask_);
    a.setTo(2, mask);

    Scalar result = cv::mean(a, mask);
    EXPECT_NEAR(result[0], 2, 1e-6);
}

TEST_P(Core_MaskTypeTest, MeanStdDev)
{
    int mask_type = GetParam();
    Size sz(9, 4);
    Mat a(sz, CV_16UC1, Scalar::all(1));
    uchar mask_[9*4] = {
        255, 255, 255,   0, 1, 255,   0, 255,   0,
        0, 255,   0,   0, 255, 255, 255, 255,   0,
        0,   0,   0, 1,   0, 255,   0, 1, 255,
        0,   0, 255,   0, 255, 255, 255,   0, 255
    };
    Mat mask(sz, mask_type, mask_);
    a.setTo(2, mask);

    Scalar m, stddev;
    cv::meanStdDev(a, m, stddev, mask);

    EXPECT_NEAR(m[0], 2, 1e-6);
    EXPECT_NEAR(stddev[0], 0, 1e-6);
}

INSTANTIATE_TEST_CASE_P(/**/, Core_MaskTypeTest, MaskType::all());

// https://github.com/opencv/opencv/issues/28557
TEST(Core_Arithm, mul_overflow_28557)
{
    uint16_t data[] = {5000, 60000, 5000, 60000, 5000, 60000};
    cv::Mat m(1, 6, CV_16U, data);
    cv::Mat res = m.mul(m);

    for (int i = 0; i < 6; i++)
    {
        EXPECT_EQ(65535, res.at<uint16_t>(0, i));
    }
}

// multiply / pow(x, 2) on 8- and 16-bit integer arrays whose products overflow the element type
// (and, for 16U, int): every row length from 1 to 70, so that both the vector body and the scalar
// tail are exercised, out-of-place and in-place. The scalar tail computes the product in float and
// narrows it with saturate_cast<> -> cvRound(), which must saturate (#28557).
template<typename T> static void checkMulOverflow(int depth, const std::vector<T>& vals)
{
    const int nvals = (int)vals.size();
    for (int n = 1; n <= 70; n++)
    {
        Mat a(1, n, depth), b(1, n, depth), ref_ab(1, n, depth), ref_aa(1, n, depth);
        for (int i = 0; i < n; i++)
        {
            T x = vals[i % nvals], y = vals[(i * 7 + 3) % nvals];
            a.at<T>(0, i) = x;
            b.at<T>(0, i) = y;
            ref_ab.at<T>(0, i) = saturate_cast<T>((int64)x * (int64)y);
            ref_aa.at<T>(0, i) = saturate_cast<T>((int64)x * (int64)x);
        }
        Mat c;
        cv::multiply(a, b, c);
        EXPECT_EQ(0, cvtest::norm(c, ref_ab, NORM_INF)) << "multiply(a, b, c), depth=" << depth << ", n=" << n;
        c = a.mul(b);
        EXPECT_EQ(0, cvtest::norm(c, ref_ab, NORM_INF)) << "a.mul(b), depth=" << depth << ", n=" << n;
        cv::pow(a, 2, c);
        EXPECT_EQ(0, cvtest::norm(c, ref_aa, NORM_INF)) << "pow(a, 2, c), depth=" << depth << ", n=" << n;

        Mat d = a.clone();
        cv::multiply(d, b, d);
        EXPECT_EQ(0, cvtest::norm(d, ref_ab, NORM_INF)) << "multiply(a, b, a), depth=" << depth << ", n=" << n;
        d = a.clone();
        cv::multiply(b, d, d);
        EXPECT_EQ(0, cvtest::norm(d, ref_ab, NORM_INF)) << "multiply(b, a, a), depth=" << depth << ", n=" << n;
        d = a.clone();
        cv::pow(d, 2, d);
        EXPECT_EQ(0, cvtest::norm(d, ref_aa, NORM_INF)) << "pow(a, 2, a), depth=" << depth << ", n=" << n;
    }
}

TEST(Core_Arithm, mul_overflow_tail_and_inplace)
{
    checkMulOverflow<uchar>(CV_8U, {0, 1, 2, 15, 16, 17, 100, 128, 200, 254, 255});
    checkMulOverflow<schar>(CV_8S, {-128, -127, -100, -12, -11, -1, 0, 1, 11, 12, 100, 127});
    // 46341^2 and 65535^2 exceed INT_MAX, 46340^2 does not
    checkMulOverflow<ushort>(CV_16U, {0, 1, 2, 255, 256, 257, 300, 46340, 46341, 50000, 65534, 65535});
    checkMulOverflow<short>(CV_16S, {-32768, -32767, -256, -182, -181, -1, 0, 1, 181, 182, 256, 32767});
}


// https://github.com/opencv/opencv/issues/29880
typedef testing::TestWithParam< tuple<perf::MatDepth, int> > Core_AddWeighted_regression29880;

TEST_P(Core_AddWeighted_regression29880, dtype)
{
    const int sdepth = get<0>(GetParam());
    const int dtype = get<1>(GetParam());
    const int ddepth = dtype < 0 ? sdepth : dtype;

    cv::Mat src(4, 4, CV_MAKETYPE(sdepth, 1), cv::Scalar::all(1)), dst, dst64f;
    cv::addWeighted(src, 2.0, src, 3.0, 4.0, dst, dtype);
    ASSERT_EQ(ddepth, dst.depth());
    dst.convertTo(dst64f, CV_64F);
    EXPECT_EQ(0, cv::countNonZero(dst64f != (ddepth == CV_Bool ? 1.0 : 9.0)));
}

// sdepth excludes CV_Bool: addWeighted now rejects Bool sources outright, see below.
INSTANTIATE_TEST_CASE_P(/**/, Core_AddWeighted_regression29880, testing::Combine(
    testing::Values(CV_8U, CV_8S, CV_16U, CV_16S, CV_16F, CV_16BF, CV_32F),
    testing::Values(-1, CV_8U, CV_32F, CV_64F, CV_Bool)));

// CV_Bool sources are disabled per https://github.com/opencv/opencv/pull/29883#issuecomment-5569942015:
// the user should cast explicitly instead.
typedef testing::TestWithParam<int> Core_AddWeighted_boolInput_29880;

TEST_P(Core_AddWeighted_boolInput_29880, throws)
{
    const int dtype = GetParam();
    cv::Mat src(4, 4, CV_MAKETYPE(CV_Bool, 1), cv::Scalar::all(1)), dst;
    ASSERT_THROW(cv::addWeighted(src, 2.0, src, 3.0, 4.0, dst, dtype), cv::Exception);
}

INSTANTIATE_TEST_CASE_P(/**/, Core_AddWeighted_boolInput_29880,
    testing::Values(-1, CV_8U, CV_32F, CV_64F, CV_Bool));

// The dtype=CV_64F path computes at fp32 (addWeighted's native work precision for 8U..32F sources)
// and casts the RESULT up to fp64, rather than widening the sources to fp64 before the op; the two
// give different bit patterns for a generic alpha, so this pins down which one actually runs.
TEST(Core_Arithm, addWeighted_fp64_uses_fp32_intermediate_29880)
{
    const float srcVal = 100.f, alpha = 1.f/3, beta = 0.f, gamma = 0.f;
    cv::Mat src(1, 1, CV_8UC1, cv::Scalar(srcVal)), dst;
    cv::addWeighted(src, (double)alpha, src, (double)beta, (double)gamma, dst, CV_64F);

    const double fp32Then64 = (double)cv::saturate_cast<float>(srcVal*alpha + srcVal*beta + gamma);
    const double fp64Only = (double)srcVal*(double)alpha + (double)srcVal*(double)beta + (double)gamma;
    ASSERT_NE(fp32Then64, fp64Only) << "chosen alpha does not distinguish the two code paths";
    EXPECT_EQ(fp32Then64, dst.at<double>(0, 0));
}

struct InRangeScalarBoundCase
{
    const char* name;
    Mat src;
    Scalar lowerScalar;
    Scalar upperScalar;
    Mat lowerMat;
    Mat upperMat;
    bool useMatBounds;
    Mat expected;

    static InRangeScalarBoundCase fromScalars(const char* caseName, const Mat& srcMat,
                                              const Scalar& lb, const Scalar& ub,
                                              const Mat& expectedMask)
    {
        return {caseName, srcMat, lb, ub, Mat(), Mat(), false, expectedMask};
    }

    static InRangeScalarBoundCase fromMats(const char* caseName, const Mat& srcMat,
                                           const Mat& lb, const Mat& ub,
                                           const Mat& expectedMask)
    {
        return {caseName, srcMat, Scalar(), Scalar(), lb, ub, true, expectedMask};
    }
};

void PrintTo(const InRangeScalarBoundCase& c, std::ostream* os)
{
    *os << c.name;
}

template<typename T>
static Mat makeScalarMat(int type, const T& value)
{
    Mat m(1, 1, type);
    m.at<T>(0, 0) = value;
    return m;
}

template<typename T>
static Mat makeRowMat(int type, std::initializer_list<T> values)
{
    Mat m(1, static_cast<int>(values.size()), type);
    std::copy(values.begin(), values.end(), m.ptr<T>());
    return m;
}

static std::string inRangeScalarBoundCaseName(
    const testing::TestParamInfo<InRangeScalarBoundCase>& info)
{
    return info.param.name;
}

static void runInRangeScalarBoundCase(const InRangeScalarBoundCase& c)
{
    SCOPED_TRACE(c.name);
    Mat dst;
    if (c.useMatBounds)
        cv::inRange(c.src, c.lowerMat, c.upperMat, dst);
    else
        cv::inRange(c.src, c.lowerScalar, c.upperScalar, dst);
    ASSERT_EQ(c.expected.size(), dst.size());
    ASSERT_EQ(c.expected.type(), dst.type());
    EXPECT_EQ(0, cv::norm(dst, c.expected, cv::NORM_INF));
}

static std::vector<InRangeScalarBoundCase> getInRangeFractionalAndWideBoundCases()
{
    const Mat u8Src = Mat_<uchar>({1, 5}, {0, 1, 127, 128, 255});
    const Mat u8Zero = Mat_<uchar>({1, 5}, {0, 0, 0, 0, 0});
    const Mat u8All = Mat_<uchar>({1, 5}, {255, 255, 255, 255, 255});
    const Mat u8OnlyOne = Mat_<uchar>({1, 5}, {0, 255, 0, 0, 0});
    const Mat onlyMiddle = Mat_<uchar>({1, 3}, {0, 255, 0});
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    return {
        InRangeScalarBoundCase::fromScalars("u8_fractional_empty_0_1_0_9",
            u8Src, Scalar(0.1), Scalar(0.9), u8Zero),
        InRangeScalarBoundCase::fromScalars("u8_fractional_empty_127_1_127_9",
            u8Src, Scalar(127.1), Scalar(127.9), u8Zero),
        InRangeScalarBoundCase::fromScalars("u8_wide_upper_2147483648",
            u8Src, Scalar(0), Scalar(2147483648.0), u8All),
        InRangeScalarBoundCase::fromScalars("u8_wide_upper_2147483647",
            u8Src, Scalar(0), Scalar(2147483647.0), u8All),
        InRangeScalarBoundCase::fromScalars("u8_fractional_0_1_1_9",
            u8Src, Scalar(0.1), Scalar(1.9), u8OnlyOne),
        InRangeScalarBoundCase::fromScalars("s16_fractional_neg1_9_neg0_1",
            Mat_<short>({1, 5}, {-2, -1, 0, 1, 2}), Scalar(-1.9), Scalar(-0.1), u8OnlyOne),
        InRangeScalarBoundCase::fromScalars("s8_fractional_neg0_9_0_9",
            Mat_<schar>({1, 3}, {-128, 0, 127}), Scalar(-0.9), Scalar(0.9), onlyMiddle),
        InRangeScalarBoundCase::fromScalars("s32_fractional_neg0_9_0_9",
            Mat_<int>({1, 3}, {INT_MIN, 0, INT_MAX}), Scalar(-0.9), Scalar(0.9), onlyMiddle),
        InRangeScalarBoundCase::fromScalars("u16_fractional_0_1_1_9",
            Mat_<ushort>({1, 3}, {0, 1, 65535}), Scalar(0.1), Scalar(1.9), onlyMiddle),
        InRangeScalarBoundCase::fromScalars("u16_full_range_0_65535",
            Mat_<ushort>({1, 3}, {0, 1, 65535}), Scalar(0), Scalar(65535), Mat_<uchar>({1, 3}, {255, 255, 255})),
        InRangeScalarBoundCase::fromMats("f32_mat_bounds_1_2",
            Mat_<float>({1, 3}, {0.f, 1.f, 2.f}),
            makeScalarMat<float>(CV_32F, 1.f), makeScalarMat<float>(CV_32F, 2.f),
            Mat_<uchar>({1, 3}, {0, 255, 255})),
        InRangeScalarBoundCase::fromScalars("u32_wide_bounds_high_half",
            Mat_<unsigned>({1, 3}, {0u, 2147483648u, 4294967295u}),
            Scalar(2147483648.0), Scalar(4294967295.0), Mat_<uchar>({1, 3}, {0, 255, 255})),
        InRangeScalarBoundCase::fromScalars("u8_neg_inf_to_pos_inf",
            u8Src, Scalar(-inf), Scalar(inf), u8All),
        InRangeScalarBoundCase::fromScalars("u8_neg_inf_to_1",
            u8Src, Scalar(-inf), Scalar(1), Mat_<uchar>({1, 5}, {255, 255, 0, 0, 0})),
        InRangeScalarBoundCase::fromScalars("u8_128_to_pos_inf",
            u8Src, Scalar(128), Scalar(inf), Mat_<uchar>({1, 5}, {0, 0, 0, 255, 255})),
        InRangeScalarBoundCase::fromScalars("u8_nan_lower_empty",
            u8Src, Scalar(nan), Scalar(255), u8Zero),
        InRangeScalarBoundCase::fromScalars("u8_nan_upper_empty",
            u8Src, Scalar(0), Scalar(nan), u8Zero),
        InRangeScalarBoundCase::fromScalars("u8_pos_inf_to_pos_inf_empty",
            u8Src, Scalar(inf), Scalar(inf), u8Zero),
        InRangeScalarBoundCase::fromScalars("u8_neg_inf_to_neg_inf_empty",
            u8Src, Scalar(-inf), Scalar(-inf), u8Zero)
    };
}

typedef testing::TestWithParam<InRangeScalarBoundCase> Core_InRangeScalarFractionalAndWideBounds;

TEST_P(Core_InRangeScalarFractionalAndWideBounds, accuracy)
{
    runInRangeScalarBoundCase(GetParam());
}

INSTANTIATE_TEST_CASE_P(
    /**/,
    Core_InRangeScalarFractionalAndWideBounds,
    testing::ValuesIn(getInRangeFractionalAndWideBoundCases()),
    inRangeScalarBoundCaseName);

static std::vector<InRangeScalarBoundCase> getInRangeMultichannelAnd64BitCases()
{
    const Mat u8c3Src = makeRowMat<Vec3b>(CV_8UC3, {Vec3b(1, 7, 255), Vec3b(0, 7, 255)});
    const Mat firstOnly2 = Mat_<uchar>({1, 2}, {255, 0});
    const Mat zero2 = Mat_<uchar>({1, 2}, {0, 0});
    const Mat all2 = Mat_<uchar>({1, 2}, {255, 255});
    const Mat firstOnly3 = Mat_<uchar>({1, 3}, {255, 0, 0});
    const Mat zero3 = Mat_<uchar>({1, 3}, {0, 0, 0});

    const Mat signedSrc = makeRowMat<int64>(CV_64SC1, {INT64_MIN, 0, INT64_MAX});
    const Mat unsignedSrc = makeRowMat<uint64>(CV_64UC1, {0, UINT64_MAX});
    const double inf = std::numeric_limits<double>::infinity();
    const uint64 largeUnsigned = static_cast<uint64>(INT64_MAX) + 1;

    typedef Vec<uint64, 2> Vec2u64;
    typedef Vec<int64, 2> Vec2s64;
    typedef Vec<uint64, 3> Vec3u64;
    typedef Vec<int64, 3> Vec3s64;

    const Mat s64c3Src = makeRowMat<Vec3s64>(CV_64SC3, {
        Vec3s64(10, 15, 20), Vec3s64(10, 21, 20), Vec3s64(-1, 15, 20)
    });
    const Mat u64c3Src = makeRowMat<Vec3u64>(CV_64UC3, {
        Vec3u64(0, 5, 10), Vec3u64(0, 11, 10), Vec3u64(UINT64_MAX, 5, 10)
    });

    return {
        InRangeScalarBoundCase::fromScalars("u8c3_fractional_per_channel_match",
            u8c3Src, Scalar(0.1, 5, 0), Scalar(1.9, 10, 255), firstOnly2),
        InRangeScalarBoundCase::fromScalars("u8c3_fractional_empty_channel1",
            u8c3Src, Scalar(0, 0.1, 0), Scalar(255, 0.9, 255), zero2),
        InRangeScalarBoundCase::fromMats("u8c3_same_depth_1x1_broadcast",
            u8c3Src, makeScalarMat<uchar>(CV_8U, 1), makeScalarMat<uchar>(CV_8U, 255), firstOnly2),
        InRangeScalarBoundCase::fromMats("u8c3_same_depth_1x1c3_exact",
            u8c3Src,
            makeScalarMat<Vec3b>(CV_8UC3, Vec3b(1, 7, 255)),
            makeScalarMat<Vec3b>(CV_8UC3, Vec3b(1, 7, 255)),
            firstOnly2),
        InRangeScalarBoundCase::fromMats("u8c3_f64_1x1_broadcast",
            u8c3Src, makeScalarMat<double>(CV_64F, 0.0), makeScalarMat<double>(CV_64F, 255.0), all2),
        InRangeScalarBoundCase::fromScalars("s64_neg_inf_to_pos_inf",
            signedSrc, Scalar(-inf), Scalar(inf), Mat_<uchar>({1, 3}, {255, 255, 255})),
        InRangeScalarBoundCase::fromScalars("s64_above_max_to_pos_inf_empty",
            signedSrc, Scalar(9223372036854775808.0), Scalar(inf), zero3),
        InRangeScalarBoundCase::fromMats("s64_exact_int64_max",
            signedSrc,
            makeScalarMat<int64>(CV_64S, INT64_MAX),
            makeScalarMat<int64>(CV_64S, INT64_MAX),
            Mat_<uchar>({1, 3}, {0, 0, 255})),
        InRangeScalarBoundCase::fromScalars("u64_zero_to_pos_inf",
            unsignedSrc, Scalar(0), Scalar(inf), all2),
        InRangeScalarBoundCase::fromScalars("u64_above_max_to_pos_inf_empty",
            unsignedSrc, Scalar(18446744073709551616.0), Scalar(inf), zero2),
        InRangeScalarBoundCase::fromMats("u64_exact_uint64_max",
            unsignedSrc,
            makeScalarMat<uint64>(CV_64U, UINT64_MAX),
            makeScalarMat<uint64>(CV_64U, UINT64_MAX),
            Mat_<uchar>({1, 2}, {0, 255})),
        InRangeScalarBoundCase::fromMats("s64_with_u64_above_int64_max_empty",
            signedSrc,
            makeScalarMat<uint64>(CV_64UC1, largeUnsigned),
            makeScalarMat<uint64>(CV_64UC1, largeUnsigned),
            zero3),
        InRangeScalarBoundCase::fromMats("s64_with_u64_zero_to_uint64_max",
            signedSrc,
            makeScalarMat<uint64>(CV_64U, 0),
            makeScalarMat<uint64>(CV_64U, UINT64_MAX),
            Mat_<uchar>({1, 3}, {0, 255, 255})),
        InRangeScalarBoundCase::fromMats("u64_with_s64_int64_min_to_zero",
            unsignedSrc,
            makeScalarMat<int64>(CV_64S, INT64_MIN),
            makeScalarMat<int64>(CV_64S, 0),
            firstOnly2),
        InRangeScalarBoundCase::fromMats("s64c3_with_u64c2_partial_broadcast",
            s64c3Src,
            makeScalarMat<Vec2u64>(CV_64UC2, Vec2u64(10, UINT64_MAX)),
            makeScalarMat<Vec2u64>(CV_64UC2, Vec2u64(20, 0)),
            firstOnly3),
        InRangeScalarBoundCase::fromMats("s64c3_with_u64c2_partial_above_max_empty",
            makeRowMat<Vec3s64>(CV_64SC3, {Vec3s64(0, 0, 0), Vec3s64(INT64_MAX, INT64_MAX, INT64_MAX)}),
            makeScalarMat<Vec2u64>(CV_64UC2, Vec2u64(largeUnsigned, 0)),
            makeScalarMat<Vec2u64>(CV_64UC2, Vec2u64(UINT64_MAX, 10)),
            zero2),
        InRangeScalarBoundCase::fromMats("u64c3_with_s64c2_partial_broadcast",
            u64c3Src,
            makeScalarMat<Vec2s64>(CV_64SC2, Vec2s64(INT64_MIN, 100)),
            makeScalarMat<Vec2s64>(CV_64SC2, Vec2s64(10, -1)),
            firstOnly3),
        InRangeScalarBoundCase::fromMats("u64c3_with_s64c2_partial_negative_upper_empty",
            makeRowMat<Vec3u64>(CV_64UC3, {Vec3u64(0, 0, 0), Vec3u64(1, 1, 1)}),
            makeScalarMat<Vec2s64>(CV_64SC2, Vec2s64(INT64_MIN, 0)),
            makeScalarMat<Vec2s64>(CV_64SC2, Vec2s64(-1, 10)),
            zero2),
        InRangeScalarBoundCase::fromMats("s64c3_with_u64c3_per_channel_exact",
            makeRowMat<Vec3s64>(CV_64SC3, {
                Vec3s64(0, INT64_MAX, 5), Vec3s64(-1, INT64_MAX, 5), Vec3s64(0, INT64_MAX - 1, 5)
            }),
            makeScalarMat<Vec3u64>(CV_64UC3, Vec3u64(0, largeUnsigned - 1, 1)),
            makeScalarMat<Vec3u64>(CV_64UC3, Vec3u64(10, UINT64_MAX, 5)),
            firstOnly3),
        InRangeScalarBoundCase::fromMats("u64c3_with_s64c3_per_channel_exact",
            makeRowMat<Vec3u64>(CV_64UC3, {
                Vec3u64(0, 5, 10), Vec3u64(0, 11, 10), Vec3u64(1, 5, 10)
            }),
            makeScalarMat<Vec3s64>(CV_64SC3, Vec3s64(INT64_MIN, 5, 10)),
            makeScalarMat<Vec3s64>(CV_64SC3, Vec3s64(0, 10, 10)),
            firstOnly3),
        InRangeScalarBoundCase::fromScalars("u8c3_uniform_fractional_bounds",
            makeRowMat<Vec3b>(CV_8UC3, {Vec3b(1, 1, 1), Vec3b(0, 1, 1), Vec3b(2, 1, 1)}),
            Scalar::all(0.1), Scalar::all(1.9), firstOnly3),
        InRangeScalarBoundCase::fromScalars("u8c3_effective_uniform_fractional_bounds",
            makeRowMat<Vec3b>(CV_8UC3, {Vec3b(1, 1, 1), Vec3b(1, 2, 1)}),
            Scalar(0.1, 0.2, 0.9), Scalar(1.9, 1.5, 1.1), firstOnly2),
        InRangeScalarBoundCase::fromScalars("u8c3_nonuniform_single_arg_scalar",
            makeRowMat<Vec3b>(CV_8UC3, {Vec3b(1, 0, 0), Vec3b(1, 1, 0)}),
            Scalar(1), Scalar(255), firstOnly2),
        InRangeScalarBoundCase::fromScalars("f32c3_uniform_scalar_all",
            makeRowMat<Vec3f>(CV_32FC3, {Vec3f(0.5f, 1.0f, 1.5f), Vec3f(0.4f, 1.0f, 1.5f)}),
            Scalar::all(0.5), Scalar::all(1.5), firstOnly2),
        InRangeScalarBoundCase::fromMats("f32c3_uniform_1x1_f32_broadcast",
            makeRowMat<Vec3f>(CV_32FC3, {Vec3f(0.5f, 1.0f, 1.5f), Vec3f(0.5f, 1.6f, 1.5f)}),
            makeScalarMat<float>(CV_32F, 0.5f), makeScalarMat<float>(CV_32F, 1.5f), firstOnly2),
        InRangeScalarBoundCase::fromMats("f32c3_partial_1x1_f32c2_broadcast",
            makeRowMat<Vec3f>(CV_32FC3, {Vec3f(0.5f, 1.0f, 1.5f), Vec3f(0.5f, 1.6f, 1.5f)}),
            makeScalarMat<Vec2f>(CV_32FC2, Vec2f(0.5f, 99.f)),
            makeScalarMat<Vec2f>(CV_32FC2, Vec2f(1.5f, -99.f)),
            firstOnly2),
        InRangeScalarBoundCase::fromScalars("f32c1_double_scalar_float_precision",
            Mat_<float>({1, 2}, {0.7f, 0.6999f}),
            Scalar(0.7), Scalar(0.7), firstOnly2)
    };
}

typedef testing::TestWithParam<InRangeScalarBoundCase> Core_InRangeScalarMultichannelAnd64Bit;

TEST_P(Core_InRangeScalarMultichannelAnd64Bit, accuracy)
{
    runInRangeScalarBoundCase(GetParam());
}

INSTANTIATE_TEST_CASE_P(
    /**/,
    Core_InRangeScalarMultichannelAnd64Bit,
    testing::ValuesIn(getInRangeMultichannelAnd64BitCases()),
    inRangeScalarBoundCaseName);

TEST(Core_Arithm, InRangeMultichannelMatrixBounds)
{
    Vec3f pixels[] = { Vec3f(1.f, 7.f, 20.f), Vec3f(1.f, 3.f, 20.f) };
    const Mat src(1, 2, CV_32FC3, pixels);
    Vec3f lowerValue(0.5f, 6.f, 19.f), upperValue(1.5f, 8.f, 21.f);
    const Mat lower(1, 1, CV_32FC3, &lowerValue);
    const Mat upper(1, 1, CV_32FC3, &upperValue);
    Mat dst;
    cv::inRange(src, lower, upper, dst);
    const Mat expected = Mat_<uchar>({1, 2}, {255, 0});
    EXPECT_EQ(0, cv::norm(dst, expected, cv::NORM_INF));
}

// https://github.com/opencv/opencv/issues/30153
TEST(Core_Arithm, inRange_unsupported_depth_30153)
{
    for (int depth : {CV_Bool, CV_8F_E4M3FN, CV_8F_E4M3FNUZ})
    {
        for (int cn : {1, 3})
        {
            cv::Mat src(4, 4, CV_MAKETYPE(depth, cn), cv::Scalar::all(0)), dst;
            EXPECT_THROW(cv::inRange(src, cv::Scalar::all(0), cv::Scalar::all(1), dst), cv::Exception);
            EXPECT_THROW(cv::inRange(src, src, src, dst), cv::Exception);
        }
    }
}

TEST(Core_Arithm, sum_unsupported_depth)
{
    for (int depth : {CV_Bool})
    {
        for (int cn : {1, 3})
        {
            if (depth == CV_Bool && cn == 1)
                continue; // single-channel CV_Bool is supported by cv::sum
            cv::Mat src(4, 4, CV_MAKETYPE(depth, cn), cv::Scalar::all(0));
            try
            {
                cv::sum(src);
                ADD_FAILURE() << "cv::sum did not throw for " << cv::typeToString(src.type());
            }
            catch (const cv::Exception& e)
            {
                EXPECT_NE(std::string::npos, e.err.find(cv::typeToString(src.type()))) << e.err;
            }
        }
    }
}

TEST(Core_Arithm, min_empty)
{
  cv::Mat A, B, C;
  cv::max(A,B,C);
  EXPECT_TRUE(C.empty());
}

TEST(Core_Arithm, empty_sum)
{
  cv::Mat empty_mat;
  cv::add(empty_mat, cv::Scalar(1.0), empty_mat);
  ASSERT_TRUE(empty_mat.empty());
  ASSERT_THROW(cv::Mat empty_sum = empty_mat + cv::Scalar(1.0), cv::Exception);
}

TEST(Core_Arithm, mul_8u_8s_uses_fp32_intermediate)
{
    // CV_8U: float32: (1 * 0.7f) * 175 = 122.49999... -> 122; float16: 123
    {
        cv::Mat a(1, 128, CV_8UC1, cv::Scalar(1));
        cv::Mat b(1, 128, CV_8UC1, cv::Scalar(175));
        cv::Mat dst;
        cv::multiply(a, b, dst, 0.7);
        EXPECT_EQ(0, cv::countNonZero(dst != 122));
    }
    // CV_8S: float32: (-124 * (1/7.f)) * -5 = 88.5714... -> 89; float16: 88
    {
        cv::Mat a(1, 128, CV_8SC1, cv::Scalar(-124));
        cv::Mat b(1, 128, CV_8SC1, cv::Scalar(-5));
        cv::Mat dst;
        cv::multiply(a, b, dst, 1.0 / 7.0);
        EXPECT_EQ(0, cv::countNonZero(dst != 89));
    }
}

TEST(Core_Arithm, div_8u_8s_uses_fp32_intermediate)
{
    const double scale = 6.0 / 19.0;
    // CV_8U
    {
        cv::Mat a(1, 128, CV_8UC1, cv::Scalar(103));
        cv::Mat b(1, 128, CV_8UC1, cv::Scalar(65));
        cv::Mat dst;
        cv::divide(a, b, dst, scale);
        EXPECT_EQ(0, cv::countNonZero(dst != 1));
    }
    // CV_8S
    {
        cv::Mat a(1, 128, CV_8SC1, cv::Scalar(-103));
        cv::Mat b(1, 128, CV_8SC1, cv::Scalar(-65));
        cv::Mat dst;
        cv::divide(a, b, dst, scale);
        EXPECT_EQ(0, cv::countNonZero(dst != 1));
    }
}

TEST(Core_Arithm, addWeighted_8u_8s_uses_fp32_intermediate)
{
    // CV_8U precision: float32: 1 * (1/3.f) + 1 * (2/3.f) + 0.5f = 1.5f -> 2; float16: 1
    {
        cv::Mat a(1, 128, CV_8UC1, cv::Scalar(1));
        cv::Mat b(1, 128, CV_8UC1, cv::Scalar(1));
        cv::Mat dst;
        cv::addWeighted(a, 1.0 / 3.0, b, 2.0 / 3.0, 0.5, dst);
        EXPECT_EQ(0, cv::countNonZero(dst != 2));
    }
    // CV_8U overflow avoidance: 255 * 300 - 255 * 299 = 255; float16 intermediate overflows > 65504 to inf/nan
    {
        cv::Mat a(1, 128, CV_8UC1, cv::Scalar(255));
        cv::Mat b(1, 128, CV_8UC1, cv::Scalar(255));
        cv::Mat dst;
        cv::addWeighted(a, 300.0, b, -299.0, 0.0, dst);
        EXPECT_EQ(0, cv::countNonZero(dst != 255));
    }
    // CV_8S precision: float32: -1 * (1/3.f) + -1 * (2/3.f) - 0.5f = -1.5f -> -2; float16: -1
    {
        cv::Mat a(1, 128, CV_8SC1, cv::Scalar(-1));
        cv::Mat b(1, 128, CV_8SC1, cv::Scalar(-1));
        cv::Mat dst;
        cv::addWeighted(a, 1.0 / 3.0, b, 2.0 / 3.0, -0.5, dst);
        EXPECT_EQ(0, cv::countNonZero(dst != -2));
    }
    // CV_8S overflow avoidance: 127 * 600 - 127 * 599 = 127; float16 intermediate overflows > 65504 to inf/nan
    {
        cv::Mat a(1, 128, CV_8SC1, cv::Scalar(127));
        cv::Mat b(1, 128, CV_8SC1, cv::Scalar(127));
        cv::Mat dst;
        cv::addWeighted(a, 600.0, b, -599.0, 0.0, dst);
        EXPECT_EQ(0, cv::countNonZero(dst != 127));
    }
}

// patchNaNs replaces every NaN (either sign) and keeps numbers and infinities, including the 16-bit float depths
typedef testing::TestWithParam<int> Core_PatchNaNs;

TEST_P(Core_PatchNaNs, replaces_only_nans)
{
    const int depth = GetParam();
    Mat src64(3, 37, CV_64F);   // 111 values: wide enough for the SIMD loop, odd for the scalar tail
    for (int i = 0; i < (int)src64.total(); i++)
        src64.at<double>(i) = i % 5 == 0 ? (i % 2 ? NAN : -NAN) :
                              i % 7 == 0 ? (i % 2 ? INFINITY : -INFINITY) : i - 50.0;

    Mat a;
    src64.convertTo(a, depth);
    cv::patchNaNs(a, 7.5);
    ASSERT_EQ(depth, a.depth());

    Mat res;
    a.convertTo(res, CV_64F);
    for (int i = 0; i < (int)src64.total(); i++)
    {
        double expected = cvIsNaN(src64.at<double>(i)) ? 7.5 : src64.at<double>(i);
        EXPECT_EQ(expected, res.at<double>(i)) << i;
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_PatchNaNs, testing::Values(CV_16F, CV_16BF, CV_32F, CV_64F));

typedef testing::TestWithParam<int> Core_PatchNaNs_FP8;

TEST_P(Core_PatchNaNs_FP8, all_byte_values)
{
    const int depth = GetParam();
    // 256 elements covers every possible FP8 byte encoding and exercises both SIMD and scalar tail
    Mat a(1, 256, depth);
    uchar* p = a.ptr<uchar>();
    for (int i = 0; i < 256; i++)
        p[i] = (uchar)i;

    cv::patchNaNs(a, 7.5);
    ASSERT_EQ(depth, a.depth());

    uchar expectedVal = 0;
    if (depth == CV_8F_E4M3FN)
    {
        fp8_t v(7.5f);
        memcpy(&expectedVal, &v, 1);
    }
    else
    {
        fp8a_t v(7.5f);
        memcpy(&expectedVal, &v, 1);
    }

    for (int i = 0; i < 256; i++)
    {
        const bool isNan = depth == CV_8F_E4M3FN ? ((i & 0x7f) == 0x7f) : (i == 0x80);
        EXPECT_EQ(isNan ? expectedVal : (uchar)i, p[i]) << "byte " << i;
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_PatchNaNs_FP8, testing::Values(CV_8F_E4M3FN, CV_8F_E4M3FNUZ));

TEST(Core_Multiply, scale_simd_scalar_consistency)
{
    const float big = std::ldexp(1.0f, 80);    // exact power of 2 (< FLT_MAX = 2^128)
    const float small = std::ldexp(1.0f, -80);

    // Two contiguous inputs: (a * s) * b = 2^80 vs (a * b) * s = +inf.
    {
        Mat a(1, 65, CV_32F, Scalar(big));
        Mat b(1, 65, CV_32F, Scalar(big));
        cv::multiply(a, b, a, small);   // in-place -> tail element 64 uses EwMul::scl
        EXPECT_EQ(a.at<float>(0),  big);
        EXPECT_EQ(a.at<float>(64), big);
    }

    // src1 scalar/column broadcast (s1x == 0): SIMD folds scale into src1, computing (b * s) * a = 2^80;
    // without canonicalizing src1 onto src0, the scalar tail would compute (a * s) * b = +inf.
    {
        Mat a(1, 65, CV_32F, Scalar(big));
        Mat b(1, 1, CV_32F, Scalar(small));
        cv::multiply(a, b, a, big);
        EXPECT_EQ(a.at<float>(0),  big);
        EXPECT_EQ(a.at<float>(64), big);
    }
    {
        Mat a(1, 65, CV_32F, Scalar(big));
        cv::multiply(a, Scalar(small), a, big);
        EXPECT_EQ(a.at<float>(0),  big);
        EXPECT_EQ(a.at<float>(64), big);
    }

    // src1 short-row broadcast (s1y == 0, width <= 4): short-row SIMD processes full row blocks and
    // leaves row 64 for the scalar loop.
    {
        Mat a(65, 3, CV_32F, Scalar(big));
        Mat b(1, 3, CV_32F, Scalar(small));
        cv::multiply(a, b, a, big);
        EXPECT_EQ(a.at<float>(0, 0),  big);
        EXPECT_EQ(a.at<float>(64, 0), big);
    }

    // src1 wide-row broadcast (s1y == 0, width > 4):
    {
        Mat a(2, 65, CV_32F, Scalar(big));
        Mat b(1, 65, CV_32F, Scalar(small));
        cv::multiply(a, b, a, big);
        EXPECT_EQ(a.at<float>(0, 0),  big);
        EXPECT_EQ(a.at<float>(1, 64), big);
    }

    // CV_64F broadcast (covers v_float64 SIMD and scalarBinaryKernel fallback):
    {
        const double big64 = std::ldexp(1.0, 600);
        const double small64 = std::ldexp(1.0, -600);
        Mat a(1, 65, CV_64F, Scalar(big64));
        Mat b(1, 1, CV_64F, Scalar(small64));
        cv::multiply(a, b, a, big64);
        EXPECT_EQ(a.at<double>(0),  big64);
        EXPECT_EQ(a.at<double>(64), big64);
    }
}

// cv::compare had no CV_Bool kernel for the matrix/matrix form, so every comparison of two
// CV_Bool matrices threw "no kernel for this op/type combination" while the matrix/scalar
// overload of the same function worked. CV_Bool is logical: a byte is true when it is non-zero,
// which is how countNonZero, norm and the scalar overload already read it. A matrix wrapping an
// external buffer is never converted, so bytes other than 0 and 1 are reachable through the
// public API and must not compare as integers.
typedef testing::TestWithParam<int> Core_CompareBool_canonical;
typedef testing::TestWithParam<int> Core_CompareBool_nonCanonical;
typedef testing::TestWithParam<int> Core_CompareBool_scalarAgreement;

// Canonical 0/1 operands: the result must match the same comparison done on CV_8U.
TEST_P(Core_CompareBool_canonical, matches_CV_8U)
{
    const int op = GetParam();
    uchar abytes[4] = { 0, 0, 1, 1 };
    uchar bbytes[4] = { 0, 1, 0, 1 };
    const Mat ab(1, 4, CV_Bool, abytes), bb(1, 4, CV_Bool, bbytes);
    const Mat au(1, 4, CV_8U, abytes), bu(1, 4, CV_8U, bbytes);

    Mat got, want;
    ASSERT_NO_THROW(cv::compare(ab, bb, got, op));
    cv::compare(au, bu, want, op);
    EXPECT_EQ(0, cv::norm(got, want, NORM_INF));
}

// Non-canonical bytes: 1, 2 and 255 all mean true, so each must compare exactly as 1 does.
TEST_P(Core_CompareBool_nonCanonical, true_bytes_compare_as_one)
{
    const int op = GetParam();
    uchar raw[4] = { 0, 1, 2, 255 };
    uchar one[4] = { 0, 1, 1, 1 };
    const Mat a(1, 4, CV_Bool, raw), canonical(1, 4, CV_Bool, one);
    uchar ones[4] = { 1, 1, 1, 1 };
    const Mat rhs(1, 4, CV_Bool, ones);

    Mat got, want;
    ASSERT_NO_THROW(cv::compare(a, rhs, got, op));
    cv::compare(canonical, rhs, want, op);
    EXPECT_EQ(0, cv::norm(got, want, NORM_INF)) << "non-canonical bytes must compare logically";
}

// The matrix/matrix form must agree with the matrix/scalar form, which already worked.
TEST_P(Core_CompareBool_scalarAgreement, matrix_matrix_matches_matrix_scalar)
{
    const int op = GetParam();
    uchar raw[4] = { 0, 1, 2, 255 };
    const Mat a(1, 4, CV_Bool, raw);
    uchar ones[4] = { 1, 1, 1, 1 };
    const Mat rhs(1, 4, CV_Bool, ones);

    Mat fromMat, fromScalar;
    cv::compare(a, rhs, fromMat, op);
    cv::compare(a, Scalar(1), fromScalar, op);
    EXPECT_EQ(0, cv::norm(fromMat, fromScalar, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Core_CompareBool_canonical,
    testing::Values(CMP_EQ, CMP_NE, CMP_GT, CMP_GE, CMP_LT, CMP_LE));
INSTANTIATE_TEST_CASE_P(/**/, Core_CompareBool_nonCanonical,
    testing::Values(CMP_EQ, CMP_NE, CMP_GT, CMP_GE, CMP_LT, CMP_LE));
INSTANTIATE_TEST_CASE_P(/**/, Core_CompareBool_scalarAgreement,
    testing::Values(CMP_EQ, CMP_NE, CMP_GT, CMP_GE, CMP_LT, CMP_LE));

// https://github.com/opencv/opencv/issues/31385
typedef testing::TestWithParam< tuple<perf::MatDepth, int> > Core_CompareFP8;

TEST_P(Core_CompareFP8, matrix_matrix_and_nan_signed_zero)
{
    const int depth = get<0>(GetParam());
    const int op = get<1>(GetParam());
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    const float aVals[8] = { -4.0f, -0.0f, +0.0f, 0.125f, 2.0f, 3.5f, qnan, 240.0f };
    const float bVals[8] = { -2.0f, +0.0f, -0.0f, 0.25f,  2.0f, 1.5f, 1.0f, qnan   };
    Mat a, b, a32f, b32f;
    Mat(1, 8, CV_32F, const_cast<float*>(aVals)).convertTo(a, depth);
    Mat(1, 8, CV_32F, const_cast<float*>(bVals)).convertTo(b, depth);
    if (depth == CV_8F_E4M3FN)
    {
        a.ptr()[1] = 0x80; // raw -0.0 in E4M3FN
        b.ptr()[2] = 0x80; // raw -0.0 in E4M3FN
    }
    a.convertTo(a32f, CV_32F);
    b.convertTo(b32f, CV_32F);

    Mat got, want;
    ASSERT_NO_THROW(cv::compare(a, b, got, op));
    cv::compare(a32f, b32f, want, op);
    EXPECT_EQ(0, cv::norm(got, want, NORM_INF));

    // Row broadcast check
    Mat a2x4(2, 4, depth);
    a.colRange(0, 4).copyTo(a2x4.row(0));
    a.colRange(4, 8).copyTo(a2x4.row(1));
    Mat bRow = b.colRange(0, 4);
    Mat a2x4_32f, bRow_32f;
    a2x4.convertTo(a2x4_32f, CV_32F);
    bRow.convertTo(bRow_32f, CV_32F);

    Mat gotBc, wantBc;
    ASSERT_NO_THROW(cv::compare(a2x4, bRow, gotBc, op));
    cv::compare(a2x4_32f, bRow_32f, wantBc, op);
    EXPECT_EQ(0, cv::norm(gotBc, wantBc, NORM_INF));

    // Matrix/matrix must agree with matrix/scalar
    Mat fromMat, fromScalar;
    Mat rhsScalarMat(a.size(), depth, Scalar(2.0));
    cv::compare(a, rhsScalarMat, fromMat, op);
    cv::compare(a, Scalar(2.0), fromScalar, op);
    EXPECT_EQ(0, cv::norm(fromMat, fromScalar, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Core_CompareFP8, testing::Combine(
    testing::Values(perf::MatDepth(CV_8F_E4M3FN), perf::MatDepth(CV_8F_E4M3FNUZ)),
    testing::Values(CMP_EQ, CMP_NE, CMP_GT, CMP_GE, CMP_LT, CMP_LE)));

TEST(SanityTest, MinMat) {
  cv::Mat1b a(2, 2, uchar{10});
  cv::Mat1b b(2, 2, uchar{20});
  cv::Mat dst;
  cv::min(a, b, dst);
  EXPECT_EQ(dst.at<uchar>(0, 0), 10);

  cv::Mat roi_dst(4, 4, CV_8UC1, cv::Scalar(0));
  cv::min(cv::Mat(a), cv::Mat(b), roi_dst(cv::Rect(0, 0, 2, 2)));
  EXPECT_EQ(roi_dst.at<uchar>(0, 0), 10);
}

// scaleAdd forwards every depth but CV_32F/CV_64F to addWeighted, which used to report the
// CV_Bool refusal under its own name. The other depths are left to Core_ScaleAdd above, which
// value-checks them; CV_Bool is not in its type mask, so this is the only coverage of the guard.
TEST(Core_ScaleAdd, bool_reports_its_own_name)
{
    Mat src1(4, 5, CV_MAKETYPE(CV_Bool, 1), Scalar::all(1));
    Mat src2(4, 5, CV_MAKETYPE(CV_Bool, 1), Scalar::all(1));
    Mat dst;

    bool threw = false;
    std::string msg;
    int code = 0;
    try { cv::scaleAdd(src1, 2.0, src2, dst); }
    catch (const cv::Exception& e) { threw = true; msg = e.msg; code = e.code; }

    ASSERT_TRUE(threw) << "scaleAdd silently accepted CV_Bool";
    EXPECT_EQ(Error::StsNotImplemented, code);
    // The message must name the function the caller actually called, not addWeighted, whose
    // alpha/beta parameters the caller never supplied.
    EXPECT_NE(std::string::npos, msg.find("scaleAdd")) << msg;
    EXPECT_EQ(std::string::npos, msg.find("addWeighted")) << msg;
}

TEST(Core_ExpLog, regression_31309)
{
    struct IPPStateGuard
    {
        bool prev;
        IPPStateGuard() : prev(cv::ipp::useIPP()) {}
        ~IPPStateGuard() { cv::ipp::setUseIPP(prev); }
    } guard;

    const int depths[] = { CV_32F, CV_64F };
    const Size sizes[] = { Size(17, 13), Size(640, 480) };

    for (int di = 0; di < 2; ++di)
    {
        const int depth = depths[di];
        const double tol = (depth == CV_32F) ? 1e-4 : 1e-11;

        for (int si = 0; si < 2; ++si)
        {
            const Size sz = sizes[si];
            Mat storage(sz.height + 4, sz.width + 7, depth);
            theRNG().fill(storage, RNG::UNIFORM, 0.5, 4.0);

            const Mat mats[] = {
                storage(Rect(0, 0, sz.width, sz.height)).clone(),
                storage(Rect(3, 2, sz.width, sz.height))
            };

            for (int mi = 0; mi < 2; ++mi)
            {
                const Mat& src = mats[mi];
                Mat dst(sz, depth);

                const bool ippSeq[] = { true, false, true };
                for (int pi = 0; pi < 3; ++pi)
                {
                    cv::ipp::setUseIPP(ippSeq[pi]);

                    dst.setTo(Scalar::all(-12345.0));
                    cv::exp(src, dst);
                    double maxRelErrExp = 0.0;
                    for (int r = 0; r < sz.height; ++r)
                    {
                        for (int c = 0; c < sz.width; ++c)
                        {
                            const double s = (depth == CV_32F) ? (double)src.at<float>(r, c) : src.at<double>(r, c);
                            const double d = (depth == CV_32F) ? (double)dst.at<float>(r, c) : dst.at<double>(r, c);
                            const double ref = std::exp(s);
                            maxRelErrExp = std::max(maxRelErrExp, std::fabs(d - ref) / std::max(1.0, ref));
                        }
                    }
                    EXPECT_LE(maxRelErrExp, tol)
                        << "exp depth=" << depth << " sz=" << sz << " roi=" << mi << " ipp=" << ippSeq[pi];

                    dst.setTo(Scalar::all(-12345.0));
                    cv::log(src, dst);
                    double maxRelErrLog = 0.0;
                    for (int r = 0; r < sz.height; ++r)
                    {
                        for (int c = 0; c < sz.width; ++c)
                        {
                            const double s = (depth == CV_32F) ? (double)src.at<float>(r, c) : src.at<double>(r, c);
                            const double d = (depth == CV_32F) ? (double)dst.at<float>(r, c) : dst.at<double>(r, c);
                            const double ref = std::log(s);
                            maxRelErrLog = std::max(maxRelErrLog, std::fabs(d - ref) / std::max(1.0, std::fabs(ref)));
                        }
                    }
                    EXPECT_LE(maxRelErrLog, tol)
                        << "log depth=" << depth << " sz=" << sz << " roi=" << mi << " ipp=" << ippSeq[pi];
                }
            }
        }
    }
}

}} // namespace

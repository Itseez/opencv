// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"
#include "ref_reduce_arg.impl.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>

namespace opencv_test { namespace {

const int ARITHM_NTESTS = 1000;
const int ARITHM_RNG_SEED = -1;
const int ARITHM_MAX_CHANNELS = 4;
const int ARITHM_MAX_NDIMS = 4;
const int ARITHM_MAX_SIZE_LOG = 10;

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
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL_BUT_8S, 1,
                                  ninputs > 1 ? ARITHM_MAX_CHANNELS : 4);
    }

    virtual double getMaxErr(int depth) { return depth < CV_32F ? 1 : depth == CV_32F ? 1e-5 : 1e-12; }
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


struct BaseAddOp : public BaseElemWiseOp
{
    BaseAddOp(int _ninputs, int _flags, double _alpha, double _beta, Scalar _gamma=Scalar::all(0))
    : BaseElemWiseOp(_ninputs, _flags, _alpha, _beta, _gamma) {}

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
        return depth < CV_32F ? 1 : depth == CV_32F ? 3e-5 : 1e-12;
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
    double getMaxErr(int depth)
    {
        return depth < CV_32F ? 1 : depth == CV_32F ? 1e-4 : 1e-12;
    }
};

struct MulOp : public BaseElemWiseOp
{
    MulOp() : BaseElemWiseOp(2, FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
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

struct MulSOp : public BaseElemWiseOp
{
    MulSOp() : BaseElemWiseOp(1, FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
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

struct DivOp : public BaseElemWiseOp
{
    DivOp() : BaseElemWiseOp(2, FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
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

struct RecipOp : public BaseElemWiseOp
{
    RecipOp() : BaseElemWiseOp(1, FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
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

struct MinOp : public BaseElemWiseOp
{
    MinOp() : BaseElemWiseOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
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

struct MaxOp : public BaseElemWiseOp
{
    MaxOp() : BaseElemWiseOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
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

struct MinSOp : public BaseElemWiseOp
{
    MinSOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+REAL_GAMMA, 1, 1, Scalar::all(0)) {}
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

struct MaxSOp : public BaseElemWiseOp
{
    MaxSOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+REAL_GAMMA, 1, 1, Scalar::all(0)) {}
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

struct CmpOp : public BaseElemWiseOp
{
    CmpOp() : BaseElemWiseOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) { cmpop = 0; }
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
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL_BUT_8S, 1, 1);
    }

    double getMaxErr(int)
    {
        return 0;
    }
    int cmpop;
};

struct CmpSOp : public BaseElemWiseOp
{
    CmpSOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+REAL_GAMMA, 1, 1, Scalar::all(0)) { cmpop = 0; }
    void generateScalars(int depth, RNG& rng)
    {
        BaseElemWiseOp::generateScalars(depth, rng);
        cmpop = rng.uniform(0, 6);
        if( depth < CV_32F )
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
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL_BUT_8S, 1, 1);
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
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL_16F, 1, ARITHM_MAX_CHANNELS);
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
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL_16F, 1, ARITHM_MAX_CHANNELS);
    }
    double getMaxErr(int)
    {
        return 0;
    }
};

template<typename _Tp, typename _WTp> static void
inRangeS_(const _Tp* src, const _WTp* a, const _WTp* b, uchar* dst, size_t total, int cn)
{
    size_t i;
    int c;
    for( i = 0; i < total; i++ )
    {
        _Tp val = src[i*cn];
        dst[i] = (a[0] <= val && val <= b[0]) ? uchar(255) : 0;
    }
    for( c = 1; c < cn; c++ )
    {
        for( i = 0; i < total; i++ )
        {
            _Tp val = src[i*cn + c];
            dst[i] = a[c] <= val && val <= b[c] ? dst[i] : 0;
        }
    }
}

template<typename _Tp> static void inRange_(const _Tp* src, const _Tp* a, const _Tp* b, uchar* dst, size_t total, int cn)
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
    dst.create( src.dims, &src.size[0], CV_8U );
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
        case CV_32S:
            inRange_((const int*)sptr, (const int*)aptr, (const int*)bptr, dptr, total, cn);
            break;
        case CV_32F:
            inRange_((const float*)sptr, (const float*)aptr, (const float*)bptr, dptr, total, cn);
            break;
        case CV_64F:
            inRange_((const double*)sptr, (const double*)aptr, (const double*)bptr, dptr, total, cn);
            break;
        default:
            CV_Error(cv::Error::StsUnsupportedFormat, "");
        }
    }
}

static void inRangeS(const Mat& src, const Scalar& lb, const Scalar& rb, Mat& dst)
{
    dst.create( src.dims, &src.size[0], CV_8U );
    const Mat *arrays[]={&src, &dst, 0};
    Mat planes[2];

    NAryMatIterator it(arrays, planes);
    size_t total = planes[0].total();
    size_t i, nplanes = it.nplanes;
    int depth = src.depth(), cn = src.channels();
    union { double d[4]; float f[4]; int i[4];} lbuf, rbuf;
    int wtype = CV_MAKETYPE(depth <= CV_32S ? CV_32S : depth, cn);
    scalarToRawData(lb, lbuf.d, wtype, cn);
    scalarToRawData(rb, rbuf.d, wtype, cn);

    for( i = 0; i < nplanes; i++, ++it )
    {
        const uchar* sptr = planes[0].ptr();
        uchar* dptr = planes[1].ptr();

        switch( depth )
        {
        case CV_8U:
            inRangeS_((const uchar*)sptr, lbuf.i, rbuf.i, dptr, total, cn);
            break;
        case CV_8S:
            inRangeS_((const schar*)sptr, lbuf.i, rbuf.i, dptr, total, cn);
            break;
        case CV_16U:
            inRangeS_((const ushort*)sptr, lbuf.i, rbuf.i, dptr, total, cn);
            break;
        case CV_16S:
            inRangeS_((const short*)sptr, lbuf.i, rbuf.i, dptr, total, cn);
            break;
        case CV_32S:
            inRangeS_((const int*)sptr, lbuf.i, rbuf.i, dptr, total, cn);
            break;
        case CV_32F:
            inRangeS_((const float*)sptr, lbuf.f, rbuf.f, dptr, total, cn);
            break;
        case CV_64F:
            inRangeS_((const double*)sptr, lbuf.d, rbuf.d, dptr, total, cn);
            break;
        default:
            CV_Error(cv::Error::StsUnsupportedFormat, "");
        }
    }
}

} // namespace
CVTEST_GUARD_SYMBOL(inRange)

struct InRangeSOp : public BaseElemWiseOp
{
    InRangeSOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA, 1, 1, Scalar::all(0)) {}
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


struct InRangeOp : public BaseElemWiseOp
{
    InRangeOp() : BaseElemWiseOp(3, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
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
        int srctype = cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL, 1, ARITHM_MAX_CHANNELS);
        ddepth = cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL, 1, 1);
        return srctype;
    }
    double getMaxErr(int)
    {
        return ddepth <= CV_32S ? 2 : ddepth < CV_64F ? 1e-3 : 1e-12;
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
        convertFp16(src[0], m);
        convertFp16(m, dst);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        cvtest::copy(src[0], dst);
    }
    int getRandomType(RNG&)
    {
        // 0: FP32 -> FP16 -> FP32
        // 1: FP16 -> FP32 -> FP16
        int srctype = (nextRange & 1) == 0 ? CV_32F : CV_16S;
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
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL, 1,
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
    CV_Assert(src.dims == 2);
    dst.create(src.size(), src.type());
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

typedef testing::TestWithParam<tuple<int, Size, int> > RotatePaddedTest;

static void expectRotateBytes(const Mat& expected, const Mat& actual)
{
    ASSERT_EQ(expected.size(), actual.size());
    ASSERT_EQ(expected.type(), actual.type());
    for (int y = 0; y < expected.rows; ++y)
        ASSERT_EQ(0, std::memcmp(expected.ptr(y), actual.ptr(y),
                                expected.cols * expected.elemSize())) << "row " << y;
}

TEST_P(RotatePaddedTest, accuracy)
{
    const int type = get<0>(GetParam());
    const Size size = get<1>(GetParam());
    const int rotateCode = get<2>(GetParam());
    RNG& rng = theRNG();

    Mat storage(size.height + 2, size.width + 2, type);
    Mat src = storage(Rect(1, 1, size.width, size.height));
    // Rotation must preserve every bit, including NaN payloads and signed zeros.
    Mat storageBytes(storage.rows, static_cast<int>(storage.cols * storage.elemSize()),
                     CV_8U, storage.data, storage.step);
    rng.fill(storageBytes, RNG::UNIFORM, 0, 256);
    if (type == CV_32FC3)
    {
        const uint32_t bits[] = { 0x80000000U, 0x7fc01234U, 0x7f800001U };
        std::memcpy(src.ptr(), bits, sizeof(bits));
    }
    else if (type == CV_64FC3)
    {
        const uint64_t bits[] = { 0x8000000000000000ULL, 0x7ff8000000001234ULL,
                                  0x7ff0000000000001ULL };
        std::memcpy(src.ptr(), bits, sizeof(bits));
    }
    const Mat originalStorage = storage.clone();
    const Size dstSize = rotateCode == ROTATE_180 ? size : Size(size.height, size.width);
    Mat dstStorage(dstSize.height + 2, dstSize.width + 2, type, Scalar::all(0));
    Mat actual = dstStorage(Rect(1, 1, dstSize.width, dstSize.height));
    Mat expected;
    reference::rotate(src, expected, rotateCode);
    cv::rotate(src, actual, rotateCode);
    expectRotateBytes(expected, actual);
    Mat expectedStorage(dstStorage.size(), type, Scalar::all(0));
    expected.copyTo(expectedStorage(Rect(1, 1, dstSize.width, dstSize.height)));
    expectRotateBytes(expectedStorage, dstStorage);
    expectRotateBytes(originalStorage, storage);

    Mat packed = src.clone(), packedResult;
    cv::rotate(packed, packedResult, rotateCode);
    expectRotateBytes(expected, packedResult);

    Mat inplaceStorage = storage.clone();
    Mat inplace = inplaceStorage(Rect(1, 1, size.width, size.height));
    cv::rotate(inplace, inplace, rotateCode);
    expectRotateBytes(expected, inplace);
    Mat expectedInplaceStorage = originalStorage.clone();
    if (rotateCode == ROTATE_180 || size.width == size.height)
        expected.copyTo(expectedInplaceStorage(Rect(1, 1, size.width, size.height)));
    expectRotateBytes(expectedInplaceStorage, inplaceStorage);
}

INSTANTIATE_TEST_CASE_P(Core_Rotate, RotatePaddedTest, testing::Combine(
    testing::Values(CV_8UC1, CV_16UC1, CV_32SC1, CV_64FC1,
                    CV_8UC3, CV_16UC3, CV_32FC3, CV_64FC3),
    testing::Values(Size(3550, 3), Size(513, 7), Size(1025, 9), Size(17, 19),
                    Size(1, 1), Size(1, 19), Size(17, 1), Size(32, 8)),
    testing::Values(ROTATE_90_CLOCKWISE, ROTATE_180, ROTATE_90_COUNTERCLOCKWISE)));

typedef testing::TestWithParam<tuple<Size, int, bool, bool> > FlipWideTest;

TEST_P(FlipWideTest, accuracy)
{
    const Size size = get<0>(GetParam());
    const int flipCode = get<1>(GetParam());
    const bool inPlace = get<2>(GetParam());
    const bool padded = get<3>(GetParam());
    const int border = padded ? 1 : 0;
    const Rect roi(border, border, size.width, size.height);
    Mat storage(size.height + 2 * border, size.width + 2 * border, CV_8UC1, Scalar::all(0));
    Mat src = storage(roi);
    theRNG().fill(src, RNG::UNIFORM, 0, 256);
    Mat expected;
    reference::flip(src, expected, flipCode);
    Mat dstStorage(storage.size(), CV_8UC1, Scalar::all(0));
    Mat actual = inPlace ? src : dstStorage(roi);
    cv::flip(src, actual, flipCode);
    EXPECT_EQ(0, cvtest::norm(expected, actual, NORM_INF));
    Mat expectedStorage(storage.size(), CV_8UC1, Scalar::all(0));
    expected.copyTo(expectedStorage(roi));
    EXPECT_EQ(0, cvtest::norm(expectedStorage, inPlace ? storage : dstStorage, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(Core_Flip, FlipWideTest, testing::Combine(
    testing::Values(Size(255, 1), Size(256, 2), Size(257, 3), Size(513, 3),
                    Size(1025, 4), Size(3550, 3)),
    testing::Values(-1, 1), testing::Bool(), testing::Bool()));

// Multi-channel byte matrices may have a row step not divisible by elemSize().
typedef testing::TestWithParam<tuple<int, int, int> > TransformByteStepTest;

TEST_P(TransformByteStepTest, accuracy)
{
    const int type = get<0>(GetParam());
    const int operation = get<1>(GetParam());
    const int paddedSide = get<2>(GetParam());
    const Size size(17, 9);
    const Size dstSize = operation == ROTATE_180 ? size : Size(size.height, size.width);
    const size_t srcStep = size.width * CV_ELEM_SIZE(type) + (paddedSide != 1 ? 1 : 0);
    const size_t dstStep = dstSize.width * CV_ELEM_SIZE(type) + (paddedSide != 0 ? 1 : 0);
    vector<uchar> srcBuffer(srcStep * size.height, 0);
    vector<uchar> dstBuffer(dstStep * dstSize.height, 0);
    Mat src(size, type, srcBuffer.data(), srcStep);
    Mat actual(dstSize, type, dstBuffer.data(), dstStep);
    theRNG().fill(src, RNG::UNIFORM, 0, 256);
    Mat expected(dstSize, type);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x)
        {
            int dy = x, dx = y;
            if (operation == ROTATE_90_CLOCKWISE)
                dx = size.height - 1 - y;
            else if (operation == ROTATE_180)
            {
                dy = size.height - 1 - y;
                dx = size.width - 1 - x;
            }
            else if (operation == ROTATE_90_COUNTERCLOCKWISE)
                dy = size.width - 1 - x;
            std::memcpy(expected.ptr(dy) + dx * expected.elemSize(),
                        src.ptr(y) + x * src.elemSize(), src.elemSize());
        }
    if (operation == -1)
        cv::transpose(src, actual);
    else
        cv::rotate(src, actual, operation);
    EXPECT_EQ(0, cvtest::norm(expected, actual, NORM_INF));
    for (int y = 0; y < dstSize.height; ++y)
        for (size_t x = dstSize.width * actual.elemSize(); x < dstStep; ++x)
            EXPECT_EQ(0, dstBuffer[y * dstStep + x]);
}

INSTANTIATE_TEST_CASE_P(Core_Transform, TransformByteStepTest, testing::Combine(
    testing::Values(CV_8UC2, CV_8UC4, CV_8UC(8)),
    testing::Values(-1, 0, 1, 2), testing::Values(0, 1, 2)));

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
    dst.create( src.dims, &src.size[0], src.type() );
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
    dst.create( src.dims, &src.size[0], src.type() );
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

struct ExpOp : public BaseElemWiseOp
{
    ExpOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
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


struct LogOp : public BaseElemWiseOp
{
    LogOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)) {}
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
    mmag.create( mx.dims, &mx.size[0], mx.type() );
    mangle.create( mx.dims, &mx.size[0], mx.type() );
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

struct CartToPolarToCartOp : public BaseElemWiseOp
{
    CartToPolarToCartOp() : BaseElemWiseOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0))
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
        dst.create(src[0].dims, src[0].size, CV_MAKETYPE(src[0].depth(), 4));
        cv::mixChannels(msrc, 4, &dst, 1, pairs, 4);
    }
    void refop(const vector<Mat>& src, Mat& dst, const Mat&)
    {
        Mat mag, angle;
        reference::cartToPolar(src[0], src[1], mag, angle, angleInDegrees);
        Mat msrc[] = {mag, angle, src[0], src[1]};
        int pairs[] = {0, 0, 1, 1, 2, 2, 3, 3};
        dst.create(src[0].dims, src[0].size, CV_MAKETYPE(src[0].depth(), 4));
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


struct MeanOp : public BaseElemWiseOp
{
    MeanOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK+SCALAR_OUTPUT, 1, 1, Scalar::all(0))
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


struct SumOp : public BaseElemWiseOp
{
    SumOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SCALAR_OUTPUT, 1, 1, Scalar::all(0))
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
    double getMaxErr(int)
    {
        return 1e-5;
    }
};


struct CountNonZeroOp : public BaseElemWiseOp
{
    CountNonZeroOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SCALAR_OUTPUT+SUPPORT_MASK, 1, 1, Scalar::all(0))
    {}
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL, 1, 1);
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


struct MeanStdDevOp : public BaseElemWiseOp
{
    Scalar sqmeanRef;
    int cn;

    MeanStdDevOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK+SCALAR_OUTPUT, 1, 1, Scalar::all(0))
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


struct NormOp : public BaseElemWiseOp
{
    NormOp() : BaseElemWiseOp(2, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK+SCALAR_OUTPUT, 1, 1, Scalar::all(0))
    {
        context = 1;
        normType = 0;
    }
    int getRandomType(RNG& rng)
    {
        int type = cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL_BUT_8S, 1, 4);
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
    double getMaxErr(int)
    {
        return 1e-6;
    }
    int normType;
};


struct MinMaxLocOp : public BaseElemWiseOp
{
    MinMaxLocOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA+SUPPORT_MASK+SCALAR_OUTPUT, 1, 1, Scalar::all(0))
    {
        context = ARITHM_MAX_NDIMS*2 + 2;
    }
    int getRandomType(RNG& rng)
    {
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL_BUT_8S, 1, 1);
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

struct reduceArgMinMaxOp : public BaseElemWiseOp
{
    reduceArgMinMaxOp() : BaseElemWiseOp(1, FIX_ALPHA+FIX_BETA+FIX_GAMMA, 1, 1, Scalar::all(0)),
                          isLast(false), isMax(false), axis(0)
    {
        context = ARITHM_MAX_NDIMS*2 + 2;
    }
    int getRandomType(RNG& rng) override
    {
        return cvtest::randomType(rng, _OutputArray::DEPTH_MASK_ALL_BUT_8S, 1, 1);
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

TEST(Core_Reduce, wideAccumulatorFor8u)
{
    const int sumLength = INT_MAX / UCHAR_MAX + 1;
    const int sum2Length = INT_MAX / (UCHAR_MAX * UCHAR_MAX) + 1;
    const int64 sum = static_cast<int64>(sumLength) * UCHAR_MAX;
    const int64 sum2 = static_cast<int64>(sum2Length) * UCHAR_MAX * UCHAR_MAX;
    for (int dim : {0, 1, 2})
    {
        SCOPED_TRACE(dim);
        Mat src(dim == 0 ? sumLength : 1, dim == 0 ? 1 : sumLength, CV_8U, Scalar::all(UCHAR_MAX));
        Mat dst;
        cv::reduce(src, dst, dim, REDUCE_SUM, CV_32F);
        EXPECT_EQ(static_cast<float>(sum), dst.at<float>(0, 0));
        cv::reduce(src, dst, dim, REDUCE_SUM, CV_64F);
        EXPECT_EQ(static_cast<double>(sum), dst.at<double>(0, 0));

        const Mat src2 = dim == 0 ? src.rowRange(0, sum2Length) : src.colRange(0, sum2Length);
        cv::reduce(src2, dst, dim, REDUCE_SUM2, CV_32F);
        EXPECT_EQ(static_cast<float>(sum2), dst.at<float>(0, 0));
        cv::reduce(src2, dst, dim, REDUCE_SUM2, CV_64F);
        EXPECT_EQ(static_cast<double>(sum2), dst.at<double>(0, 0));

        // Rounding the sum to float before division changes the float average.
        src.at<uchar>(0, 0) = UCHAR_MAX - 64;
        const double avg = static_cast<double>(sum - 64) / sumLength;
        cv::reduce(src, dst, dim, REDUCE_AVG, CV_32F);
        EXPECT_EQ(static_cast<float>(avg), dst.at<float>(0, 0));
        cv::reduce(src, dst, dim, REDUCE_AVG, CV_64F);
        EXPECT_NEAR(avg, dst.at<double>(0, 0), 1e-9);
        cv::reduce(src, dst, dim, REDUCE_AVG, CV_32S);
        EXPECT_EQ(cvRound(avg), dst.at<int>(0, 0));
        cv::reduce(src, dst, dim, REDUCE_AVG);
        ASSERT_EQ(CV_8UC1, dst.type());
        EXPECT_EQ(cvRound(avg), dst.at<uchar>(0, 0));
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

        dst0 = cvtest::randomMat(rng, size, dstType, minval, maxval, false);
        dst = cvtest::randomMat(rng, size, dstType, minval, maxval, true);
        cvtest::copy(dst, dst0);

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
                EXPECT_LE(cvtest::norm(c, d1, CV_C), DBL_EPSILON);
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
    cv::Mat m1 = (cv::Mat_<double>(3, 2) << 1, 2, 3, 4, 5, 6);
    m1.col(1) += 10;

    cv::Mat m2 = (cv::Mat_<double>(3, 2) << 1, 12, 3, 14, 5, 16);

    ASSERT_EQ(0, countNonZero(m1 - m2));
}

TEST(Core_Add, AddToColumnWhen4Rows)
{
    cv::Mat m1 = (cv::Mat_<double>(4, 2) << 1, 2, 3, 4, 5, 6, 7, 8);
    m1.col(1) += 10;

    cv::Mat m2 = (cv::Mat_<double>(4, 2) << 1, 12, 3, 14, 5, 16, 7, 18);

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

    img.convertTo( img, CV_32F );
    pts.resize(pts.size()*5);
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);

    img.convertTo( img, CV_64F );
    pts.clear();
    findNonZero(img, pts);
    ASSERT_TRUE(pts.size() == nz);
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

typedef testing::TestWithParam<int> Core_MinMaxIdx_empty;

TEST_P(Core_MinMaxIdx_empty, no_data)
{
    const int depth = GetParam();
    const Size sizes[] = { Size(0, 0), Size(0, 5), Size(5, 0) };
    for (const Size& sz : sizes)
    {
        SCOPED_TRACE(cv::format("depth=%d size=%dx%d", depth, sz.width, sz.height));
        Mat src(sz, CV_MAKETYPE(depth, 1));

        double minVal = -1, maxVal = -1;
        int minIdx[2] = { 7, 7 }, maxIdx[2] = { 7, 7 };
        ASSERT_NO_THROW(cv::minMaxIdx(src, &minVal, &maxVal, minIdx, maxIdx));
        EXPECT_EQ(0., minVal);
        EXPECT_EQ(0., maxVal);
        EXPECT_EQ(-1, minIdx[0]);
        EXPECT_EQ(-1, minIdx[1]);
        EXPECT_EQ(-1, maxIdx[0]);
        EXPECT_EQ(-1, maxIdx[1]);

        minVal = maxVal = -1;
        Point minLoc(7, 7), maxLoc(7, 7);
        ASSERT_NO_THROW(cv::minMaxLoc(src, &minVal, &maxVal, &minLoc, &maxLoc));
        EXPECT_EQ(0., minVal);
        EXPECT_EQ(0., maxVal);
        EXPECT_EQ(Point(-1, -1), minLoc);
        EXPECT_EQ(Point(-1, -1), maxLoc);
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_MinMaxIdx_empty,
    testing::Values((int)CV_8U, (int)CV_8S, (int)CV_16U, (int)CV_16S, (int)CV_32S, (int)CV_32F,
                    (int)CV_64F));

// a default constructed Mat has dims == 0, unlike the 0x0, 0x5 and 5x0 matrices above
TEST(Core_MinMaxIdx_default_mat, empty)
{
    Mat src;
    ASSERT_EQ(0, src.dims);

    double minVal = -1, maxVal = -1;
    ASSERT_NO_THROW(cv::minMaxIdx(src, &minVal, &maxVal));
    EXPECT_EQ(0., minVal);
    EXPECT_EQ(0., maxVal);

    int minIdx[2] = { 7, 7 }, maxIdx[2] = { 7, 7 };
    minVal = maxVal = -1;
    ASSERT_NO_THROW(cv::minMaxIdx(src, &minVal, &maxVal, minIdx, maxIdx));
    EXPECT_EQ(0., minVal);
    EXPECT_EQ(0., maxVal);

    minVal = maxVal = -1;
    Point minLoc(7, 7), maxLoc(7, 7);
    ASSERT_NO_THROW(cv::minMaxLoc(src, &minVal, &maxVal, &minLoc, &maxLoc));
    EXPECT_EQ(0., minVal);
    EXPECT_EQ(0., maxVal);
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
    Mat_<double> A(4,1); A << 1, 3, 2, 4;
    Mat_<double> B(1,1); B << 2;
    Mat C;
    EXPECT_THROW(cv::compare(A, B, C, CMP_LT), cv::Exception);
}

TEST(Compare, regression_16F_do_not_crash)
{
    cv::Mat mat1(2, 2, CV_16F, cv::Scalar(1));
    cv::Mat mat2(2, 2, CV_16F, cv::Scalar(2));
    cv::Mat dst;
    EXPECT_THROW(cv::compare(mat1, mat2, dst, cv::CMP_EQ), cv::Exception);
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
        cv::transposeND(inp, order, out);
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

typedef testing::TestWithParam<int> MinMaxIdxEmptyMask2D;

TEST_P(MinMaxIdxEmptyMask2D, empty_mask)
{
    Mat src(4, 5, GetParam(), Scalar(3)), mask(4, 5, CV_8U, Scalar(0));
    double minVal = -1, maxVal = -1;
    int minIdx[2] = {77, 77}, maxIdx[2] = {77, 77};
    cv::minMaxIdx(src, &minVal, &maxVal, minIdx, maxIdx, mask);
    EXPECT_EQ(0, minVal);
    EXPECT_EQ(0, maxVal);
    EXPECT_EQ(-1, minIdx[0]);
    EXPECT_EQ(-1, minIdx[1]);
    EXPECT_EQ(-1, maxIdx[0]);
    EXPECT_EQ(-1, maxIdx[1]);

    minVal = maxVal = -1;
    Point minLoc(77, 77), maxLoc(77, 77);
    cv::minMaxLoc(src, &minVal, &maxVal, &minLoc, &maxLoc, mask);
    EXPECT_EQ(0, minVal);
    EXPECT_EQ(0, maxVal);
    EXPECT_EQ(Point(-1, -1), minLoc);
    EXPECT_EQ(Point(-1, -1), maxLoc);
}

INSTANTIATE_TEST_CASE_P(Core, MinMaxIdxEmptyMask2D,
    testing::Values(CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F));

typedef testing::TestWithParam<int> MinMaxIdxEmptyMask3D;

TEST_P(MinMaxIdxEmptyMask3D, empty_mask)
{
    // Exercise both RVV helpers on the flattened 3D path.
    const int sz[3] = {2, 3, 4};
    Mat src(3, sz, GetParam(), Scalar(3)), mask(3, sz, CV_8U, Scalar(0));
    Vec3i minIdx(77, 77, 77), maxIdx(77, 77, 77);
    cv::minMaxIdx(src, NULL, NULL, minIdx.val, maxIdx.val, mask);
    EXPECT_EQ(Vec3i(-1, -1, -1), minIdx);
    EXPECT_EQ(Vec3i(-1, -1, -1), maxIdx);
}

INSTANTIATE_TEST_CASE_P(Core, MinMaxIdxEmptyMask3D,
    testing::Values(CV_8U, CV_32F));

typedef std::pair<int, double> MinMaxTypeLimit;
typedef testing::TestWithParam<tuple<MinMaxTypeLimit, bool> > MinMaxIdxTypeLimit;

TEST_P(MinMaxIdxTypeLimit, all_values_at_type_limit)
{
    const MinMaxTypeLimit& limit = get<0>(GetParam());
    const bool masked = get<1>(GetParam());
    Mat src(2, 3, limit.first, Scalar(limit.second));
    Mat mask(src.size(), CV_8U, Scalar(0));
    const Point selected(2, 1);
    mask.at<uchar>(selected) = 255;

    double minVal = 0, maxVal = 0;
    int minIdx[2] = {77, 77}, maxIdx[2] = {77, 77};
    cv::minMaxIdx(src, &minVal, &maxVal, minIdx, maxIdx, masked ? mask : Mat());
    const Point expected = masked ? selected : Point(0, 0);
    EXPECT_EQ(limit.second, minVal);
    EXPECT_EQ(limit.second, maxVal);
    EXPECT_EQ(expected.y, minIdx[0]);
    EXPECT_EQ(expected.x, minIdx[1]);
    EXPECT_EQ(expected.y, maxIdx[0]);
    EXPECT_EQ(expected.x, maxIdx[1]);
}

static const double minMaxInf = std::numeric_limits<double>::infinity();

INSTANTIATE_TEST_CASE_P(Core, MinMaxIdxTypeLimit, testing::Combine(
    testing::Values(MinMaxTypeLimit(CV_32S, INT_MAX), MinMaxTypeLimit(CV_32S, INT_MIN),
                    MinMaxTypeLimit(CV_32F, minMaxInf), MinMaxTypeLimit(CV_32F, -minMaxInf),
                    MinMaxTypeLimit(CV_64F, minMaxInf), MinMaxTypeLimit(CV_64F, -minMaxInf)),
    testing::Bool()));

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

TEST(Core_AbsDiff, regression_29639_integer_overflow)
{
    const struct { int a, b; } cases[] = {
        { INT_MIN, 0       },
        { 0,       INT_MIN },
        { INT_MIN, INT_MAX },
        { INT_MAX, INT_MIN },
        { INT_MIN, -1      },
        { INT_MAX, 0       },
        { 7,      -5       },
    };
    for (const auto& c : cases)
    {
        cv::Mat a(3, 11, CV_32SC1, cv::Scalar(c.a));
        cv::Mat b(3, 11, CV_32SC1, cv::Scalar(c.b));
        cv::Mat d;
        cv::absdiff(a, b, d);

        int wraparound = (int)((unsigned)std::max(c.a, c.b) - (unsigned)std::min(c.a, c.b));
        int64 diff = (int64)c.a - (int64)c.b;
        int saturated = cv::saturate_cast<int>(diff < 0 ? -diff : diff);

        int first = d.at<int>(0, 0);
        int last  = d.at<int>(d.rows - 1, d.cols - 1);
        EXPECT_TRUE(first == wraparound || first == saturated)
            << "absdiff(" << c.a << ", " << c.b << ") first element (vector path) = "
            << first << ", expected wraparound " << wraparound << " or saturate " << saturated;
        EXPECT_TRUE(last == wraparound || last == saturated)
            << "absdiff(" << c.a << ", " << c.b << ") last element (scalar remainder) = "
            << last << ", expected wraparound " << wraparound << " or saturate " << saturated;
    }
}

// cv::sum() returns doubles, so a CV_32S array whose total exceeds the 32-bit range must still
// come back exact. The scalar step of the accumulation added four elements to each other as int
// before reaching the double accumulator, so large values wrapped (signed overflow).
typedef testing::TestWithParam< tuple<int, int> > Core_SumWide;

TEST_P(Core_SumWide, no_32bit_wraparound)
{
    const int cn  = get<0>(GetParam());
    const int len = get<1>(GetParam());
    const double value = 2147483647.0;

    Mat flat(1, len * cn, CV_32S, Scalar(value));
    Mat src = flat.reshape(cn);

    const Scalar got = cv::sum(src);
    const double expected = (double)len * value;
    for (int c = 0; c < cn; c++)
        EXPECT_DOUBLE_EQ(expected, got[c])
            << "channels " << cn << ", length " << len << ", channel " << c;
}

INSTANTIATE_TEST_CASE_P(/**/, Core_SumWide,
    testing::Combine(testing::Values(1, 2, 3, 4), testing::Values(4, 7, 127)));

typedef testing::TestWithParam<tuple<int, int>> Core_Sum3C;

TEST_P(Core_Sum3C, accuracy)
{
    int depth = get<0>(GetParam());
    int npix  = get<1>(GetParam());
    int type  = CV_MAKETYPE(depth, 3);

    RNG rng(42 + depth * 1000 + npix);
    Mat src(1, npix, type);
    double lo = (depth == CV_8U || depth == CV_16U) ? 0 : (depth == CV_8S ? -128 : -32768);
    double hi = depth == CV_8U ? 255 : (depth == CV_8S ? 127 : (depth == CV_16U ? 65535 : 32767));
    rng.fill(src, RNG::UNIFORM, lo, hi + 1);

    Scalar got = cv::sum(src);

    Mat srcf;
    src.convertTo(srcf, CV_64FC3);
    Scalar ref = cv::sum(srcf);

    for (int c = 0; c < 3; c++)
        EXPECT_DOUBLE_EQ(ref[c], got[c]) << "depth=" << depth << " npix=" << npix << " channel=" << c;

    for (double v : {lo, hi})
    {
        Scalar sum_v = cv::sum(Mat(1, npix, type, Scalar::all(v)));
        for (int c = 0; c < 3; c++)
            EXPECT_EQ(npix * v, sum_v[c]) << "depth=" << depth << " npix=" << npix << " value=" << v << " channel=" << c;
    }
}

INSTANTIATE_TEST_CASE_P(Core, Core_Sum3C,
    testing::Combine(
        testing::Values(CV_8U, CV_8S, CV_16U, CV_16S),
        testing::Values(15, 16, 64, 300, 9600)));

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

CV_ENUM(LutIdxType, CV_8U, CV_8S, CV_16U, CV_16S)
CV_ENUM(LutMatType, CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F, CV_16F)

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

TEST(Core_InRange, unsupported_depth_throws)
{
    Mat src(1, 4, CV_16F, Scalar(1)), lower(1, 4, CV_16F, Scalar(0)), upper(1, 4, CV_16F, Scalar(2)), dst;
    EXPECT_THROW(cv::inRange(src, Scalar(0), Scalar(2), dst), cv::Exception);
    EXPECT_THROW(cv::inRange(src, lower, upper, dst), cv::Exception);
}

// Products of two int values with a scale that is not a power of two. Operands are even in
// [-80000, 80000], so most products exceed 2^31 and are divisible by 4: x * y * 0.3, 0.2 and -0.3
// are never exact ties, and every scaled result fits in an int (at most 1.92e9).
typedef testing::TestWithParam<double> Core_MulScale32S;

TEST_P(Core_MulScale32S, large_products)
{
    RNG& rng = theRNG();
    const double scale = GetParam();
    Mat a(2, 37, CV_32S), b(2, 37, CV_32S), dst;
    rng.fill(a, RNG::UNIFORM, -40000, 40001);
    rng.fill(b, RNG::UNIFORM, -40000, 40001);
    a *= 2;
    b *= 2;
    cv::multiply(a, b, dst, scale);
    ASSERT_EQ(CV_32S, dst.type());
    for (int y = 0; y < a.rows; y++)
        for (int x = 0; x < a.cols; x++)
        {
            int expected = saturate_cast<int>((double)a.at<int>(y, x) * b.at<int>(y, x) * scale);
            ASSERT_EQ(expected, dst.at<int>(y, x))
                << "a=" << a.at<int>(y, x) << " b=" << b.at<int>(y, x);
        }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_MulScale32S, testing::Values(0.3, -0.3, 0.2));

// Power-of-two scales of 2^-14 .. 2^-20: 2^-16 and smaller used to index past the shift table.
typedef testing::TestWithParam< tuple<int, int> > Core_MulTinyPowerOfTwoScale;

TEST_P(Core_MulTinyPowerOfTwoScale, result_within_one)
{
    RNG& rng = theRNG();
    const int depth = get<0>(GetParam());
    const double scale = std::ldexp(1.0, -get<1>(GetParam()));
    const int maxValue = depth == CV_16U ? 32000 : depth == CV_16S ? 22000 : 100000;

    Mat a(2, 37, depth), b(2, 37, depth), dst;
    rng.fill(a, RNG::UNIFORM, 1, maxValue);
    rng.fill(b, RNG::UNIFORM, 1, maxValue);
    cv::multiply(a, b, dst, scale);
    ASSERT_EQ(depth, dst.depth());

    // exact value is at most one away from the result, whatever the rounding
    Mat a64, b64, dst64;
    a.convertTo(a64, CV_64F);
    b.convertTo(b64, CV_64F);
    dst.convertTo(dst64, CV_64F);
    Mat exact = a64.mul(b64) * scale;
    EXPECT_LE(cvtest::norm(exact, dst64, NORM_INF), 1.0);
}

INSTANTIATE_TEST_CASE_P(/**/, Core_MulTinyPowerOfTwoScale,
    testing::Combine(testing::Values((int)CV_16U, (int)CV_16S, (int)CV_32S), testing::Range(14, 21)));

// For signed types the largest absolute product is min() * min(), not max() * max(). Widths cover
// the 128-bit and 64-bit vector bodies and the scalar tail of the Carotene kernels.
typedef testing::TestWithParam<int> Core_MulScale;

template <typename T>
static void checkMulLargestProduct(int width, T a, T b, double scale, T expected)
{
    Mat src1(2, width, DataType<T>::type, Scalar::all((double)a));
    Mat src2(2, width, DataType<T>::type, Scalar::all((double)b));
    Mat dst;
    cv::multiply(src1, src2, dst, scale);
    ASSERT_EQ(src1.type(), dst.type());
    Mat ref(src1.size(), src1.type(), Scalar::all((double)expected));
    EXPECT_EQ(0, cvtest::norm(ref, dst, NORM_INF))
        << "width=" << width << " a=" << (double)a << " b=" << (double)b << " scale=" << scale;
}

TEST_P(Core_MulScale, signed_min_times_min_is_not_rounded_to_zero)
{
    const int width = GetParam();
    checkMulLargestProduct<schar>(width, -128, -128, std::ldexp(1.0, -14), 1);
    checkMulLargestProduct<short>(width, -32768, -32768, std::ldexp(1.0, -30), 1);
    checkMulLargestProduct<int>(width, INT_MIN, INT_MIN, std::ldexp(1.0, -62), 1);
}

// An exact 0.5 result rounds to even, i.e. to 0, like saturate_cast does
TEST_P(Core_MulScale, signed_min_times_min_exact_half_rounds_to_even)
{
    const int width = GetParam();
    checkMulLargestProduct<schar>(width, -128, -128, std::ldexp(1.0, -15), 0);
    checkMulLargestProduct<short>(width, -32768, -32768, std::ldexp(1.0, -31), 0);
    checkMulLargestProduct<int>(width, INT_MIN, INT_MIN, std::ldexp(1.0, -63), 0);
}

INSTANTIATE_TEST_CASE_P(/**/, Core_MulScale, testing::Values(1, 7, 8, 15, 16, 37, 64));

TEST(Core_Arithm, regression_31045_small_array_with_scalar)
{
    // Regression test for Issue #31045 and documented 1x1/4x1 broadcast contracts:
    // A 1x1 array combined with a genuine cv::Scalar (MATX) stays 1x1.
    Mat a(1, 1, CV_64FC1, Scalar(0.5));
    Scalar s(1.0, 1.0, 1.0, 1.0);
    Mat dst;

    // cv::add
    cv::add(a, s, dst);
    EXPECT_EQ(Size(1, 1), dst.size());
    EXPECT_DOUBLE_EQ(1.5, dst.at<double>(0, 0));

    // scalar as first operand
    cv::add(s, a, dst);
    EXPECT_EQ(Size(1, 1), dst.size());
    EXPECT_DOUBLE_EQ(1.5, dst.at<double>(0, 0));

    // cv::subtract
    cv::subtract(a, s, dst);
    EXPECT_EQ(Size(1, 1), dst.size());
    EXPECT_DOUBLE_EQ(-0.5, dst.at<double>(0, 0));

    // scalar as first operand in subtract
    cv::subtract(s, a, dst);
    EXPECT_EQ(Size(1, 1), dst.size());
    EXPECT_DOUBLE_EQ(0.5, dst.at<double>(0, 0));

    // cv::multiply
    cv::multiply(a, s, dst);
    EXPECT_EQ(Size(1, 1), dst.size());
    EXPECT_DOUBLE_EQ(0.5, dst.at<double>(0, 0));

    // cv::divide
    cv::divide(a, s, dst);
    EXPECT_EQ(Size(1, 1), dst.size());
    EXPECT_DOUBLE_EQ(0.5, dst.at<double>(0, 0));

    // scalar as first operand in divide
    cv::divide(s, a, dst);
    EXPECT_EQ(Size(1, 1), dst.size());
    EXPECT_DOUBLE_EQ(2.0, dst.at<double>(0, 0));

    // cv::absdiff
    cv::absdiff(a, s, dst);
    EXPECT_EQ(Size(1, 1), dst.size());
    EXPECT_DOUBLE_EQ(0.5, dst.at<double>(0, 0));

    // cv::max and cv::bitwise_and with genuine Scalar
    cv::max(a, s, dst);
    EXPECT_EQ(Size(1, 1), dst.size());
    EXPECT_DOUBLE_EQ(1.0, dst.at<double>(0, 0));

    Mat a_u8(1, 1, CV_8UC1, Scalar(5));
    cv::bitwise_and(a_u8, Scalar(3), dst);
    EXPECT_EQ(Size(1, 1), dst.size());
    EXPECT_EQ(1, dst.at<uchar>(0, 0));

    // Documented contract: B (1x1 CV_64F) combined with genuine 4x1 Mat A returns 4x1
    Mat B(1, 1, CV_64FC1, Scalar(2.0));
    Mat A = (Mat_<double>(4, 1) << 1.0, 3.0, 2.0, 4.0);
    cv::add(B, A, dst);
    EXPECT_EQ(Size(1, 4), dst.size());
    EXPECT_DOUBLE_EQ(3.0, dst.at<double>(0, 0));
    EXPECT_DOUBLE_EQ(5.0, dst.at<double>(1, 0));
    EXPECT_DOUBLE_EQ(4.0, dst.at<double>(2, 0));
    EXPECT_DOUBLE_EQ(6.0, dst.at<double>(3, 0));

    cv::max(B, A, dst);
    EXPECT_EQ(Size(1, 4), dst.size());
    EXPECT_DOUBLE_EQ(2.0, dst.at<double>(0, 0));
    EXPECT_DOUBLE_EQ(3.0, dst.at<double>(1, 0));
    EXPECT_DOUBLE_EQ(2.0, dst.at<double>(2, 0));
    EXPECT_DOUBLE_EQ(4.0, dst.at<double>(3, 0));

    // Documented contract: 3x1 CV_8UC1 scalar-broadcasted against 1x1 CV_8UC3 returns 1x1 CV_8UC3
    Mat sc_3x1(3, 1, CV_8UC1, Scalar(3));
    Mat arr_1x1_c3(1, 1, CV_8UC3, Scalar(5, 6, 7));
    cv::bitwise_and(sc_3x1, arr_1x1_c3, dst);
    EXPECT_EQ(Size(1, 1), dst.size());
    EXPECT_EQ(CV_8UC3, dst.type());
    EXPECT_EQ(Vec3b(1, 2, 3), dst.at<Vec3b>(0, 0));

    // Genuine 4x1 array with cv::Scalar preserves 4x1 shape
    Mat a_4x1_f(4, 1, CV_32FC1, Scalar(2.0));
    cv::add(a_4x1_f, Scalar(1.0), dst);
    EXPECT_EQ(Size(1, 4), dst.size());
    for (int i = 0; i < 4; i++)
    {
        EXPECT_FLOAT_EQ(3.0f, dst.at<float>(i, 0));
    }

    cv::add(Scalar(1.0), A, dst);
    EXPECT_EQ(Size(1, 4), dst.size());
    EXPECT_DOUBLE_EQ(2.0, dst.at<double>(0, 0));
    EXPECT_DOUBLE_EQ(4.0, dst.at<double>(1, 0));
    EXPECT_DOUBLE_EQ(3.0, dst.at<double>(2, 0));
    EXPECT_DOUBLE_EQ(5.0, dst.at<double>(3, 0));
}

}} // namespace

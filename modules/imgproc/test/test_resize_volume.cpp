// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"

namespace opencv_test { namespace {

static ResizeParams volumeParams(Size dsize, int dsizeZ, int interpolation, bool channelsLast)
{
    ResizeParams params(dsize, 0, 0, interpolation);
    params.dsizeZ = dsizeZ;
    params.channelsLast = channelsLast;
    return params;
}

// A random batch of volumes: (batch, D, H, W) of cn-channel pixels, or (batch, D, H, W, cn).
static Mat randomVolume(int batch, Vec3i size, int depth, int cn, bool channelsLast)
{
    const int shape[] = { batch, size[0], size[1], size[2], cn };
    Mat volume(channelsLast ? 5 : 4, shape, channelsLast ? depth : CV_MAKETYPE(depth, cn));
    theRNG().fill(volume.reshape(1, 1), RNG::UNIFORM, 0, depth == CV_8S ? 100 : 200);
    return volume;
}

// The value of channel c of voxel (z, y, x) of volume v, whichever way the channels are stored.
static const uchar* voxel(const Mat& m, bool channelsLast, int v, int z, int y, int x, int c)
{
    const int axis = m.dims - (channelsLast ? 4 : 3);
    const uchar* p = m.data + v*m.step[0] + z*m.step[axis] + y*m.step[axis + 1] + x*m.step[axis + 2];
    return p + c*m.elemSize1();
}

static double value(const uchar* p, int depth)
{
    double result = 0;
    Mat(1, 1, depth, (void*)p).convertTo(Mat(1, 1, CV_64F, &result), CV_64F);
    return result;
}

// Source coordinate of an output sample, clamped to the axis.
static double sourceCoord(ResizeCoord mode, int i, int inLen, int outLen)
{
    double x = (i + 0.5)*inLen/outLen - 0.5;
    if (mode == ResizeCoord::ALIGN_CORNERS)
        x = outLen > 1 ? (double)i*(inLen - 1)/(outLen - 1) : 0.;
    else if (mode == ResizeCoord::ASYMMETRIC)
        x = (double)i*inLen/outLen;
    return std::min(std::max(x, 0.), (double)(inLen - 1));
}

// Every output voxel from the definition of trilinear interpolation, or of classic nearest.
static void checkVolume(const Mat& src, const Mat& dst, Vec3i dsize, bool channelsLast,
                        int interpolation, ResizeCoord mode, double eps)
{
    const int axis = src.dims - (channelsLast ? 4 : 3), depth = src.depth();
    const int cn = channelsLast ? src.size[src.dims - 1] : src.channels();
    const Vec3i ssize(src.size[axis], src.size[axis + 1], src.size[axis + 2]);
    ASSERT_EQ(src.type(), dst.type());
    ASSERT_EQ(src.dims, dst.dims);
    for (int i = 0; i < 3; i++)
        ASSERT_EQ(dsize[i], dst.size[axis + i]);

    for (int v = 0; v < src.size[0]; v++)
    for (int z = 0; z < dsize[0]; z++)
    for (int y = 0; y < dsize[1]; y++)
    for (int x = 0; x < dsize[2]; x++)
    {
        const Vec3i out(z, y, x);
        int lo[3], hi[3];
        double w[3];
        for (int i = 0; i < 3; i++)
        {
            if (interpolation == INTER_NEAREST)
            {
                lo[i] = hi[i] = std::min(cvFloor(out[i]*((double)ssize[i]/dsize[i])), ssize[i] - 1);
                w[i] = 0;
                continue;
            }
            const double s = sourceCoord(mode, out[i], ssize[i], dsize[i]);
            lo[i] = cvFloor(s);
            hi[i] = std::min(lo[i] + 1, ssize[i] - 1);
            w[i] = s - lo[i];
        }
        for (int c = 0; c < cn; c++)
        {
            double expected = 0;
            for (int corner = 0; corner < 8; corner++)
            {
                const double weight = (corner & 4 ? w[0] : 1 - w[0])*(corner & 2 ? w[1] : 1 - w[1])*
                                      (corner & 1 ? w[2] : 1 - w[2]);
                expected += weight*value(voxel(src, channelsLast, v, corner & 4 ? hi[0] : lo[0],
                                               corner & 2 ? hi[1] : lo[1], corner & 1 ? hi[2] : lo[2], c), depth);
            }
            ASSERT_NEAR(expected, value(voxel(dst, channelsLast, v, z, y, x, c), depth), eps)
                << "volume=" << v << " voxel=" << Vec3i(z, y, x) << " channel=" << c;
        }
    }
}

typedef tuple<Vec3i, Vec3i> SizePair;
typedef tuple<MatDepth, int, bool, SizePair, ResizeCoord> VolumeLinearParam;
typedef testing::TestWithParam<VolumeLinearParam> Resize_Volume_Linear;

TEST_P(Resize_Volume_Linear, matchesDefinition)
{
    const int depth = get<0>(GetParam()), cn = get<1>(GetParam());
    const bool channelsLast = get<2>(GetParam());
    const Vec3i ssize = get<0>(get<3>(GetParam())), dsize = get<1>(get<3>(GetParam()));
    const ResizeCoord mode = get<4>(GetParam());

    const Mat src = randomVolume(2, ssize, depth, cn, channelsLast);
    ResizeParams params = volumeParams(Size(dsize[2], dsize[1]), dsize[0], INTER_LINEAR, channelsLast);
    params.coordMode = mode;
    Mat dst;
    resize(src, dst, params);

    // Integer slices are rounded by the 2D resize and again by the blend along the depth. On Arm the
    // 8-bit linear resize of the carotene HAL is itself off by up to 4 levels.
    const double eps = depth >= CV_32F ? 1e-2 : depth == CV_8U ? 4.5 : 1.01;
    checkVolume(src, dst, dsize, channelsLast, INTER_LINEAR, mode, eps);
}

INSTANTIATE_TEST_CASE_P(/**/, Resize_Volume_Linear, testing::Combine(
    testing::Values(CV_8U, CV_16U, CV_16S, CV_32F, CV_64F),
    testing::Values(1, 3, 5),
    testing::Bool(),
    testing::Values(SizePair(Vec3i(5, 7, 9), Vec3i(8, 11, 13)),    // upscale
                    SizePair(Vec3i(9, 12, 16), Vec3i(4, 6, 8)),    // exact halving of H and W
                    SizePair(Vec3i(6, 10, 11), Vec3i(6, 17, 5)),   // depth unchanged
                    SizePair(Vec3i(4, 10, 11), Vec3i(9, 10, 11)),  // depth only
                    SizePair(Vec3i(7, 8, 9), Vec3i(1, 1, 1)),
                    SizePair(Vec3i(1, 8, 9), Vec3i(3, 5, 4))),
    testing::Values(ResizeCoord::PIXEL_CENTER, ResizeCoord::ALIGN_CORNERS, ResizeCoord::ASYMMETRIC)));

typedef tuple<MatDepth, int, bool, SizePair> VolumeNearestParam;
typedef testing::TestWithParam<VolumeNearestParam> Resize_Volume_Nearest;

TEST_P(Resize_Volume_Nearest, matchesDefinition)
{
    const int depth = get<0>(GetParam()), cn = get<1>(GetParam());
    const bool channelsLast = get<2>(GetParam());
    const Vec3i ssize = get<0>(get<3>(GetParam())), dsize = get<1>(get<3>(GetParam()));

    const Mat src = randomVolume(2, ssize, depth, cn, channelsLast);
    Mat dst;
    resize(src, dst, volumeParams(Size(dsize[2], dsize[1]), dsize[0], INTER_NEAREST, channelsLast));

    checkVolume(src, dst, dsize, channelsLast, INTER_NEAREST, ResizeCoord::PIXEL_CENTER, 0);
}

INSTANTIATE_TEST_CASE_P(/**/, Resize_Volume_Nearest, testing::Combine(
    testing::Values(CV_8U, CV_8S, CV_32S, CV_32F),
    testing::Values(1, 3),
    testing::Bool(),
    testing::Values(SizePair(Vec3i(5, 7, 9), Vec3i(8, 11, 13)),
                    SizePair(Vec3i(9, 12, 16), Vec3i(4, 6, 8)))));

// More channels than a Mat type can hold, which only the channels-last layout can express.
typedef testing::TestWithParam<tuple<int, int> > Resize_Volume_ManyChannels;

TEST_P(Resize_Volume_ManyChannels, matchesDefinition)
{
    const int cn = get<0>(GetParam()), interpolation = get<1>(GetParam());
    const Vec3i ssize(3, 5, 6), dsize(5, 7, 4);
    const Mat src = randomVolume(1, ssize, CV_32F, cn, true);
    Mat dst;
    resize(src, dst, volumeParams(Size(dsize[2], dsize[1]), dsize[0], interpolation, true));
    checkVolume(src, dst, dsize, true, interpolation, ResizeCoord::PIXEL_CENTER, 1e-2);
}

INSTANTIATE_TEST_CASE_P(/**/, Resize_Volume_ManyChannels, testing::Combine(
    testing::Values(CV_CN_MAX, CV_CN_MAX + 1, 2*CV_CN_MAX + 44),
    testing::Values((int)INTER_NEAREST, (int)INTER_LINEAR)));

// Views with gaps between rows and, for channels-last, between the pixels of a row.
typedef testing::TestWithParam<tuple<bool, int> > Resize_Volume_Views;

TEST_P(Resize_Volume_Views, matchesContinuous)
{
    const bool channelsLast = get<0>(GetParam());
    const int cn = get<1>(GetParam());
    const Mat whole = randomVolume(2, Vec3i(5, 9, 11), CV_8U, cn + 2, channelsLast);
    std::vector<Range> ranges(whole.dims, Range::all());
    const int axis = whole.dims - (channelsLast ? 4 : 3);
    ranges[axis + 1] = Range(1, 8);
    ranges[axis + 2] = Range(2, 9);
    if (channelsLast)
        ranges[whole.dims - 1] = Range(1, cn + 1);
    const Mat view = whole(ranges);
    const ResizeParams params = volumeParams(Size(10, 6), 7, INTER_LINEAR, channelsLast);

    Mat expected;
    resize(view.clone(), expected, params);

    std::vector<int> outerShape(expected.size.p, expected.size.p + expected.dims);
    std::vector<Range> inner(expected.dims, Range::all());
    outerShape.back() += 2;
    inner.back() = Range(1, 1 + expected.size[expected.dims - 1]);
    Mat outer(expected.dims, outerShape.data(), expected.type());
    Mat dst = outer(inner);
    const uchar* data = dst.data;
    resize(view, dst, params);

    EXPECT_EQ(data, dst.data);
    EXPECT_EQ(0, cvtest::norm(expected, dst, NORM_INF));
}

// Only channels-last can express more than CV_CN_MAX channels.
INSTANTIATE_TEST_CASE_P(/**/, Resize_Volume_Views, testing::Values(
    make_tuple(false, 3), make_tuple(true, 3), make_tuple(true, CV_CN_MAX + 2)));

// With one thread the ring of resized slices holds two, far fewer than the volume has; several
// threads get a larger ring.
typedef testing::TestWithParam<tuple<int, SizePair> > Resize_Volume_Deep;

TEST_P(Resize_Volume_Deep, matchesDefinition)
{
    const int threads = get<0>(GetParam());
    const Vec3i ssize = get<0>(get<1>(GetParam())), dsize = get<1>(get<1>(GetParam()));
    const Mat src = randomVolume(3, ssize, CV_32F, 2, false);

    const int previous = getNumThreads();
    setNumThreads(threads);
    Mat dst;
    resize(src, dst, volumeParams(Size(dsize[2], dsize[1]), dsize[0], INTER_LINEAR, false));
    setNumThreads(previous);

    checkVolume(src, dst, dsize, false, INTER_LINEAR, ResizeCoord::PIXEL_CENTER, 1e-2);
}

INSTANTIATE_TEST_CASE_P(/**/, Resize_Volume_Deep, testing::Combine(
    testing::Values(1, 4),
    testing::Values(SizePair(Vec3i(23, 5, 6), Vec3i(37, 7, 4)),
                    SizePair(Vec3i(41, 5, 6), Vec3i(9, 7, 4)))));

TEST(Resize_Volume, scaleFactorsAndInPlace)
{
    const Mat src = randomVolume(1, Vec3i(4, 6, 8), CV_32F, 3, false);
    ResizeParams scales(Size(), 0.5, 0.5);
    scales.fz = 2;
    Mat bySize, byScale;
    resize(src, bySize, volumeParams(Size(4, 3), 8, INTER_LINEAR, false));
    resize(src, byScale, scales);
    EXPECT_EQ(0, cvtest::norm(bySize, byScale, NORM_INF));

    Mat inPlace = src.clone();
    resize(inPlace, inPlace, scales);
    EXPECT_EQ(0, cvtest::norm(bySize, inPlace, NORM_INF));
}

typedef testing::TestWithParam<bool> Resize_Volume_Short;

TEST_P(Resize_Volume_Short, matchesParams)
{
    const bool channelsLast = GetParam();
    const Mat batch = randomVolume(1, Vec3i(4, 6, 8), CV_32F, 3, channelsLast);
    // The 3D size form takes one volume, so drop the batch axis.
    const Mat src(batch.dims - 1, batch.size.p + 1, batch.type(), batch.data);
    Mat expected, dst;
    resize(src, expected, volumeParams(Size(5, 7), 9, INTER_LINEAR, channelsLast));
    resize(src, dst, Point3i(5, 7, 9));
    ASSERT_EQ(expected.size, dst.size);
    EXPECT_EQ(0, cvtest::norm(expected, dst, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Resize_Volume_Short, testing::Bool());

TEST(Resize_Volume, rejectsInvalidInputs)
{
    const Mat volume = randomVolume(1, Vec3i(4, 6, 8), CV_8U, 1, false);
    const Mat image(6, 8, CV_8UC3, Scalar::all(1));
    Mat dst;
    EXPECT_THROW(resize(volume, dst, volumeParams(Size(4, 3), 2, INTER_CUBIC, false)), cv::Exception);
    EXPECT_THROW(resize(image, dst, volumeParams(Size(4, 3), 2, INTER_LINEAR, false)), cv::Exception);
    EXPECT_THROW(resize(std::vector<Mat>(1, volume), dst, volumeParams(Size(4, 3), 2, INTER_LINEAR, false)),
                 cv::Exception);
    EXPECT_THROW(resize(volume, dst, volumeParams(Size(4, 3), 0, INTER_LINEAR, true)), cv::Exception);
    EXPECT_THROW(resize(image, dst, Point3i(4, 3, 2)), cv::Exception);
    EXPECT_THROW(resize(Mat(3, Vec3i(4, 6, 8).val, CV_8U), dst, Point3i(4, 3, 0)), cv::Exception);
}

}} // namespace

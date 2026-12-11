// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "test_precomp.hpp"

// #define GENERATE_DATA // generate data in debug mode

namespace opencv_test { namespace {

#ifndef GENERATE_DATA
static bool isSimilarKeypoints( const KeyPoint& p1, const KeyPoint& p2 )
{
    const float maxPtDif = 1.f;
    const float maxSizeDif = 1.f;
    const float maxAngleDif = 2.f;
    const float maxResponseDif = 0.1f;

    float dist = (float)cv::norm( p1.pt - p2.pt );
    return (dist < maxPtDif &&
            fabs(p1.size - p2.size) < maxSizeDif &&
            abs(p1.angle - p2.angle) < maxAngleDif &&
            abs(p1.response - p2.response) < maxResponseDif &&
            (p1.octave & 0xffff) == (p2.octave & 0xffff)     // do not care about sublayers and class_id
            );
}
#endif

TEST(Features2d_AFFINE_FEATURE, regression)
{
    Mat image = imread(cvtest::findDataFile("features2d/tsukuba.png"));
    string xml = cvtest::TS::ptr()->get_data_path() + "asift/regression_cpp.xml.gz";
    ASSERT_FALSE(image.empty());

    Mat gray;
    cvtColor(image, gray, COLOR_BGR2GRAY);

    // Default ASIFT generates too large descriptors. This test uses small maxTilt to suppress the size of testdata.
    Ptr<AffineFeature> ext = AffineFeature::create(SIFT::create(), 2, 0, 1.4142135623730951f, 144.0f);
    Mat mpt, msize, mangle, mresponse, moctave, mclass_id;
#ifdef GENERATE_DATA
    // calculate
    vector<KeyPoint> calcKeypoints;
    Mat calcDescriptors;
    ext->detectAndCompute(gray, Mat(), calcKeypoints, calcDescriptors, false);

    // create keypoints XML
    FileStorage fs(xml, FileStorage::WRITE);
    ASSERT_TRUE(fs.isOpened()) << xml;
    std::cout << "Creating keypoints XML..." << std::endl;

    mpt = Mat(calcKeypoints.size(), 2, CV_32F);
    msize = Mat(calcKeypoints.size(), 1, CV_32F);
    mangle = Mat(calcKeypoints.size(), 1, CV_32F);
    mresponse = Mat(calcKeypoints.size(), 1, CV_32F);
    moctave = Mat(calcKeypoints.size(), 1, CV_32S);
    mclass_id = Mat(calcKeypoints.size(), 1, CV_32S);

    for( size_t i = 0; i < calcKeypoints.size(); i++ )
    {
        const KeyPoint& key = calcKeypoints[i];
        mpt.at<float>(i, 0) = key.pt.x;
        mpt.at<float>(i, 1) = key.pt.y;
        msize.at<float>(i, 0) = key.size;
        mangle.at<float>(i, 0) = key.angle;
        mresponse.at<float>(i, 0) = key.response;
        moctave.at<int>(i, 0) = key.octave;
        mclass_id.at<int>(i, 0) = key.class_id;
    }

    fs << "keypoints_pt" << mpt;
    fs << "keypoints_size" << msize;
    fs << "keypoints_angle" << mangle;
    fs << "keypoints_response" << mresponse;
    fs << "keypoints_octave" << moctave;
    fs << "keypoints_class_id" << mclass_id;

    // create descriptor XML
    fs << "descriptors" << calcDescriptors;
    fs.release();
#else
    const float badCountsRatio = 0.01f;
    const float badDescriptorDist = 1.0f;
    const float maxBadKeypointsRatio = 0.15f;
    const float maxBadDescriptorRatio = 0.15f;

    // read keypoints
    vector<KeyPoint> validKeypoints;
    Mat validDescriptors;
    FileStorage fs(xml, FileStorage::READ);
    ASSERT_TRUE(fs.isOpened()) << xml;

    fs["keypoints_pt"] >> mpt;
    ASSERT_EQ(mpt.type(), CV_32F);
    fs["keypoints_size"] >> msize;
    ASSERT_EQ(msize.type(), CV_32F);
    fs["keypoints_angle"] >> mangle;
    ASSERT_EQ(mangle.type(), CV_32F);
    fs["keypoints_response"] >> mresponse;
    ASSERT_EQ(mresponse.type(), CV_32F);
    fs["keypoints_octave"] >> moctave;
    ASSERT_EQ(moctave.type(), CV_32S);
    fs["keypoints_class_id"] >> mclass_id;
    ASSERT_EQ(mclass_id.type(), CV_32S);

    validKeypoints.resize(mpt.rows);
    for( int i = 0; i < (int)validKeypoints.size(); i++ )
    {
        validKeypoints[i].pt.x = mpt.at<float>(i, 0);
        validKeypoints[i].pt.y = mpt.at<float>(i, 1);
        validKeypoints[i].size = msize.at<float>(i, 0);
        validKeypoints[i].angle = mangle.at<float>(i, 0);
        validKeypoints[i].response = mresponse.at<float>(i, 0);
        validKeypoints[i].octave = moctave.at<int>(i, 0);
        validKeypoints[i].class_id = mclass_id.at<int>(i, 0);
    }

    // read descriptors
    fs["descriptors"] >> validDescriptors;
    fs.release();

    // calc and compare keypoints
    vector<KeyPoint> calcKeypoints;
    ext->detectAndCompute(gray, Mat(), calcKeypoints, noArray(), false);

    float countRatio = (float)validKeypoints.size() / (float)calcKeypoints.size();
    ASSERT_LT(countRatio, 1 + badCountsRatio) << "Bad keypoints count ratio.";
    ASSERT_GT(countRatio, 1 - badCountsRatio) << "Bad keypoints count ratio.";

    int badPointCount = 0, commonPointCount = max((int)validKeypoints.size(), (int)calcKeypoints.size());
    for( size_t v = 0; v < validKeypoints.size(); v++ )
    {
        int nearestIdx = -1;
        float minDist = std::numeric_limits<float>::max();
        float angleDistOfNearest = std::numeric_limits<float>::max();

        for( size_t c = 0; c < calcKeypoints.size(); c++ )
        {
            if( validKeypoints[v].class_id != calcKeypoints[c].class_id )
                continue;
            float curDist = (float)cv::norm( calcKeypoints[c].pt - validKeypoints[v].pt );
            if( curDist < minDist )
            {
                minDist = curDist;
                nearestIdx = (int)c;
                angleDistOfNearest = abs( calcKeypoints[c].angle - validKeypoints[v].angle );
            }
            else if( curDist == minDist ) // the keypoints whose positions are same but angles are different
            {
                float angleDist = abs( calcKeypoints[c].angle - validKeypoints[v].angle );
                if( angleDist < angleDistOfNearest )
                {
                    nearestIdx = (int)c;
                    angleDistOfNearest = angleDist;
                }
            }
        }
        if( nearestIdx == -1 || !isSimilarKeypoints( validKeypoints[v], calcKeypoints[nearestIdx] ) )
            badPointCount++;
    }
    float badKeypointsRatio = (float)badPointCount / (float)commonPointCount;
    std::cout << "badKeypointsRatio: " << badKeypointsRatio << std::endl;
    ASSERT_LT( badKeypointsRatio , maxBadKeypointsRatio ) << "Bad accuracy!";

    // Calc and compare descriptors. This uses validKeypoints for extraction.
    Mat calcDescriptors;
    ext->detectAndCompute(gray, Mat(), validKeypoints, calcDescriptors, true);

    int dim = validDescriptors.cols;
    int badDescriptorCount = 0;
    L1<float> distance;

    for( int i = 0; i < (int)validKeypoints.size(); i++ )
    {
        float dist = distance( validDescriptors.ptr<float>(i), calcDescriptors.ptr<float>(i), dim );
        if( dist > badDescriptorDist )
            badDescriptorCount++;
    }
    float badDescriptorRatio = (float)badDescriptorCount / (float)validKeypoints.size();
    std::cout << "badDescriptorRatio: " << badDescriptorRatio << std::endl;
    ASSERT_LT( badDescriptorRatio, maxBadDescriptorRatio ) << "Too many descriptors mismatched.";
#endif
}

TEST(Features2d_AFFINE_FEATURE, mask)
{
    Mat gray = imread(cvtest::findDataFile("features2d/tsukuba.png"), IMREAD_GRAYSCALE);
    ASSERT_FALSE(gray.empty()) << "features2d/tsukuba.png image was not found in test data!";

    // small tilt range to limit internal mask warping
    Ptr<AffineFeature> ext = AffineFeature::create(SIFT::create(), 1, 0);
    Mat mask = Mat::zeros(gray.size(), CV_8UC1);
    mask(Rect(50, 50, mask.cols-100, mask.rows-100)).setTo(255);

    // calc and compare keypoints
    vector<KeyPoint> calcKeypoints;
    ext->detectAndCompute(gray, mask, calcKeypoints, noArray(), false);

    // added expanded test range to cover sub-pixel coordinates for features on mask border
    for( size_t i = 0; i < calcKeypoints.size(); i++ )
    {
        ASSERT_TRUE((calcKeypoints[i].pt.x >= 50-1) && (calcKeypoints[i].pt.x <= mask.cols-50+1));
        ASSERT_TRUE((calcKeypoints[i].pt.y >= 50-1) && (calcKeypoints[i].pt.y <= mask.rows-50+1));
    }
}

static Mat makeTexturedFeatureImage(Size sz)
{
    Mat img(sz, CV_8UC1);
    theRNG().fill(img, RNG::UNIFORM, 20, 235);
    GaussianBlur(img, img, Size(5, 5), 1.2);
    for (int y = 16; y < sz.height - 16; y += 24)
    {
        for (int x = 16; x < sz.width - 16; x += 24)
        {
            circle(img, Point(x, y), 6, Scalar(((x + y) % 48 == 0) ? 240 : 15), -1);
            rectangle(img, Point(x - 3, y - 3), Point(x + 3, y + 3), Scalar(180), 1);
        }
    }
    return img;
}

TEST(Features2d_AFFINE_FEATURE, compute_preserves_reordered_keypoints)
{
    Mat gray = makeTexturedFeatureImage(Size(160, 160));
    Ptr<AffineFeature> ext = AffineFeature::create(SIFT::create(), 2, 0);

    std::vector<KeyPoint> refKps;
    ext->detect(gray, refKps);
    ASSERT_GT(refKps.size(), 10u);

    Mat refDesc;
    ext->compute(gray, refKps, refDesc);
    ASSERT_EQ((int)refKps.size(), refDesc.rows);

    // Reverse keypoints so class_id values are no longer grouped in ascending view order
    std::vector<KeyPoint> revKps(refKps.rbegin(), refKps.rend());
    Mat revDesc;
    ext->compute(gray, revKps, revDesc);

    ASSERT_EQ(refKps.size(), revKps.size());
    ASSERT_EQ(refDesc.rows, revDesc.rows);
    for (size_t i = 0; i < revKps.size(); ++i)
    {
        size_t refIdx = refKps.size() - 1 - i;
        EXPECT_EQ(0.0, cv::norm(revDesc.row((int)i), refDesc.row((int)refIdx), NORM_INF))
            << "Mismatch at reordered index " << i;
    }
}

TEST(Features2d_AFFINE_FEATURE, compute_default_class_id_and_border_filtering)
{
    Mat gray = makeTexturedFeatureImage(Size(160, 160));
    Ptr<ORB> orb = ORB::create();
    Ptr<AffineFeature> ext = AffineFeature::create(orb, 2, 0);

    // Manual keypoints have default class_id == -1; include border keypoints that ORB drops
    std::vector<KeyPoint> kps = {
        KeyPoint(Point2f(2.f, 2.f), 31.f),
        KeyPoint(Point2f(80.f, 80.f), 31.f),
        KeyPoint(Point2f(157.f, 157.f), 31.f),
        KeyPoint(Point2f(64.f, 96.f), 31.f)
    };
    const size_t initialCount = kps.size();

    Mat desc;
    ASSERT_NO_THROW(ext->compute(gray, kps, desc));
    EXPECT_LT(kps.size(), initialCount);
    EXPECT_GT(kps.size(), 0u);
    EXPECT_EQ((int)kps.size(), desc.rows);
    EXPECT_EQ(ext->descriptorSize(), desc.cols);

    // Interior-only manual keypoints (class_id == -1) should match direct ORB compute on view 0
    std::vector<KeyPoint> interiorA = {
        KeyPoint(Point2f(80.f, 80.f), 31.f),
        KeyPoint(Point2f(64.f, 96.f), 31.f)
    };
    std::vector<KeyPoint> interiorB = interiorA;
    Mat descAffine, descOrb;
    ext->compute(gray, interiorA, descAffine);
    orb->compute(gray, interiorB, descOrb);
    ASSERT_EQ(descOrb.rows, descAffine.rows);
    EXPECT_EQ(0.0, cv::norm(descAffine, descOrb, NORM_INF));
}

class DuplicatingBackend CV_FINAL : public Feature2D
{
public:
    int descriptorSize() const CV_OVERRIDE { return 3; }
    int descriptorType() const CV_OVERRIDE { return CV_32F; }
    int defaultNorm() const CV_OVERRIDE { return NORM_L2; }

    void detectAndCompute(InputArray, InputArray,
                          std::vector<KeyPoint>& keypoints,
                          OutputArray descriptors,
                          bool useProvidedKeypoints = false) CV_OVERRIDE
    {
        CV_Assert(useProvidedKeypoints);
        std::vector<KeyPoint> outKps;
        outKps.reserve(keypoints.size() * 2);
        for (size_t i = 0; i < keypoints.size(); ++i)
        {
            KeyPoint k1 = keypoints[i];
            k1.angle = 10.f;
            KeyPoint k2 = keypoints[i];
            k2.angle = 190.f;
            outKps.push_back(k1);
            outKps.push_back(k2);
        }
        keypoints.swap(outKps);

        if (descriptors.needed())
        {
            descriptors.create((int)keypoints.size(), 3, CV_32F);
            Mat d = descriptors.getMat();
            for (int i = 0; i < d.rows; ++i)
            {
                d.at<float>(i, 0) = keypoints[(size_t)i].pt.x;
                d.at<float>(i, 1) = keypoints[(size_t)i].pt.y;
                d.at<float>(i, 2) = keypoints[(size_t)i].angle;
            }
        }
    }
};

TEST(Features2d_AFFINE_FEATURE, compute_syncs_when_backend_duplicates_keypoints)
{
    Mat gray = makeTexturedFeatureImage(Size(128, 128));
    Ptr<AffineFeature> ext = AffineFeature::create(makePtr<DuplicatingBackend>(), 2, 0);

    std::vector<KeyPoint> kps = {
        KeyPoint(Point2f(64.f, 64.f), 16.f, -1.f, 0.f, 0, 1),
        KeyPoint(Point2f(48.f, 32.f), 12.f, -1.f, 0.f, 0, 0)
    };
    const size_t initialCount = kps.size();

    Mat desc;
    ASSERT_NO_THROW(ext->compute(gray, kps, desc));
    ASSERT_GT(kps.size(), initialCount);
    ASSERT_EQ(initialCount * 2, kps.size());
    ASSERT_EQ((int)kps.size(), desc.rows);
    ASSERT_EQ(ext->descriptorSize(), desc.cols);

    for (size_t i = 0; i < kps.size(); ++i)
    {
        float expectedScaleX = (kps[i].class_id == 0) ? 1.f : (1.f / 1.4142135623730951f);
        EXPECT_NEAR(kps[i].pt.x * expectedScaleX, desc.at<float>((int)i, 0), 1e-3f);
        EXPECT_NEAR(kps[i].pt.y, desc.at<float>((int)i, 1), 1e-3f);
        EXPECT_FLOAT_EQ(kps[i].angle, desc.at<float>((int)i, 2));
    }
}

TEST(Features2d_AFFINE_FEATURE, compute_same_view_orb_reorder)
{
    Mat gray = makeTexturedFeatureImage(Size(160, 160));
    Ptr<ORB> orb = ORB::create();
    Ptr<AffineFeature> ext = AffineFeature::create(orb, 2, 0);

    // Two interior keypoints in the same view (class_id = 0) with out-of-order octaves [1, 0]
    std::vector<KeyPoint> kps = {
        KeyPoint(Point2f(80.f, 80.f), 37.2f, -1.f, 0.f, 1, 0),
        KeyPoint(Point2f(64.f, 96.f), 31.0f, -1.f, 0.f, 0, 0)
    };
    std::vector<KeyPoint> refKps = kps;

    Mat desc, refDesc;
    ext->compute(gray, kps, desc);
    orb->compute(gray, refKps, refDesc);

    ASSERT_EQ(refKps.size(), kps.size());
    ASSERT_EQ(refDesc.rows, desc.rows);
    for (size_t i = 0; i < kps.size(); ++i)
    {
        EXPECT_EQ(refKps[i].octave, kps[i].octave);
        EXPECT_EQ(0.0, cv::norm(desc.row((int)i), refDesc.row((int)i), NORM_INF));
    }
}

TEST(Features2d_AFFINE_FEATURE, compute_empty_and_invalid_class_id)
{
    Mat gray = makeTexturedFeatureImage(Size(96, 96));
    Ptr<AffineFeature> ext = AffineFeature::create(ORB::create(), 2, 0);

    std::vector<KeyPoint> emptyKps;
    Mat emptyDesc;
    ASSERT_NO_THROW(ext->compute(gray, emptyKps, emptyDesc));
    EXPECT_EQ(0, emptyDesc.rows);

    std::vector<KeyPoint> badNeg = { KeyPoint(Point2f(48.f, 48.f), 31.f, 0.f, 0.f, 0, -2) };
    Mat badDesc;
    EXPECT_THROW(ext->compute(gray, badNeg, badDesc), cv::Exception);

    std::vector<KeyPoint> badOob = { KeyPoint(Point2f(48.f, 48.f), 31.f, 0.f, 0.f, 0, 999) };
    EXPECT_THROW(ext->compute(gray, badOob, badDesc), cv::Exception);
}

}} // namespace

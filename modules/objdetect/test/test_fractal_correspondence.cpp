// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory.
#include "test_precomp.hpp"
#include "opencv2/objdetect/fractal_detector.hpp"

namespace opencv_test { namespace {

static void expectUnique(const std::vector<Point3f>& object, const std::vector<Point2f>& image)
{
    ASSERT_EQ(object.size(), image.size());
    for (size_t i = 0; i < object.size(); ++i)
        for (size_t j = 0; j < i; ++j)
        {
            EXPECT_GT(cv::norm(object[i] - object[j]), 1e-5);
            EXPECT_GE(cv::norm(image[i] - image[j]), 1.0);
        }
}

TEST(FractalCorrespondence, distortionNeighborAssociation)
{
    Mat image = imread(cvtest::findDataFile("fractal_aruco/distortion.jpg"));
    aruco::FractalDetector detector;
    std::vector<Point3f> object;
    std::vector<Point2f> points;
    std::vector<int> ids;
    std::vector<std::vector<Point2f> > corners;
    ASSERT_TRUE(detector.detect(image, corners, ids, object, points));
    expectUnique(object, points);
    // This feature belongs to M0 K20, not the adjacent M0 K26 recorded in the old snapshot.
    const Point2f observed(1063.674f, 771.152f);
    size_t nearest = 0;
    ASSERT_FALSE(points.empty());
    for (size_t i = 1; i < points.size(); ++i)
        if (cv::norm(points[i] - observed) < cv::norm(points[nearest] - observed)) nearest = i;
    EXPECT_LT(cv::norm(points[nearest] - observed), 2.0);
    EXPECT_LT(cv::norm(object[nearest] - Point3f(1.f/3, 11.f/15, 0)), 1e-5);
    EXPECT_GT(points.size(), size_t(49));
}

TEST(FractalCorrespondence, knownProjectiveGeometry)
{
    for (int type = 0; type < 4; ++type)
    {
        auto dictionary = aruco::getPredefinedFractalArucoDictionary(
            static_cast<aruco::PredefinedFractalDictionaryType>(type));
        Mat canvas(1400, 1400, CV_8U, Scalar(255));
        // Render the public dictionary, from outer level to inner level.
        for (int id = 0; id < type + 2; ++id)
        {
            auto marker = dictionary.getMarker(id);
            auto keys = marker.getKeypoints();
            Mat bits = marker.getBits(), bordered, raster;
            cv::copyMakeBorder(bits * 255, bordered, 1, 1, 1, 1, BORDER_CONSTANT, Scalar(0));
            int x = cvRound(700 + keys[0].pt.x * 600);
            int y = cvRound(700 - keys[0].pt.y * 600);
            int width = cvRound((keys[1].pt.x - keys[0].pt.x) * 600);
            resize(bordered, raster, Size(width, width), 0, 0, INTER_NEAREST);
            raster.copyTo(canvas(Rect(x, y, width, width)));
        }
        std::vector<Point2f> source = {{99.5f,99.5f},{1299.5f,99.5f},
                                       {1299.5f,1299.5f},{99.5f,1299.5f}};
        std::vector<Point2f> target = {{180,130},{780,190},{710,710},{230,650}};
        std::vector<Point2f> world = {{-1,1},{1,1},{1,-1},{-1,-1}};
        Mat image, H = getPerspectiveTransform(world, target);
        warpPerspective(canvas, image, getPerspectiveTransform(source, target), Size(960,800),
                        INTER_LINEAR, BORDER_CONSTANT, Scalar(255));
        aruco::FractalDetector detector(dictionary);
        std::vector<Point3f> object;
        std::vector<Point2f> points, flat, expected;
        std::vector<int> ids;
        std::vector<std::vector<Point2f> > corners;
        ASSERT_TRUE(detector.detect(image, corners, ids, object, points)) << type;
        ASSERT_GT(points.size(), size_t(20)) << type;
        expectUnique(object, points);
        for (const auto& p : object) flat.push_back(Point2f(p.x, p.y));
        perspectiveTransform(flat, expected, H);
        for (size_t i = 0; i < points.size(); ++i)
            EXPECT_LT(cv::norm(points[i] - expected[i]), 3.0) << "type=" << type << " point=" << i;
    }
}

TEST(FractalCorrespondence, smallVisibleChildUnderOcclusion)
{
    auto dictionary = aruco::getPredefinedFractalArucoDictionary(aruco::FRACTAL_4L_6);
    Mat canvas(1400, 1400, CV_8U, Scalar(255));
    for (int id = 0; id < 4; ++id)
    {
        auto marker = dictionary.getMarker(id);
        auto keys = marker.getKeypoints();
        Mat bordered, raster;
        cv::copyMakeBorder(marker.getBits() * 255, bordered, 1, 1, 1, 1, BORDER_CONSTANT, Scalar(0));
        int x = cvRound(700 + keys[0].pt.x * 600);
        int y = cvRound(700 - keys[0].pt.y * 600);
        int width = cvRound((keys[1].pt.x - keys[0].pt.x) * 600);
        resize(bordered, raster, Size(width, width), 0, 0, INTER_NEAREST);
        raster.copyTo(canvas(Rect(x, y, width, width)));
    }
    std::vector<Point2f> source = {{99.5f,99.5f},{1299.5f,99.5f},
                                   {1299.5f,1299.5f},{99.5f,1299.5f}};
    std::vector<Point2f> target = {{280,180},{680,210},{650,610},{250,580}};
    std::vector<Point2f> world = {{-1,1},{1,1},{1,-1},{-1,-1}};
    Mat image, H = getPerspectiveTransform(world, target);
    warpPerspective(canvas, image, getPerspectiveTransform(source, target), Size(960,800),
                    INTER_LINEAR, BORDER_CONSTANT, Scalar(255));
    // Cover every larger marker's upper-left corner, leaving the 27px child visible.
    std::vector<Point2f> cover = {{-1.3f,1.3f},{-.12f,1.3f},{-.12f,0},{-1.3f,0}};
    std::vector<Point2f> projected;
    perspectiveTransform(cover, projected, H);
    std::vector<Point> polygon;
    for (auto p : projected) polygon.push_back(Point(cvRound(p.x), cvRound(p.y)));
    fillConvexPoly(image, polygon, Scalar(180));
    aruco::FractalDetector detector(dictionary);
    std::vector<Point3f> object;
    std::vector<Point2f> points, flat, expected;
    std::vector<int> ids;
    std::vector<std::vector<Point2f> > corners;
    ASSERT_TRUE(detector.detect(image, corners, ids, object, points));
    ASSERT_GE(points.size(), size_t(4));
    EXPECT_NE(std::find(ids.begin(), ids.end(), 3), ids.end());
    expectUnique(object, points);
    for (auto p : object) flat.push_back(Point2f(p.x, p.y));
    perspectiveTransform(flat, expected, H);
    for (size_t i = 0; i < points.size(); ++i)
        EXPECT_LT(cv::norm(points[i] - expected[i]), 3.0) << i;
    // Removing the remaining child must not create a decoded marker.
    cover = {{-.12f,.12f},{.12f,.12f},{.12f,-.12f},{-.12f,-.12f}};
    perspectiveTransform(cover, projected, H);
    polygon.clear();
    for (auto p : projected) polygon.push_back(Point(cvRound(p.x), cvRound(p.y)));
    fillConvexPoly(image, polygon, Scalar(180));
    object.clear(); points.clear();
    EXPECT_FALSE(detector.detect(image, corners, ids, object, points));
}

static Mat renderFractal(const aruco::FractalMarkerDictionary& dictionary, Mat& H,
                         const std::vector<Point2f>& target = {{300,280},{3820,340},{3760,3800},{260,3850}},
                         Size imageSize = Size(4096, 4096))
{
    Mat canvas(1400, 1400, CV_8U, Scalar(255));
    for (int id = 0; id < 4; ++id)
    {
        auto marker = dictionary.getMarker(id);
        auto keys = marker.getKeypoints();
        Mat bordered, raster;
        cv::copyMakeBorder(marker.getBits() * 255, bordered, 1, 1, 1, 1, BORDER_CONSTANT, Scalar(0));
        int x = cvRound(700 + keys[0].pt.x * 600);
        int y = cvRound(700 - keys[0].pt.y * 600);
        int width = cvRound((keys[1].pt.x - keys[0].pt.x) * 600);
        resize(bordered, raster, Size(width, width), 0, 0, INTER_NEAREST);
        raster.copyTo(canvas(Rect(x, y, width, width)));
    }
    std::vector<Point2f> source = {{99.5f,99.5f},{1299.5f,99.5f},
                                  {1299.5f,1299.5f},{99.5f,1299.5f}};
    std::vector<Point2f> world = {{-1,1},{1,1},{1,-1},{-1,-1}};
    H = getPerspectiveTransform(world, target);
    Mat image;
    warpPerspective(canvas, image, getPerspectiveTransform(source, target), imageSize,
                    INTER_LINEAR, BORDER_CONSTANT, Scalar(255));
    return image;
}

TEST(FractalCorrespondence, coveredCornerDoesNotUseProjectedSeed)
{
    auto dictionary = aruco::getPredefinedFractalArucoDictionary(aruco::FRACTAL_4L_6);
    Mat H, image = renderFractal(dictionary, H);
    const Point3f target(-7.f/15, 3.f/5, 0);
    std::vector<Point2f> model = {{target.x,target.y}}, projected;
    perspectiveTransform(model, projected, H);
    const Point2f expected = projected[0];
    circle(image, Point(cvRound(expected.x), cvRound(expected.y)), 8, Scalar(255), FILLED);
    // A nearby texture feature must not certify the hidden template corner.
    image.at<uchar>(cvRound(expected.y) + 12, cvRound(expected.x)) = 0;
    aruco::FractalDetector detector(dictionary);
    std::vector<Point3f> object;
    std::vector<Point2f> points;
    std::vector<int> ids;
    std::vector<std::vector<Point2f> > corners;
    ASSERT_TRUE(detector.detect(image, corners, ids, object, points));
    ASSERT_GT(points.size(), size_t(20));
    expectUnique(object, points);
    for (const auto& p : object)
        EXPECT_GT(cv::norm(p - target), 1e-5);
}

TEST(FractalCorrespondence, occluderCornerCoincidentWithMarkerVertex)
{
    auto dictionary = aruco::getPredefinedFractalArucoDictionary(aruco::FRACTAL_4L_6);
    const std::vector<Point2f> target = {{366.48126f, 164.53432f}, {733.11151f, 320.19382f},
                                         {568.67340f, 583.93036f}, {264.62494f, 467.90787f}};
    Mat H, image = renderFractal(dictionary, H, target, Size(960, 800));
    const std::vector<Point2f> band = {{-1, 1}, {1, 1}, {1, .5f}, {-1, .5f}};
    std::vector<Point2f> projected;
    perspectiveTransform(band, projected, H);
    std::vector<Point> cover(projected.begin(), projected.end());
    fillConvexPoly(image, cover, Scalar(180));

    aruco::FractalDetector detector(dictionary);
    std::vector<Point3f> object;
    std::vector<Point2f> points;
    std::vector<int> ids;
    std::vector<std::vector<Point2f> > corners;
    ASSERT_TRUE(detector.detect(image, corners, ids, object, points));
    ASSERT_GE(points.size(), size_t(18));
    for (const auto& p : object)
        EXPECT_LE(p.y, .5f + 1e-5f);
}

TEST(FractalCorrespondence, accuratePartiallyVisibleCornerIsRetained)
{
    auto dictionary = aruco::getPredefinedFractalArucoDictionary(aruco::FRACTAL_4L_6);
    Mat H, image = renderFractal(dictionary, H);
    const Point3f target(-7.f/15, 3.f/5, 0);
    std::vector<Point2f> model = {{target.x,target.y}}, projected;
    perspectiveTransform(model, projected, H);
    const Point2f expected = projected[0];
    // The vertex is just inside the cover; its visible edges still support localization.
    circle(image, Point(cvRound(expected.x), cvRound(expected.y + 7.5f)), 8, Scalar(255), FILLED);
    aruco::FractalDetector detector(dictionary);
    std::vector<Point3f> object;
    std::vector<Point2f> points;
    std::vector<int> ids;
    std::vector<std::vector<Point2f> > corners;
    ASSERT_TRUE(detector.detect(image, corners, ids, object, points));
    expectUnique(object, points);
    bool found = false;
    for (size_t i = 0; i < object.size(); ++i)
        if (cv::norm(object[i] - target) < 1e-5)
        {
            found = true;
            EXPECT_LT(cv::norm(points[i] - expected), 2.0);
        }
    EXPECT_TRUE(found);
}


TEST(FractalCorrespondence, drawingWithoutIds)
{
    Mat image = Mat::zeros(100, 100, CV_8UC3);
    std::vector<std::vector<Point2f>> corners = {{{10, 10}, {80, 10}, {80, 80}, {10, 80}}};
    EXPECT_NO_THROW(aruco::drawDetectedFractalMarkers(image, corners));
    EXPECT_GT(countNonZero(image.reshape(1)), 0);

    std::vector<std::vector<Point2f>> incomplete = {{{10, 10}, {80, 10}, {80, 80}}};
    EXPECT_THROW(aruco::drawDetectedFractalMarkers(image, incomplete), cv::Exception);
    EXPECT_THROW(aruco::drawDetectedFractalMarkers(image, corners, Mat::zeros(1, 1, CV_32F)),
                 cv::Exception);
}

TEST(FractalCorrespondence, clearsCorrespondencesOnFailure)
{
    Mat image = imread(cvtest::findDataFile("fractal_aruco/far.jpg"));
    ASSERT_FALSE(image.empty());
    aruco::FractalDetector detector;
    std::vector<Point3f> object;
    std::vector<Point2f> points;
    std::vector<int> ids;
    std::vector<std::vector<Point2f>> corners;
    ASSERT_TRUE(detector.detect(image, corners, ids, object, points));
    ASSERT_FALSE(object.empty());
    ASSERT_FALSE(points.empty());

    Mat blank(image.size(), CV_8UC1, Scalar(255));
    EXPECT_FALSE(detector.detect(blank, corners, ids, object, points));
    EXPECT_TRUE(ids.empty());
    EXPECT_TRUE(corners.empty());
    EXPECT_TRUE(object.empty());
    EXPECT_TRUE(points.empty());
    EXPECT_THROW(detector.detect(Mat::zeros(10, 10, CV_32F), corners, ids, object, points),
                 cv::Exception);
}

TEST(FractalCorrespondence, emptyMarkerAndInvalidGeometry)
{
    aruco::FractalArucoMarker empty;
    EXPECT_EQ(empty.getId(), -1);
    EXPECT_TRUE(empty.getKeypoints().empty());
    Mat bits = Mat::zeros(6, 6, CV_8UC1);
    std::vector<Point3f> corners = {{-1, 1, 0}, {1, 1, 0}, {1, -1, 0}, {-1, -1, 0}};
    aruco::FractalArucoMarker parent(0, bits, corners, {});
    EXPECT_THROW(parent.addSubFractalMarker(empty), cv::Exception);
    for (auto& p : corners)
        p.x += 10;
    aruco::FractalArucoMarker outside(1, bits, corners, {});
    EXPECT_THROW(parent.addSubFractalMarker(outside), cv::Exception);
    corners.pop_back();
    EXPECT_THROW(aruco::FractalArucoMarker(1, bits, corners, {}), cv::Exception);
}

TEST(FractalCorrespondence, invalidDictionaryIsRejected)
{
    EXPECT_THROW((void)aruco::FractalMarkerDictionary(Mat()), cv::Exception);
    Mat truncated = Mat::zeros(1, sizeof(int), CV_8UC1);
    EXPECT_THROW((void)aruco::FractalMarkerDictionary(truncated), cv::Exception);
    auto dictionary = aruco::getPredefinedFractalArucoDictionary(aruco::FRACTAL_4L_6);
    EXPECT_THROW(dictionary.getMarker(-1), cv::Exception);
    EXPECT_THROW(dictionary.getMarker(100), cv::Exception);
    EXPECT_EQ(dictionary.getMarker(0).getId(), 0);
}

TEST(FractalCorrespondence, detectorScaleIsIndependent)
{
    auto dictionary = aruco::getPredefinedFractalArucoDictionary(aruco::FRACTAL_4L_6);
    const auto original = dictionary.getMarker(0).getKeypoints();
    aruco::FractalDetector normalized(dictionary);
    aruco::FractalDetector metric(dictionary, 150, .2f);
    metric.setParams(150, .4f);
    metric.setParams(150, .2f);
    const auto after = dictionary.getMarker(0).getKeypoints();
    ASSERT_EQ(original.size(), after.size());
    for (size_t i = 0; i < original.size(); ++i)
        EXPECT_EQ(original[i].pt, after[i].pt);

    Mat image = imread(cvtest::findDataFile("fractal_aruco/far.jpg"));
    std::vector<Point3f> object, scaled;
    std::vector<Point2f> points, scaledPoints;
    std::vector<int> ids;
    std::vector<std::vector<Point2f>> corners;
    ASSERT_TRUE(normalized.detect(image, corners, ids, object, points));
    ASSERT_TRUE(metric.detect(image, corners, ids, scaled, scaledPoints));
    ASSERT_EQ(object.size(), scaled.size());
    ASSERT_EQ(points.size(), scaledPoints.size());
    for (size_t i = 0; i < object.size(); ++i)
    {
        size_t nearest = 0;
        for (size_t j = 1; j < scaledPoints.size(); ++j)
            if (cv::norm(scaledPoints[j] - points[i]) < cv::norm(scaledPoints[nearest] - points[i]))
                nearest = j;
        EXPECT_LT(cv::norm(scaled[nearest] - object[i] * .1f), 1e-6);
        EXPECT_LT(cv::norm(scaledPoints[nearest] - points[i]), .01);
    }
    EXPECT_THROW(metric.setParams(-1), cv::Exception);
    EXPECT_THROW(metric.setParams(150, 0), cv::Exception);
}

}} // namespace

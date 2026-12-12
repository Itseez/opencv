// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

using namespace cv;

class OctreeTest: public testing::Test
{
protected:
    void SetUp() override
    {
        pointCloudSize = 1000;
        resolution = 0.0001;
        int scale;
        Point3i pmin, pmax;
        scale = 1 << 20;
        pmin = Point3i(-scale, -scale, -scale);
        pmax = Point3i(scale, scale, scale);

        // SetUp() runs before cvtest::testSetUp() reseeds theRNG()
        theRNG().state = cvtest::param_seed;
        RNG& rng_Point = theRNG();

        // Generate 3D PointCloud
        for(size_t i = 0; i < pointCloudSize; i++)
        {
            float _x = 10 * (float)rng_Point.uniform(pmin.x, pmax.x)/scale;
            float _y = 10 * (float)rng_Point.uniform(pmin.y, pmax.y)/scale;
            float _z = 10 * (float)rng_Point.uniform(pmin.z, pmax.z)/scale;
            pointCloud.push_back(Point3f(_x, _y, _z));
        }

        // Generate Octree From PointCloud
        treeTest = Octree::createWithResolution(resolution, pointCloud);

        // Randomly generate another 3D point.
        float _x = 10 * (float)rng_Point.uniform(pmin.x, pmax.x)/scale;
        float _y = 10 * (float)rng_Point.uniform(pmin.y, pmax.y)/scale;
        float _z = 10 * (float)rng_Point.uniform(pmin.z, pmax.z)/scale;
        restPoint = Point3f(_x, _y, _z);
    }

public:
    //Origin point cloud data
    std::vector<Point3f> pointCloud;

    //Point cloud data from octree
    std::vector<Point3f> restorePointCloudData;

    //Color attribute of pointCloud from octree
    std::vector<Point3f> restorePointCloudColor;

    size_t pointCloudSize;
    Point3f restPoint;
    Ptr<Octree> treeTest;
    double resolution;
};

TEST_F(OctreeTest, BasicFunctionTest)
{
    // Check if the point in Bound.
    EXPECT_TRUE(treeTest->isPointInBound(restPoint));
    EXPECT_FALSE(treeTest->isPointInBound(restPoint + Point3f(60, 60, 60)));

    // insert, delete Test.
    EXPECT_FALSE(treeTest->deletePoint(restPoint));
    EXPECT_FALSE(treeTest->insertPoint(restPoint + Point3f(60, 60, 60)));
    EXPECT_TRUE(treeTest->insertPoint(restPoint));
    EXPECT_TRUE(treeTest->deletePoint(restPoint));

    EXPECT_FALSE(treeTest->empty());
    EXPECT_NO_THROW(treeTest->clear());
    EXPECT_TRUE(treeTest->empty());
}

TEST_F(OctreeTest, RadiusSearchTest)
{
    float radius = 2.0f;
    std::vector<Point3f> outputPoints;
    std::vector<float> outputSquareDist;
    EXPECT_NO_THROW(treeTest->radiusNNSearch(restPoint, radius, outputPoints, outputSquareDist));
    EXPECT_EQ(outputPoints.size(),(unsigned int)5);

    // The output is unsorted, so let's sort it before checking
    std::map<float, Point3f> sortResults;
    for (int i = 0; i < (int)outputPoints.size(); i++)
    {
        sortResults[outputSquareDist[i]] = outputPoints[i];
    }

    std::vector<Point3f> goldVals = {
        {-8.1184864044189f, -0.528564453125f, 0.f},
        {-8.405818939208f,  -2.991247177124f, 0.f},
        {-8.88461112976f,   -1.881799697875f, 0.f},
        {-6.551313400268f,  -0.708484649658f, 0.f}
    };

    auto it = sortResults.begin();
    for (int i = 0; i < (int)goldVals.size(); i++, it++)
    {
        Point3f p = it->second;
        EXPECT_FLOAT_EQ(goldVals[i].x, p.x);
        EXPECT_FLOAT_EQ(goldVals[i].y, p.y);
    }
}

TEST_F(OctreeTest, KNNSearchTest)
{
    int K = 10;
    std::vector<Point3f> outputPoints;
    std::vector<float> outputSquareDist;
    EXPECT_NO_THROW(treeTest->KNNSearch(restPoint, K, outputPoints, outputSquareDist));

    // The output is unsorted, so let's sort it before checking
    std::map<float, Point3f> sortResults;
    for (int i = 0; i < (int)outputPoints.size(); i++)
    {
        sortResults[outputSquareDist[i]] = outputPoints[i];
    }

    std::vector<Point3f> goldVals = {
        { -8.118486404418f, -0.528564453125f, 0.f },
        { -8.405818939208f, -2.991247177124f, 0.f },
        { -8.884611129760f, -1.881799697875f, 0.f },
        { -6.551313400268f, -0.708484649658f, 0.f }
    };

    auto it = sortResults.begin();
    for (int i = 0; i < (int)goldVals.size(); i++, it++)
    {
        Point3f p = it->second;
        EXPECT_FLOAT_EQ(goldVals[i].x, p.x);
        EXPECT_FLOAT_EQ(goldVals[i].y, p.y);
    }
}

TEST_F(OctreeTest, restoreTest) {
    //restore the pointCloud data from octree.
    EXPECT_NO_THROW(treeTest->getPointCloudByOctree(restorePointCloudData,restorePointCloudColor));

    //The points in same leaf node will be seen as the same point. So if the resolution is small,
    //it will work as a downSampling function.
    EXPECT_LE(restorePointCloudData.size(),pointCloudSize);

    //The distance between the restore point cloud data and origin data should less than resolution.
    std::vector<Point3f> outputPoints;
    std::vector<float> outputSquareDist;
    EXPECT_NO_THROW(treeTest->getPointCloudByOctree(restorePointCloudData,restorePointCloudColor));
    EXPECT_NO_THROW(treeTest->KNNSearch(restorePointCloudData[0], 1, outputPoints, outputSquareDist));
    EXPECT_LE(abs(outputPoints[0].x - restorePointCloudData[0].x), resolution);
    EXPECT_LE(abs(outputPoints[0].y - restorePointCloudData[0].y), resolution);
    EXPECT_LE(abs(outputPoints[0].z - restorePointCloudData[0].z), resolution);
}

TEST(Octree, KNNSearchReturnsColors)
{
    const std::vector<Point3f> points = {
        {0.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f},
        {0.0f, 2.0f, 0.0f},
        {0.0f, 0.0f, 3.0f}
    };
    const std::vector<Point3f> colors = {
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f},
        {0.5f, 0.25f, 0.75f}
    };

    Ptr<Octree> tree = Octree::createWithResolution(0.1, points, colors);
    std::vector<Point3f> outPoints, outColors;
    std::vector<float> outSqDists;
    tree->KNNSearch(Point3f(0.0f, 0.0f, 0.0f), 4, outPoints, outColors, outSqDists);

    ASSERT_EQ(outPoints.size(), points.size());
    ASSERT_EQ(outColors.size(), colors.size());
    ASSERT_EQ(outSqDists.size(), points.size());
    for (size_t i = 0; i < points.size(); ++i)
    {
        EXPECT_EQ(outPoints[i], points[i]);
        EXPECT_EQ(outColors[i], colors[i]);
    }
}

TEST(Octree, CreateWithDepthAndBoundsEdgeCases)
{
    // Multi-point cloud with createWithDepth
    {
        const std::vector<Point3f> points = {
            {0.0f, 0.0f, 0.0f},
            {1.5f, 0.0f, 0.0f},
            {0.0f, 1.5f, 0.0f},
            {0.0f, 0.0f, 1.5f}
        };
        const std::vector<Point3f> colors = {
            {1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
            {1.0f, 1.0f, 0.0f}
        };
        Ptr<Octree> tree;
        ASSERT_NO_THROW(tree = Octree::createWithDepth(4, points, colors));

        std::vector<Point3f> outPts, outCols;
        std::vector<float> outDists;
        tree->KNNSearch(Point3f(1.5f, 0.0f, 0.0f), 1, outPts, outCols, outDists);
        ASSERT_EQ(outPts.size(), 1u);
        EXPECT_EQ(outPts[0], points[1]);
        EXPECT_EQ(outCols[0], colors[1]);
    }

    // Sub-unit span (< 1.0)
    {
        const std::vector<Point3f> smallPts = {
            {0.0f, 0.0f, 0.0f},
            {0.25f, 0.1f, 0.05f}
        };
        Ptr<Octree> treeDepth, treeRes;
        ASSERT_NO_THROW(treeDepth = Octree::createWithDepth(4, smallPts));
        ASSERT_NO_THROW(treeRes = Octree::createWithResolution(0.05, smallPts));

        for (const Ptr<Octree>& tree : {treeDepth, treeRes})
        {
            std::vector<Point3f> outPts;
            std::vector<float> outDists;
            tree->KNNSearch(smallPts[1], 2, outPts, outDists);
            ASSERT_EQ(outPts.size(), 2u);
            EXPECT_EQ(outPts[0], smallPts[1]);
            EXPECT_EQ(outPts[1], smallPts[0]);
        }
    }

    // Single-point (zero span) cloud
    {
        const std::vector<Point3f> singlePt = {{3.5f, -2.0f, 1.25f}};
        Ptr<Octree> treeDepth, treeRes;
        ASSERT_NO_THROW(treeDepth = Octree::createWithDepth(3, singlePt));
        ASSERT_NO_THROW(treeRes = Octree::createWithResolution(0.5, singlePt));

        for (const Ptr<Octree>& tree : {treeDepth, treeRes})
        {
            std::vector<Point3f> outPts;
            std::vector<float> outDists;
            tree->KNNSearch(singlePt[0], 1, outPts, outDists);
            ASSERT_EQ(outPts.size(), 1u);
            EXPECT_EQ(outPts[0], singlePt[0]);
        }
    }

    // Origin floor-snapping pushing maxBound beyond initial power-of-2 span
    {
        const std::vector<Point3f> shiftedPts = {
            {0.5f, 0.0f, 0.0f},
            {2.5f, 0.0f, 0.0f}
        };
        Ptr<Octree> tree;
        ASSERT_NO_THROW(tree = Octree::createWithResolution(1.0, shiftedPts));
        std::vector<Point3f> outPts;
        std::vector<float> outDists;
        EXPECT_EQ(tree->radiusNNSearch(shiftedPts[1], 0.1f, outPts, outDists), 1);
        ASSERT_EQ(outPts.size(), 1u);
        EXPECT_EQ(outPts[0], shiftedPts[1]);
    }

    // Exact power-of-2 span must not wrap maxBound voxel key back to 0
    {
        const std::vector<Point3f> boundaryPts = {
            {0.0f, 0.0f, 0.0f},
            {2.0f, 0.0f, 0.0f}
        };
        Ptr<Octree> tree;
        ASSERT_NO_THROW(tree = Octree::createWithResolution(1.0, boundaryPts));
        std::vector<Point3f> outPts;
        std::vector<float> outDists;
        EXPECT_EQ(tree->radiusNNSearch(boundaryPts[1], 0.1f, outPts, outDists), 1);
        ASSERT_EQ(outPts.size(), 1u);
        EXPECT_EQ(outPts[0], boundaryPts[1]);
    }

    // Worst-case origin snapping with createWithDepth(1, ...)
    {
        const std::vector<Point3f> depth1Pts = {
            {0.9f, 0.0f, 0.0f},
            {2.8f, 0.0f, 0.0f}
        };
        Ptr<Octree> tree;
        ASSERT_NO_THROW(tree = Octree::createWithDepth(1, depth1Pts));
        std::vector<Point3f> outPts;
        std::vector<float> outDists;
        EXPECT_EQ(tree->radiusNNSearch(depth1Pts[1], 0.1f, outPts, outDists), 1);
        ASSERT_EQ(outPts.size(), 1u);
        EXPECT_EQ(outPts[0], depth1Pts[1]);
    }
}

TEST(Octree, CreateEmptyFactoriesInsertAndSearch)
{
    const Point3f p0(1.2f, 2.3f, 3.4f);
    const Point3f p1(8.5f, 7.5f, 6.5f);
    const Point3f c0(1.0f, 0.0f, 0.0f);
    const Point3f c1(0.0f, 1.0f, 0.0f);

    // createWithDepth(maxDepth, size, origin, withColors)
    {
        Ptr<Octree> tree = Octree::createWithDepth(4, 16.0, Point3f(0.0f, 0.0f, 0.0f), true);
        EXPECT_TRUE(tree->empty());
        EXPECT_TRUE(tree->isPointInBound(p0));
        EXPECT_FALSE(tree->isPointInBound(Point3f(20.0f, 0.0f, 0.0f)));
        EXPECT_FALSE(tree->insertPoint(Point3f(20.0f, 0.0f, 0.0f), c0));
        EXPECT_TRUE(tree->empty());

        EXPECT_TRUE(tree->insertPoint(p0, c0));
        EXPECT_TRUE(tree->insertPoint(p1, c1));
        EXPECT_FALSE(tree->empty());

        std::vector<Point3f> outPts, outCols;
        std::vector<float> outDists;
        tree->KNNSearch(p1, 2, outPts, outCols, outDists);
        ASSERT_EQ(outPts.size(), 2u);
        EXPECT_EQ(outPts[0], p1);
        EXPECT_EQ(outCols[0], c1);
        EXPECT_EQ(outPts[1], p0);
        EXPECT_EQ(outCols[1], c0);

        outPts.clear();
        outCols.clear();
        outDists.clear();
        EXPECT_EQ(tree->radiusNNSearch(p0, 0.5f, outPts, outCols, outDists), 1);
        ASSERT_EQ(outPts.size(), 1u);
        EXPECT_EQ(outPts[0], p0);
        EXPECT_EQ(outCols[0], c0);
    }

    // createWithResolution(resolution, size, origin, withColors)
    {
        Ptr<Octree> tree = Octree::createWithResolution(1.0, 10.0, Point3f(0.0f, 0.0f, 0.0f), true);
        EXPECT_TRUE(tree->empty());
        EXPECT_TRUE(tree->isPointInBound(p0));

        EXPECT_TRUE(tree->insertPoint(p0, c0));
        EXPECT_TRUE(tree->insertPoint(p1, c1));

        std::vector<Point3f> outPts, outCols;
        std::vector<float> outDists;
        tree->KNNSearch(p0, 2, outPts, outCols, outDists);
        ASSERT_EQ(outPts.size(), 2u);
        EXPECT_EQ(outPts[0], p0);
        EXPECT_EQ(outCols[0], c0);
        EXPECT_EQ(outPts[1], p1);
        EXPECT_EQ(outCols[1], c1);

        outPts.clear();
        outCols.clear();
        outDists.clear();
        EXPECT_EQ(tree->radiusNNSearch(p1, 0.5f, outPts, outCols, outDists), 1);
        ASSERT_EQ(outPts.size(), 1u);
        EXPECT_EQ(outPts[0], p1);
        EXPECT_EQ(outCols[0], c1);
    }

    // createWithResolution with non-power-of-two size must enforce the requested bounding box
    {
        const Point3f origin(10.0f, 20.0f, 30.0f);
        Ptr<Octree> tree = Octree::createWithResolution(1.0, 3.0, origin, true);
        const Point3f insidePt(12.5f, 22.5f, 32.5f);
        const Point3f outsidePt(13.5f, 20.0f, 30.0f);

        EXPECT_TRUE(tree->isPointInBound(insidePt));
        EXPECT_FALSE(tree->isPointInBound(outsidePt));
        EXPECT_FALSE(tree->insertPoint(outsidePt, c0));
        EXPECT_TRUE(tree->empty());

        EXPECT_TRUE(tree->insertPoint(insidePt, c1));
        std::vector<Point3f> outPts, outCols;
        std::vector<float> outDists;
        tree->KNNSearch(insidePt, 1, outPts, outCols, outDists);
        ASSERT_EQ(outPts.size(), 1u);
        EXPECT_EQ(outPts[0], insidePt);
        EXPECT_EQ(outCols[0], c1);
    }
}

TEST(Octree, DeletePointPreservesColorsAndHandlesEmptyTree)
{
    const Point3f p0(0.1f, 0.1f, 0.1f);
    const Point3f p1(0.2f, 0.2f, 0.2f);
    const Point3f p2(2.5f, 2.5f, 2.5f);
    const Point3f c0(1.0f, 0.0f, 0.0f);
    const Point3f c1(0.0f, 1.0f, 0.0f);
    const Point3f c2(0.0f, 0.0f, 1.0f);

    const std::vector<Point3f> points = {p0, p1, p2};
    const std::vector<Point3f> colors = {c0, c1, c2};
    Ptr<Octree> tree = Octree::createWithResolution(1.0, points, colors);

    // Deleting p0 from a shared leaf must also remove c0 so p1 keeps c1.
    ASSERT_TRUE(tree->deletePoint(p0));
    {
        std::vector<Point3f> outPts, outCols;
        std::vector<float> outDists;
        EXPECT_EQ(tree->radiusNNSearch(p1, 0.5f, outPts, outCols, outDists), 1);
        ASSERT_EQ(outPts.size(), 1u);
        EXPECT_EQ(outPts[0], p1);
        EXPECT_EQ(outCols[0], c1);

        outPts.clear();
        outCols.clear();
        outDists.clear();
        tree->KNNSearch(p1, 1, outPts, outCols, outDists);
        ASSERT_EQ(outPts.size(), 1u);
        EXPECT_EQ(outPts[0], p1);
        EXPECT_EQ(outCols[0], c1);

        std::vector<Point3f> restoredPts, restoredCols;
        tree->getPointCloudByOctree(restoredPts, restoredCols);
        ASSERT_EQ(restoredPts.size(), 2u);
        ASSERT_EQ(restoredCols.size(), 2u);
        bool foundC1 = false;
        for (size_t i = 0; i < restoredPts.size(); ++i)
        {
            if (cv::norm(restoredPts[i] - Point3f(0.5f, 0.5f, 0.5f)) < 1e-4)
            {
                EXPECT_EQ(restoredCols[i], c1);
                foundC1 = true;
            }
        }
        EXPECT_TRUE(foundC1);
    }

    // Deleting all remaining points must cleanly empty the tree without crashing on rootNode->parent.
    ASSERT_TRUE(tree->deletePoint(p2));
    EXPECT_FALSE(tree->empty());
    ASSERT_TRUE(tree->deletePoint(p1));
    EXPECT_TRUE(tree->empty());
    EXPECT_FALSE(tree->deletePoint(p1));

    {
        std::vector<Point3f> outPts, outCols;
        std::vector<float> outDists;
        EXPECT_NO_THROW(tree->KNNSearch(p1, 1, outPts, outCols, outDists));
        EXPECT_TRUE(outPts.empty());
        EXPECT_TRUE(outCols.empty());
        EXPECT_TRUE(outDists.empty());

        EXPECT_EQ(tree->radiusNNSearch(p1, 1.0f, outPts, outCols, outDists), 0);
        EXPECT_TRUE(outPts.empty());

        std::vector<Point3f> restoredPts, restoredCols;
        EXPECT_NO_THROW(tree->getPointCloudByOctree(restoredPts, restoredCols));
        EXPECT_TRUE(restoredPts.empty());
        EXPECT_TRUE(restoredCols.empty());
    }

    // Re-inserting after emptying and clearing must work safely.
    EXPECT_TRUE(tree->insertPoint(p0, c0));
    EXPECT_FALSE(tree->empty());
    tree->clear();
    EXPECT_TRUE(tree->empty());
    EXPECT_FALSE(tree->isPointInBound(p0));
    EXPECT_FALSE(tree->insertPoint(p0, c0));
    EXPECT_FALSE(tree->deletePoint(p0));
}

} // namespace
} // opencv_test
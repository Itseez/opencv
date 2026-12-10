/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2010-2012, Institute Of Software Chinese Academy Of Science, all rights reserved.
// Copyright (C) 2010-2012, Advanced Micro Devices, Inc., all rights reserved.
// Copyright (C) 2010-2012, Multicoreware, Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// @Authors
//    Niko Li, newlife20080214@gmail.com
//    Jia Haipeng, jiahaipeng95@gmail.com
//    Zero Lin, Zero.Lin@amd.com
//    Zhang Ying, zhangying913@gmail.com
//    Yao Wang, bitwangyaoyao@gmail.com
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
//   * The name of the copyright holders may not be used to endorse or promote products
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

#include "../test_precomp.hpp"
#include "cvconfig.h"
#include "opencv2/ts/ocl_test.hpp"
#ifdef CV_COLLECT_IMPL_DATA
#include "opencv2/core/utils/instrumentation.hpp"
#endif

#ifdef HAVE_OPENCL

namespace opencv_test {
namespace ocl {
PARAM_TEST_CASE(BruteForceMatcher, int, int)
{
    int distType;
    int dim;

    int queryDescCount;
    int countFactor;

    Mat query, train;
    UMat uquery, utrain;

    virtual void SetUp()
    {
        distType = GET_PARAM(0);
        dim = GET_PARAM(1);

        queryDescCount = 300; // must be even number because we split train data in some cases in two
        countFactor = 4; // do not change it

        cv::Mat queryBuf, trainBuf;

        // Generate query descriptors randomly.
        // Descriptor vector elements are integer values.
        queryBuf.create(queryDescCount, dim, CV_32SC1);
        rng.fill(queryBuf, cv::RNG::UNIFORM, cv::Scalar::all(0), cv::Scalar::all(3));
        queryBuf.convertTo(queryBuf, CV_32FC1);

        // Generate train descriptors as follows:
        // copy each query descriptor to train set countFactor times
        // and perturb some one element of the copied descriptors in
        // in ascending order. General boundaries of the perturbation
        // are (0.f, 1.f).
        trainBuf.create(queryDescCount * countFactor, dim, CV_32FC1);
        float step = 1.f / countFactor;
        for (int qIdx = 0; qIdx < queryDescCount; qIdx++)
        {
            cv::Mat queryDescriptor = queryBuf.row(qIdx);
            for (int c = 0; c < countFactor; c++)
            {
                int tIdx = qIdx * countFactor + c;
                cv::Mat trainDescriptor = trainBuf.row(tIdx);
                queryDescriptor.copyTo(trainDescriptor);
                int elem = rng(dim);
                float diff = rng.uniform(step * c, step * (c + 1));
                trainDescriptor.at<float>(0, elem) += diff;
            }
        }

        queryBuf.convertTo(query, CV_32F);
        trainBuf.convertTo(train, CV_32F);
        query.copyTo(uquery);
        train.copyTo(utrain);
    }
};

#ifdef __ANDROID__
OCL_TEST_P(BruteForceMatcher, DISABLED_Match_Single)
#else
OCL_TEST_P(BruteForceMatcher, Match_Single)
#endif
{
    BFMatcher matcher(distType);

    std::vector<cv::DMatch> matches;
    matcher.match(uquery, utrain,  matches);

    ASSERT_EQ(static_cast<size_t>(queryDescCount), matches.size());

    int badCount = 0;
    for (size_t i = 0; i < matches.size(); i++)
    {
        cv::DMatch match = matches[i];
        if ((match.queryIdx != (int)i) || (match.trainIdx != (int)i * countFactor) || (match.imgIdx != 0))
            badCount++;
    }

    ASSERT_EQ(0, badCount);
}

#ifdef __ANDROID__
OCL_TEST_P(BruteForceMatcher, DISABLED_KnnMatch_2_Single)
#else
OCL_TEST_P(BruteForceMatcher, KnnMatch_2_Single)
#endif
{
    const int knn = 2;

    BFMatcher matcher(distType);

    std::vector< std::vector<cv::DMatch> > matches;
    matcher.knnMatch(uquery, utrain, matches, knn);

    ASSERT_EQ(static_cast<size_t>(queryDescCount), matches.size());

    int badCount = 0;
    for (size_t i = 0; i < matches.size(); i++)
    {
        if ((int)matches[i].size() != knn)
            badCount++;
        else
        {
            int localBadCount = 0;
            for (int k = 0; k < knn; k++)
            {
                cv::DMatch match = matches[i][k];
                if ((match.queryIdx != (int)i) || (match.trainIdx != (int)i * countFactor + k) || (match.imgIdx != 0))
                    localBadCount++;
            }
            badCount += localBadCount > 0 ? 1 : 0;
        }
    }

    ASSERT_EQ(0, badCount);
}

#ifdef __ANDROID__
OCL_TEST_P(BruteForceMatcher, DISABLED_RadiusMatch_Single)
#else
OCL_TEST_P(BruteForceMatcher, RadiusMatch_Single)
#endif
{
    float radius = 1.f / countFactor;

    BFMatcher matcher(distType);

    std::vector< std::vector<cv::DMatch> > matches;
    matcher.radiusMatch(uquery, utrain, matches, radius);

    ASSERT_EQ(static_cast<size_t>(queryDescCount), matches.size());

    int badCount = 0;
    for (size_t i = 0; i < matches.size(); i++)
    {
        if ((int)matches[i].size() != 1)
        {
            badCount++;
        }
        else
        {
            cv::DMatch match = matches[i][0];
            if ((match.queryIdx != (int)i) || (match.trainIdx != (int)i * countFactor) || (match.imgIdx != 0))
                badCount++;
        }
    }

    ASSERT_EQ(0, badCount);
}

OCL_TEST(BruteForceMatcher, HammingFloat_SameAsMat)
{
    Mat query = Mat::zeros(1, 4, CV_32F);
    Mat train = Mat::zeros(2, 4, CV_32F);
    UMat uquery, utrain;
    query.copyTo(uquery);
    train.copyTo(utrain);

    const int norms[] = { NORM_HAMMING, NORM_HAMMING2 };
    for (size_t i = 0; i < sizeof(norms) / sizeof(norms[0]); ++i)
    {
        BFMatcher matcher(norms[i]);
        BFMatcher crossCheckMatcher(norms[i], true);
        std::vector<DMatch> matches;
        std::vector<std::vector<DMatch> > knnMatches;

        EXPECT_THROW(matcher.match(query, train, matches), cv::Exception);
        EXPECT_THROW(matcher.match(uquery, utrain, matches), cv::Exception);
        EXPECT_THROW(matcher.knnMatch(query, train, knnMatches, 2), cv::Exception);
        EXPECT_THROW(matcher.knnMatch(uquery, utrain, knnMatches, 2), cv::Exception);
        EXPECT_THROW(matcher.radiusMatch(query, train, knnMatches, 10.f), cv::Exception);
        EXPECT_THROW(matcher.radiusMatch(uquery, utrain, knnMatches, 10.f), cv::Exception);
        EXPECT_THROW(crossCheckMatcher.match(query, train, matches), cv::Exception);
        EXPECT_THROW(crossCheckMatcher.match(uquery, utrain, matches), cv::Exception);
    }
}

OCL_TEST(BruteForceMatcher, VectorizedFloatDistances64)
{
    struct OpenCLState
    {
        bool previous;
        OpenCLState() : previous(cv::ocl::useOpenCL()) { cv::ocl::setUseOpenCL(true); }
        ~OpenCLState() { cv::ocl::setUseOpenCL(previous); }
    } openclState;

#ifdef CV_COLLECT_IMPL_DATA
    struct ImplCollectionState
    {
        bool previous;
        int previousFlags;
        std::vector<int> previousImpl;
        std::vector<cv::String> previousFunName;

        ImplCollectionState() : previous(cv::useCollection()),
            previousFlags(cv::getImpl(previousImpl, previousFunName))
        {
            cv::setUseCollection(true);
        }

        ~ImplCollectionState()
        {
            cv::setImpl(previousFlags);
            for (size_t i = 0; i < previousImpl.size(); ++i)
                cv::addImpl(previousImpl[i], previousFunName[i].c_str());
            cv::setUseCollection(previous);
        }

        void reset() { cv::setImpl(0); }
        void expectOpenCL()
        {
            std::vector<int> impl;
            std::vector<cv::String> funName;
            EXPECT_NE(0, cv::getImpl(impl, funName) & CV_IMPL_OCL);

            bool matcherUsedOpenCL = false;
            for (size_t i = 0; i < impl.size() && i < funName.size(); ++i)
            {
                if ((impl[i] & CV_IMPL_OCL) != 0 && funName[i] == "knnMatchImpl")
                {
                    matcherUsedOpenCL = true;
                    break;
                }
            }
            EXPECT_TRUE(matcherUsedOpenCL);
        }
    } implCollectionState;
#endif

    if (!cv::ocl::useOpenCL())
        throw cvtest::SkipTestException("OpenCL is not available");

    cv::ocl::Device device = cv::ocl::Device::getDefault();
    if (!device.isIntel())
        throw cvtest::SkipTestException("Intel OpenCL device is required for kercn=4");

    Mat query = Mat::zeros(1, 64, CV_32F);
    Mat train = Mat::zeros(2, 64, CV_32F);
    train.at<float>(0, 0) = 3.0f;
    train.at<float>(0, 1) = 4.0f;
    train.row(1).colRange(0, 4).setTo(1.0f);
    UMat uquery, utrain;
    query.copyTo(uquery);
    train.copyTo(utrain);

    ASSERT_EQ(0u, uquery.step % 4);
    ASSERT_EQ(0, uquery.cols % 4);
    ASSERT_EQ(0u, uquery.offset % 4);
    ASSERT_EQ(0u, utrain.step % 4);
    ASSERT_EQ(0, utrain.cols % 4);
    ASSERT_EQ(0u, utrain.offset % 4);

    const int norms[] = { NORM_L1, NORM_L2 };
    const float bestDistances[] = { 4.0f, 2.0f };
    const float secondDistances[] = { 7.0f, 5.0f };
    for (int i = 0; i < 2; ++i)
    {
        BFMatcher matcher(norms[i]);
        std::vector<DMatch> matches;
#ifdef CV_COLLECT_IMPL_DATA
        implCollectionState.reset();
#endif
        matcher.match(uquery, utrain, matches);
#ifdef CV_COLLECT_IMPL_DATA
        implCollectionState.expectOpenCL();
#endif
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(0, matches[0].queryIdx);
        EXPECT_EQ(1, matches[0].trainIdx);
        EXPECT_EQ(0, matches[0].imgIdx);
        EXPECT_FLOAT_EQ(bestDistances[i], matches[0].distance);

        std::vector<std::vector<DMatch> > knnMatches;
#ifdef CV_COLLECT_IMPL_DATA
        implCollectionState.reset();
#endif
        matcher.knnMatch(uquery, utrain, knnMatches, 2);
#ifdef CV_COLLECT_IMPL_DATA
        implCollectionState.expectOpenCL();
#endif
        ASSERT_EQ(1u, knnMatches.size());
        ASSERT_EQ(2u, knnMatches[0].size());
        EXPECT_EQ(0, knnMatches[0][0].queryIdx);
        EXPECT_EQ(1, knnMatches[0][0].trainIdx);
        EXPECT_EQ(0, knnMatches[0][0].imgIdx);
        EXPECT_FLOAT_EQ(bestDistances[i], knnMatches[0][0].distance);
        EXPECT_EQ(0, knnMatches[0][1].queryIdx);
        EXPECT_EQ(0, knnMatches[0][1].trainIdx);
        EXPECT_EQ(0, knnMatches[0][1].imgIdx);
        EXPECT_FLOAT_EQ(secondDistances[i], knnMatches[0][1].distance);

        BFMatcher crossCheckMatcher(norms[i], true);
#ifdef CV_COLLECT_IMPL_DATA
        implCollectionState.reset();
#endif
        crossCheckMatcher.match(uquery, utrain, matches);
#ifdef CV_COLLECT_IMPL_DATA
        implCollectionState.expectOpenCL();
#endif
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(0, matches[0].queryIdx);
        EXPECT_EQ(1, matches[0].trainIdx);
        EXPECT_EQ(0, matches[0].imgIdx);
        EXPECT_FLOAT_EQ(bestDistances[i], matches[0].distance);
    }
}

OCL_INSTANTIATE_TEST_CASE_P(Matcher, BruteForceMatcher, Combine( Values((int)NORM_L1, (int)NORM_L2),
                                                                Values(57, 64, 83, 128, 179, 256, 304) ) );

}//ocl
}//cvtest

#endif //HAVE_OPENCL

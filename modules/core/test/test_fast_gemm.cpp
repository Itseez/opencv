// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.

#include "test_precomp.hpp"
#include "opencv2/core/private/fast_gemm.hpp"

namespace opencv_test { namespace {

static Mat randMat(int rows, int cols, RNG& rng, int pad)
{
    Mat m(rows, cols + pad, CV_32F);
    rng.fill(m, RNG::UNIFORM, -1., 1.);
    return m.colRange(0, cols);
}

static int ld(const Mat& m) { return (int)(m.step / sizeof(float)); }

// ref = alpha*op(A)*op(B) + beta*op(C) in double; scale is the same with absolute values and bounds
// the rounding error of each element. C is read only when beta != 0.
static void refGemm(const Mat& A, const Mat& B, double alpha, const Mat& C, double beta, int flags,
                    Mat& ref, Mat& scale)
{
    Mat a, b, c;
    A.convertTo(a, CV_64F);
    B.convertTo(b, CV_64F);
    if (beta != 0. && !C.empty())
        C.convertTo(c, CV_64F);
    cvtest::gemm(a, b, alpha, c, beta, ref, flags);
    cvtest::gemm(cv::abs(a), cv::abs(b), std::abs(alpha), c.empty() ? c : Mat(cv::abs(c)), std::abs(beta),
                 scale, flags);
}

static void checkGemm(const Mat& D, const Mat& ref, const Mat& scale, int K)
{
    const double eps = (K + 4) * FLT_EPSILON;
    for (int i = 0; i < ref.rows; i++)
        for (int j = 0; j < ref.cols; j++)
        {
            double r = ref.at<double>(i, j);
            ASSERT_LE(std::abs(D.at<float>(i, j) - r), eps * scale.at<double>(i, j) + 1e-6)
                << "at (" << i << ", " << j << ")";
        }
}

enum { NO_C, SEPARATE_C, INPLACE_C };

typedef tuple<Vec3i, int, int> GemmParams;
typedef TestWithParam<GemmParams> Core_HalGemm32f;

TEST_P(Core_HalGemm32f, accuracy)
{
    const Vec3i mnk = get<0>(GetParam());
    const int M = mnk[0], N = mnk[1], K = mnk[2], flags = get<1>(GetParam()), cmode = get<2>(GetParam());
    const bool ta = (flags & GEMM_1_T) != 0, tb = (flags & GEMM_2_T) != 0, tc = (flags & GEMM_3_T) != 0;
    RNG& rng = theRNG();

    Mat A = randMat(ta ? K : M, ta ? M : K, rng, 3), B = randMat(tb ? N : K, tb ? K : N, rng, 1);
    Mat D = randMat(M, N, rng, 2), C;
    if (cmode == SEPARATE_C)
        C = randMat(tc ? N : M, tc ? M : N, rng, 5);
    else if (cmode == INPLACE_C)
        C = D;
    const float alpha = 1.5f, beta = cmode == NO_C ? 0.f : 0.75f;

    Mat ref, scale;
    refGemm(A, B, alpha, C, beta, flags, ref, scale);

    cv::hal::gemm32f(A.ptr<float>(), A.step, B.ptr<float>(), B.step, alpha,
                     C.ptr<float>(), C.empty() ? 0 : C.step, beta,
                     D.ptr<float>(), D.step, A.rows, A.cols, N, flags);
    ASSERT_NO_FATAL_FAILURE(checkGemm(D, ref, scale, K));
}

static const Vec3i gemmShapes[] = {
    Vec3i(3, 3, 3), Vec3i(16, 16, 16), Vec3i(32, 32, 32), Vec3i(5, 64, 300), Vec3i(1, 64, 2500),
    Vec3i(64, 1, 256), Vec3i(130, 70, 90), Vec3i(197, 192, 576)
};

INSTANTIATE_TEST_CASE_P(/**/, Core_HalGemm32f, testing::Combine(
    testing::ValuesIn(gemmShapes),
    testing::Values(0, (int)GEMM_1_T, (int)GEMM_2_T, (int)(GEMM_1_T | GEMM_2_T)),
    testing::Values((int)NO_C, (int)SEPARATE_C, (int)INPLACE_C)));

INSTANTIATE_TEST_CASE_P(TransposedC, Core_HalGemm32f, testing::Combine(
    testing::ValuesIn(gemmShapes),
    testing::Values((int)GEMM_3_T, (int)(GEMM_1_T | GEMM_3_T), (int)(GEMM_2_T | GEMM_3_T),
                    (int)(GEMM_1_T | GEMM_2_T | GEMM_3_T)),
    testing::Values((int)SEPARATE_C)));

// (M, N, K), whether fastGemm32f takes the call
typedef TestWithParam<tuple<Vec3i, bool> > Core_FastGemm32f_SizeThreshold;

TEST_P(Core_FastGemm32f_SizeThreshold, taken)
{
    const Vec3i mnk = get<0>(GetParam());
    const int M = mnk[0], N = mnk[1], K = mnk[2];
    RNG& rng = theRNG();
    Mat A = randMat(M, K, rng, 0), B = randMat(K, N, rng, 0), D(M, N, CV_32F);
    bool taken = cv::hal::fastGemm32f(A.ptr<float>(), A.step, B.ptr<float>(), B.step, 1.f, NULL, 0, 0.f,
                                      D.ptr<float>(), D.step, M, K, N, 0);
    EXPECT_EQ(get<1>(GetParam()), taken);
}

INSTANTIATE_TEST_CASE_P(/**/, Core_FastGemm32f_SizeThreshold, testing::Values(
    make_tuple(Vec3i(4, 4, 4), false), make_tuple(Vec3i(64, 64, 64), true),
    make_tuple(Vec3i(1, 64, 2500), false), make_tuple(Vec3i(1, 1024, 1024), true),
    make_tuple(Vec3i(256, 256, 4), false), make_tuple(Vec3i(256, 1, 256), true)));

TEST(Core_FastGemm32f, overlapping_output)
{
    RNG& rng = theRNG();
    Mat A = randMat(64, 64, rng, 0), B = randMat(64, 64, rng, 0);
    EXPECT_FALSE(cv::hal::fastGemm32f(A.ptr<float>(), A.step, B.ptr<float>(), B.step, 1.f, NULL, 0, 0.f,
                                      A.ptr<float>(), A.step, 64, 64, 64, 0));
}

static cv::FastGemmOpt fastGemmOpt(bool multi_thread)
{
    cv::FastGemmOpt opt;
    opt.init();
    opt.multi_thread = multi_thread;
    return opt;
}

// multi_thread, transposed A, transposed B
typedef TestWithParam<tuple<bool, bool, bool> > Core_FastGemmTrans;

TEST_P(Core_FastGemmTrans, strides)
{
    cv::FastGemmOpt opt = fastGemmOpt(get<0>(GetParam()));
    const bool ta = get<1>(GetParam()), tb = get<2>(GetParam());
    const int flags = (ta ? GEMM_1_T : 0) | (tb ? GEMM_2_T : 0);
    RNG& rng = theRNG();
    const int M = 45, N = 70, K = 93;
    Mat A = randMat(ta ? K : M, ta ? M : K, rng, 2), B = randMat(tb ? N : K, tb ? K : N, rng, 3);
    Mat C = randMat(M, N, rng, 1), ref, scale;
    refGemm(A, B, 0.5, C, 2., flags, ref, scale);
    cv::hal::fastGemm(ta, tb, A.rows, A.cols, B.rows, B.cols, 0.5f, A.ptr<float>(), ld(A), 1,
                      B.ptr<float>(), ld(B), 1, 2.f, C.ptr<float>(), ld(C), opt);
    ASSERT_NO_FATAL_FAILURE(checkGemm(C, ref, scale, K)) << "transpose flags";

    C = randMat(M, N, rng, 1);
    refGemm(A, B, 0.5, Mat(), 0., flags, ref, scale);
    cv::hal::fastGemm(false, false, M, K, K, N, 0.5f, A.ptr<float>(), ta ? 1 : ld(A), ta ? ld(A) : 1,
                      B.ptr<float>(), tb ? 1 : ld(B), tb ? ld(B) : 1, 0.f, C.ptr<float>(), ld(C), opt);
    ASSERT_NO_FATAL_FAILURE(checkGemm(C, ref, scale, K)) << "explicit strides";
}

TEST_P(Core_FastGemmTrans, packedB)
{
    cv::FastGemmOpt opt = fastGemmOpt(get<0>(GetParam()));
    const bool ta = get<1>(GetParam()), tb = get<2>(GetParam());
    const int flags = (ta ? GEMM_1_T : 0) | (tb ? GEMM_2_T : 0);
    RNG& rng = theRNG();
    const int M = 50, N = 330, K = 140;
    Mat A = randMat(ta ? K : M, ta ? M : K, rng, 0), B = randMat(tb ? N : K, tb ? K : N, rng, 4);
    std::vector<float> packed(cv::hal::fastGemmPackBSize(N, K, opt));
    cv::hal::fastGemmPackB(tb, B.cols, B.rows, B.ptr<float>(), ld(B), packed.data(), opt);

    Mat C = randMat(M, N, rng, 0), ref, scale;
    refGemm(A, B, 1., C, 1., flags, ref, scale);
    cv::hal::fastGemm(ta, M, N, K, 1.f, A.ptr<float>(), ld(A), packed.data(), 1.f, C.ptr<float>(), ld(C), opt);
    ASSERT_NO_FATAL_FAILURE(checkGemm(C, ref, scale, K));
}

INSTANTIATE_TEST_CASE_P(/**/, Core_FastGemmTrans, testing::Combine(testing::Bool(), testing::Bool(), testing::Bool()));

// multi_thread, M
typedef TestWithParam<tuple<bool, int> > Core_FastGemmBatch;

TEST_P(Core_FastGemmBatch, transposedB)
{
    cv::FastGemmOpt opt = fastGemmOpt(get<0>(GetParam()));
    const int M = get<1>(GetParam()), N = 96, K = 64, batch = 3;
    RNG& rng = theRNG();
    Mat A = randMat(batch * M, K, rng, 0), B = randMat(batch * N, K, rng, 0), C(batch * M, N, CV_32F);
    std::vector<size_t> a_ofs(batch), b_ofs(batch), c_ofs(batch);
    for (int i = 0; i < batch; i++)
    {
        a_ofs[i] = (size_t)i * M * K;
        b_ofs[i] = (size_t)i * N * K;
        c_ofs[i] = (size_t)i * M * N;
    }
    cv::hal::fastGemmBatch(batch, a_ofs.data(), b_ofs.data(), c_ofs.data(), M, N, K, 1.f,
                           A.ptr<float>(), K, 1, B.ptr<float>(), 1, K, 0.f, C.ptr<float>(), N, opt);
    for (int i = 0; i < batch; i++)
    {
        Mat ref, scale;
        refGemm(A.rowRange(i * M, (i + 1) * M), B.rowRange(i * N, (i + 1) * N), 1., Mat(), 0., GEMM_2_T, ref, scale);
        ASSERT_NO_FATAL_FAILURE(checkGemm(C.rowRange(i * M, (i + 1) * M), ref, scale, K)) << "batch " << i;
    }
}

TEST_P(Core_FastGemmBatch, packedB)
{
    cv::FastGemmOpt opt = fastGemmOpt(get<0>(GetParam()));
    const int M = get<1>(GetParam()), N = 100, K = 64, batch = 3;
    RNG& rng = theRNG();
    Mat A = randMat(batch * M, K, rng, 0), B = randMat(batch * K, N, rng, 0), C(batch * M, N, CV_32F);
    const size_t packed_size = cv::hal::fastGemmPackBSize(N, K, opt);
    std::vector<float> packed(packed_size * batch);
    std::vector<size_t> a_ofs(batch), p_ofs(batch), c_ofs(batch);
    for (int i = 0; i < batch; i++)
    {
        cv::hal::fastGemmPackB(false, N, K, B.ptr<float>(i * K), N, packed.data() + i * packed_size, opt);
        a_ofs[i] = (size_t)i * M * K;
        p_ofs[i] = i * packed_size;
        c_ofs[i] = (size_t)i * M * N;
    }
    cv::hal::fastGemmBatch(batch, a_ofs.data(), p_ofs.data(), c_ofs.data(), M, N, K, 1.f,
                           A.ptr<float>(), K, 1, packed.data(), 0.f, C.ptr<float>(), N, opt);
    for (int i = 0; i < batch; i++)
    {
        Mat ref, scale;
        refGemm(A.rowRange(i * M, (i + 1) * M), B.rowRange(i * K, (i + 1) * K), 1., Mat(), 0., 0, ref, scale);
        ASSERT_NO_FATAL_FAILURE(checkGemm(C.rowRange(i * M, (i + 1) * M), ref, scale, K)) << "batch " << i;
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_FastGemmBatch, testing::Combine(testing::Bool(), testing::Values(2, 33, 40)));

// multi_thread
typedef TestWithParam<bool> Core_FastGemm;

TEST_P(Core_FastGemm, thin)
{
    RNG& rng = theRNG();
    const int M = 3, N = 75, K = 200;
    ASSERT_TRUE(cv::hal::fastGemmThinEligible(M, N, K));
    Mat A = randMat(M, K, rng, 0), B = randMat(K, N, rng, 0), C = randMat(M, N, rng, 0), ref, scale;
    std::vector<float> packed(cv::hal::fastGemmThinPackBSize(N, K));
    cv::hal::fastGemmThinPackB(N, K, B.ptr<float>(), ld(B), 1, packed.data());
    refGemm(A, B, 2., C, 0.5, 0, ref, scale);
    cv::hal::fastGemmThin(M, N, K, 2.f, A.ptr<float>(), ld(A), 1, packed.data(), 0.5f, C.ptr<float>(), ld(C),
                          GetParam());
    ASSERT_NO_FATAL_FAILURE(checkGemm(C, ref, scale, K));
}

INSTANTIATE_TEST_CASE_P(/**/, Core_FastGemm, testing::Bool());

struct ScopedNumThreads
{
    explicit ScopedNumThreads(int n) : saved(getNumThreads()) { setNumThreads(n); }
    ~ScopedNumThreads() { setNumThreads(saved); }
    const int saved;
};

template<typename F> static Mat runWithThreads(int threads, F f)
{
    ScopedNumThreads numThreads(threads);
    return f();
}

// NaN when beta == 0, so a kernel that reads C anyway fails the comparison.
static Mat initialC(int rows, int cols, float beta, RNG& rng)
{
    Mat C(rows, cols, CV_32F);
    if (beta == 0.f)
        C.setTo(Scalar::all(std::numeric_limits<float>::quiet_NaN()));
    else
        rng.fill(C, RNG::UNIFORM, -1.f, 1.f);
    return C;
}

static const float gemmAlpha[] = { 1.f, 0.5f, -1.5f }, gemmBeta[] = { 0.f, 1.f, 0.25f };

// The blocked kernels, single and batched, with every transpose, alpha/beta pair, and row,
// column and K tails. M > 12 keeps the products off the thin path.
typedef TestWithParam<tuple<Vec3i, int, int> > Core_FastGemmKernels;

TEST_P(Core_FastGemmKernels, accuracy)
{
    const Vec3i shapeMNK = get<0>(GetParam());
    const int M = shapeMNK[0], N = shapeMNK[1], K = shapeMNK[2], batch = 3;
    const bool ta = (get<1>(GetParam()) & 1) != 0, tb = (get<1>(GetParam()) & 2) != 0;
    const int flags = (ta ? GEMM_1_T : 0) | (tb ? GEMM_2_T : 0);
    const float alpha = gemmAlpha[get<2>(GetParam())], beta = gemmBeta[get<2>(GetParam())];
    const int a0 = ta ? 1 : K, a1 = ta ? M : 1, b0 = tb ? 1 : N, b1 = tb ? K : 1;
    const int ar = ta ? K : M, ac = ta ? M : K, br = tb ? N : K, bc = tb ? K : N;

    RNG& rng = theRNG();
    Mat A = randMat(batch * ar, ac, rng, 0), B = randMat(batch * br, bc, rng, 0);
    Mat C0 = initialC(batch * M, N, beta, rng);
    cv::FastGemmOpt opt;
    opt.init();

    std::vector<size_t> aofs(batch), bofs(batch), cofs(batch);
    for (int i = 0; i < batch; i++)
    {
        aofs[i] = (size_t)i * ar * ac;
        bofs[i] = (size_t)i * br * bc;
        cofs[i] = (size_t)i * M * N;
    }

    auto plain = [&]() {
        Mat C = C0.rowRange(0, M).clone();
        cv::hal::fastGemm(ta, tb, ar, ac, br, bc, alpha, A.ptr<float>(), ac, 1, B.ptr<float>(), bc, 1,
                          beta, C.ptr<float>(), N, opt);
        return C;
    };
    auto batched = [&]() {
        Mat C = C0.clone();
        cv::hal::fastGemmBatch(batch, aofs.data(), bofs.data(), cofs.data(), M, N, K, alpha, A.ptr<float>(), a0, a1,
                               B.ptr<float>(), b0, b1, beta, C.ptr<float>(), N, opt);
        return C;
    };

    Mat ref, scale;
    Mat C1 = runWithThreads(1, plain), C8 = runWithThreads(8, plain);
    EXPECT_EQ(0., cvtest::norm(C1, C8, NORM_INF)) << "plain: 1 and 8 threads differ";
    refGemm(A.rowRange(0, ar), B.rowRange(0, br), alpha, C0.rowRange(0, M), beta, flags, ref, scale);
    ASSERT_NO_FATAL_FAILURE(checkGemm(C8, ref, scale, K)) << "plain";

    C1 = runWithThreads(1, batched);
    C8 = runWithThreads(8, batched);
    EXPECT_EQ(0., cvtest::norm(C1, C8, NORM_INF)) << "batched: 1 and 8 threads differ";
    for (int i = 0; i < batch; i++)
    {
        refGemm(A.rowRange(i * ar, (i + 1) * ar), B.rowRange(i * br, (i + 1) * br), alpha,
                C0.rowRange(i * M, (i + 1) * M), beta, flags, ref, scale);
        ASSERT_NO_FATAL_FAILURE(checkGemm(C8.rowRange(i * M, (i + 1) * M), ref, scale, K)) << "batched, batch " << i;
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_FastGemmKernels, testing::Combine(
    testing::Values(Vec3i(13, 1000, 300), Vec3i(50, 520, 257), Vec3i(197, 190, 64), Vec3i(64, 37, 129)),
    testing::Values(0, 1, 2, 3),  // bit 0: A transposed, bit 1: B transposed
    testing::Values(0, 1, 2)      // alpha/beta pair
));

// 1-4 rows times a transposed B, computed directly from B: column tails (N % 4) and K tails
// (K % vector width), with every alpha/beta pair.
typedef TestWithParam<tuple<int, int, int> > Core_FastGemmFewRows;

TEST_P(Core_FastGemmFewRows, transposedB)
{
    const int M = get<0>(GetParam()), N = get<1>(GetParam()), K = get<2>(GetParam()), batch = 2;
    RNG& rng = theRNG();
    Mat A = randMat(batch * M, K, rng, 0), B = randMat(batch * N, K, rng, 0);
    cv::FastGemmOpt opt;
    opt.init();
    std::vector<size_t> aofs = {0, (size_t)M * K}, bofs = {0, (size_t)N * K}, cofs = {0, (size_t)M * N};

    for (int ab = 0; ab < 3; ab++)
    {
        const float alpha = gemmAlpha[ab], beta = gemmBeta[ab];
        const std::string what = cv::format("alpha=%g beta=%g", alpha, beta);
        Mat C0 = initialC(batch * M, N, beta, rng);
        auto run = [&]() {
            Mat C = C0.clone();
            cv::hal::fastGemmBatch(batch, aofs.data(), bofs.data(), cofs.data(), M, N, K, alpha, A.ptr<float>(), K, 1,
                                   B.ptr<float>(), 1, K, beta, C.ptr<float>(), N, opt);
            return C;
        };
        Mat C1 = runWithThreads(1, run), C8 = runWithThreads(8, run);
        EXPECT_EQ(0., cvtest::norm(C1, C8, NORM_INF)) << what << ": 1 and 8 threads differ";
        for (int i = 0; i < batch; i++)
        {
            Mat ref, scale;
            refGemm(A.rowRange(i * M, (i + 1) * M), B.rowRange(i * N, (i + 1) * N), alpha,
                    C0.rowRange(i * M, (i + 1) * M), beta, GEMM_2_T, ref, scale);
            ASSERT_NO_FATAL_FAILURE(checkGemm(C8.rowRange(i * M, (i + 1) * M), ref, scale, K)) << what << ", batch " << i;
        }
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_FastGemmFewRows, testing::Combine(
    testing::Values(1, 2, 3, 4),
    testing::Values(1, 5, 67, 700),
    testing::Values(1, 7, 9, 300)
));

}} // namespace

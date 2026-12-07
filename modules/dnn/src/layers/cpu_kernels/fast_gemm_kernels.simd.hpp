// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// This file is modified from the ficus (https://github.com/vpisarev/ficus/blob/master/runtime/ficus/impl/gemm.impl.h).
// Here is the original license:
/*
    This file is a part of ficus language project.
    See ficus/LICENSE for the licensing terms
*/

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/core/utility.hpp> // parallel_for_
#include "fast_gemm.hpp" // FAST_GEMM_THIN_NEON_W

#define FAST_GEMM_STORAGE (1<<20) // 2^20
#define FAST_GEMM_MAX_STACKBUF (1 << 13)
#define FAST_GEMM_MIN_TILE_MACS (1 << 17)

#if CV_RVV
#define FAST_GEMM_F32_MC 64
#define FAST_GEMM_F32_NC 128
#elif CV_AVX
#define FAST_GEMM_F32_MC 60
#define FAST_GEMM_F32_NC 320
#elif CV_LASX || CV_SVE
#define FAST_GEMM_F32_MC 48
#define FAST_GEMM_F32_NC 128
#else // CV_NEON_AARCH64, SIMD128
#define FAST_GEMM_F32_MC 144
#define FAST_GEMM_F32_NC 72
#endif

#if CV_RVV
#define FAST_GEMM_F32_MR 8
#define FAST_GEMM_F32_NR 16
#elif CV_AVX2
#define FAST_GEMM_F32_MR 6
#define FAST_GEMM_F32_NR 16
#elif CV_AVX
#define FAST_GEMM_F32_MR 12
#define FAST_GEMM_F32_NR 8
#elif CV_SVE
#define FAST_GEMM_F32_MR 8
// FAST_GEMM_F32_NR is dynamic for SVE no need for its definition
#elif CV_LASX
#define FAST_GEMM_F32_MR 12
#define FAST_GEMM_F32_NR 16

#else // CV_NEON_AARCH64, CV_SIMD128
#define FAST_GEMM_F32_MR 8
#define FAST_GEMM_F32_NR 12
#endif

#if CV_AVX2
#define FAST_GEMM_F32_ROWS_A 1
#else
#define FAST_GEMM_F32_ROWS_A 0
#endif

#if CV_AVX2
#define FAST_GEMM_F32_MIN_SPLIT_NC 32
#else
#define FAST_GEMM_F32_MIN_SPLIT_NC (FAST_GEMM_F32_NR * 4)
#endif

#if CV_RVV
#define FAST_GEMM_F32_PACKED_STRIDE_K 128
#elif CV_AVX
#define FAST_GEMM_F32_PACKED_STRIDE_K 128
#elif CV_SVE
#define FAST_GEMM_F32_PACKED_STRIDE_K 32
#else // CV_LASX, CV_NEON_AARCH64, CV_SIMD128
#define FAST_GEMM_F32_PACKED_STRIDE_K 64
#endif

#define FAST_GEMM_IMPLEMENT_PACK(N, suffix, styp, dtyp) \
static void fast_gemm_pack##N##suffix( int m, int k, const void* A_, \
                                      int lda0, int lda1, void* packA_ ) \
{ \
    const styp* A = (const styp*)A_; \
    dtyp* packA = (dtyp*)packA_; \
    for( int i = 0; i < m; i += N ) { \
        if (i + N-1 < m) { \
            const styp* a_ptr = A + lda0*i; \
            if (lda0 == 1) { \
                for( int j = 0; j < k*lda1; packA += N, j += lda1 ) \
                    FAST_GEMM_PACK##suffix##_##N(a_ptr + j, packA); \
            } else { \
                for( int j = 0; j < k*lda1; packA += N, j += lda1 ) \
                { \
                    FAST_GEMM_LOAD_TO_BUF_##N(styp); \
                    FAST_GEMM_PACK##suffix##_##N(buf, packA); \
                } \
            } \
        } else { \
            const styp* a_ptr[N]; \
            for (int k = 0; k < N; k++) a_ptr[k] = A + lda0*(i+k < m ? i+k : i); \
            for( int j = 0; j < k*lda1; packA += N, j += lda1 ) \
            { \
                FAST_GEMM_LOAD_TO_BUF_BORDERS_##N(styp); \
                FAST_GEMM_PACK##suffix##_##N(buf, packA); \
            } \
        } \
    } \
}

#define FAST_GEMM_LOAD_TO_BUF_6(styp) \
    styp buf[] = { \
        a_ptr[j], a_ptr[j+lda0], a_ptr[j+lda0*2], \
        a_ptr[j+lda0*3], a_ptr[j+lda0*4], a_ptr[j+lda0*5] }

#define FAST_GEMM_LOAD_TO_BUF_BORDERS_6(styp) \
    styp buf[] = { \
        a_ptr[0][j], a_ptr[1][j], a_ptr[2][j], \
        a_ptr[3][j], a_ptr[4][j], a_ptr[5][j] }

#define FAST_GEMM_LOAD_TO_BUF_8(styp) \
    styp buf[] = { \
        a_ptr[j], a_ptr[j+lda0], a_ptr[j+lda0*2], a_ptr[j+lda0*3], \
        a_ptr[j+lda0*4], a_ptr[j+lda0*5], a_ptr[j+lda0*6], a_ptr[j+lda0*7] }

#define FAST_GEMM_LOAD_TO_BUF_BORDERS_8(styp) \
    styp buf[] = { \
        a_ptr[0][j], a_ptr[1][j], a_ptr[2][j], a_ptr[3][j], \
        a_ptr[4][j], a_ptr[5][j], a_ptr[6][j], a_ptr[7][j] }

#define FAST_GEMM_LOAD_TO_BUF_12(styp) \
    styp buf[] = { \
        a_ptr[j], a_ptr[j+lda0], a_ptr[j+lda0*2], a_ptr[j+lda0*3], \
        a_ptr[j+lda0*4], a_ptr[j+lda0*5], a_ptr[j+lda0*6], a_ptr[j+lda0*7], \
        a_ptr[j+lda0*8], a_ptr[j+lda0*9], a_ptr[j+lda0*10], a_ptr[j+lda0*11] }

#define FAST_GEMM_LOAD_TO_BUF_BORDERS_12(styp) \
    styp buf[] = { \
        a_ptr[0][j], a_ptr[1][j], a_ptr[2][j], a_ptr[3][j], \
        a_ptr[4][j], a_ptr[5][j], a_ptr[6][j], a_ptr[7][j], \
        a_ptr[8][j], a_ptr[9][j], a_ptr[10][j], a_ptr[11][j] }

#define FAST_GEMM_LOAD_TO_BUF_16(styp) \
    styp buf[] = { \
        a_ptr[j], a_ptr[j+lda0], a_ptr[j+lda0*2], a_ptr[j+lda0*3], \
        a_ptr[j+lda0*4], a_ptr[j+lda0*5], a_ptr[j+lda0*6], a_ptr[j+lda0*7], \
        a_ptr[j+lda0*8], a_ptr[j+lda0*9], a_ptr[j+lda0*10], a_ptr[j+lda0*11], \
        a_ptr[j+lda0*12], a_ptr[j+lda0*13], a_ptr[j+lda0*14], a_ptr[j+lda0*15] }

#define FAST_GEMM_LOAD_TO_BUF_BORDERS_16(styp) \
    styp buf[] = { \
        a_ptr[0][j], a_ptr[1][j], a_ptr[2][j], a_ptr[3][j], \
        a_ptr[4][j], a_ptr[5][j], a_ptr[6][j], a_ptr[7][j], \
        a_ptr[8][j], a_ptr[9][j], a_ptr[10][j], a_ptr[11][j], \
        a_ptr[12][j], a_ptr[13][j], a_ptr[14][j], a_ptr[15][j] }

#define FAST_GEMM_PACK_COPY(src, dst, N) \
    memcpy((dst), (src), N*sizeof(src[0]))
#define FAST_GEMM_PACK_f32_6(src, dst) FAST_GEMM_PACK_COPY((src), (dst), 6)
#define FAST_GEMM_PACK_f32_8(src, dst) FAST_GEMM_PACK_COPY((src), (dst), 8)
#define FAST_GEMM_PACK_f32_12(src, dst) FAST_GEMM_PACK_COPY((src), (dst), 12)
#define FAST_GEMM_PACK_f32_16(src, dst) FAST_GEMM_PACK_COPY((src), (dst), 16)

namespace cv { namespace dnn {

CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

size_t fastGemmPackBSize(int N, int K);

int fastGemmMC();
int fastGemmNC();
int fastGemmKC();
int fastGemmNR();

void fastGemmPackBKernel(const char *B, char *packed_B, size_t N, size_t K, size_t ldb0, size_t ldb1, size_t esz);

void fastGemmKernel(size_t M, size_t N, size_t K,
                    float alpha, const char *A, size_t lda0, size_t lda1,
                    const char *B, size_t ldb0, size_t ldb1,
                    float beta, char *C, size_t ldc, size_t esz, bool multi_thread);
void fastGemmKernel(size_t M, size_t N, size_t K,
                    float alpha, const char *A, size_t lda0, size_t lda1,
                    const char *packed_B, float beta, char *C, size_t ldc, size_t esz, bool multi_thread);

void fastGemmBatchKernel(size_t batch, const size_t *A_offsets, const size_t *B_offsets, const size_t *C_offsets,
                         size_t M, size_t N, size_t K, float alpha, const char *A, size_t lda0, size_t lda1,
                         const char *B, size_t ldb0, size_t ldb1, float beta, char *C, size_t ldc, size_t esz);
void fastGemmBatchKernel(size_t batch, const size_t *A_offsets, const size_t *B_offsets, const size_t *C_offsets,
                         size_t M, size_t N, size_t K, float alpha, const char *A, size_t lda0, size_t lda1,
                         const char *packed_B, float beta, char *C, size_t ldc, size_t esz);

void pagedAttnQKGemmKernel(
    const char *Q, const std::vector<const char *> &K, char *A,
    size_t B, size_t T_q, size_t Nq, size_t N_k, size_t T_s, size_t D, size_t T_k,
    float sm_scale, size_t esz, bool isQ3d
);

void pagedAttnAVGemmKernel(
    const char* A, const std::vector<const char *> &V, char*Out,
    size_t B, size_t T_a, size_t Nq, size_t N_k, size_t T_s, size_t D, size_t T_v,
    size_t esz, bool canonical_layout, size_t packed_stride
);

#if CV_NEON && CV_NEON_AARCH64
// C = alpha * A * B + beta * C for up to 12 rows. B is packed by fastGemmThinPackB, or row-major
// with row stride ldb and read in place.
void fastGemmThinKernel(int M, int N, int K, float alpha, const float* A, int lda0, int lda1,
                        const float* B, int ldb, bool packed, float beta, float* C, int ldc, bool multi_thread);
#endif

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

/*
    Compute kernels that optimized for different platforms
*/
#if CV_RVV // RVV (32 x VLEN-bit registers, LMUL=m2 for NR=16)

FAST_GEMM_IMPLEMENT_PACK(8, _f32, float, float) // a packer
FAST_GEMM_IMPLEMENT_PACK(16, _f32, float, float) // b packer

static inline void fast_gemm8x16_f32(int k, const char *a_, const char *b_,
                                     char *c_, int ldc, float alpha) {
    const float* a = (const float*)a_;
    const float* b = (const float*)b_;
    float* c = (float*)c_;

    if (__riscv_vsetvlmax_e32m1() >= 8) {
        const size_t vl = __riscv_vsetvl_e32m2(FAST_GEMM_F32_NR);
        vfloat32m2_t s0 = __riscv_vfmv_v_f_f32m2(0.f, vl);
        vfloat32m2_t s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;

        for (int p = 0; p < k; p++, a += FAST_GEMM_F32_MR, b += FAST_GEMM_F32_NR) {
            vfloat32m2_t bp = __riscv_vle32_v_f32m2(b, vl);
            s0 = __riscv_vfmacc_vf_f32m2(s0, a[0], bp, vl);
            s1 = __riscv_vfmacc_vf_f32m2(s1, a[1], bp, vl);
            s2 = __riscv_vfmacc_vf_f32m2(s2, a[2], bp, vl);
            s3 = __riscv_vfmacc_vf_f32m2(s3, a[3], bp, vl);
            s4 = __riscv_vfmacc_vf_f32m2(s4, a[4], bp, vl);
            s5 = __riscv_vfmacc_vf_f32m2(s5, a[5], bp, vl);
            s6 = __riscv_vfmacc_vf_f32m2(s6, a[6], bp, vl);
            s7 = __riscv_vfmacc_vf_f32m2(s7, a[7], bp, vl);
        }

#define FAST_GEMM_RVV_STORE(row) \
        __riscv_vse32_v_f32m2(c + (row) * ldc, \
            __riscv_vfmacc_vf_f32m2(__riscv_vle32_v_f32m2(c + (row) * ldc, vl), alpha, s##row, vl), vl)
        FAST_GEMM_RVV_STORE(0);
        FAST_GEMM_RVV_STORE(1);
        FAST_GEMM_RVV_STORE(2);
        FAST_GEMM_RVV_STORE(3);
        FAST_GEMM_RVV_STORE(4);
        FAST_GEMM_RVV_STORE(5);
        FAST_GEMM_RVV_STORE(6);
        FAST_GEMM_RVV_STORE(7);
#undef FAST_GEMM_RVV_STORE
        return;
    }

    // fallback for VLEN < 256: strip-mine NR columns with m1
    for (int j = 0; j < FAST_GEMM_F32_NR; ) {
        const size_t vl = __riscv_vsetvl_e32m1(FAST_GEMM_F32_NR - j);
        vfloat32m1_t s0 = __riscv_vfmv_v_f_f32m1(0.f, vl);
        vfloat32m1_t s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
        for (int p = 0; p < k; p++) {
            vfloat32m1_t bp = __riscv_vle32_v_f32m1(b + p * FAST_GEMM_F32_NR + j, vl);
            const float* ap = a + p * FAST_GEMM_F32_MR;
            s0 = __riscv_vfmacc_vf_f32m1(s0, ap[0], bp, vl);
            s1 = __riscv_vfmacc_vf_f32m1(s1, ap[1], bp, vl);
            s2 = __riscv_vfmacc_vf_f32m1(s2, ap[2], bp, vl);
            s3 = __riscv_vfmacc_vf_f32m1(s3, ap[3], bp, vl);
            s4 = __riscv_vfmacc_vf_f32m1(s4, ap[4], bp, vl);
            s5 = __riscv_vfmacc_vf_f32m1(s5, ap[5], bp, vl);
            s6 = __riscv_vfmacc_vf_f32m1(s6, ap[6], bp, vl);
            s7 = __riscv_vfmacc_vf_f32m1(s7, ap[7], bp, vl);
        }
#define FAST_GEMM_RVV_STORE_TAIL(row) \
        __riscv_vse32_v_f32m1(c + (row) * ldc + j, \
            __riscv_vfmacc_vf_f32m1(__riscv_vle32_v_f32m1(c + (row) * ldc + j, vl), alpha, s##row, vl), vl)
        FAST_GEMM_RVV_STORE_TAIL(0);
        FAST_GEMM_RVV_STORE_TAIL(1);
        FAST_GEMM_RVV_STORE_TAIL(2);
        FAST_GEMM_RVV_STORE_TAIL(3);
        FAST_GEMM_RVV_STORE_TAIL(4);
        FAST_GEMM_RVV_STORE_TAIL(5);
        FAST_GEMM_RVV_STORE_TAIL(6);
        FAST_GEMM_RVV_STORE_TAIL(7);
#undef FAST_GEMM_RVV_STORE_TAIL
        j += (int)vl;
    }
}

#elif CV_SVE // SVE (32 x VL(Dynamic)-bit registers)
template<typename styp, typename dtyp>
static inline void fast_gemm_packB_runtime(int m, int k, const void* B_,int ldb0, int ldb1, void* packB_) // b packer
{
    int N = svcntw()*2; // twice the size of vector bit length is packed
    const styp* B = (const styp*)B_;
    dtyp* packB = (dtyp*)packB_;
    for( int i = 0; i < m; i += N ) {
        if (i + N-1 < m) {
            const styp* b_ptr = B + ldb0*i;
            for( int j = 0; j < k*ldb1; packB += N, j += ldb1 )
            {
                if constexpr (std::is_same<styp,float>::value) {
                    int k_ = 0;
                    svbool_t enable_all_predicate = svptrue_b32();

                    svint32_t idx = svindex_s32(k_+j, ldb0);
                    svfloat32_t v = svld1_gather_s32index_f32(enable_all_predicate, b_ptr, idx);
                    svst1(enable_all_predicate, packB + k_, v);

                    k_ += svcntw();

                    idx = svindex_s32(k_*ldb0+j, ldb0);
                    v = svld1_gather_s32index_f32(enable_all_predicate, b_ptr, idx);
                    svst1(enable_all_predicate, packB + k_, v);
                }
                else
                {
                    static_assert(std::is_same<styp, float>::value,
                                "SVE fastgemm only supports only styp = float");
                }
            }
        } else {
            const styp** b_ptr = (const styp **) alloca(N * sizeof(styp*));
            for (int k_ = 0; k_ < N; k_++)
                b_ptr[k_] = B + ldb0*(i+k_ < m ? i+k_ : i);
            for( int j = 0; j < k*ldb1; packB += N, j += ldb1 )
                {
                    for(int l = 0; l < N; ++l){
                        packB[l] = b_ptr[l][j];
                    }
                }
        }
    }
}

FAST_GEMM_IMPLEMENT_PACK(8, _f32, float, float) // a packer
static inline void fast_gemm8xvl_f32(int k, const char *a_, const char *b_, char *c_, int ldc, float alpha) {
    const float* a = (const float*)a_;
    const float* b = (const float*)b_;
    float* c = (float*)c_;
    svbool_t enable_all_predicate = svptrue_b32();
    const int vector_length_f32 = svcntw();

    svfloat32_t  s00  = svdup_n_f32(0), s01  = s00,
           s10  = s00, s11  = s00,
           s20  = s00, s21  = s00,
           s30  = s00, s31  = s00,
           s40  = s00, s41  = s00,
           s50  = s00, s51  = s00,
           s60  = s00, s61  = s00,
           s70  = s00, s71  = s00;

    for (int p = 0; p < k; p++, a += FAST_GEMM_F32_MR, b +=  (vector_length_f32 * 2)) {

        svfloat32_t b0 = svld1_f32(enable_all_predicate, b), b1 = svld1_f32(enable_all_predicate, b + vector_length_f32);
        float a0 = *(a+0), a1 = *(a+1), a2 = *(a+2), a3 = *(a+3), a4 = *(a+4), a5 = *(a+5), a6 = *(a+6), a7 = *(a+7);

        s00 = svmla_n_f32_m(enable_all_predicate,s00,b0,a0);
        s01 = svmla_n_f32_m(enable_all_predicate,s01,b1,a0);

        s10 = svmla_n_f32_m(enable_all_predicate,s10,b0,a1);
        s11 = svmla_n_f32_m(enable_all_predicate,s11,b1,a1);

        s20 = svmla_n_f32_m(enable_all_predicate,s20,b0,a2);
        s21 = svmla_n_f32_m(enable_all_predicate,s21,b1,a2);

        s30 = svmla_n_f32_m(enable_all_predicate,s30,b0,a3);
        s31 = svmla_n_f32_m(enable_all_predicate,s31,b1,a3);

        s40 = svmla_n_f32_m(enable_all_predicate,s40,b0,a4);
        s41 = svmla_n_f32_m(enable_all_predicate,s41,b1,a4);

        s50 = svmla_n_f32_m(enable_all_predicate,s50,b0,a5);
        s51 = svmla_n_f32_m(enable_all_predicate,s51,b1,a5);

        s60 = svmla_n_f32_m(enable_all_predicate,s60,b0,a6);
        s61 = svmla_n_f32_m(enable_all_predicate,s61,b1,a6);

        s70 = svmla_n_f32_m(enable_all_predicate,s70,b0,a7);
        s71 = svmla_n_f32_m(enable_all_predicate,s71,b1,a7);

    }

    svfloat32_t c0, c1, c2, c3, v_alpha = svdup_n_f32(alpha);

    #define FAST_GEMM_FINALE(row0, row1)       \
        c0 = svld1_f32(enable_all_predicate, c + row0 * ldc); \
        c1 = svld1_f32(enable_all_predicate, c + row0 * ldc + vector_length_f32); \
        c2 = svld1_f32(enable_all_predicate, c + row1 * ldc ); \
        c3 = svld1_f32(enable_all_predicate, c + row1 * ldc + vector_length_f32); \
        c0 = svmla_f32_z(enable_all_predicate, c0, s##row0##0, v_alpha); \
        c1 = svmla_f32_z(enable_all_predicate, c1, s##row0##1, v_alpha); \
        c2 = svmla_f32_z(enable_all_predicate, c2, s##row1##0, v_alpha);  \
        c3 = svmla_f32_z(enable_all_predicate, c3, s##row1##1, v_alpha);  \
        svst1(enable_all_predicate, c + row0 * ldc, c0);    \
        svst1(enable_all_predicate, c + row0 * ldc + vector_length_f32, c1);    \
        svst1(enable_all_predicate, c + row1 * ldc, c2);    \
        svst1(enable_all_predicate, c + row1 * ldc + vector_length_f32, c3);    \

        FAST_GEMM_FINALE(0, 1);
        FAST_GEMM_FINALE(2, 3);
        FAST_GEMM_FINALE(4, 5);
        FAST_GEMM_FINALE(6, 7);
    #undef FAST_GEMM_FINALE
}

#elif CV_NEON && CV_NEON_AARCH64 // AARCH64: 32 x 128-bit registers

FAST_GEMM_IMPLEMENT_PACK(8, _f32, float, float) // a packer
FAST_GEMM_IMPLEMENT_PACK(12, _f32, float, float) // b packer

static inline void fast_gemm8x12_f32(int k, const char *a_, const char *b_,
                                     char *c_, int ldc, float alpha) {
    const float* a = (const float*)a_;
    const float* b = (const float*)b_;
    float* c = (float*)c_;

    float32x4_t s00 = vdupq_n_f32(0.f), s01 = s00, s02 = s00;
    float32x4_t s10 = s00, s11 = s00, s12 = s00;
    float32x4_t s20 = s00, s21 = s00, s22 = s00;
    float32x4_t s30 = s00, s31 = s00, s32 = s00;
    float32x4_t s40 = s00, s41 = s00, s42 = s00;
    float32x4_t s50 = s00, s51 = s00, s52 = s00;
    float32x4_t s60 = s00, s61 = s00, s62 = s00;
    float32x4_t s70 = s00, s71 = s00, s72 = s00;

    for(int p = 0; p < k; p++, a += FAST_GEMM_F32_MR, b += FAST_GEMM_F32_NR)
    {
        float32x4_t a0 = vld1q_f32(a);
        float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8);

        s00 = vfmaq_laneq_f32(s00, b0, a0, 0);
        s01 = vfmaq_laneq_f32(s01, b1, a0, 0);
        s02 = vfmaq_laneq_f32(s02, b2, a0, 0);
        s10 = vfmaq_laneq_f32(s10, b0, a0, 1);
        s11 = vfmaq_laneq_f32(s11, b1, a0, 1);
        s12 = vfmaq_laneq_f32(s12, b2, a0, 1);

        s20 = vfmaq_laneq_f32(s20, b0, a0, 2);
        s21 = vfmaq_laneq_f32(s21, b1, a0, 2);
        s22 = vfmaq_laneq_f32(s22, b2, a0, 2);
        s30 = vfmaq_laneq_f32(s30, b0, a0, 3);
        s31 = vfmaq_laneq_f32(s31, b1, a0, 3);
        s32 = vfmaq_laneq_f32(s32, b2, a0, 3);

        a0 = vld1q_f32(a + 4);

        s40 = vfmaq_laneq_f32(s40, b0, a0, 0);
        s41 = vfmaq_laneq_f32(s41, b1, a0, 0);
        s42 = vfmaq_laneq_f32(s42, b2, a0, 0);
        s50 = vfmaq_laneq_f32(s50, b0, a0, 1);
        s51 = vfmaq_laneq_f32(s51, b1, a0, 1);
        s52 = vfmaq_laneq_f32(s52, b2, a0, 1);

        s60 = vfmaq_laneq_f32(s60, b0, a0, 2);
        s61 = vfmaq_laneq_f32(s61, b1, a0, 2);
        s62 = vfmaq_laneq_f32(s62, b2, a0, 2);
        s70 = vfmaq_laneq_f32(s70, b0, a0, 3);
        s71 = vfmaq_laneq_f32(s71, b1, a0, 3);
        s72 = vfmaq_laneq_f32(s72, b2, a0, 3);
    }

    float32x4_t c0, c1, c2, c3, c4, c5, v_alpha = vdupq_n_f32(alpha);
#define FAST_GEMM_FINALE(row0, row1)         \
    c0 = vld1q_f32(c + row0 * ldc);          \
    c1 = vld1q_f32(c + row0 * ldc + 4);      \
    c2 = vld1q_f32(c + row0 * ldc + 8);      \
    c3 = vld1q_f32(c + row1 * ldc);          \
    c4 = vld1q_f32(c + row1 * ldc + 4);      \
    c5 = vld1q_f32(c + row1 * ldc + 8);      \
    c0 = vfmaq_f32(c0, s##row0##0, v_alpha); \
    c1 = vfmaq_f32(c1, s##row0##1, v_alpha); \
    c2 = vfmaq_f32(c2, s##row0##2, v_alpha); \
    c3 = vfmaq_f32(c3, s##row1##0, v_alpha); \
    c4 = vfmaq_f32(c4, s##row1##1, v_alpha); \
    c5 = vfmaq_f32(c5, s##row1##2, v_alpha); \
    vst1q_f32(c + row0 * ldc, c0);           \
    vst1q_f32(c + row0 * ldc + 4, c1);       \
    vst1q_f32(c + row0 * ldc + 8, c2);       \
    vst1q_f32(c + row1 * ldc, c3);           \
    vst1q_f32(c + row1 * ldc + 4, c4);       \
    vst1q_f32(c + row1 * ldc + 8, c5);

    FAST_GEMM_FINALE(0, 1);
    FAST_GEMM_FINALE(2, 3);
    FAST_GEMM_FINALE(4, 5);
    FAST_GEMM_FINALE(6, 7);
#undef FAST_GEMM_FINALE
}

#elif CV_AVX2 // AVX2 (16 x 256-bit registers)

FAST_GEMM_IMPLEMENT_PACK(6, _f32, float, float) // a packer
FAST_GEMM_IMPLEMENT_PACK(16, _f32, float, float) // b packer

template<int ASTEP>
static inline void fast_gemm6x16_f32_impl(int k, const float* r0, const float* r1, const float* r2,
                                          const float* r3, const float* r4, const float* r5,
                                          const char *b_, char *c_, int ldc, float alpha) {
    const float* b = (const float*)b_;
    float* c = (float*)c_;

    __m256 s00 = _mm256_setzero_ps(), s01 = s00,
           s10 = s00, s11 = s00,
           s20 = s00, s21 = s00,
           s30 = s00, s31 = s00,
           s40 = s00, s41 = s00,
           s50 = s00, s51 = s00;
    for (int p = 0, q = 0; p < k; p++, q += ASTEP, b += FAST_GEMM_F32_NR) {
        __m256 b0 = _mm256_loadu_ps(b), b1 = _mm256_loadu_ps(b + 8);

        __m256 a0 = _mm256_set1_ps(r0[q]);
        s00 = _mm256_fmadd_ps(b0, a0, s00);
        s01 = _mm256_fmadd_ps(b1, a0, s01);
        __m256 a1 = _mm256_set1_ps(r1[q]);
        s10 = _mm256_fmadd_ps(b0, a1, s10);
        s11 = _mm256_fmadd_ps(b1, a1, s11);

        a0 = _mm256_set1_ps(r2[q]);
        s20 = _mm256_fmadd_ps(b0, a0, s20);
        s21 = _mm256_fmadd_ps(b1, a0, s21);
        a1 = _mm256_set1_ps(r3[q]);
        s30 = _mm256_fmadd_ps(b0, a1, s30);
        s31 = _mm256_fmadd_ps(b1, a1, s31);

        a0 = _mm256_set1_ps(r4[q]);
        s40 = _mm256_fmadd_ps(b0, a0, s40);
        s41 = _mm256_fmadd_ps(b1, a0, s41);
        a1 = _mm256_set1_ps(r5[q]);
        s50 = _mm256_fmadd_ps(b0, a1, s50);
        s51 = _mm256_fmadd_ps(b1, a1, s51);
    }

    __m256 c0, c1, c2, c3, v_alpha = _mm256_set1_ps(alpha);
#define FAST_GEMM_FINALE(row0, row1)                \
    c0 = _mm256_loadu_ps(c + row0 * ldc);           \
    c1 = _mm256_loadu_ps(c + row0 * ldc + 8);       \
    c2 = _mm256_loadu_ps(c + row1 * ldc);           \
    c3 = _mm256_loadu_ps(c + row1 * ldc + 8);       \
    c0 = _mm256_fmadd_ps(s##row0##0, v_alpha, c0);  \
    c1 = _mm256_fmadd_ps(s##row0##1, v_alpha, c1);  \
    c2 = _mm256_fmadd_ps(s##row1##0, v_alpha, c2);  \
    c3 = _mm256_fmadd_ps(s##row1##1, v_alpha, c3);  \
    _mm256_storeu_ps(c + row0 * ldc, c0);           \
    _mm256_storeu_ps(c + row0 * ldc + 8, c1);       \
    _mm256_storeu_ps(c + row1 * ldc, c2);           \
    _mm256_storeu_ps(c + row1 * ldc + 8, c3);

    FAST_GEMM_FINALE(0, 1);
    FAST_GEMM_FINALE(2, 3);
    FAST_GEMM_FINALE(4, 5);
#undef FAST_GEMM_FINALE
}

static inline void fast_gemm6x16_f32(int k, const char *a_, const char *b_, char *c_, int ldc, float alpha) {
    const float* a = (const float*)a_;
    fast_gemm6x16_f32_impl<FAST_GEMM_F32_MR>(k, a, a + 1, a + 2, a + 3, a + 4, a + 5, b_, c_, ldc, alpha);
}

static inline void fast_gemm6x16_f32_rows(int k, const float* a, int lda, int mr,
                                          const char *b_, char *c_, int ldc, float alpha) {
    const float* r[FAST_GEMM_F32_MR];
    for (int i = 0; i < FAST_GEMM_F32_MR; i++)
        r[i] = a + (size_t)(i < mr ? i : 0) * lda;
    fast_gemm6x16_f32_impl<1>(k, r[0], r[1], r[2], r[3], r[4], r[5], b_, c_, ldc, alpha);
}

#elif CV_AVX // AVX (16 x 256-bit registers)

FAST_GEMM_IMPLEMENT_PACK(8, _f32, float, float) // a packer
FAST_GEMM_IMPLEMENT_PACK(12, _f32, float, float) // b packer

#if !CV_FMA3 // AVX workaround for FMA
#undef _mm256_fmadd_ps
#define _mm256_fmadd_ps(a, b, c) _mm256_add_ps(c, _mm256_mul_ps(a, b))
#endif

static inline void fast_gemm12x8_f32(int k, const char *a_, const char *b_, char *c_, int ldc, float alpha) {
    const float* a = (const float*)a_;
    const float* b = (const float*)b_;
    float* c = (float*)c_;

    __m256 s00 = _mm256_setzero_ps(),
           s10 = _mm256_setzero_ps(),
           s20 = _mm256_setzero_ps(),
           s30 = _mm256_setzero_ps(),
           s40 = _mm256_setzero_ps(),
           s50 = _mm256_setzero_ps(),
           s60 = _mm256_setzero_ps(),
           s70 = _mm256_setzero_ps(),
           s80 = _mm256_setzero_ps(),
           s90 = _mm256_setzero_ps(),
           s100 = _mm256_setzero_ps(),
           s110 = _mm256_setzero_ps();
    for (int p = 0; p < k; p++, a += FAST_GEMM_F32_MR, b += FAST_GEMM_F32_NR) {
        __m256 b0 = _mm256_loadu_ps(b);

        __m256 a0 = _mm256_set1_ps(*a);
        s00 = _mm256_fmadd_ps(b0, a0, s00);
        __m256 a1 = _mm256_set1_ps(*(a + 1));
        s10 = _mm256_fmadd_ps(b0, a1, s10);
        __m256 a2 = _mm256_set1_ps(*(a + 2));
        s20 = _mm256_fmadd_ps(b0, a2, s20);

        a0 = _mm256_set1_ps(*(a + 3));
        s30 = _mm256_fmadd_ps(b0, a0, s30);
        a1 = _mm256_set1_ps(*(a + 4));
        s40 = _mm256_fmadd_ps(b0, a1, s40);
        a2 = _mm256_set1_ps(*(a + 5));
        s50 = _mm256_fmadd_ps(b0, a2, s50);

        a0 = _mm256_set1_ps(*(a + 6));
        s60 = _mm256_fmadd_ps(b0, a0, s60);
        a1 = _mm256_set1_ps(*(a + 7));
        s70 = _mm256_fmadd_ps(b0, a1, s70);
        a2 = _mm256_set1_ps(*(a + 8));
        s80 = _mm256_fmadd_ps(b0, a2, s80);

        a0 = _mm256_set1_ps(*(a + 9));
        s90 = _mm256_fmadd_ps(b0, a0, s90);
        a1 = _mm256_set1_ps(*(a + 10));
        s100 = _mm256_fmadd_ps(b0, a1, s100);
        a2 = _mm256_set1_ps(*(a + 11));
        s110 = _mm256_fmadd_ps(b0, a2, s110);
    }

    __m256 c0, c1, c2, c3, v_alpha = _mm256_set1_ps(alpha);
#define FAST_GEMM_FINALE(row0, row1, row2, row3)    \
    c0 = _mm256_loadu_ps(c + row0 * ldc);   \
    c1 = _mm256_loadu_ps(c + row1 * ldc);   \
    c2 = _mm256_loadu_ps(c + row2 * ldc);   \
    c3 = _mm256_loadu_ps(c + row3 * ldc);   \
    c0 = _mm256_fmadd_ps(s##row0##0, v_alpha, c0);  \
    c1 = _mm256_fmadd_ps(s##row1##0, v_alpha, c1);  \
    c2 = _mm256_fmadd_ps(s##row2##0, v_alpha, c2);  \
    c3 = _mm256_fmadd_ps(s##row3##0, v_alpha, c3);  \
    _mm256_storeu_ps(c + row0 * ldc, c0);   \
    _mm256_storeu_ps(c + row1 * ldc, c1);   \
    _mm256_storeu_ps(c + row2 * ldc, c2);   \
    _mm256_storeu_ps(c + row3 * ldc, c3);   \

    FAST_GEMM_FINALE(0, 1,  2,  3);
    FAST_GEMM_FINALE(4, 5,  6,  7);
    FAST_GEMM_FINALE(8, 9, 10, 11);
#undef FAST_GEMM_FINALE
}

#elif CV_LASX // LASX (32 x 256-bit registers)

FAST_GEMM_IMPLEMENT_PACK(12, _f32, float, float) // a packer
FAST_GEMM_IMPLEMENT_PACK(16, _f32, float, float) // b packer

static inline void fast_gemm12x16_f32(int k, const char *a_, const char *b_, char *c_, int ldc, float alpha) {
    const float* a = (const float*)a_;
    const float* b = (const float*)b_;
    float* c = (float*)c_;

    __m256 s00  = _v256_setall_ps(0), s01  = s00,
           s10  = s00, s11  = s00,
           s20  = s00, s21  = s00,
           s30  = s00, s31  = s00,
           s40  = s00, s41  = s00,
           s50  = s00, s51  = s00,
           s60  = s00, s61  = s00,
           s70  = s00, s71  = s00,
           s80  = s00, s81  = s00,
           s90  = s00, s91  = s00,
           s100 = s00, s101 = s00,
           s110 = s00, s111 = s00;
    for (int p = 0; p < k; p++, a += FAST_GEMM_F32_MR, b += FAST_GEMM_F32_NR) {
        __m256 b0 = (__m256)__lasx_xvld(b, 0), b1 = (__m256)__lasx_xvld(b + 8, 0);

        __m256 a0 = _v256_setall_ps(*a);
        s00 = __lasx_xvfmadd_s(b0, a0, s00);
        s01 = __lasx_xvfmadd_s(b1, a0, s01);
        __m256 a1 = _v256_setall_ps(*(a + 1));
        s10 = __lasx_xvfmadd_s(b0, a1, s10);
        s11 = __lasx_xvfmadd_s(b1, a1, s11);
        __m256 a2 = _v256_setall_ps(*(a + 2));
        s20 = __lasx_xvfmadd_s(b0, a2, s20);
        s21 = __lasx_xvfmadd_s(b1, a2, s21);
        __m256 a3 = _v256_setall_ps(*(a + 3));
        s30 = __lasx_xvfmadd_s(b0, a3, s30);
        s31 = __lasx_xvfmadd_s(b1, a3, s31);

        a0 = _v256_setall_ps(*(a + 4));
        s40 = __lasx_xvfmadd_s(b0, a0, s40);
        s41 = __lasx_xvfmadd_s(b1, a0, s41);
        a1 = _v256_setall_ps(*(a + 5));
        s50 = __lasx_xvfmadd_s(b0, a1, s50);
        s51 = __lasx_xvfmadd_s(b1, a1, s51);
        a2 = _v256_setall_ps(*(a + 6));
        s60 = __lasx_xvfmadd_s(b0, a2, s60);
        s61 = __lasx_xvfmadd_s(b1, a2, s61);
        a3 = _v256_setall_ps(*(a + 7));
        s70 = __lasx_xvfmadd_s(b0, a3, s70);
        s71 = __lasx_xvfmadd_s(b1, a3, s71);

        a0 = _v256_setall_ps(*(a + 8));
        s80 = __lasx_xvfmadd_s(b0, a0, s80);
        s81 = __lasx_xvfmadd_s(b1, a0, s81);
        a1 = _v256_setall_ps(*(a + 9));
        s90 = __lasx_xvfmadd_s(b0, a1, s90);
        s91 = __lasx_xvfmadd_s(b1, a1, s91);
        a2 = _v256_setall_ps(*(a + 10));
        s100 = __lasx_xvfmadd_s(b0, a2, s100);
        s101 = __lasx_xvfmadd_s(b1, a2, s101);
        a3 = _v256_setall_ps(*(a + 11));
        s110 = __lasx_xvfmadd_s(b0, a3, s110);
        s111 = __lasx_xvfmadd_s(b1, a3, s111);
    }

    __m256 c0, c1, c2, c3, c4, c5, c6, c7, v_alpha = _v256_setall_ps(alpha);
#define FAST_GEMM_FINALE(row0, row1, row2, row3)       \
    c0 = (__m256)__lasx_xvld(c + row0 * ldc, 0);       \
    c1 = (__m256)__lasx_xvld(c + row0 * ldc, 8 * 4);   \
    c2 = (__m256)__lasx_xvld(c + row1 * ldc, 0);       \
    c3 = (__m256)__lasx_xvld(c + row1 * ldc, 8 * 4);   \
    c4 = (__m256)__lasx_xvld(c + row2 * ldc, 0);       \
    c5 = (__m256)__lasx_xvld(c + row2 * ldc, 8 * 4);   \
    c6 = (__m256)__lasx_xvld(c + row3 * ldc, 0);       \
    c7 = (__m256)__lasx_xvld(c + row3 * ldc, 8 * 4);   \
    c0 = __lasx_xvfmadd_s(s##row0##0, v_alpha, c0);    \
    c1 = __lasx_xvfmadd_s(s##row0##1, v_alpha, c1);    \
    c2 = __lasx_xvfmadd_s(s##row1##0, v_alpha, c2);    \
    c3 = __lasx_xvfmadd_s(s##row1##1, v_alpha, c3);    \
    c4 = __lasx_xvfmadd_s(s##row2##0, v_alpha, c4);    \
    c5 = __lasx_xvfmadd_s(s##row2##1, v_alpha, c5);    \
    c6 = __lasx_xvfmadd_s(s##row3##0, v_alpha, c6);    \
    c7 = __lasx_xvfmadd_s(s##row3##1, v_alpha, c7);    \
    __lasx_xvst(c0, c + row0 * ldc,     0);            \
    __lasx_xvst(c1, c + row0 * ldc, 8 * 4);            \
    __lasx_xvst(c2, c + row1 * ldc,     0);            \
    __lasx_xvst(c3, c + row1 * ldc, 8 * 4);            \
    __lasx_xvst(c4, c + row2 * ldc,     0);            \
    __lasx_xvst(c5, c + row2 * ldc, 8 * 4);            \
    __lasx_xvst(c6, c + row3 * ldc,     0);            \
    __lasx_xvst(c7, c + row3 * ldc, 8 * 4);

    FAST_GEMM_FINALE(0, 1,  2,  3);
    FAST_GEMM_FINALE(4, 5,  6,  7);
    FAST_GEMM_FINALE(8, 9, 10, 11);
#undef FAST_GEMM_FINALE
}

#elif CV_SIMD128 // armv7: 16 x 128-bit registers

FAST_GEMM_IMPLEMENT_PACK(8, _f32, float, float) // a packer
FAST_GEMM_IMPLEMENT_PACK(12, _f32, float, float) // b packer

static inline void fast_gemm8x12_f32(int k, const char *a_, const char *b_,
                                     char *c_, int ldc, float alpha) {
    const float* a = (const float*)a_;
    const float* b = (const float*)b_;
    float* c = (float*)c_;

    v_float32x4 s00 = v_setzero_f32(), s01 = s00, s02 = s00;
    v_float32x4 s10 = s00, s11 = s00, s12 = s00;
    v_float32x4 s20 = s00, s21 = s00, s22 = s00;
    v_float32x4 s30 = s00, s31 = s00, s32 = s00;
    v_float32x4 s40 = s00, s41 = s00, s42 = s00;
    v_float32x4 s50 = s00, s51 = s00, s52 = s00;
    v_float32x4 s60 = s00, s61 = s00, s62 = s00;
    v_float32x4 s70 = s00, s71 = s00, s72 = s00;

    for(int p = 0; p < k; p++, a += FAST_GEMM_F32_MR, b += FAST_GEMM_F32_NR) {
        v_float32x4 b0 = v_load(b), b1 = v_load(b + 4), b2 = v_load(b + 8);

        v_float32x4 a0 = v_setall_f32(*a);
        s00 = v_fma(b0, a0, s00);
        s01 = v_fma(b1, a0, s01);
        s02 = v_fma(b2, a0, s02);
        v_float32x4 a1 = v_setall_f32(*(a + 1));
        s10 = v_fma(b0, a1, s10);
        s11 = v_fma(b1, a1, s11);
        s12 = v_fma(b2, a1, s12);

        v_float32x4 a2 = v_setall_f32(*(a + 2));
        s20 = v_fma(b0, a2, s20);
        s21 = v_fma(b1, a2, s21);
        s22 = v_fma(b2, a2, s22);
        v_float32x4 a3 = v_setall_f32(*(a + 3));
        s30 = v_fma(b0, a3, s30);
        s31 = v_fma(b1, a3, s31);
        s32 = v_fma(b2, a3, s32);

        a0 = v_setall_f32(*(a + 4));
        s40 = v_fma(b0, a0, s40);
        s41 = v_fma(b1, a0, s41);
        s42 = v_fma(b2, a0, s42);
        a1 = v_setall_f32(*(a + 5));
        s50 = v_fma(b0, a1, s50);
        s51 = v_fma(b1, a1, s51);
        s52 = v_fma(b2, a1, s52);

        a2 = v_setall_f32(*(a + 6));
        s60 = v_fma(b0, a2, s60);
        s61 = v_fma(b1, a2, s61);
        s62 = v_fma(b2, a2, s62);
        a3 = v_setall_f32(*(a + 7));
        s70 = v_fma(b0, a3, s70);
        s71 = v_fma(b1, a3, s71);
        s72 = v_fma(b2, a3, s72);
    }

    v_float32x4 c0, c1, c2, c3, c4, c5, v_alpha = v_setall_f32(alpha);
#define FAST_GEMM_FINALE(row0, row1)       \
    c0 = v_load(c + row0 * ldc);         \
    c1 = v_load(c + row0 * ldc + 4);     \
    c2 = v_load(c + row0 * ldc + 8);     \
    c3 = v_load(c + row1 * ldc);         \
    c4 = v_load(c + row1 * ldc + 4);     \
    c5 = v_load(c + row1 * ldc + 8);     \
    c0 = v_fma(s##row0##0, v_alpha, c0); \
    c1 = v_fma(s##row0##1, v_alpha, c1); \
    c2 = v_fma(s##row0##2, v_alpha, c2); \
    c3 = v_fma(s##row1##0, v_alpha, c3); \
    c4 = v_fma(s##row1##1, v_alpha, c4); \
    c5 = v_fma(s##row1##2, v_alpha, c5); \
    v_store(c + row0 * ldc, c0);         \
    v_store(c + row0 * ldc + 4, c1);     \
    v_store(c + row0 * ldc + 8, c2);     \
    v_store(c + row1 * ldc, c3);         \
    v_store(c + row1 * ldc + 4, c4);     \
    v_store(c + row1 * ldc + 8, c5);

    FAST_GEMM_FINALE(0, 1);
    FAST_GEMM_FINALE(2, 3);
    FAST_GEMM_FINALE(4, 5);
    FAST_GEMM_FINALE(6, 7);
#undef FAST_GEMM_FINALE
}

#endif

static inline void fast_gemm_macro_kernel(int m, int n, int k,
                                          const char *packed_A, const char *packed_B,
                                          float alpha, char *c, int ldc0, int esz, int lda = 0) {
    int ldc0_esz = ldc0 * esz;
    #if CV_SVE
    const int FAST_GEMM_F32_NR = svcntw() * 2; // FAST_GEMM_F32_NR is dynamic for SVE
    #endif

    const size_t tempC_count = (size_t)FAST_GEMM_F32_MR * FAST_GEMM_F32_NR;
    const size_t tempC_bytes = tempC_count * esz;

    #if CV_SVE
    AutoBuffer<double, 1024/sizeof(double)> tempC_buf( (tempC_bytes + sizeof(double) - 1) / sizeof(double)); // heap fallback if allocated memory exceeds 1024 bytes.
    double *tempC = (double *)tempC_buf.data();
    #else
    double tempC[FAST_GEMM_F32_MR * FAST_GEMM_F32_NR]; // make sure the buffer is big enough
    #endif

    for(int i = 0; i < m; i += FAST_GEMM_F32_MR) {
        for(int j = 0; j < n; j += FAST_GEMM_F32_NR) {
            char* cptr0 = &c[i * ldc0_esz + j * esz];
            char* cptr = cptr0;
            int ldc = ldc0;
            int mr = m - i < FAST_GEMM_F32_MR ? m - i : FAST_GEMM_F32_MR;
            int nr = n - j < FAST_GEMM_F32_NR ? n - j : FAST_GEMM_F32_NR;
            int nr_esz = nr * esz;
            bool partial = (bool)((mr < FAST_GEMM_F32_MR) | (nr < FAST_GEMM_F32_NR));
            if (partial) {
                memset(tempC, 0, tempC_bytes);
                cptr = (char *)tempC;
                ldc = FAST_GEMM_F32_NR;
                for(int p = 0; p < mr; p++)
                    memcpy(cptr + p * (ldc * esz), cptr0 + p * ldc0_esz, nr_esz);
            }

#if CV_RVV
            fast_gemm8x16_f32(k, packed_A + i * k * esz, packed_B + j * k * esz, cptr, ldc, alpha);
#elif CV_SVE
            fast_gemm8xvl_f32(k, packed_A + i * k * esz, packed_B + j * k * esz, cptr, ldc, alpha);
#elif CV_NEON && CV_NEON_AARCH64
            fast_gemm8x12_f32(k, packed_A + i * k * esz, packed_B + j * k * esz, cptr, ldc, alpha);
#elif CV_AVX2
            if (lda > 0)
                fast_gemm6x16_f32_rows(k, (const float*)packed_A + (size_t)i * lda, lda, mr,
                                       packed_B + j * k * esz, cptr, ldc, alpha);
            else
                fast_gemm6x16_f32(k, packed_A + i * k * esz, packed_B + j * k * esz, cptr, ldc, alpha);
#elif CV_AVX
            fast_gemm12x8_f32(k, packed_A + i * k * esz, packed_B + j * k * esz, cptr, ldc, alpha);
#elif CV_LASX
            fast_gemm12x16_f32(k, packed_A + i * k * esz, packed_B + j * k * esz, cptr, ldc, alpha);
#elif CV_SIMD128
            fast_gemm8x12_f32(k, packed_A + i * k * esz, packed_B + j * k * esz, cptr, ldc, alpha);
#endif

            if (partial) {
                for(int p = 0; p < mr; p++)
                    memcpy(cptr0 + p * ldc0_esz, cptr + p * (ldc * esz), nr_esz);
            }
        }
    }
}

size_t fastGemmPackBSize(int N, int K) {
    size_t GEMM_NC = FAST_GEMM_F32_NC,
    #if CV_SVE
        GEMM_NR = svcntw() * 2;
    #else
        GEMM_NR = FAST_GEMM_F32_NR;
    #endif
    size_t NC = (((GEMM_NC < N ? GEMM_NC : N) + GEMM_NR - 1) / GEMM_NR) * GEMM_NR;

    return static_cast<size_t>((N + NC - 1) / NC) * NC * K;
}

int fastGemmMC() {return FAST_GEMM_F32_MC;}
int fastGemmNC() {return FAST_GEMM_F32_NC;}
int fastGemmKC() {return FAST_GEMM_F32_PACKED_STRIDE_K;}
int fastGemmNR() {
    return
    # if CV_SVE
        svcntw() * 2; // FAST_GEMM_F32_NR is not a constant for SVE
    #else
        FAST_GEMM_F32_NR;
    #endif
}

static size_t fast_gemm_target_tiles(size_t M, size_t N, size_t K, bool multi_thread) {
    int nthreads = multi_thread ? getNumThreads() : 1;
    if (nthreads <= 1)
        return 1;
    double tiles = (double)M * N * K / FAST_GEMM_MIN_TILE_MACS;
    return (size_t)std::max(1., std::min((double)nthreads * 4, tiles));
}

static size_t fast_gemm_split(size_t len, size_t cur, size_t parts, size_t R, size_t minsz) {
    size_t sz = ((len + parts - 1) / parts + R - 1) / R * R;
    return std::min(cur, std::max(sz, minsz));
}

// Picks MC and the column tiling so that one GEMM gives at least `want` tiles.
// Plain kernels pack B per tile, so NC itself shrinks. Packed kernels keep NC (the packed B
// block width) and split each NC block into `subs` sub-tiles of sub_nc columns.
static void fast_gemm_plan_tiles(size_t M, size_t N, size_t want, bool packed,
                                 size_t &MC, size_t &NC, size_t &sub_nc, size_t &subs,
                                 size_t &m_tiles, size_t &n_tiles) {
    const size_t MR = FAST_GEMM_F32_MR, NR = FAST_GEMM_F32_NR;
    m_tiles = (M + MC - 1) / MC;
    n_tiles = (N + NC - 1) / NC;
    sub_nc = NC;
    subs = 1;
    if (m_tiles * n_tiles >= want)
        return;
    sub_nc = fast_gemm_split(N, NC, (want + m_tiles - 1) / m_tiles, NR, FAST_GEMM_F32_MIN_SPLIT_NC);
    if (packed) {
        subs = (NC + sub_nc - 1) / sub_nc;
        size_t last_nc = N - (n_tiles - 1) * NC;
        n_tiles = (n_tiles - 1) * subs + (last_nc + sub_nc - 1) / sub_nc;
    } else {
        NC = sub_nc;
        n_tiles = (N + NC - 1) / NC;
    }
    if (m_tiles * n_tiles < want) {
        MC = fast_gemm_split(M, MC, (want + n_tiles - 1) / n_tiles, MR, MR);
        m_tiles = (M + MC - 1) / MC;
    }
}

void fastGemmPackBKernel(const char *B, char *packed_B, size_t N, size_t K, size_t ldb0, size_t ldb1, size_t esz) {
    size_t GEMM_NC = FAST_GEMM_F32_NC,
    #if CV_SVE
        GEMM_NR = svcntw() * 2;
    #else
        GEMM_NR = FAST_GEMM_F32_NR;
    #endif
    size_t NC = (((GEMM_NC < N ? GEMM_NC : N) + GEMM_NR - 1) / GEMM_NR) * GEMM_NR;
    size_t KC = std::min(static_cast<size_t>(FAST_GEMM_F32_PACKED_STRIDE_K), K);

    size_t n_tiles = (N + NC - 1) / NC;
    for (size_t r = 0; r < n_tiles; ++r) {
        size_t j0 = r * NC;
        size_t nc = N - j0 < NC ? N - j0 : NC;
        size_t _nc = (nc + GEMM_NR - 1) / GEMM_NR * GEMM_NR * esz;
        for (size_t k = 0; k < K; k += KC) {
            size_t kc = K - k < KC ? K - k : KC;
            size_t step = (k * ldb0 + j0 * ldb1) * esz;
#if CV_RVV
            fast_gemm_pack16_f32(nc, kc, B + step, ldb1, ldb0, packed_B);
#elif CV_SVE
            fast_gemm_packB_runtime<float,float>(nc, kc, B + step, ldb1, ldb0, packed_B);
#elif CV_NEON && CV_NEON_AARCH64
            fast_gemm_pack12_f32(nc, kc, B + step, ldb1, ldb0, packed_B);
#elif CV_AVX2
            fast_gemm_pack16_f32(nc, kc, B + step, ldb1, ldb0, packed_B);
#elif CV_AVX
            fast_gemm_pack8_f32(nc, kc, B + step, ldb1, ldb0, packed_B);
#elif CV_LASX
            fast_gemm_pack16_f32(nc, kc, B + step, ldb1, ldb0, packed_B);
#elif CV_SIMD128
            fast_gemm_pack12_f32(nc, kc, B + step, ldb1, ldb0, packed_B);
#endif
            packed_B += _nc * kc;
        }
    }
}

void fastGemmKernel(size_t M, size_t N, size_t K,
                    float alpha, const char *A, size_t lda0, size_t lda1,
                    const char *B, size_t ldb0, size_t ldb1,
                    float beta, char *C, size_t ldc, size_t esz, bool multi_thread) {
    size_t GEMM_MC = FAST_GEMM_F32_MC,
        GEMM_NC = FAST_GEMM_F32_NC,
        GEMM_MR = FAST_GEMM_F32_MR,
    #if CV_SVE
        GEMM_NR = svcntw() * 2;
    #else
        GEMM_NR = FAST_GEMM_F32_NR;
    #endif

    size_t MC = (((GEMM_MC < M ? GEMM_MC : M) + GEMM_MR - 1) / GEMM_MR) * GEMM_MR;
    size_t NC = (((GEMM_NC < N ? GEMM_NC : N) + GEMM_NR - 1) / GEMM_NR) * GEMM_NR;
    // KC comes from the default tiles, so the result does not depend on the thread count
    size_t KC = FAST_GEMM_STORAGE / ((MC + NC) * esz);
    KC = KC > 8 ? KC : 8;
    KC = KC < K ? KC : K;
    size_t sub_nc, subs, m_tiles, n_tiles;
    fast_gemm_plan_tiles(M, N, fast_gemm_target_tiles(M, N, K, multi_thread), false,
                         MC, NC, sub_nc, subs, m_tiles, n_tiles);

    size_t buff_size = KC * (MC + NC) * esz;
    bool use_stackbuff = buff_size <= FAST_GEMM_MAX_STACKBUF;
    size_t total_tiles = m_tiles * n_tiles;
    const bool rows_a = FAST_GEMM_F32_ROWS_A && lda1 == 1;

    auto fn = [&](const Range &r) {
        char* packed_a = (char*)(use_stackbuff ? alloca(buff_size) : malloc(buff_size));
        char* packed_b = packed_a + KC * MC * esz;
        size_t start = r.start;
        size_t end = r.end;

        for (size_t tile_idx = start; tile_idx < end; tile_idx++) {
            size_t i0 = (tile_idx / n_tiles) * MC;
            size_t j0 = (tile_idx % n_tiles) * NC;
            size_t mc = M - i0 < MC ? M - i0 : MC;
            size_t nc = N - j0 < NC ? N - j0 : NC;
            size_t ldc_block = ldc;
            char* c_block = C + (i0 * ldc + j0) * esz;

            if (beta == 0.f) {
                for(size_t i = 0; i < mc; i++)
                    memset(c_block + i * ldc_block * esz, 0, nc * esz);
            } else if (beta != 1.f) {
                for(size_t i = 0; i < mc; i++) {
                    float* c_i = (float*)c_block + i * ldc_block;
                    for(size_t j = 0; j < nc; j++)
                        c_i[j] *= beta;
                }
            }

            for(size_t k0 = 0; k0 < K; k0 += KC)
            {
                size_t kc = K - k0 < KC ? K - k0 : KC;
                // pack a
#if CV_RVV
                fast_gemm_pack8_f32(mc, kc, A + (i0 * lda0 + k0 * lda1) * esz, lda0, lda1, packed_a);
#elif CV_SVE
                fast_gemm_pack8_f32(mc, kc, A + (i0 * lda0 + k0 * lda1) * esz, lda0, lda1, packed_a);
#elif CV_NEON && CV_NEON_AARCH64
                fast_gemm_pack8_f32(mc, kc, A + (i0 * lda0 + k0 * lda1) * esz, lda0, lda1, packed_a);
#elif CV_AVX2
                if (!rows_a)
                    fast_gemm_pack6_f32(mc, kc, A + (i0 * lda0 + k0 * lda1) * esz, lda0, lda1, packed_a);
#elif CV_AVX
                fast_gemm_pack12_f32(mc, kc, A + (i0 * lda0 + k0 * lda1) * esz, lda0, lda1, packed_a);
#elif CV_LASX
                fast_gemm_pack12_f32(mc, kc, A + (i0 * lda0 + k0 * lda1) * esz, lda0, lda1, packed_a);
#elif CV_SIMD128
                fast_gemm_pack8_f32(mc, kc, A + (i0 * lda0 + k0 * lda1) * esz, lda0, lda1, packed_a);
#endif
                // pack b
#if CV_RVV
                fast_gemm_pack16_f32(nc, kc, B + (k0 * ldb0 + j0 * ldb1) * esz, ldb1, ldb0, packed_b);
#elif CV_SVE
                fast_gemm_packB_runtime<float,float>(nc, kc, B + (k0 * ldb0 + j0 * ldb1) * esz, ldb1, ldb0, packed_b);
#elif CV_NEON && CV_NEON_AARCH64
                fast_gemm_pack12_f32(nc, kc, B + (k0 * ldb0 + j0 * ldb1) * esz, ldb1, ldb0, packed_b);
#elif CV_AVX2
                fast_gemm_pack16_f32(nc, kc, B + (k0 * ldb0 + j0 * ldb1) * esz, ldb1, ldb0, packed_b);
#elif CV_AVX
                fast_gemm_pack8_f32(nc, kc, B +  (k0 * ldb0 + j0 * ldb1) * esz, ldb1, ldb0, packed_b);
#elif CV_LASX
                fast_gemm_pack16_f32(nc, kc, B + (k0 * ldb0 + j0 * ldb1) * esz, ldb1, ldb0, packed_b);
#elif CV_SIMD128
                fast_gemm_pack12_f32(nc, kc, B + (k0 * ldb0 + j0 * ldb1) * esz, ldb1, ldb0, packed_b);
#endif

                // run kernel
                fast_gemm_macro_kernel(mc, nc, kc, rows_a ? A + (i0 * lda0 + k0) * esz : packed_a, packed_b, alpha,
                                       c_block, ldc_block, esz, rows_a ? (int)lda0 : 0);
            }
        }

        if (!use_stackbuff) {
            free(packed_a);
        }
    };

    if (multi_thread) {
        double nstripes = (double)M * N * K * (1.0 / 1024.0);
        parallel_for_(Range(0, total_tiles), fn, nstripes);
    } else {
        fn(Range(0, total_tiles));
    }

}

void fastGemmKernel(size_t M, size_t N, size_t K,
                    float alpha, const char *A, size_t lda0, size_t lda1,
                    const char *packed_B, float beta, char *C, size_t ldc, size_t esz, bool multi_thread) {
    size_t GEMM_MC = FAST_GEMM_F32_MC,
        GEMM_NC = FAST_GEMM_F32_NC,
        GEMM_MR = FAST_GEMM_F32_MR,
    #if CV_SVE
        GEMM_NR = svcntw() * 2;
    #else
        GEMM_NR = FAST_GEMM_F32_NR;
    #endif

    size_t MC = (((GEMM_MC < M ? GEMM_MC : M) + GEMM_MR - 1) / GEMM_MR) * GEMM_MR;
    size_t NC = (((GEMM_NC < N ? GEMM_NC : N) + GEMM_NR - 1) / GEMM_NR) * GEMM_NR;
    size_t KC = std::min(static_cast<size_t>(FAST_GEMM_F32_PACKED_STRIDE_K), K);

    size_t sub_nc, subs, m_tiles, n_tiles;
    fast_gemm_plan_tiles(M, N, fast_gemm_target_tiles(M, N, K, multi_thread), true,
                         MC, NC, sub_nc, subs, m_tiles, n_tiles);

    size_t buff_size = KC * MC * esz;
    bool use_stackbuff = buff_size <= FAST_GEMM_MAX_STACKBUF;
    size_t total_tiles = m_tiles * n_tiles;
    const bool rows_a = FAST_GEMM_F32_ROWS_A && lda1 == 1;

    auto fn = [&](const Range &r) {
        char* packed_a = (char*)(use_stackbuff ? alloca(buff_size) : malloc(buff_size)); // TODO: use AutoBuffer
        const char *packed_b_ = packed_B;
        size_t start = r.start;
        size_t end = r.end;

        for (size_t tile_idx = start; tile_idx < end; tile_idx++) {
            size_t i0 = (tile_idx / n_tiles) * MC;
            size_t t = tile_idx % n_tiles;
            size_t jb = (t / subs) * NC;
            size_t jb_end = N - jb < NC ? N : jb + NC;
            size_t j0 = jb + (t % subs) * sub_nc;
            size_t mc = M - i0 < MC ? M - i0 : MC;
            size_t nc = jb_end - j0 < sub_nc ? jb_end - j0 : sub_nc;
            size_t ldc_block = ldc;
            size_t step_c = ((size_t)i0 * (size_t)ldc + (size_t)j0) * (size_t)esz;
            char* c_block = C + step_c;

            size_t step_b = (size_t)jb * (size_t)K  * (size_t)esz;
            packed_b_ = packed_B + step_b;

            if (beta == 0.f) {
                for(size_t i = 0; i < mc; i++)
                    memset(c_block + i * ldc_block * esz, 0, nc * esz);
            } else if (beta != 1.f) {
                for(size_t i = 0; i < mc; i++) {
                    float* c_i = (float*)c_block + i * ldc_block;
                    for(size_t j = 0; j < nc; j++)
                        c_i[j] *= beta;
                }
            }

            size_t _nc = static_cast<size_t>((jb_end - jb + GEMM_NR - 1) / GEMM_NR) * GEMM_NR * esz;
            for(size_t k0 = 0; k0 < K; k0 += KC)
            {
                size_t kc = K - k0 < KC ? K - k0 : KC;
                size_t step_a = (i0 * lda0 + k0 * lda1) * esz;
                // pack a
#if CV_RVV
                fast_gemm_pack8_f32(mc, kc, A + step_a, lda0, lda1, packed_a);
#elif CV_SVE
                fast_gemm_pack8_f32(mc, kc, A + step_a, lda0, lda1, packed_a);
#elif CV_NEON && CV_NEON_AARCH64
                fast_gemm_pack8_f32(mc, kc, A + step_a, lda0, lda1, packed_a);
#elif CV_AVX2
                if (!rows_a)
                    fast_gemm_pack6_f32(mc, kc, A + step_a, lda0, lda1, packed_a);
#elif CV_AVX
                fast_gemm_pack12_f32(mc, kc, A + step_a, lda0, lda1, packed_a);
#elif CV_LASX
                fast_gemm_pack12_f32(mc, kc, A + step_a, lda0, lda1, packed_a);
#elif CV_SIMD128
                fast_gemm_pack8_f32(mc, kc, A + step_a, lda0, lda1, packed_a);
#endif

                // run kernel
                fast_gemm_macro_kernel(mc, nc, kc, rows_a ? A + step_a : packed_a, packed_b_ + (j0 - jb) * kc * esz,
                                       alpha, c_block, ldc_block, esz, rows_a ? (int)lda0 : 0);
                packed_b_ += _nc * kc;
            }
        }

        if (!use_stackbuff) {
            free(packed_a);
        }
    };

    if (multi_thread) {
        double nstripes = (double)M * N * K * (1.0 / 1024.0);
        parallel_for_(Range(0, total_tiles), fn, nstripes);
    } else {
        fn(Range(0, total_tiles));
    }
}

void fastGemmBatchKernel(size_t batch, const size_t *A_offsets, const size_t *B_offsets, const size_t *C_offsets,
                         size_t M, size_t N, size_t K, float alpha, const char *A, size_t lda0, size_t lda1,
                         const char *B, size_t ldb0, size_t ldb1, float beta, char *C, size_t ldc, size_t esz) {
    size_t GEMM_MC = FAST_GEMM_F32_MC,
        GEMM_NC = FAST_GEMM_F32_NC,
        GEMM_MR = FAST_GEMM_F32_MR,
    #if CV_SVE
        GEMM_NR = svcntw() * 2;
    #else
        GEMM_NR = FAST_GEMM_F32_NR;
    #endif


    size_t MC = (((GEMM_MC < M ? GEMM_MC : M) + GEMM_MR - 1) / GEMM_MR) * GEMM_MR;
    size_t NC = (((GEMM_NC < N ? GEMM_NC : N) + GEMM_NR - 1) / GEMM_NR) * GEMM_NR;
    size_t KC = std::min(static_cast<size_t>(FAST_GEMM_F32_PACKED_STRIDE_K), K);

    size_t sub_nc, subs, m_tiles, n_tiles;
    size_t want = (fast_gemm_target_tiles(batch * M, N, K, true) + batch - 1) / batch;
    fast_gemm_plan_tiles(M, N, want, false, MC, NC, sub_nc, subs, m_tiles, n_tiles);

    size_t buff_size = KC * (MC + NC) * esz;
    bool use_stackbuff = buff_size <= FAST_GEMM_MAX_STACKBUF;
    size_t total_tiles = m_tiles * n_tiles;
    const bool rows_a = FAST_GEMM_F32_ROWS_A && lda1 == 1;

    auto fn = [&](const Range &r) {
        char* packed_a = (char*)(use_stackbuff ? alloca(buff_size) : malloc(buff_size));
        char* packed_b = packed_a + KC * MC * esz;
        size_t start = r.start;
        size_t end = r.end;

        for (size_t tile_idx = start; tile_idx < end; tile_idx++) {
            const size_t batch_index = tile_idx / total_tiles;
            const size_t m_tiles_index = (tile_idx - batch_index * total_tiles) / n_tiles;
            const size_t n_tiles_index = tile_idx % n_tiles;

            size_t i0 = m_tiles_index * MC;
            size_t j0 = n_tiles_index * NC;
            size_t mc = M - i0 < MC ? M - i0 : MC;
            size_t nc = N - j0 < NC ? N - j0 : NC;
            size_t ldc_block = ldc;
            const char *a_block = A + A_offsets[batch_index] * esz;
            const char *b_block = B + B_offsets[batch_index] * esz;

            char* c_block = C + C_offsets[batch_index] * esz + (i0 * ldc + j0) * esz;

            if (beta == 0.f) {
                for(size_t i = 0; i < mc; i++)
                    memset(c_block + i * ldc_block * esz, 0, nc * esz);
            } else if (beta != 1.f) {
                for(size_t i = 0; i < mc; i++) {
                    float* c_i = (float*)c_block + i * ldc_block;
                    for(size_t j = 0; j < nc; j++)
                        c_i[j] *= beta;
                }
            }

            for(size_t k0 = 0; k0 < K; k0 += KC)
            {
                size_t kc = K - k0 < KC ? K - k0 : KC;
                size_t step_a = (i0 * lda0 + k0 * lda1) * esz;

                // pack a
#if CV_RVV
                fast_gemm_pack8_f32(mc, kc, a_block + step_a, lda0, lda1, packed_a);
#elif CV_SVE
                fast_gemm_pack8_f32(mc, kc, a_block + step_a, lda0, lda1, packed_a);
#elif CV_NEON && CV_NEON_AARCH64
                fast_gemm_pack8_f32(mc, kc, a_block + step_a, lda0, lda1, packed_a);
#elif CV_AVX2
                if (!rows_a)
                    fast_gemm_pack6_f32(mc, kc, a_block + step_a, lda0, lda1, packed_a);
#elif CV_AVX
                fast_gemm_pack12_f32(mc, kc, a_block + step_a, lda0, lda1, packed_a);
#elif CV_LASX
                fast_gemm_pack12_f32(mc, kc, a_block + step_a, lda0, lda1, packed_a);
#elif CV_SIMD128
                fast_gemm_pack8_f32(mc, kc, a_block + step_a, lda0, lda1, packed_a);
#endif
                size_t step_b = (k0 * ldb0 + j0 * ldb1) * esz;
                // pack b
#if CV_RVV
                fast_gemm_pack16_f32(nc, kc, b_block + step_b, ldb1, ldb0, packed_b);

#elif CV_SVE
                fast_gemm_packB_runtime<float,float>(nc, kc, b_block + step_b, ldb1, ldb0, packed_b);
#elif CV_NEON && CV_NEON_AARCH64
                fast_gemm_pack12_f32(nc, kc, b_block + step_b, ldb1, ldb0, packed_b);
#elif CV_AVX2
                fast_gemm_pack16_f32(nc, kc, b_block + step_b, ldb1, ldb0, packed_b);
#elif CV_AVX
                fast_gemm_pack8_f32(nc, kc, b_block + step_b, ldb1, ldb0, packed_b);
#elif CV_LASX
                fast_gemm_pack16_f32(nc, kc, b_block + step_b, ldb1, ldb0, packed_b);
#elif CV_SIMD128
                fast_gemm_pack12_f32(nc, kc, b_block + step_b, ldb1, ldb0, packed_b);
#endif

                // run kernel
                fast_gemm_macro_kernel(mc, nc, kc, rows_a ? a_block + step_a : packed_a, packed_b, alpha,
                                       c_block, ldc_block, esz, rows_a ? (int)lda0 : 0);
            }
        }

        if (!use_stackbuff) {
            free(packed_a);
        }
    };

    int total = batch * total_tiles;
    double nstripes = (double)batch * M * N * K * (1.0 / 1024.0);
    parallel_for_(Range(0, total), fn, nstripes);
}

void fastGemmBatchKernel(size_t batch, const size_t *A_offsets, const size_t *B_offsets, const size_t *C_offsets,
                         size_t M, size_t N, size_t K, float alpha, const char *A, size_t lda0, size_t lda1,
                         const char *packed_B, float beta, char *C, size_t ldc, size_t esz) {
    size_t GEMM_MC = static_cast<size_t>(FAST_GEMM_F32_MC),
        GEMM_NC = static_cast<size_t>(FAST_GEMM_F32_NC),
        GEMM_MR = static_cast<size_t>(FAST_GEMM_F32_MR),
    #if CV_SVE
        GEMM_NR = svcntw() * 2;
    #else
        GEMM_NR = FAST_GEMM_F32_NR;
    #endif

    size_t MC = (((GEMM_MC < M ? GEMM_MC : M) + GEMM_MR - 1) / GEMM_MR) * GEMM_MR;
    size_t NC = (((GEMM_NC < N ? GEMM_NC : N) + GEMM_NR - 1) / GEMM_NR) * GEMM_NR;
    size_t KC = std::min( static_cast<size_t>(FAST_GEMM_F32_PACKED_STRIDE_K), K);

    size_t sub_nc, subs, m_tiles, n_tiles;
    size_t want = (fast_gemm_target_tiles(batch * M, N, K, true) + batch - 1) / batch;
    fast_gemm_plan_tiles(M, N, want, true, MC, NC, sub_nc, subs, m_tiles, n_tiles);

    size_t buff_size = KC * MC * esz;
    size_t total_tiles = m_tiles * n_tiles;
    const bool rows_a = FAST_GEMM_F32_ROWS_A && lda1 == 1;

    auto fn = [&](const Range &r) {
        cv::AutoBuffer<char, FAST_GEMM_MAX_STACKBUF> packed_a_buff;
        packed_a_buff.allocate(buff_size);
        char*packed_a = packed_a_buff.data();

        const char *packed_b = packed_B;
        size_t start = r.start;
        size_t end = r.end;

        for (size_t tile_idx = start; tile_idx < end; tile_idx++) {
            const size_t batch_index = tile_idx / total_tiles;
            const size_t m_tiles_index = (tile_idx - batch_index * total_tiles) / n_tiles;
            const size_t t = tile_idx % n_tiles;

            size_t i0 = m_tiles_index * MC;
            size_t jb = (t / subs) * NC;
            size_t jb_end = N - jb < NC ? N : jb + NC;
            size_t j0 = jb + (t % subs) * sub_nc;
            size_t mc = M - i0 < MC ? M - i0 : MC;
            size_t nc = jb_end - j0 < sub_nc ? jb_end - j0 : sub_nc;
            size_t ldc_block = ldc;
            const char *a_block = A + A_offsets[batch_index] * esz;

            size_t step_b = B_offsets[batch_index] * esz + jb * K * esz;
            size_t step_c = C_offsets[batch_index] * esz + (i0 * ldc + j0) * esz;

            packed_b = packed_B + step_b;
            char* c_block = C + step_c;

            if (beta == 0.f) {
                for(size_t i = 0; i < mc; i++){
                    memset(c_block + i * ldc_block * esz, 0, nc * esz);
                }
            } else if (beta != 1.f) {
                for(size_t i = 0; i < mc; i++) {
                    float* c_i = (float*)c_block + i * ldc_block;
                    for(size_t j = 0; j < nc; j++)
                        c_i[j] *= beta;
                }
            }

            size_t _nc = static_cast<size_t>((jb_end - jb + GEMM_NR - 1) / GEMM_NR) * GEMM_NR * esz;
            for(int k0 = 0; k0 < K; k0 += KC)
            {
                size_t kc = K - k0 < KC ? K - k0 : KC;
                // size_t step = ((size_t)k0 * (size_t)lda1 + (size_t)i0 * (size_t)lda0) * (size_t)esz;
                size_t step = (k0 * lda1 + i0 * lda0) * esz;
                // pack a
#if CV_RVV
                fast_gemm_pack8_f32(mc, kc, a_block + step, lda0, lda1, packed_a);
#elif CV_SVE
                fast_gemm_pack8_f32(mc, kc, a_block + step, lda0, lda1, packed_a);
#elif CV_NEON && CV_NEON_AARCH64
                fast_gemm_pack8_f32(mc, kc, a_block + step, lda0, lda1, packed_a);
#elif CV_AVX2
                if (!rows_a)
                    fast_gemm_pack6_f32(mc, kc, a_block + step, lda0, lda1, packed_a);
#elif CV_AVX
                fast_gemm_pack12_f32(mc, kc, a_block + step, lda0, lda1, packed_a);
#elif CV_LASX
                fast_gemm_pack12_f32(mc, kc, a_block + step, lda0, lda1, packed_a);
#elif CV_SIMD128
                fast_gemm_pack8_f32(mc, kc, a_block + step, lda0, lda1, packed_a);
#endif

                // run kernel
                fast_gemm_macro_kernel(mc, nc, kc, rows_a ? a_block + step : packed_a, packed_b + (j0 - jb) * kc * esz,
                                       alpha, c_block, ldc_block, esz, rows_a ? (int)lda0 : 0);
                packed_b += _nc * kc;
            }
        }
    };

    int total = batch * total_tiles;
    double nstripes = (double)batch * M * N * K * (1.0 / 1024.0);
    parallel_for_(Range(0, total), fn, nstripes);
}


// specially for attention
// compute QK, supports KV Cache
// pages in K are always of shape [B, N_kv, T_s, D]
// tot. seq len T = T_s * S
void pagedAttnQKGemmKernel(
    const char *Q, const std::vector<const char *> &K, char *A,
    size_t B, size_t T_q, size_t Nq, size_t N_k, size_t T_s, size_t D, size_t T_k,
    float sm_scale, size_t esz, bool isQ3d
){
    size_t GEMM_MC = static_cast<size_t>(FAST_GEMM_F32_MC),
        GEMM_NC = static_cast<size_t>(FAST_GEMM_F32_NC),
        GEMM_MR = static_cast<size_t>(FAST_GEMM_F32_MR),
    #if CV_SVE
        GEMM_NR = svcntw() * 2;
    #else
        GEMM_NR = FAST_GEMM_F32_NR;
    #endif

    size_t MC = (((GEMM_MC < T_q ? GEMM_MC : T_q) + GEMM_MR - 1) / GEMM_MR) * GEMM_MR;
    size_t NC = (((GEMM_NC < T_s ? GEMM_NC : T_s) + GEMM_NR - 1) / GEMM_NR) * GEMM_NR;
    size_t KC = std::min( static_cast<size_t>(FAST_GEMM_F32_PACKED_STRIDE_K), D);

    size_t buff_size = KC * MC * esz;

    const size_t m_tiles = (T_q + MC - 1) / MC;
    const size_t n_tiles = (T_s + NC - 1) / NC;
    const size_t tiles_per_mat = m_tiles * n_tiles;
    const size_t S = K.size();
    const size_t T = S * T_s;
    const size_t T_r = T_s - (T - T_k);
    const int n_kq_groups = Nq / N_k;
    size_t batch = Nq * B;
    // batch = B x N_q
    int total = S *  batch * tiles_per_mat;

    size_t packed_stride = fastGemmPackBSize(T_s, D);

    auto fn = [&](const Range &r) {
        cv::AutoBuffer<char, FAST_GEMM_MAX_STACKBUF> packed_q_buff;
        packed_q_buff.allocate(buff_size);
        char*packed_q = packed_q_buff.data();

        size_t start = r.start;
        size_t end = r.end;
        size_t ldq0 = isQ3d ? Nq * D : D;

        for (size_t tile_idx = start; tile_idx < end; tile_idx++) {
            size_t idx = tile_idx / tiles_per_mat;
            size_t b = idx / (Nq * S);
            size_t nq = (idx - b * Nq * S) / S;
            size_t n_k = nq / n_kq_groups;
            size_t s = (idx - b * Nq * S) % S;

            const size_t m_tiles_index = (tile_idx - idx * tiles_per_mat) / n_tiles;
            const size_t n_tiles_index = tile_idx % n_tiles;

            size_t i0 = m_tiles_index * MC;
            size_t j0 = n_tiles_index * NC;
            size_t mc = T_q - i0 < MC ? T_q - i0 : MC;
            size_t nc = T_s - j0 < NC ? T_s - j0 : NC;

            size_t rc = nc;
            if (s == S - 1) {
                if (j0 >= T_r) continue; // Completely out of bounds, skip this tile
                rc = std::min(nc, T_r - j0);
            }

            size_t q_offset = b * Nq * T_q * D              +
                              (isQ3d ? nq * D : nq * T_q * D);
            const char *q_block = Q + q_offset * esz;

            size_t k_offset = b * N_k * packed_stride +
                              n_k * packed_stride     +
                              j0 * D;
            const char *k_block = (const char *)K[s] + k_offset * esz;

            // save result to A[b, n_q, : , T_s * s : T_s * (s + 1)]
            const size_t a_offset = b * Nq * T_q * T_k +
                                    nq * T_q * T_k     +
                                    T_s * s            +
                                    i0 * T_k + j0;
            char* a_block = A + a_offset  * esz;

            for(size_t i = 0; i < mc; i++) {
                memset(a_block + i * T_k * esz, 0, rc * esz);
            }

            int _nc = static_cast<int>((nc + GEMM_NR - 1) / GEMM_NR) * GEMM_NR * esz;
            for(int k0 = 0; k0 < D; k0 += KC)
            {
                int kc = D - k0 < KC ? D - k0 : KC;
                // pack q
                size_t step_q = (i0 * ldq0 + k0) * esz;
#if CV_RVV
                fast_gemm_pack8_f32(mc, kc, q_block + step_q, ldq0, 1, packed_q);
#elif CV_SVE
                fast_gemm_pack8_f32(mc, kc, q_block + step_q, ldq0, 1, packed_q);
#elif CV_NEON && CV_NEON_AARCH64
                fast_gemm_pack8_f32(mc, kc, q_block + step_q, ldq0, 1, packed_q);
#elif CV_AVX2
                fast_gemm_pack6_f32(mc, kc, q_block + step_q, ldq0, 1, packed_q);
#elif CV_AVX
                fast_gemm_pack12_f32(mc, kc, q_block + step_q, ldq0, 1, packed_q);
#elif CV_LASX
                fast_gemm_pack12_f32(mc, kc, q_block + step_q, ldq0, 1, packed_q);
#elif CV_SIMD128
                fast_gemm_pack8_f32(mc, kc, q_block + step_q, ldq0, 1, packed_q);
#endif
                // run kernel
                fast_gemm_macro_kernel(mc, rc, kc, packed_q, k_block, sm_scale, a_block, T_k, esz);
                k_block += _nc * kc;
            }
        }

    };

    int cost_per_thread = static_cast<int>((D / KC) * (MC / GEMM_MR) * (NC / GEMM_NR));
    double nstripes = (size_t)total * cost_per_thread * (1 / 1024.0);
    parallel_for_(Range(0, total), fn, nstripes);
}



// specially for attention
// compute QK, supports KV Cache
// A is of shape [B, N_q, T_q, T_s * S]
// pages in K are always of shape [B, N_kv, T_s, D]
// tot. seq len T = T_s * S
void pagedAttnAVGemmKernel(
    const char* A, const std::vector<const char *> &V, char*Out,
    size_t B, size_t T_a, size_t Nq, size_t N_k, size_t T_s, size_t D, size_t T_v,
    size_t esz, bool canonical_layout, size_t packed_stride
) {
    size_t GEMM_MC = static_cast<size_t>(FAST_GEMM_F32_MC),
        GEMM_NC = static_cast<size_t>(FAST_GEMM_F32_NC),
        GEMM_MR = static_cast<size_t>(FAST_GEMM_F32_MR),
    #if CV_SVE
        GEMM_NR = svcntw() * 2;
    #else
        GEMM_NR = FAST_GEMM_F32_NR;
    #endif

    size_t MC = (((GEMM_MC < T_a ? GEMM_MC : T_a) + GEMM_MR - 1) / GEMM_MR) * GEMM_MR;
    size_t NC = (((GEMM_NC < D ? GEMM_NC : D) + GEMM_NR - 1) / GEMM_NR) * GEMM_NR;
    size_t KC = std::min( static_cast<size_t>(FAST_GEMM_F32_PACKED_STRIDE_K), T_v);

    size_t buff_size = KC * MC * esz;

    const size_t m_tiles = (T_a + MC - 1) / MC;
    const size_t n_tiles = (D + NC - 1) / NC;
    const size_t tiles_per_mat = m_tiles * n_tiles;
    const int n_kq_groups = Nq / N_k;
    size_t batch = Nq * B;
    int total = batch * tiles_per_mat;

    auto fn = [&](const Range &r) {
        cv::AutoBuffer<char, FAST_GEMM_MAX_STACKBUF> packed_a_buff;
        packed_a_buff.allocate(buff_size);
        char* packed_a = packed_a_buff.data();

        cv::AutoBuffer<char, FAST_GEMM_MAX_STACKBUF> repacked_v_buff;
        repacked_v_buff.allocate(NC * T_s * esz);
        char* repacked_v = repacked_v_buff.data();

        size_t start = r.start;
        size_t end = r.end;
        size_t ldc0 = canonical_layout ? Nq * D : D;

        for (size_t tile_idx = start; tile_idx < end; tile_idx++) {
            size_t idx = tile_idx / tiles_per_mat;
            size_t b = idx / Nq;
            size_t nq = idx % Nq;
            size_t n_k = nq / n_kq_groups;

            size_t m_tiles_index = (tile_idx - idx * tiles_per_mat) / n_tiles;
            size_t n_tiles_index = tile_idx % n_tiles;

            size_t i0 = m_tiles_index * MC;
            size_t j0 = n_tiles_index * NC;

            size_t mc = T_a - i0 < MC ? T_a - i0 : MC;
            size_t nc = D - j0 < NC ? D - j0 : NC;

            const size_t a_offset = b * Nq * T_a * T_v +
                                    nq * T_a * T_v     +
                                    i0 * T_v;
            const char*a_block    = A + a_offset * esz;

            // start at the 0th row
            // column offset is determined according to packed layout
            size_t v_offset_base = b * N_k * packed_stride  +
                                   n_k * packed_stride      +
                                   n_tiles_index * T_s * NC;

            size_t o_offset = b * Nq * T_a * D;
            if (canonical_layout)
                o_offset += i0 * Nq * D + nq * D + j0;
            else
                o_offset += nq * T_a * D + i0 * D + j0;
                // nq * T_a * D + i0 * D + j0;
            char* out_block = Out + o_offset * esz;

            for(size_t i = 0; i < mc; i++) {
                memset(out_block + i * ldc0 * esz, 0, nc * esz);
            }

            // int _nc = static_cast<int>((nc + GEMM_NR - 1) / GEMM_NR) * GEMM_NR * esz;

            for(int k0 = 0; k0 < (int)T_v; )
            {
                size_t sk = k0 / T_s; // which page
                size_t k = k0 % T_s;
                int kc = std::min((int)KC, (int)T_v - k0);
                kc = std::min(kc, (int)T_s - (int)k);

                size_t v_offset = v_offset_base * esz + k * GEMM_NR * esz;
                const char *v_block = V[sk] + v_offset;

                // pack
#if CV_RVV
                fast_gemm_pack8_f32(mc, kc, a_block + k0 * esz, T_v, 1, packed_a);
#elif CV_SVE
                fast_gemm_pack8_f32(mc, kc, a_block + k0 * esz, T_v, 1, packed_a);
#elif CV_NEON && CV_NEON_AARCH64
                fast_gemm_pack8_f32(mc, kc, a_block + k0 * esz, T_v, 1, packed_a);
#elif CV_AVX2
                fast_gemm_pack6_f32(mc, kc, a_block + k0 * esz, T_v, 1, packed_a);
#elif CV_AVX
                fast_gemm_pack12_f32(mc, kc, a_block + k0 * esz, T_v, 1, packed_a);
#elif CV_LASX
                fast_gemm_pack12_f32(mc, kc, a_block + k0 * esz, T_v, 1, packed_a);
#elif CV_SIMD128
                fast_gemm_pack8_f32(mc, kc, a_block + k0 * esz, T_v, 1, packed_a);
#endif

                const char* v_block_to_use = v_block;
                if (kc < (int)T_s) {
                    for (size_t j = 0; j < nc; j += GEMM_NR) {
                        const char *src_panel = v_block + j * T_s * esz;
                        char *dst_panel = repacked_v + j * kc * esz;
                        memcpy(dst_panel, src_panel, kc * GEMM_NR * esz);
                    }
                    v_block_to_use = repacked_v;
                }

                // run kernel
                fast_gemm_macro_kernel(mc, nc, kc, packed_a, v_block_to_use, 1.f, out_block, ldc0, esz);
                k0 += kc;
            }
        }

    };

    int cost_per_thread = static_cast<int>((T_v / KC) * (MC / GEMM_MR) * (NC / GEMM_NR));
    double nstripes = (size_t)total * cost_per_thread * (1 / 1024.0);
    parallel_for_(Range(0, total), fn, nstripes);
}

#if CV_NEON && CV_NEON_AARCH64
// fastGemmThinKernel: one call computes up to 5 rows x 16 columns, or 2 rows x 32 columns.
static constexpr int FAST_GEMM_THIN_NEON_MAX_ROWS = 5;
static constexpr int FAST_GEMM_THIN_NEON_TASK_MACS = 1 << 16;

template<int MR, int NV, int Q>
static inline void fast_gemm_thin_neon_step(float32x4_t (&acc)[MR][NV], const float32x4_t (&a)[MR], const float* b) {
    float32x4_t bv[NV];
    for (int v = 0; v < NV; v++)
        bv[v] = vld1q_f32(b + v * 4);
    for (int r = 0; r < MR; r++)
        for (int v = 0; v < NV; v++)
            acc[r][v] = vfmaq_laneq_f32(acc[r][v], bv[v], a[r], Q);
}

// C(MR x cols) = alpha * A * B + beta * C, cols <= 4*NV, summed in increasing k like the generic strip.
// A rows are contiguous; B rows are ldb floats apart and readable for 4*NV columns.
template<int MR, int NV>
static void fast_gemm_thin_neon_block(int K, const float* A, int lda, const float* b, int ldb,
                                      float alpha, float beta, float* c, int ldc, int cols) {
    float32x4_t acc[MR][NV];
    for (int r = 0; r < MR; r++)
        for (int v = 0; v < NV; v++)
            acc[r][v] = vdupq_n_f32(0.f);

    int k = 0;
    for (; k + 4 <= K; k += 4, b += 4 * ldb) {
        float32x4_t a[MR];
        for (int r = 0; r < MR; r++)
            a[r] = vld1q_f32(A + r * lda + k);
        fast_gemm_thin_neon_step<MR, NV, 0>(acc, a, b);
        fast_gemm_thin_neon_step<MR, NV, 1>(acc, a, b + ldb);
        fast_gemm_thin_neon_step<MR, NV, 2>(acc, a, b + 2 * ldb);
        fast_gemm_thin_neon_step<MR, NV, 3>(acc, a, b + 3 * ldb);
    }
    for (; k < K; k++, b += ldb) {
        float32x4_t a[MR];
        for (int r = 0; r < MR; r++)
            a[r] = vdupq_n_f32(A[r * lda + k]);
        fast_gemm_thin_neon_step<MR, NV, 0>(acc, a, b);
    }

    const float32x4_t va = vdupq_n_f32(alpha), vb = vdupq_n_f32(beta);
    if (cols == NV * 4) {
        for (int i = 0; i < MR * NV; i++) {
            const int r = i / NV, v = i % NV;
            float* cv = c + r * ldc + v * 4;
            float32x4_t res = vmulq_f32(acc[r][v], va);
            if (beta == 1.f)
                res = vfmaq_f32(vld1q_f32(cv), acc[r][v], va);
            else if (beta != 0.f)
                res = vfmaq_f32(vmulq_f32(vld1q_f32(cv), vb), acc[r][v], va);
            vst1q_f32(cv, res);
        }
    } else {
        for (int r = 0; r < MR; r++) {
            float* cr = c + r * ldc;
            float t[NV * 4];
            for (int v = 0; v < NV; v++)
                vst1q_f32(t + v * 4, acc[r][v]);
            for (int j = 0; j < cols; j++)
                cr[j] = beta == 0.f ? alpha * t[j] : beta * cr[j] + alpha * t[j];
        }
    }
}

// Picks the kernel for mr rows: 1..5 rows of 4 or 16 columns, or 1..2 rows of 32 columns.
static void fast_gemm_thin_neon_rows(int mr, int W, int K, const float* A, int lda, const float* b, int ldb,
                                     float alpha, float beta, float* c, int ldc, int cols) {
    if (W == 32) {
        if (mr == 1) fast_gemm_thin_neon_block<1, 8>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols);
        else         fast_gemm_thin_neon_block<2, 8>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols);
        return;
    }
    if (W == 4) {
        switch (mr) {
            case 1: fast_gemm_thin_neon_block<1, 1>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols); break;
            case 2: fast_gemm_thin_neon_block<2, 1>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols); break;
            case 3: fast_gemm_thin_neon_block<3, 1>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols); break;
            case 4: fast_gemm_thin_neon_block<4, 1>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols); break;
            default: fast_gemm_thin_neon_block<5, 1>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols); break;
        }
        return;
    }
    switch (mr) {
        case 1: fast_gemm_thin_neon_block<1, 4>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols); break;
        case 2: fast_gemm_thin_neon_block<2, 4>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols); break;
        case 3: fast_gemm_thin_neon_block<3, 4>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols); break;
        case 4: fast_gemm_thin_neon_block<4, 4>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols); break;
        default: fast_gemm_thin_neon_block<5, 4>(K, A, lda, b, ldb, alpha, beta, c, ldc, cols); break;
    }
}

// All M rows for one block of W columns of B, in even passes of at most max_rows rows;
// the B block stays in cache between the passes.
static void fast_gemm_thin_neon_cols(int M, int max_rows, int W, int K, const float* A, int lda,
                                     const float* b, int ldb, float alpha, float beta,
                                     float* C, int ldc, int cols) {
    const int passes = (M + max_rows - 1) / max_rows;
    for (int q = 0, r0 = 0; q < passes; q++) {
        const int mr = (M - r0) / (passes - q);
        fast_gemm_thin_neon_rows(mr, W, K, A + r0 * lda, lda, b, ldb, alpha, beta, C + r0 * ldc, ldc, cols);
        r0 += mr;
    }
}

// Same for row-major B, read in place 32, 16 or 4 columns at a time (at most W).
// Only the last 1-3 columns are copied, zero-padded to 4 to keep the loads in bounds.
static void fast_gemm_thin_neon_rowmajor(int M, int max_rows, int W, int K, const float* A, int lda,
                                         const float* B, int ldb, float alpha, float beta,
                                         float* C, int ldc, int cols) {
    int c = 0;
    for (int w : {32, 16, 4})
        for (; w <= W && c + w <= cols; c += w)
            fast_gemm_thin_neon_cols(M, max_rows, w, K, A, lda, B + c, ldb, alpha, beta, C + c, ldc, w);
    if (c < cols) {
        AutoBuffer<float> tail((size_t)K * 4);
        for (int k = 0; k < K; k++)
            for (int i = 0; i < 4; i++)
                tail[(size_t)k * 4 + i] = c + i < cols ? B[(size_t)k * ldb + c + i] : 0.f;
        fast_gemm_thin_neon_cols(M, max_rows, 4, K, A, lda, tail.data(), 4, alpha, beta, C + c, ldc, cols - c);
    }
}

// Columns are split into tasks of at least 64K multiply-adds, about 4 per thread.
void fastGemmThinKernel(int M, int N, int K, float alpha, const float* A, int lda0, int lda1,
                        const float* B, int ldb, bool packed, float beta, float* C, int ldc, bool multi_thread) {
    if (M <= 0 || N <= 0)
        return; // empty C; with K == 0 the kernel below already writes beta * C
    AutoBuffer<float> a_buf;
    if (lda1 != 1) {
        // Transposed A: copy the few rows once so they are contiguous.
        a_buf.allocate((size_t)M * K);
        for (int m = 0; m < M; m++)
            for (int k = 0; k < K; k++)
                a_buf[(size_t)m * K + k] = A[m * lda0 + k * lda1];
        A = a_buf.data();
        lda0 = K;
    }

    // With 1-2 rows and row-major B, 32 columns per block read whole 128-byte cache lines.
    const int W = !packed && M <= 2 ? 32 : FAST_GEMM_THIN_NEON_W;
    const int max_rows = W == 32 ? 2 : FAST_GEMM_THIN_NEON_MAX_ROWS;
    const int n_blocks = (N + W - 1) / W;
    const int nthreads = multi_thread ? getNumThreads() : 1;
    const double by_work = std::max(1., (double)M * N * K / FAST_GEMM_THIN_NEON_TASK_MACS);
    int n_tasks = (int)std::min(std::min((double)(nthreads > 1 ? 4 * nthreads : 1), by_work), (double)n_blocks);
    const int blocks_per_task = (n_blocks + n_tasks - 1) / n_tasks;
    n_tasks = (n_blocks + blocks_per_task - 1) / blocks_per_task;

    auto fn = [&](const Range& r) {
        for (int t = r.start; t < r.end; t++) {
            const int blk0 = t * blocks_per_task, blk1 = std::min(n_blocks, blk0 + blocks_per_task);
            if (packed) {
                for (int blk = blk0; blk < blk1; blk++)
                    fast_gemm_thin_neon_cols(M, max_rows, W, K, A, lda0, B + (size_t)blk * W * K, W,
                                             alpha, beta, C + blk * W, ldc, std::min(W, N - blk * W));
            } else {
                const int j0 = blk0 * W;
                fast_gemm_thin_neon_rowmajor(M, max_rows, W, K, A, lda0, B + j0, ldb,
                                             alpha, beta, C + j0, ldc, std::min(blk1 * W, N) - j0);
            }
        }
    };
    if (n_tasks > 1)
        parallel_for_(Range(0, n_tasks), fn, n_tasks);
    else
        fn(Range(0, 1));
}
#endif // CV_NEON && CV_NEON_AARCH64

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

CV_CPU_OPTIMIZATION_NAMESPACE_END

}} // cv::dnn

#undef FAST_GEMM_STORAGE
#undef FAST_GEMM_MAX_STACKBUF
#undef FAST_GEMM_MIN_TILE_MACS
#ifdef FAST_GEMM_F32_MC
#undef FAST_GEMM_F32_MC
#endif
#ifdef FAST_GEMM_F32_NC
#undef FAST_GEMM_F32_NC
#endif
#ifdef FAST_GEMM_F32_MR
#undef FAST_GEMM_F32_MR
#endif
#ifdef FAST_GEMM_F32_NR
#undef FAST_GEMM_F32_NR
#endif
#ifdef FAST_GEMM_F32_PACKED_STRIDE_K
#undef FAST_GEMM_F32_PACKED_STRIDE_K
#endif
#undef FAST_GEMM_F32_ROWS_A
#undef FAST_GEMM_F32_MIN_SPLIT_NC
#undef FAST_GEMM_IMPLEMENT_PACK
#undef FAST_GEMM_LOAD_TO_BUF_6
#undef FAST_GEMM_LOAD_TO_BUF_BORDERS_6
#undef FAST_GEMM_LOAD_TO_BUF_8
#undef FAST_GEMM_LOAD_TO_BUF_BORDERS_8
#undef FAST_GEMM_LOAD_TO_BUF_12
#undef FAST_GEMM_LOAD_TO_BUF_BORDERS_12
#undef FAST_GEMM_LOAD_TO_BUF_16
#undef FAST_GEMM_LOAD_TO_BUF_BORDERS_16
#undef FAST_GEMM_PACK_COPY
#undef FAST_GEMM_PACK_f32_6
#undef FAST_GEMM_PACK_f32_8
#undef FAST_GEMM_PACK_f32_12
#undef FAST_GEMM_PACK_f32_16

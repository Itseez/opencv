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
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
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

#include "precomp.hpp"
#include "distortion_model.hpp"
#include <stdio.h>
#include <iterator>
#include <iostream>

/*
    This program implements Levenberg-Marquardt optimization using Schur complement to calibrate cameras.
    It implements many speedups over the original implemntation.
    The techniques used here are primarily based upon the following papers:
    [1] "Bundle Adjustment -- A Modern Synthesis", Triggs et al., 1999
    [2] "SBA: A Software Package for Generic Sparse Bundle Adjustment", Lourakis and Argyros, 2000
*/

namespace {

class SchurLMSolver
{
public:
    enum State { STARTED, CALC_J, CHECK_ERR, DONE };

    SchurLMSolver()
        : currentError(0)
        , state(STARTED)
        , NINTRINSIC(18)
        , nimages(0)
        , n_global(0)
        , lambdaLg10(-3)
        , iters(0)
        , prevErrNorm(DBL_MAX)
        , solveMethod(cv::DECOMP_EIG)
    {
    }

    void init(int _nimages, int _NINTRINSIC, int nObjPoints,
              cv::TermCriteria _criteria)
    {
        nimages = _nimages;
        NINTRINSIC = _NINTRINSIC;
        n_global = NINTRINSIC + nObjPoints * 3;
        nparts = std::min(nimages, 16);
        {
            const size_t partBytes = (size_t)n_global * n_global * sizeof(double);
            const size_t maxTotalPartBytes = 256 * 1024 * 1024;
            if (partBytes > 0)
                nparts = std::min(nparts, (int)std::max<size_t>(1, maxTotalPartBytes / partBytes));
        }
        criteria = _criteria;

        U.create(n_global, n_global, CV_64F);
        ea.create(n_global, 1, CV_64F);
        deltaGlobal.create(n_global, 1, CV_64F);

        U_part.resize(nparts);
        ea_part.resize(nparts);
        error_img.resize(nimages);
        V.resize(nimages);
        V_inv.resize(nimages);
        W.resize(nimages);
        eb.resize(nimages);
        deltaLocal.resize(nimages);

        for (int p = 0; p < nparts; p++)
        {
            U_part[p].create(n_global, n_global, CV_64F);
            ea_part[p].create(n_global, 1, CV_64F);
        }

        for (int i = 0; i < nimages; i++)
        {
            V[i].create(6, 6, CV_64F);
            V_inv[i].create(6, 6, CV_64F);
            W[i].create(n_global, 6, CV_64F);
            eb[i].create(6, 1, CV_64F);
            deltaLocal[i].create(6, 1, CV_64F);
        }

        state = STARTED;
        iters = 0;
        lambdaLg10 = -3;
        prevErrNorm = DBL_MAX;
        solveMethod = cv::DECOMP_EIG;
    }

    void reset()
    {
        U.setZero();
        ea.setZero();
        currentError = 0;
        for (int i = 0; i < nimages; i++)
        {
            V[i].setZero();
            W[i].setZero();
            eb[i].setZero();
        }
    }

    void reduceGlobal()
    {
        U_part[0].copyTo(U);
        ea_part[0].copyTo(ea);
        for (int p = 1; p < nparts; p++)
        {
            U += U_part[p];
            ea += ea_part[p];
        }
        currentError = 0;
        for (int i = 0; i < nimages; i++)
            currentError += error_img[i];
    }

    bool step(const cv::Mat& mask)
    {
        const double LOG10 = std::log(10.0);
        double lambda = std::exp(lambdaLg10 * LOG10);

        // Invert V[i] blocks with regularization
        for (int i = 0; i < nimages; i++)
        {
            cv::Mat V_reg = V[i].clone();
            V_reg.diag() *= (1.0 + lambda);
            if (solveMethod == cv::DECOMP_QR)
            {
                cv::Mat I = cv::Mat::eye(6, 6, CV_64F);
                if (!cv::solve(V_reg, I, V_inv[i], solveMethod) ||
                    !cv::checkRange(V_inv[i]))
                {
                    clearUpdates();
                    return false;
                }
            }
            else
            {
                if (cv::invert(V_reg, V_inv[i], solveMethod) == 0.0 ||
                    !cv::checkRange(V_inv[i]))
                {
                    clearUpdates();
                    return false;
                }
            }
        }

        // Form Schur complement S and reduced RHS e
        cv::Mat S = U.clone();
        S.diag() *= (1.0 + lambda);
        cv::Mat e = ea.clone();

        for (int i = 0; i < nimages; i++)
        {
            cv::Mat WtVinv = W[i] * V_inv[i];
            S -= WtVinv * W[i].t();
            e -= WtVinv * eb[i];
        }

        // Extract active submatrix using mask
        std::vector<uchar> mask_global(n_global);
        const uchar* mask_ptr = mask.ptr<uchar>();
        std::copy(mask_ptr, mask_ptr + NINTRINSIC, mask_global.begin());
        if (n_global > NINTRINSIC)
        {
            // Object points parameters follow intrinsic parameters in the global update vector
            std::copy(mask_ptr + NINTRINSIC + nimages * 6,
                      mask_ptr + NINTRINSIC + nimages * 6 + (n_global - NINTRINSIC),
                      mask_global.begin() + NINTRINSIC);
        }

        int nactive = 0;
        for (int i = 0; i < n_global; i++)
            if (mask_global[i]) nactive++;

        if (nactive == 0)
        {
            clearUpdates();
            return true;
        }

        cv::Mat S_sub(nactive, nactive, CV_64F);
        cv::Mat e_sub(nactive, 1, CV_64F);

        int ii = 0;
        for (int i = 0; i < n_global; i++)
        {
            if (!mask_global[i]) continue;
            e_sub.at<double>(ii) = e.at<double>(i);
            int jj = 0;
            for (int j = 0; j < n_global; j++)
            {
                if (!mask_global[j]) continue;
                S_sub.at<double>(ii, jj) = S.at<double>(i, j);
                jj++;
            }
            ii++;
        }

        // Solve the reduced system
        cv::Mat delta_sub;
        if (!cv::solve(S_sub, e_sub, delta_sub, solveMethod) ||
            !cv::checkRange(delta_sub))
        {
            clearUpdates();
            return false;
        }

        // Distribute the solution into the full update vector
        deltaGlobal.setZero();
        int j = 0;
        for (int i = 0; i < n_global; i++)
        {
            if (mask_global[i])
                deltaGlobal.at<double>(i) = delta_sub.at<double>(j++);
        }

        // Back-substitute to find the update for extrinsic parameters
        for (int i = 0; i < nimages; i++)
        {
            deltaLocal[i] = V_inv[i] * (eb[i] - W[i].t() * deltaGlobal);
        }
        return true;
    }

    bool iterate(double errNorm, bool& needsJacobian)
    {
        needsJacobian = false;

        if (state == DONE)
        {
            return false;
        }

        if (state == STARTED)
        {
            state = CALC_J;
            needsJacobian = true;
            return true;
        }

        if (state == CALC_J)
        {
            prevErrNorm = errNorm;
            state = CHECK_ERR;
            return true;
        }

        // state == CHECK_ERR
        if (errNorm > prevErrNorm)
        {
            // Reject step
            if (++lambdaLg10 <= 16)
            {
                // Re-solve with higher lambda, DON'T recompute Jacobian
                return true;
            }
            // Lambda exhausted
        }

        // Accept step
        lambdaLg10 = std::max(lambdaLg10 - 1, -16);
        prevErrNorm = errNorm;

        if (++iters >= criteria.maxCount)
        {
            state = DONE;
            return false;
        }

        state = CALC_J;
        needsJacobian = true;
        return true;
    }

    cv::Mat getGlobalUpdate() const { return deltaGlobal; }
    cv::Mat getLocalUpdate(int i) const { return deltaLocal[i]; }
    void setSolveMethod(int method) { solveMethod = method; }

    cv::Mat U;
    std::vector<cv::Mat> U_part;
    std::vector<cv::Mat> V;
    std::vector<cv::Mat> W;
    cv::Mat ea;
    std::vector<cv::Mat> ea_part;
    std::vector<cv::Mat> eb;
    std::vector<double> error_img;
    double currentError;

    State state;
    int NINTRINSIC;
    int nimages;
    int nparts;
    int n_global;
    int lambdaLg10;

private:
    void clearUpdates()
    {
        deltaGlobal.setZero();
        for (int i = 0; i < nimages; i++)
            deltaLocal[i].setZero();
    }

    int iters;
    double prevErrNorm;
    cv::TermCriteria criteria;
    int solveMethod;

    std::vector<cv::Mat> V_inv;
    cv::Mat deltaGlobal;
    std::vector<cv::Mat> deltaLocal;
};

struct CalibWeights
{
    bool active = false;
    bool huber = false;
    cv::Mat w;
    double scale = 1.0;
};

static double pointWeight(const CalibWeights& cw, int idx, double ex, double ey,
                          double& wx, double& wy, bool variance)
{
    wx = wy = 1.0;
    if (!cw.w.empty())
    {
        const cv::Vec2d& w = cw.w.at<cv::Vec2d>(idx);
        wx = w[0];
        wy = w[1];
    }
    double cost = wx * ex * ex + wy * ey * ey;
    double r2 = (wx > 0 ? ex * ex : 0) + (wy > 0 ? ey * ey : 0), s = cw.scale;
    if (!cw.huber || r2 <= s * s)
        return cost;
    double r = std::sqrt(r2), h = s / r;
    wx *= h;
    wy *= h;
    return cost / r2 * (variance ? s * r : 2 * s * r - s * s);
}

static double weightedError(const CalibWeights& cw, int pos, const cv::Mat& errors, bool variance = false)
{
    int n = (int)(errors.total() * errors.channels() / 2);
    if (!cw.w.empty() && !cw.huber)
    {
        // Scale the residuals by sqrt(w) and reuse norm(), so unit weights give exactly the
        // same cost as the unweighted path (multiplying by sqrt(1) is exact).
        cv::Mat sw;
        cv::sqrt(cw.w.colRange(pos, pos + n), sw);
        return cv::norm(errors.reshape(2, 1).mul(sw), cv::NORM_L2SQR);
    }
    const double* e = errors.ptr<double>();
    double sum = 0, wx, wy;
    for (int j = 0; j < n; j++)
        sum += pointWeight(cw, pos + j, e[2 * j], e[2 * j + 1], wx, wy, variance);
    return sum;
}

static int weightedResiduals(const CalibWeights& cw, int total)
{
    return cw.w.empty() ? 2 * total : cv::countNonZero(cw.w.reshape(1));
}

static void scaleRow(cv::Mat& M, int row, double s)
{
    if (M.empty())
        return;
    double* p = M.ptr<double>(row);
    for (int c = 0; c < M.cols; c++)
        p[c] *= s;
}

static void weightRows(const CalibWeights& cw, int pos, cv::Mat& err,
                       cv::Mat& Ji, cv::Mat& Je, cv::Mat& Jo)
{
    int n = err.rows / 2;
    for (int j = 0; j < n; j++)
    {
        double* e = err.ptr<double>(2 * j);
        double wx, wy;
        pointWeight(cw, pos + j, e[0], e[1], wx, wy, false);
        double sw[2] = { std::sqrt(wx), std::sqrt(wy) };
        for (int a = 0; a < 2; a++)
        {
            e[a] *= sw[a];
            scaleRow(Ji, 2 * j + a, sw[a]);
            scaleRow(Je, 2 * j + a, sw[a]);
            scaleRow(Jo, 2 * j + a, sw[a]);
        }
    }
}

class JAccumulator : public cv::ParallelLoopBody
{
public:
    JAccumulator(SchurLMSolver& _solver,
                 const cv::Mat& _matM, const cv::Mat& _m, const cv::Mat& _npoints,
                 const cv::Mat& _param, int _flags, double _aspectRatio,
                 int _NINTRINSIC, bool _releaseObject, int _maxPoints,
                 const CalibWeights& _weights)
        : solver(_solver), matM(_matM), m(_m), npoints(_npoints),
          param(_param), flags(_flags), aspectRatio(_aspectRatio),
          NINTRINSIC(_NINTRINSIC), releaseObject(_releaseObject),
          maxPoints(_maxPoints), weights(_weights) {}

    void operator()(const cv::Range& range) const CV_OVERRIDE
    {
        int nimages_total = npoints.checkVector(1, CV_32S);
        int so = NINTRINSIC + nimages_total * 6;

        double fx = param.at<double>(0), fy = param.at<double>(1);
        double cx = param.at<double>(2), cy = param.at<double>(3);
        cv::Matx33d intrin(fx, 0, cx, 0, fy, cy, 0, 0, 1);
        cv::Mat dist = param.rowRange(4, 4 + 14);

        cv::Mat JiBuf(maxPoints * 2, NINTRINSIC, CV_64F);
        cv::Mat JeBuf(maxPoints * 2, 6, CV_64F);
        cv::Mat JoBuf;
        if (releaseObject)
            JoBuf.create(maxPoints * 2, maxPoints * 3, CV_64F);
        cv::Mat errBuf(maxPoints * 2, 1, CV_64F);

        int nparts = solver.nparts;
        int istart = range.start * nimages_total / nparts;
        int iend = range.end * nimages_total / nparts;
        for (int p = range.start; p < range.end; p++)
        {
            solver.U_part[p].setZero();
            solver.ea_part[p].setZero();
        }

        int pos = 0;
        for (int i = 0; i < istart; i++)
            pos += npoints.at<int>(i);

        int p = range.start;
        for (int i = istart; i < iend; i++)
        {
            while (i >= (p + 1) * nimages_total / nparts)
                p++;
            int ni = npoints.at<int>(i);
            int si = NINTRINSIC + i * 6;

            cv::Mat _ri = param.rowRange(si, si + 3);
            cv::Mat _ti = param.rowRange(si + 3, si + 6);

            cv::Mat _Mi = matM.colRange(pos, pos + ni);
            if (releaseObject)
            {
                _Mi = param.rowRange(so, so + ni * 3);
                _Mi = _Mi.reshape(3, 1);
            }
            cv::Mat _mi = m.colRange(pos, pos + ni);

            // Buffers for derivatives
            cv::Mat Ji = JiBuf.rowRange(0, ni * 2);
            Ji.setZero();
            cv::Mat Je = JeBuf.rowRange(0, ni * 2);
            Je.setZero();
            cv::Mat Jo;
            if (releaseObject)
            {
                Jo = JoBuf.rowRange(0, ni * 2).colRange(0, ni * 3);
                Jo.setZero();
            }
            cv::Mat err = errBuf.rowRange(0, ni * 2);
            cv::Mat _mp = err.reshape(2, 1);

            cv::Mat _dpdr, _dpdt, _dpdf, _dpdc, _dpdk, _dpdo;

            // Allocate contiguous buffers for Jacobians
            _dpdr.create(ni * 2, 3, CV_64F);
            _dpdt.create(ni * 2, 3, CV_64F);
            _dpdk.create(ni * 2, NINTRINSIC - 4, CV_64F);

            if (!(flags & cv::CALIB_FIX_FOCAL_LENGTH))
                _dpdf.create(ni * 2, 2, CV_64F);
            if (!(flags & cv::CALIB_FIX_PRINCIPAL_POINT))
                _dpdc.create(ni * 2, 2, CV_64F);
            if (releaseObject)
                _dpdo.create(ni * 2, ni * 3, CV_64F);

            cv::projectPoints(_Mi, _ri, _ti, intrin, dist, _mp,
                              _dpdr, _dpdt,
                              _dpdf.empty() ? cv::noArray() : _dpdf,
                              _dpdc.empty() ? cv::noArray() : _dpdc,
                              _dpdk,
                              _dpdo.empty() ? cv::noArray() : _dpdo,
                              (flags & cv::CALIB_FIX_ASPECT_RATIO) ? aspectRatio : 0.);

            // Copy Jacobians from projectPoints buffers to solver blocks
            _dpdr.copyTo(Je.colRange(0, 3));
            _dpdt.copyTo(Je.colRange(3, 6));

            if (!_dpdf.empty())
            {
                if (flags & cv::CALIB_FIX_ASPECT_RATIO)
                {
                    cv::Mat dpdf_fx = _dpdf.col(0);
                    cv::Mat dpdf_fy = _dpdf.col(1);
                    cv::scaleAdd(dpdf_fx, aspectRatio, dpdf_fy, dpdf_fy);
                }
                _dpdf.copyTo(Ji.colRange(0, 2));
            }
            if (!_dpdc.empty())
                _dpdc.copyTo(Ji.colRange(2, 4));

            _dpdk.copyTo(Ji.colRange(4, NINTRINSIC));

            if (!_dpdo.empty())
                _dpdo.copyTo(Jo);

            cv::subtract(_mp, _mi, _mp);
            solver.error_img[i] = cv::norm(err, cv::NORM_L2SQR);
            if (weights.active)
                weightRows(weights, pos, err, Ji, Je, Jo);

            // Accumulate V and eb blocks (per-image)
            solver.V[i] = Je.t() * Je;
            solver.eb[i] = Je.t() * err;
            cv::Mat JitJe = Ji.t() * Je;
            JitJe.copyTo(solver.W[i].rowRange(0, NINTRINSIC));

            if (releaseObject)
            {
                cv::Mat JotJe = Jo.t() * Je;
                JotJe.copyTo(solver.W[i].rowRange(NINTRINSIC, NINTRINSIC + Jo.cols));
            }

            // Accumulate U and ea blocks (shared parameters)
            cv::Mat& Ui = solver.U_part[p];
            cv::Mat& eai = solver.ea_part[p];
            Ui(cv::Rect(0, 0, NINTRINSIC, NINTRINSIC)) += Ji.t() * Ji;
            eai.rowRange(0, NINTRINSIC) += Ji.t() * err;

            if (releaseObject)
            {
                cv::Mat JitJo = Ji.t() * Jo;
                Ui(cv::Rect(NINTRINSIC, 0, Jo.cols, NINTRINSIC)) += JitJo;
                Ui(cv::Rect(0, NINTRINSIC, NINTRINSIC, Jo.cols)) += JitJo.t();
                Ui(cv::Rect(NINTRINSIC, NINTRINSIC, Jo.cols, Jo.cols)) += Jo.t() * Jo;
                eai.rowRange(NINTRINSIC, NINTRINSIC + Jo.cols) += Jo.t() * err;
            }

            pos += ni;
        }
    }

private:
    SchurLMSolver& solver;
    const cv::Mat& matM;
    const cv::Mat& m;
    const cv::Mat& npoints;
    const cv::Mat& param;
    int flags;
    double aspectRatio;
    int NINTRINSIC;
    bool releaseObject;
    int maxPoints;
    const CalibWeights& weights;
};

} // anonymous namespace


/*
    This is straight-forward port v3 of Matlab calibration engine by Jean-Yves Bouguet
    that is (in a large extent) based on the paper:
    Z. Zhang. "A flexible new technique for camera calibration".
    IEEE Transactions on Pattern Analysis and Machine Intelligence, 22(11):1330-1334, 2000.
    The 1st initial port was done by Valery Mosyagin.
*/

namespace cv {

static void initIntrinsicParams2D( const Mat& objectPoints,
                         const Mat& imagePoints, const Mat& npoints,
                         Size imageSize, OutputArray cameraMatrix,
                         double aspectRatio )
{
    CV_Assert(npoints.type() == CV_32SC1 && (npoints.rows == 1 || npoints.cols == 1) && npoints.isContinuous());
    int nimages = npoints.rows + npoints.cols - 1;

    CV_Assert( objectPoints.type() == CV_32FC3 ||
               objectPoints.type() == CV_64FC3 );
    CV_Assert( imagePoints.type() == CV_32FC2 ||
               imagePoints.type() == CV_64FC2 );

    if( objectPoints.rows != 1 || imagePoints.rows != 1 )
        CV_Error( cv::Error::StsBadSize, "object points and image points must be a single-row matrices" );

    Mat_<double> matA(2*nimages, 2);
    Mat_<double> matb(2*nimages, 1, CV_64F );
    double fx, fy, cx, cy;
    cx = (!imageSize.width ) ? 0.5 : (imageSize.width - 1)*0.5;
    cy = (!imageSize.height) ? 0.5 : (imageSize.height - 1)*0.5;

    // extract vanishing points in order to obtain initial value for the focal length
    int pos = 0;
    for(int i = 0; i < nimages; i++ )
    {
        int ni = npoints.at<int>(i);
        Mat matM = objectPoints.colRange(pos, pos + ni);
        Mat _m = imagePoints.colRange(pos, pos + ni);
        pos += ni;

        Matx33d H;
        Mat matH0 = findHomography(matM, _m);
        CV_Assert(matH0.size() == Size(3, 3));
        matH0.convertTo(H, CV_64F);

        H(0, 0) -= H(2, 0)*cx; H(0, 1) -= H(2, 1)*cx; H(0, 2) -= H(2, 2)*cx;
        H(1, 0) -= H(2, 0)*cy; H(1, 1) -= H(2, 1)*cy; H(1, 2) -= H(2, 2)*cy;

        Vec3d h, v, d1, d2;
        Vec4d n;
        for(int j = 0; j < 3; j++ )
        {
            double t0 = H(j, 0), t1 = H(j, 1);
            h[j] = t0; v[j] = t1;
            d1[j] = (t0 + t1)*0.5;
            d2[j] = (t0 - t1)*0.5;
            n[0] += t0*t0; n[1] += t1*t1;
            n[2] += d1[j]*d1[j]; n[3] += d2[j]*d2[j];
        }

        for(int j = 0; j < 4; j++ )
            n[j] = 1./std::sqrt(n[j]);

        for(int j = 0; j < 3; j++ )
        {
            h[j] *= n[0]; v[j] *= n[1];
            d1[j] *= n[2]; d2[j] *= n[3];
        }

        matA(i*2+0, 0) = h[0]*v[0];   matA(i*2+0, 1) = h[1]*v[1];
        matA(i*2+1, 0) = d1[0]*d2[0]; matA(i*2+1, 1) = d1[1]*d2[1];
        matb(i*2+0) = -h[2]*v[2];
        matb(i*2+1) = -d1[2]*d2[2];
    }

    Vec2d f;
    solve(matA, matb, f, DECOMP_NORMAL + DECOMP_SVD);
    fx = std::sqrt(fabs(1./f[0]));
    fy = std::sqrt(fabs(1./f[1]));
    if( aspectRatio != 0 )
    {
        double tf = (fx + fy)/(aspectRatio + 1.);
        fx = aspectRatio*tf;
        fy = tf;
    }
    Matx33d(fx,  0, cx,
             0, fy, cy,
             0,  0,  1).copyTo(cameraMatrix);
}

static void subMatrix(const Mat& src, Mat& dst,
                      const std::vector<uchar>& cols,
                      const std::vector<uchar>& rows)
{
    CV_Assert(src.type() == CV_64F && dst.type() == CV_64F);
    int m = (int)rows.size(), n = (int)cols.size();
    int i1 = 0, j1 = 0;
    for(int i = 0; i < m; i++)
    {
        if(rows[i])
        {
            const double* srcptr = src.ptr<double>(i);
            double* dstptr = dst.ptr<double>(i1++);

            if(n > 0)
            {
                const uchar* colsdata = cols.data();
                for(int j = j1 = 0; j < n; j++)
                {
                    if(colsdata[j])
                        dstptr[j1++] = srcptr[j];
                }
            }
        }
    }
}

/*
 T his is straight-forward port v3 of Matlab calibration engine by Jean-Yves Bouguet                *
 that is (in a large extent) based on the paper:
 Z. Zhang. "A flexible new technique for camera calibration".
 IEEE Transactions on Pattern Analysis and Machine Intelligence, 22(11):1330-1334, 2000.
 The 1st initial port was done by Valery Mosyagin.
 */
static double calibrateCameraInternalBouguet( const Mat& objectPoints,
                                              const Mat& imagePoints, const Mat& npoints,
                                              Size imageSize, int iFixedPoint, Mat& cameraMatrix, Mat& distCoeffs,
                                              Mat rvecs, Mat tvecs, Mat newObjPoints, Mat stdDevs,
                                              Mat perViewErr, int flags, const TermCriteria& termCrit,
                                              const CalibWeights& weights = CalibWeights() )
{
    int NINTRINSIC = CALIB_NINTRINSIC;

    double aspectRatio = 0.;
    int nimages = npoints.checkVector(1, CV_32S);
    CV_Assert(nimages >= 1);
    int ndistCoeffs = (int)distCoeffs.total();
    bool releaseObject = iFixedPoint > 0 && iFixedPoint < npoints.at<int>(0) - 1;

    // 0. check the parameters & allocate buffers
    if( imageSize.width <= 0 || imageSize.height <= 0 )
        CV_Error( cv::Error::StsOutOfRange, "image width and height must be positive" );

    if(flags & CALIB_TILTED_MODEL)
    {
        //when the tilted sensor model is used the distortion coefficients matrix must have 14 parameters
        if (ndistCoeffs != 14)
            CV_Error( cv::Error::StsBadArg, "The tilted sensor model must have 14 parameters in the distortion matrix" );
    }
    else
    {
        //when the thin prism model is used the distortion coefficients matrix must have 12 parameters
        if(flags & CALIB_THIN_PRISM_MODEL)
            if (ndistCoeffs != 12)
                CV_Error( cv::Error::StsBadArg, "Thin prism model must have 12 parameters in the distortion matrix" );
    }

    if( !rvecs.empty() )
    {
        int cn = rvecs.channels();
        CV_Assert(rvecs.depth() == CV_32F || rvecs.depth() == CV_64F);
        CV_Assert((rvecs.rows == nimages && (rvecs.cols*cn == 3 || rvecs.cols*cn == 3)) ||
                  (rvecs.rows == 1 && rvecs.cols == nimages && cn == 3));
    }

    if( !tvecs.empty() )
    {
        int cn = tvecs.channels();
        CV_Assert(tvecs.depth() == CV_32F || tvecs.depth() == CV_64F);
        CV_Assert((tvecs.rows == nimages && tvecs.cols*cn == 3) ||
                  (tvecs.rows == 1 && tvecs.cols == nimages && cn == 3));
    }

    CV_Assert(cameraMatrix.type() == CV_32F || cameraMatrix.type() == CV_64F);
    CV_Assert(cameraMatrix.rows == 3 && cameraMatrix.cols == 3);

    CV_Assert(distCoeffs.type() == CV_32F || distCoeffs.type() == CV_64F);
    CV_Assert(distCoeffs.rows == 1 || distCoeffs.cols == 1);
    CV_Assert(ndistCoeffs == 4 || ndistCoeffs == 5 || ndistCoeffs == 8 ||
              ndistCoeffs == 12 || ndistCoeffs == 14);

    int total = 0, maxPoints = 0;
    for(int i = 0; i < nimages; i++ )
    {
        int ni = npoints.at<int>(i);
        if( ni < 4 )
        {
            CV_Error_( cv::Error::StsOutOfRange, ("The number of points in the view #%d is < 4", i));
        }
        maxPoints = MAX( maxPoints, ni );
        total += ni;
    }

    if( !newObjPoints.empty() )
    {
        int cn = newObjPoints.channels();
        CV_Assert(newObjPoints.depth() == CV_32F || newObjPoints.depth() == CV_64F);
        CV_Assert((newObjPoints.rows == maxPoints && newObjPoints.cols*cn == 3) ||
                  (newObjPoints.rows == 1 && newObjPoints.cols == maxPoints && cn == 3));
    }

    if( !stdDevs.empty() )
    {
        int cn = stdDevs.channels();
        CV_Assert(stdDevs.depth() == CV_32F || stdDevs.depth() == CV_64F);
        int nstddev = nimages*6 + NINTRINSIC + (releaseObject ? maxPoints*3 : 0);

        CV_Assert((stdDevs.rows == nstddev && stdDevs.cols*cn == 1) ||
                  (stdDevs.rows == 1 && stdDevs.cols == nstddev && cn == 1));
    }

    Mat matM( 1, total, CV_64FC3 );
    Mat _m( 1, total, CV_64FC2 );
    Mat allErrors(1, total, CV_64FC2);

    if(objectPoints.channels() == 3)
        objectPoints.convertTo(matM, CV_64F);
    else
        convertPointsToHomogeneous(objectPoints, matM, CV_64F);

    if(imagePoints.channels() == 2)
        imagePoints.convertTo(_m, CV_64F);
    else
        convertPointsFromHomogeneous(imagePoints, _m, CV_64F);

    int nparams = NINTRINSIC + nimages*6;
    if( releaseObject )
        nparams += maxPoints * 3;

    std::vector<double> k(14, 0.0);
    Mat _k( distCoeffs.rows, distCoeffs.cols, CV_64F, k.data());
    if( distCoeffs.total() < 8 )
    {
        if( distCoeffs.total() < 5 )
            flags |= CALIB_FIX_K3;
        flags |= CALIB_FIX_K4 | CALIB_FIX_K5 | CALIB_FIX_K6;
    }
    const double minValidAspectRatio = 0.01;
    const double maxValidAspectRatio = 100.0;

    Matx33d A;
    cameraMatrix.convertTo(A, CV_64F);

    // 1. initialize intrinsic parameters & LM solver
    if( flags & CALIB_USE_INTRINSIC_GUESS )
    {
        if( A(0, 0) <= 0 || A(1, 1) <= 0 )
            CV_Error( cv::Error::StsOutOfRange, "Focal length (fx and fy) must be positive" );
        if( A(0, 2) < 0 || A(0, 2) >= imageSize.width ||
            A(1, 2) < 0 || A(1, 2) >= imageSize.height )
            CV_Error( cv::Error::StsOutOfRange, "Principal point must be within the image" );
        if( fabs(A(0, 1)) > 1e-5 )
            CV_Error( cv::Error::StsOutOfRange, "Non-zero skew is not supported by the function" );
        if( fabs(A(1, 0)) > 1e-5 || fabs(A(2, 0)) > 1e-5 ||
            fabs(A(2, 1)) > 1e-5 || fabs(A(2,2)-1) > 1e-5 )
            CV_Error( cv::Error::StsOutOfRange,
                "The intrinsic matrix must have [fx 0 cx; 0 fy cy; 0 0 1] shape" );
        A(0, 1) = A(1, 0) = A(2, 0) = A(2, 1) = 0.;
        A(2, 2) = 1.;

        if( flags & CALIB_FIX_ASPECT_RATIO )
        {
            aspectRatio = A(0, 0)/A(1, 1);

            if( aspectRatio < minValidAspectRatio || aspectRatio > maxValidAspectRatio )
                CV_Error( cv::Error::StsOutOfRange,
                    "The specified aspect ratio (= cameraMatrix[0][0] / cameraMatrix[1][1]) is incorrect" );
        }
        distCoeffs.convertTo(_k, CV_64F);
    }
    else
    {
        Scalar mean, sdv;
        meanStdDev(matM, mean, sdv);
        if( fabs(mean[2]) > 1e-5 || fabs(sdv[2]) > 1e-5 )
            CV_Error( cv::Error::StsBadArg,
            "For non-planar calibration rigs the initial intrinsic matrix must be specified" );
        for(int i = 0; i < total; i++ )
            matM.at<Point3d>(i).z = 0.;

        if( flags & CALIB_FIX_ASPECT_RATIO )
        {
            aspectRatio = A(0, 0);
            aspectRatio /= A(1, 1);
            if( aspectRatio < minValidAspectRatio || aspectRatio > maxValidAspectRatio )
                CV_Error( cv::Error::StsOutOfRange,
                    "The specified aspect ratio (= cameraMatrix[0][0] / cameraMatrix[1][1]) is incorrect" );
        }
        initIntrinsicParams2D( matM, _m, npoints, imageSize, A, aspectRatio );
    }

    //std::cout << "A0: " << A << std::endl;
    //std::cout << "dist0:" << _k << std::endl;

    std::vector<double> param(nparams, 0.0);
    Mat paramM = Mat(param, false).reshape(1, nparams);
    std::vector<uchar> mask(nparams, (uchar)1);

    int solveMethod = DECOMP_EIG;

    if(flags & CALIB_USE_LU) {
        solveMethod = DECOMP_LU;
    }
    else if(flags & CALIB_USE_QR) {
        solveMethod = DECOMP_QR;
    }

    param[0] = A(0, 0); param[1] = A(1, 1); param[2] = A(0, 2); param[3] = A(1, 2);
    std::copy(k.begin(), k.end(), param.begin() + 4);

    if(flags & CALIB_FIX_ASPECT_RATIO)
        mask[0] = 0;
    if( flags & CALIB_FIX_FOCAL_LENGTH )
        mask[0] = mask[1] = 0;
    if( flags & CALIB_FIX_PRINCIPAL_POINT )
        mask[2] = mask[3] = 0;
    if( flags & CALIB_ZERO_TANGENT_DIST )
    {
        param[6] = param[7] = 0;
        mask[6] = mask[7] = 0;
    }
    if( !(flags & CALIB_RATIONAL_MODEL) )
        flags |= CALIB_FIX_K4 + CALIB_FIX_K5 + CALIB_FIX_K6;
    if( !(flags & CALIB_THIN_PRISM_MODEL))
        flags |= CALIB_FIX_S1_S2_S3_S4;
    if( !(flags & CALIB_TILTED_MODEL))
        flags |= CALIB_FIX_TAUX_TAUY;

    mask[ 4] = !(flags & CALIB_FIX_K1);
    mask[ 5] = !(flags & CALIB_FIX_K2);
    if( flags & CALIB_FIX_TANGENT_DIST )
        mask[6]  = mask[7]  = 0;
    mask[ 8] = !(flags & CALIB_FIX_K3);
    mask[ 9] = !(flags & CALIB_FIX_K4);
    mask[10] = !(flags & CALIB_FIX_K5);
    mask[11] = !(flags & CALIB_FIX_K6);

    if(flags & CALIB_FIX_S1_S2_S3_S4)
    {
        mask[12] = 0;
        mask[13] = 0;
        mask[14] = 0;
        mask[15] = 0;
    }
    if(flags & CALIB_FIX_TAUX_TAUY)
        mask[16] = mask[17] = 0;

    if(releaseObject)
    {
        // copy object points
        int s = NINTRINSIC + nimages * 6;

        std::copy( matM.ptr<double>(), matM.ptr<double>( 0, maxPoints - 1 ) + 3,
                   param.begin() + NINTRINSIC + nimages * 6 );

        // fix points
        mask[s + 0] = 0;
        mask[s + 1] = 0;
        mask[s + 2] = 0;
        mask[s + iFixedPoint * 3 + 0] = 0;
        mask[s + iFixedPoint * 3 + 1] = 0;
        mask[s + iFixedPoint * 3 + 2] = 0;
        mask[nparams - 1] = 0;
    }

    int nparams_nz = countNonZero(mask);
    int nresiduals = weightedResiduals(weights, total);

    if (nparams_nz >= nresiduals)
        CV_Error_(Error::StsBadArg,
                  ("There should be less vars to optimize (having %d) than the number of residuals (%d)", nparams_nz, nresiduals));

    // 2. initialize extrinsic parameters
    for(int i = 0, pos = 0; i < nimages; i++ )
    {
        int ni = npoints.at<int>(i);

        int s = NINTRINSIC + i*6;
        Mat _ri = paramM.rowRange(s, s + 3);
        Mat _ti = paramM.rowRange(s + 3, s + 6);

        Mat _Mi = matM.colRange(pos, pos + ni);
        Mat _mi = _m.colRange(pos, pos + ni);

        solvePnP(_Mi, _mi, A, _k, _ri, _ti, false);

        pos += ni;
    }

    //std::cout << "single camera calib. param before LM: " << param0.t() << "\n";
    //std::cout << "single camera calib. mask: " << mask0.t() << "\n";

    // 3. run the optimization

    Mat errBuf( maxPoints*2, 1, CV_64FC1 );
    Mat JiBuf ( maxPoints*2, NINTRINSIC, CV_64FC1, Scalar(0));
    Mat JeBuf ( maxPoints*2, 6, CV_64FC1 );
    Mat JoBuf;
    if (releaseObject)
        JoBuf = Mat( maxPoints*2, maxPoints*3, CV_64FC1);

    double plainErr = 0;
    auto cameraCalcJErr = [&, npoints, nimages, flags, releaseObject, nparams, maxPoints, NINTRINSIC]
                          (InputOutputArray _param, OutputArray _JtErr, OutputArray _JtJ, double& errnorm) -> bool
    {
        bool optimizeObjPoints = releaseObject;

        Mat_<double> param_m = _param.getMat();
        param_m = param_m.reshape(1, std::max(param_m.rows, param_m.cols));

        if( flags & CALIB_FIX_ASPECT_RATIO )
        {
            param_m(0) = param_m(1)*aspectRatio;
        }

        double fx = param_m(0), fy = param_m(1), cx = param_m(2), cy = param_m(3);
        Matx33d intrin(fx,  0, cx,
                        0, fy, cy,
                        0,  0,  1);
        Mat dist = param_m.rowRange(4, 4+14);

        bool calcJ = !_JtErr.empty() && !_JtJ.empty();
        Mat JtErr, JtJ;
        if (calcJ)
        {
            JtErr = _JtErr.getMat();
            JtJ   = _JtJ.getMat();
            JtJ.setZero();
            JtErr.setZero();
        }

        double reprojErr = 0;
        plainErr = 0;

        int so = NINTRINSIC + nimages * 6;
        int pos = 0;
        for( int i = 0; i < nimages; i++ )
        {
            int si = NINTRINSIC + i * 6;

            int ni = npoints.at<int>(i);
            Mat _ri = param_m.rowRange(si, si + 3);
            Mat _ti = param_m.rowRange(si + 3, si + 6);

            Mat _Mi = matM.colRange(pos, pos + ni);
            if( optimizeObjPoints )
            {
                _Mi = param_m.rowRange(so, so + ni * 3);
                _Mi = _Mi.reshape(3, 1);
            }
            Mat _mi = _m.colRange(pos, pos + ni);
            Mat _me = allErrors.colRange(pos, pos + ni);

            Mat Jo;
            if (optimizeObjPoints)
                Jo = JoBuf(Range(0, ni*2), Range(0, ni*3));

            Mat Je  = JeBuf.rowRange(0, ni*2);
            Mat Ji  = JiBuf.rowRange(0, ni*2);
            Mat err = errBuf.rowRange(0, ni*2);
            Mat _mp = err.reshape(2, 1);

            if( calcJ )
            {
                Mat _dpdr = Je.colRange(0, 3);
                Mat _dpdt = Je.colRange(3, 6);
                Mat _dpdf = (flags & CALIB_FIX_FOCAL_LENGTH) ? Mat() : Ji.colRange(0, 2);
                Mat _dpdc = (flags & CALIB_FIX_PRINCIPAL_POINT) ? Mat() : Ji.colRange(2, 4);
                Mat _dpdk = Ji.colRange(4, NINTRINSIC);
                Mat _dpdo = Jo.empty() ? Mat() : Jo.colRange(0, ni * 3);

                projectPoints(_Mi, _ri, _ti, intrin, dist, _mp, _dpdr, _dpdt,
                              (_dpdf.empty() ? noArray() : _dpdf),
                              (_dpdc.empty() ? noArray() : _dpdc),
                              _dpdk, (_dpdo.empty() ? noArray() : _dpdo),
                              (flags & CALIB_FIX_ASPECT_RATIO) ? aspectRatio : 0.);
            }
            else
                projectPoints( _Mi, _ri, _ti, intrin, dist, _mp);

            subtract( _mp, _mi, _mp );
            _mp.copyTo(_me);

            double viewErr = norm(err, NORM_L2SQR);
            double viewCost = viewErr;
            if( weights.active )
            {
                viewCost = weightedError(weights, pos, err);
                if( calcJ )
                    weightRows(weights, pos, err, Ji, Je, Jo);
            }

            if( calcJ )
            {
                // see HZ: (A6.14) for details on the structure of the Jacobian
                JtJ(Rect(0, 0, NINTRINSIC, NINTRINSIC)) += Ji.t() * Ji;
                JtJ(Rect(si, si, 6, 6)) = Je.t() * Je;
                JtJ(Rect(si,  0, 6, NINTRINSIC)) = Ji.t() * Je;
                if( optimizeObjPoints )
                {
                    JtJ(Rect(so, 0, maxPoints * 3, NINTRINSIC)) += Ji.t() * Jo;
                    JtJ(Rect(so, si, maxPoints * 3, 6)) += Je.t() * Jo;
                    JtJ(Rect(so, so, maxPoints * 3, maxPoints * 3)) += Jo.t() * Jo;
                }

                JtErr.rowRange(0, NINTRINSIC) += Ji.t() * err;
                JtErr.rowRange(si, si + 6) = Je.t() * err;
                if( optimizeObjPoints )
                {
                    JtErr.rowRange(so, nparams) += Jo.t() * err;
                }
            }

            if( !perViewErr.empty() )
                perViewErr.at<double>(i) = std::sqrt(viewErr / ni);

            reprojErr += viewCost;
            plainErr += viewErr;
            pos += ni;
        }

        errnorm = reprojErr;
        return true;
    };

    LevMarq solver(param, cameraCalcJErr,
                   LevMarq::Settings()
                   .setMaxIterations((unsigned int)termCrit.maxCount)
                   .setStepNormTolerance(termCrit.epsilon)
                   .setSmallEnergyTolerance(termCrit.epsilon * termCrit.epsilon),
                   mask, MatrixType::AUTO, VariableType::LINEAR, /* LtoR */ false, solveMethod);
    // geodesic is not supported for normal callbacks
    solver.optimize();

    // If solver failed or last LM iteration was not successful,
    // then the last calculated perViewErr can be wrong & should be recalculated
    Mat JtErr, JtJ, JtJinv, JtJN;
    double reprojErr = 0;
    if (!stdDevs.empty())
    {
        JtErr = Mat(nparams, 1, CV_64F);
        JtJ = Mat(nparams, nparams, CV_64F);
        JtErr.setZero();
        JtJ.setZero();
    }

    cameraCalcJErr(param, JtErr, JtJ, reprojErr);
    reprojErr = plainErr;

    if (!stdDevs.empty())
    {
        JtJN.create(nparams_nz, nparams_nz, CV_64F);

        subMatrix(JtJ, JtJN, mask, mask);
        completeSymm(JtJN, false);
        //TODO: try DECOMP_CHOLESKY maybe?
        cv::invert(JtJN, JtJinv, DECOMP_EIG);
        // an explanation of that denominator correction can be found here:
        // R. Hartley, A. Zisserman, Multiple View Geometry in Computer Vision, 2004, section 5.1.3, page 134
        // see the discussion for more details: https://github.com/opencv/opencv/pull/22992
        double sqErr = weights.active ? weightedError(weights, 0, allErrors, true) : norm(allErrors, NORM_L2SQR);
        double sigma2 = sqErr / (nresiduals - nparams_nz);
        int j = 0;
        for ( int s = 0; s < nparams; s++ )
        {
            stdDevs.at<double>(s) = mask[s] ? std::sqrt(JtJinv.at<double>(j, j) * sigma2) : 0.0;
            if( mask[s] )
                j++;
        }
    }

    // 4. store the results
    A = Matx33d(param[0], 0, param[2], 0, param[1], param[3], 0, 0, 1);
    A.convertTo(cameraMatrix, cameraMatrix.type());
    _k = Mat(distCoeffs.size(), CV_64F, param.data() + 4);
    _k.convertTo(distCoeffs, distCoeffs.type());

    if( !newObjPoints.empty() && releaseObject )
    {
        int s = NINTRINSIC + nimages * 6;
        Mat _Mi = paramM.rowRange(s, s + maxPoints * 3);
        _Mi.reshape(3, 1).convertTo(newObjPoints, newObjPoints.type());
    }

    for(int i = 0; i < nimages; i++ )
    {
        if( !rvecs.empty() )
        {
            Mat src = Mat(3, 1, CV_64F, param.data() + NINTRINSIC + i*6);
            if( rvecs.rows == nimages && rvecs.cols*rvecs.channels() == 9 )
            {
                Mat dst(3, 3, rvecs.depth(), rvecs.ptr(i));
                Rodrigues(src, A);
                A.convertTo(dst, dst.type());
            }
            else
            {
                Mat dst(3, 1, rvecs.depth(), rvecs.rows == 1 ?
                    rvecs.data + i*rvecs.elemSize() : rvecs.ptr(i));
                src.convertTo(dst, dst.type());
            }
        }
        if( !tvecs.empty() )
        {
            Mat src(3, 1, CV_64F, param.data() + NINTRINSIC + i*6 + 3);
            Mat dst(3, 1, tvecs.depth(), tvecs.rows == 1 ?
                    tvecs.data + i*tvecs.elemSize() : tvecs.ptr(i));
            src.convertTo(dst, dst.type());
        }
    }

    return std::sqrt(reprojErr/total);
}

static double calibrateCameraInternalSchur( const Mat& objectPoints,
                                       const Mat& imagePoints, const Mat& npoints,
                                       Size imageSize, int iFixedPoint, Mat& cameraMatrix, Mat& distCoeffs,
                                       Mat rvecs, Mat tvecs, Mat newObjPoints, Mat stdDevs,
                                       Mat perViewErr, int flags, const TermCriteria& termCrit,
                                       const CalibWeights& weights = CalibWeights() )
{
    int NINTRINSIC = CALIB_NINTRINSIC;
    double reprojErr = 0;

    double aspectRatio = 0.;
    int nimages = npoints.checkVector(1, CV_32S);
    CV_Assert(nimages >= 1);
    int ndistCoeffs = (int)distCoeffs.total();
    bool releaseObject = iFixedPoint > 0 && iFixedPoint < npoints.at<int>(0) - 1;

    // 0. check the parameters & allocate buffers
    if (imageSize.width <= 0 || imageSize.height <= 0)
    {
        CV_Error(cv::Error::StsOutOfRange, "image width and height must be positive");
    }

    if (flags & CALIB_TILTED_MODEL)
    {
        // when the tilted sensor model is used the distortion coefficients matrix must have 14 parameters
        if (ndistCoeffs != 14)
        {
            CV_Error(cv::Error::StsBadArg, "The tilted sensor model must have 14 parameters");
        }
    }
    else
    {
        // when the thin prism model is used the distortion coefficients matrix must have 12 parameters
        if (flags & CALIB_THIN_PRISM_MODEL)
        {
            if (ndistCoeffs != 12)
            {
                CV_Error(cv::Error::StsBadArg, "Thin prism model must have 12 parameters");
            }
        }
    }

    if (!rvecs.empty())
    {
        int cn = rvecs.channels();
        CV_Assert(rvecs.depth() == CV_32F || rvecs.depth() == CV_64F);
        CV_Assert((rvecs.rows == nimages && (rvecs.cols * cn == 3)) ||
                  (rvecs.rows == 1 && rvecs.cols == nimages && cn == 3));
    }

    if (!tvecs.empty())
    {
        int cn = tvecs.channels();
        CV_Assert(tvecs.depth() == CV_32F || tvecs.depth() == CV_64F);
        CV_Assert((tvecs.rows == nimages && tvecs.cols * cn == 3) ||
                  (tvecs.rows == 1 && tvecs.cols == nimages && cn == 3));
    }

    CV_Assert(cameraMatrix.type() == CV_32F || cameraMatrix.type() == CV_64F);
    CV_Assert(cameraMatrix.rows == 3 && cameraMatrix.cols == 3);

    CV_Assert(distCoeffs.type() == CV_32F || distCoeffs.type() == CV_64F);
    CV_Assert(distCoeffs.rows == 1 || distCoeffs.cols == 1);
    CV_Assert(ndistCoeffs == 4 || ndistCoeffs == 5 || ndistCoeffs == 8 ||
              ndistCoeffs == 12 || ndistCoeffs == 14);

    int total = 0, maxPoints = 0;
    for(int i = 0; i < nimages; i++ )
    {
        int ni = npoints.at<int>(i);
        if( ni < 4 )
        {
            CV_Error_( cv::Error::StsOutOfRange, ("The number of points in the view #%d is < 4", i));
        }
        maxPoints = MAX( maxPoints, ni );
        total += ni;
    }

    if( !newObjPoints.empty() )
    {
        int cn = newObjPoints.channels();
        CV_Assert(newObjPoints.depth() == CV_32F || newObjPoints.depth() == CV_64F);
        CV_Assert((newObjPoints.rows == maxPoints && newObjPoints.cols*cn == 3) ||
                  (newObjPoints.rows == 1 && newObjPoints.cols == maxPoints && cn == 3));
    }

    if( !stdDevs.empty() )
    {
        int cn = stdDevs.channels();
        CV_Assert(stdDevs.depth() == CV_32F || stdDevs.depth() == CV_64F);
        int nstddev = nimages*6 + NINTRINSIC + (releaseObject ? maxPoints*3 : 0);

        CV_Assert((stdDevs.rows == nstddev && stdDevs.cols*cn == 1) ||
                  (stdDevs.rows == 1 && stdDevs.cols == nstddev && cn == 1));
    }

    Mat matM( 1, total, CV_64FC3 );
    Mat _m( 1, total, CV_64FC2 );
    Mat allErrors(1, total, CV_64FC2);

    if (objectPoints.channels() == 3)
    {
        objectPoints.convertTo(matM, CV_64F);
    }else
    {
        convertPointsToHomogeneous(objectPoints, matM);
        matM.convertTo(matM, CV_64F);
    }

    if (imagePoints.channels() == 2)
    {
        imagePoints.convertTo(_m, CV_64F);
    }else
    {
        convertPointsFromHomogeneous(imagePoints, _m);
        _m.convertTo(_m, CV_64F);
    }

    int nparams = NINTRINSIC + nimages*6;
    if( releaseObject )
        nparams += maxPoints * 3;

    std::vector<double> k(14, 0.0);
    Mat _k( distCoeffs.rows, distCoeffs.cols, CV_64F, k.data());
    if( distCoeffs.total() < 8 )
    {
        if( distCoeffs.total() < 5 )
            flags |= CALIB_FIX_K3;
        flags |= CALIB_FIX_K4 | CALIB_FIX_K5 | CALIB_FIX_K6;
    }
    const double minValidAspectRatio = 0.01;
    const double maxValidAspectRatio = 100.0;

    Matx33d A;
    cameraMatrix.convertTo(A, CV_64F);

    // 1. initialize intrinsic parameters & LM solver
    if( flags & CALIB_USE_INTRINSIC_GUESS )
    {
        if( A(0, 0) <= 0 || A(1, 1) <= 0 )
            CV_Error( cv::Error::StsOutOfRange, "Focal length (fx and fy) must be positive" );
        if( A(0, 2) < 0 || A(0, 2) >= imageSize.width ||
            A(1, 2) < 0 || A(1, 2) >= imageSize.height )
            CV_Error( cv::Error::StsOutOfRange, "Principal point must be within the image" );
        if( fabs(A(0, 1)) > 1e-5 )
            CV_Error( cv::Error::StsOutOfRange, "Non-zero skew is not supported by the function" );
        if( fabs(A(1, 0)) > 1e-5 || fabs(A(2, 0)) > 1e-5 ||
            fabs(A(2, 1)) > 1e-5 || fabs(A(2,2)-1) > 1e-5 )
            CV_Error( cv::Error::StsOutOfRange,
                "The intrinsic matrix must have [fx 0 cx; 0 fy cy; 0 0 1] shape" );
        A(0, 1) = A(1, 0) = A(2, 0) = A(2, 1) = 0.;
        A(2, 2) = 1.;

        if (flags & CALIB_FIX_ASPECT_RATIO)
        {
            aspectRatio = A(0, 0) / A(1, 1);
            if (aspectRatio < minValidAspectRatio || aspectRatio > maxValidAspectRatio)
            {
                CV_Error(cv::Error::StsOutOfRange,
                    "The specified aspect ratio (= cameraMatrix[0][0] / cameraMatrix[1][1]) is incorrect");
            }
        }
        distCoeffs.convertTo(_k, CV_64F);
    }else
    {
        Scalar mean, sdv;
        meanStdDev(matM, mean, sdv);
        if (fabs(mean[2]) > 1e-5 || fabs(sdv[2]) > 1e-5)
        {
            CV_Error(cv::Error::StsBadArg,
            "For non-planar calibration rigs the initial intrinsic matrix must be specified");
        }
        for (int i = 0; i < total; i++)
        {
            matM.at<Point3d>(i).z = 0.;
        }

        if (flags & CALIB_FIX_ASPECT_RATIO)
        {
            aspectRatio = A(0, 0);
            aspectRatio /= A(1, 1);
            if (aspectRatio < minValidAspectRatio || aspectRatio > maxValidAspectRatio)
            {
                CV_Error(cv::Error::StsOutOfRange,
                    "The specified aspect ratio (= cameraMatrix[0][0] / cameraMatrix[1][1]) is incorrect");
            }
        }
        initIntrinsicParams2D(matM, _m, npoints, imageSize, A, aspectRatio);
    }

    SchurLMSolver solver;
    solver.init(nimages, NINTRINSIC, releaseObject ? maxPoints : 0, termCrit);
    if (flags & CALIB_USE_LU)
        solver.setSolveMethod(cv::DECOMP_LU);
    else if (flags & CALIB_USE_QR)
        solver.setSolveMethod(cv::DECOMP_QR);

    Mat_<double> param_m(nparams, 1);
    std::vector<uchar> mask_vec(nparams, 1);

    param_m(0) = A(0, 0); param_m(1) = A(1, 1); param_m(2) = A(0, 2); param_m(3) = A(1, 2);
    for (int i = 0; i < 14; i++)
        param_m(4 + i) = k[i];

    if (flags & CALIB_FIX_ASPECT_RATIO)
        mask_vec[0] = 0;
    if (flags & CALIB_FIX_FOCAL_LENGTH)
        mask_vec[0] = mask_vec[1] = 0;
    if (flags & CALIB_FIX_PRINCIPAL_POINT)
        mask_vec[2] = mask_vec[3] = 0;
    if (flags & CALIB_ZERO_TANGENT_DIST)
    {
        param_m(6) = param_m(7) = 0;
        mask_vec[6] = mask_vec[7] = 0;
    }
    if (!(flags & CALIB_RATIONAL_MODEL))
        flags |= CALIB_FIX_K4 + CALIB_FIX_K5 + CALIB_FIX_K6;
    if (!(flags & CALIB_THIN_PRISM_MODEL))
        flags |= CALIB_FIX_S1_S2_S3_S4;
    if (!(flags & CALIB_TILTED_MODEL))
        flags |= CALIB_FIX_TAUX_TAUY;

    mask_vec[4] = !(flags & CALIB_FIX_K1);
    mask_vec[5] = !(flags & CALIB_FIX_K2);
    if (flags & CALIB_FIX_TANGENT_DIST)
        mask_vec[6] = mask_vec[7] = 0;
    mask_vec[8] = !(flags & CALIB_FIX_K3);
    mask_vec[9] = !(flags & CALIB_FIX_K4);
    mask_vec[10] = !(flags & CALIB_FIX_K5);
    mask_vec[11] = !(flags & CALIB_FIX_K6);

    if (flags & CALIB_FIX_S1_S2_S3_S4)
    {
        mask_vec[12] = 0;
        mask_vec[13] = 0;
        mask_vec[14] = 0;
        mask_vec[15] = 0;
    }

    if (flags & CALIB_USE_INTRINSIC_GUESS)
    {
        CV_Assert(nparams == NINTRINSIC + nimages * 6);
    }

    if (flags & CALIB_FIX_ASPECT_RATIO)
    {
        mask_vec[0] = 0;
        if (aspectRatio <= 0)
            CV_Error(Error::StsBadArg, "CALIB_FIX_ASPECT_RATIO is set but aspectRatio is not positive");
    }

    if (flags & CALIB_FIX_TAUX_TAUY)
    {
        mask_vec[16] = mask_vec[17] = 0;
    }

    if (releaseObject)
    {
        int s = NINTRINSIC + nimages * 6;
        std::copy(matM.ptr<double>(), matM.ptr<double>(0, maxPoints - 1) + 3,
                  param_m.ptr<double>() + s);
        mask_vec[s + 0] = 0;
        mask_vec[s + 1] = 0;
        mask_vec[s + 2] = 0;
        mask_vec[s + iFixedPoint * 3 + 0] = 0;
        mask_vec[s + iFixedPoint * 3 + 1] = 0;
        mask_vec[s + iFixedPoint * 3 + 2] = 0;
        mask_vec[nparams - 1] = 0;
    }

    Mat mask(mask_vec);
    int nparams_nz = countNonZero(mask);

    int nresiduals = weightedResiduals(weights, total);
    if (nparams_nz >= nresiduals)
    {
        CV_Error_(Error::StsBadArg,
                  ("There should be less vars to optimize (having %d) than the "
                   "number of residuals (%d)", nparams_nz, nresiduals));
    }

    // 2. initialize extrinsic parameters
    for(int i = 0, pos = 0; i < nimages; i++ )
    {
        int ni = npoints.at<int>(i);

        int s = NINTRINSIC + i*6;
        Mat _ri = param_m.rowRange(s, s + 3);
        Mat _ti = param_m.rowRange(s + 3, s + 6);

        Mat _Mi = matM.colRange(pos, pos + ni);
        Mat _mi = _m.colRange(pos, pos + ni);

        solvePnP(_Mi, _mi, A, _k, _ri, _ti, false);

        pos += ni;
    }

    // 3. run the optimization
    Mat_<double> prev_param = param_m.clone();

    // Compute initial error
    Mat allErrorsBuf(1, total, CV_64FC2);
    reprojErr = 0;
    double cost = 0;
    int so = NINTRINSIC + nimages * 6;
    int pos = 0;
    for (int i = 0; i < nimages; i++)
    {
        int ni = npoints.at<int>(i);
        int si = NINTRINSIC + i * 6;

        Mat _ri = param_m.rowRange(si, si + 3);
        Mat _ti = param_m.rowRange(si + 3, si + 6);

        Mat _Mi = matM.colRange(pos, pos + ni);
        if (releaseObject)
        {
            _Mi = param_m.rowRange(so, so + ni * 3);
            _Mi = _Mi.reshape(3, 1);
        }
        Mat _mi = _m.colRange(pos, pos + ni);
        Mat _me = allErrorsBuf.colRange(pos, pos + ni);

        double fx = param_m(0), fy = param_m(1), cx = param_m(2), cy = param_m(3);
        if (flags & CALIB_FIX_ASPECT_RATIO)
            fx = fy * aspectRatio;
        Matx33d intrin(fx, 0, cx, 0, fy, cy, 0, 0, 1);
        Mat dist = param_m.rowRange(4, 4 + 14);

        projectPoints(_Mi, _ri, _ti, intrin, dist, _me);
        subtract(_me, _mi, _me);

        double viewErr = norm(_me, NORM_L2SQR);
        reprojErr += viewErr;
        cost += weights.active ? weightedError(weights, pos, _me) : viewErr;
        pos += ni;
    }

    bool recomputeFinalErrors = (termCrit.maxCount == 0);
    bool jacobianAtCurrentParams = false;
    if (termCrit.maxCount > 0)
    {
        const auto computeStep = [&solver, &mask]()
        {
            for (;;)
            {
                if (solver.step(mask))
                    return true;
                if (++solver.lambdaLg10 > 16)
                    return false;
            }
        };

        solver.reset();

        parallel_for_(Range(0, solver.nparts),
                      JAccumulator(solver, matM, _m, npoints, param_m,
                                   flags, aspectRatio, NINTRINSIC,
                                   releaseObject, maxPoints, weights));
        solver.reduceGlobal();
        jacobianAtCurrentParams = true;
        // JAccumulator acc(solver, matM, _m, npoints, param_m,
        //                         flags, aspectRatio, NINTRINSIC,
        //                         releaseObject, maxPoints, globalMutex);
        // acc(Range(0, nimages));
        double prevErr = cost;
        if (!computeStep())
        {
            recomputeFinalErrors = true;
        }
        else
        {
            // Apply the initial step
            param_m.copyTo(prev_param);
            // 1. Global parameters (Intrinsics + Objects)
            for (int kk = 0; kk < NINTRINSIC; kk++)
                param_m(kk) -= solver.getGlobalUpdate().at<double>(kk);

            if (releaseObject)
            {
                 int param_obj_start = NINTRINSIC + nimages * 6;
                 int num_obj_params = solver.n_global - NINTRINSIC;
                 for (int kk = 0; kk < num_obj_params; kk++)
                     param_m(param_obj_start + kk) -= solver.getGlobalUpdate().at<double>(NINTRINSIC + kk);
            }
            for (int i = 0; i < nimages; i++)
            {
                int si = NINTRINSIC + i * 6;
                for (int kk = 0; kk < 6; kk++)
                    param_m(si + kk) -= solver.getLocalUpdate(i).at<double>(kk);
            }
        }
        jacobianAtCurrentParams = false;
        for (int iter = 0; !recomputeFinalErrors && iter < termCrit.maxCount; iter++)
        {
            if (flags & CALIB_FIX_ASPECT_RATIO)
            {
                param_m(0) = param_m(1) * aspectRatio;
            }

            reprojErr = 0;
            cost = 0;
            int pos_iter = 0;
            for (int i = 0; i < nimages; i++)
            {
                int ni = npoints.at<int>(i);
                int si = NINTRINSIC + i * 6;

                Mat _ri = param_m.rowRange(si, si + 3);
                Mat _ti = param_m.rowRange(si + 3, si + 6);

                Mat _Mi = matM.colRange(pos_iter, pos_iter + ni);
                if (releaseObject)
                {
                    _Mi = param_m.rowRange(so, so + ni * 3).reshape(3, 1);
                }
                Mat _mi = _m.colRange(pos_iter, pos_iter + ni);
                Mat _me = allErrorsBuf.colRange(pos_iter, pos_iter + ni);

                double fx = param_m(0), fy = param_m(1), cx = param_m(2), cy = param_m(3);
                Matx33d intrin(fx, 0, cx, 0, fy, cy, 0, 0, 1);
                Mat dist = param_m.rowRange(4, 4 + 14);

                projectPoints(_Mi, _ri, _ti, intrin, dist, _me);
                subtract(_me, _mi, _me);

                double viewErr = norm(_me, NORM_L2SQR);
                if (!perViewErr.empty())
                {
                    perViewErr.at<double>(i) = std::sqrt(viewErr / ni);
                }
                reprojErr += viewErr;
                cost += weights.active ? weightedError(weights, pos_iter, _me) : viewErr;
                pos_iter += ni;
            }

            // Accept or reject the step
            if (cost < prevErr)
            {
                // Step accepted
                solver.lambdaLg10 = std::max(solver.lambdaLg10 - 1, -16);
                prevErr = cost;

                // Check convergence BEFORE saving new prev_param
                double paramChange = norm(param_m, prev_param, NORM_L2) /
                                     (norm(prev_param, NORM_L2) + DBL_EPSILON);
                param_m.copyTo(prev_param);
                if (paramChange < termCrit.epsilon)
                {
                    break;
                }

                // Compute new Jacobian at new position
                solver.reset();
                parallel_for_(Range(0, solver.nparts),
                              JAccumulator(solver, matM, _m, npoints, param_m,
                                           flags, aspectRatio, NINTRINSIC,
                                           releaseObject, maxPoints, weights));
                solver.reduceGlobal();
                jacobianAtCurrentParams = true;
            }
            else
            {
                // Step rejected, increase lambda and recompute step
                if (++solver.lambdaLg10 > 16)
                {
                    // Lambda exhausted, restore best params
                    prev_param.copyTo(param_m);
                    recomputeFinalErrors = true;
                    break;
                }

                // Revert params
                prev_param.copyTo(param_m);
            }

            // Compute step (possibly with new lambda)
            if (!computeStep())
            {
                prev_param.copyTo(param_m);
                recomputeFinalErrors = true;
                break;
            }

            // Apply step. Update layouts:
            // deltaGlobal: [Intrinsics (0..NINTRINSIC-1) | Object points (NINTRINSIC..n_global-1)]
            // param_m: [Intrinsics | Extrinsic parameters | Object points]

            // Apply Intrinsics update
            for (int kk = 0; kk < NINTRINSIC; kk++)
            {
                param_m(kk) -= solver.getGlobalUpdate().at<double>(kk);
            }

            // Apply Objects update (if any)
            if (releaseObject)
            {
                 int param_obj_start = NINTRINSIC + nimages * 6;
                 int num_obj_params = solver.n_global - NINTRINSIC;
                 for (int kk = 0; kk < num_obj_params; kk++)
                 {
                     param_m(param_obj_start + kk) -= solver.getGlobalUpdate().at<double>(NINTRINSIC + kk);
                 }
            }

            // Apply Local parameters (Extrinsics)
            for (int i = 0; i < nimages; i++)
            {
                int si = NINTRINSIC + i * 6;
                for (int kk = 0; kk < 6; kk++)
                    param_m(si + kk) -= solver.getLocalUpdate(i).at<double>(kk);
            }
            jacobianAtCurrentParams = false;
        }
        if (!recomputeFinalErrors)
        {
            prev_param.copyTo(param_m);
            recomputeFinalErrors = true;
        }
    }

    if (flags & CALIB_FIX_ASPECT_RATIO)
    {
        param_m(0) = param_m(1) * aspectRatio;
    }

    Mat finalErrorsBuf;
    if (recomputeFinalErrors)
    {
        Mat* errorsPtr = &allErrorsBuf;
        if (!stdDevs.empty())
        {
            finalErrorsBuf.create(1, total, CV_64FC2);
            errorsPtr = &finalErrorsBuf;
        }

        Mat& errors = *errorsPtr;
        reprojErr = 0;
        pos = 0;
        for (int i = 0; i < nimages; i++)
        {
            int ni = npoints.at<int>(i);
            int si = NINTRINSIC + i * 6;

            Mat _ri = param_m.rowRange(si, si + 3);
            Mat _ti = param_m.rowRange(si + 3, si + 6);

            Mat _Mi = matM.colRange(pos, pos + ni);
            if (releaseObject)
            {
                _Mi = param_m.rowRange(so, so + ni * 3).reshape(3, 1);
            }
            Mat _mi = _m.colRange(pos, pos + ni);
            Mat _me = errors.colRange(pos, pos + ni);

            double fx = param_m(0), fy = param_m(1), cx = param_m(2), cy = param_m(3);
            Matx33d intrin(fx, 0, cx, 0, fy, cy, 0, 0, 1);
            Mat dist = param_m.rowRange(4, 4 + 14);

            projectPoints(_Mi, _ri, _ti, intrin, dist, _me);
            subtract(_me, _mi, _me);

            double viewErr = norm(_me, NORM_L2SQR);
            if (!perViewErr.empty())
            {
                perViewErr.at<double>(i) = std::sqrt(viewErr / ni);
            }
            reprojErr += viewErr;
            pos += ni;
        }
    }

    if (!stdDevs.empty())
    {
        if (!jacobianAtCurrentParams)
        {
            solver.reset();
            parallel_for_(Range(0, solver.nparts),
                          JAccumulator(solver, matM, _m, npoints, param_m,
                                       flags, aspectRatio, NINTRINSIC,
                                       releaseObject, maxPoints, weights));
            solver.reduceGlobal();
            jacobianAtCurrentParams = true;
        }
        Mat JtJ = Mat::zeros(nparams, nparams, CV_64F);

        // Manual copy for U to avoid assertion
        Mat srcU = solver.U(Rect(0, 0, NINTRINSIC, NINTRINSIC));
        Mat dstU = JtJ(Rect(0, 0, NINTRINSIC, NINTRINSIC));
        for(int r=0; r<srcU.rows; r++) {
            const double* sptr = srcU.ptr<double>(r);
            double* dptr = dstU.ptr<double>(r);
            for(int c=0; c<srcU.cols; c++) dptr[c] = sptr[c];
        }

        for (int i = 0; i < nimages; i++)
        {
            int si = NINTRINSIC + i * 6;
            // Manual copy for V[i]
            Mat srcV = solver.V[i];
            Mat dstV = JtJ(Rect(si, si, 6, 6));
            for(int r=0; r<srcV.rows; r++) {
                const double* sptr = srcV.ptr<double>(r);
                double* dptr = dstV.ptr<double>(r);
                for(int c=0; c<srcV.cols; c++) dptr[c] = sptr[c];
            }

            Mat srcW = solver.W[i].rowRange(0, NINTRINSIC);
            Mat dstJ = JtJ(Rect(si, 0, 6, NINTRINSIC));

            // Manual copy for W part
            srcW.copyTo(dstJ);
        }

        if (releaseObject)
        {
            int obj_start = NINTRINSIC + nimages * 6;

            // Manual copy for U (extended) parts
            // Top-right block
            Mat srcU_tr = solver.U(Rect(NINTRINSIC, 0, maxPoints * 3, NINTRINSIC));
            Mat dstU_tr = JtJ(Rect(obj_start, 0, maxPoints * 3, NINTRINSIC));
            srcU_tr.copyTo(dstU_tr);

            // Bottom-right block
            Mat srcU_br = solver.U(Rect(NINTRINSIC, NINTRINSIC, maxPoints * 3, maxPoints * 3));
            Mat dstU_br = JtJ(Rect(obj_start, obj_start, maxPoints * 3, maxPoints * 3));
            srcU_br.copyTo(dstU_br);

            for (int i = 0; i < nimages; i++)
            {
                int si = NINTRINSIC + i * 6;
                // Manual copy for W extended part
                Mat srcW_ext = solver.W[i].rowRange(NINTRINSIC, solver.W[i].rows);
                Mat dstJ_ext = JtJ(Rect(obj_start, si, maxPoints * 3, 6));
                cv::transpose(srcW_ext, dstJ_ext);
            }
        }

        completeSymm(JtJ, false);

        Mat JtJinv, JtJN;
        JtJN.create(nparams_nz, nparams_nz, CV_64F);
        std::vector<uchar> mask_copy(mask.ptr<uchar>(), mask.ptr<uchar>() + nparams);
        subMatrix(JtJ, JtJN, mask_copy, mask_copy);
        completeSymm(JtJN, false);
        cv::invert(JtJN, JtJinv, DECOMP_SVD);

        int nErrors = nresiduals - nparams_nz;
        const Mat& errorsForStats = finalErrorsBuf.empty() ? allErrorsBuf : finalErrorsBuf;
        double sqErr = weights.active ? weightedError(weights, 0, errorsForStats, true)
                                      : norm(errorsForStats, NORM_L2SQR);
        double sigma2 = sqErr / nErrors;

        int j = 0;
        for (int s = 0; s < nparams; s++)
        {
            stdDevs.at<double>(s) = mask.at<uchar>(s) ?
                std::sqrt(JtJinv.at<double>(j, j) * sigma2) : 0.0;
            if (mask.at<uchar>(s))
            {
                j++;
            }
        }
    }

    // Store optimization results
    A = Matx33d(param_m(0), 0, param_m(2), 0, param_m(1), param_m(3), 0, 0, 1);
    Mat(A).convertTo(cameraMatrix, cameraMatrix.type());

    _k = Mat(distCoeffs.size(), CV_64F, param_m.ptr<double>() + 4);
    _k.convertTo(distCoeffs, distCoeffs.type());


    if (!newObjPoints.empty() && releaseObject)
    {
        int s = NINTRINSIC + nimages * 6;
        Mat _Mi = param_m.rowRange(s, s + maxPoints * 3);
        _Mi.reshape(3, 1).convertTo(newObjPoints, newObjPoints.type());

    }
    for (int i = 0; i < nimages; i++)
    {
        if (!rvecs.empty())
        {
            Mat src = param_m.rowRange(NINTRINSIC + i * 6, NINTRINSIC + i * 6 + 3);
            if (rvecs.rows == nimages && rvecs.cols * rvecs.channels() == 9)
            {
                Mat dst(3, 3, rvecs.depth(), rvecs.ptr(i));
                Rodrigues(src, A);
                Mat(A).convertTo(dst, dst.type());
            }
            else
            {
                Mat dst(3, 1, rvecs.depth(), rvecs.rows == 1 ?
                    rvecs.data + i * rvecs.elemSize() : rvecs.ptr(i));
                src.convertTo(dst, dst.type());
            }
        }
        if (!tvecs.empty())
        {
            Mat src = param_m.rowRange(NINTRINSIC + i * 6 + 3, NINTRINSIC + i * 6 + 6);
            Mat dst(3, 1, tvecs.depth(), tvecs.rows == 1 ?
                    tvecs.data + i * tvecs.elemSize() : tvecs.ptr(i));
            src.convertTo(dst, dst.type());
        }
    }
    return std::sqrt(reprojErr/total);
}

//////////////////////////////// Stereo Calibration ///////////////////////////////////

static double stereoCalibrateImpl(
        const Mat& _objectPoints, const Mat& _imagePoints1,
        const Mat& _imagePoints2, const Mat& _npoints,
        Mat& _cameraMatrix1, Mat& _distCoeffs1,
        Mat& _cameraMatrix2, Mat& _distCoeffs2,
        Size imageSize, Mat matR, Mat matT,
        Mat matE, Mat matF,
        Mat rvecs, Mat tvecs,
        Mat perViewErr, int flags,
        TermCriteria termCrit )
{
    int NINTRINSIC = CALIB_NINTRINSIC;

    // initial camera intrinsicss
    Vec<double, 14> distInitial[2];
    Matx33d A[2];
    int pointsTotal = 0, maxPoints = 0, nparams;
    bool recomputeIntrinsics = false;
    double aspectRatio[2] = {0, 0};

    CV_Assert( _imagePoints1.type() == _imagePoints2.type() &&
               _imagePoints1.depth() == _objectPoints.depth() );

    CV_Assert( (_npoints.cols == 1 || _npoints.rows == 1) &&
                _npoints.type() == CV_32S );

    int nimages = (int)_npoints.total();
    for(int i = 0; i < nimages; i++ )
    {
        int ni = _npoints.at<int>(i);
        maxPoints = std::max(maxPoints, ni);
        pointsTotal += ni;
    }

    Mat objectPoints;
    Mat imagePoints[2];
    _objectPoints.convertTo(objectPoints, CV_64F);
    objectPoints = objectPoints.reshape(3, 1);

    if( !rvecs.empty() )
    {
        int cn = rvecs.channels();
        int depth = rvecs.depth();
        if( (depth != CV_32F && depth != CV_64F) ||
            ((rvecs.rows != nimages || (rvecs.cols*cn != 3 && rvecs.cols*cn != 9)) &&
             (rvecs.rows != 1 || rvecs.cols != nimages || cn != 3)) )
            CV_Error( cv::Error::StsBadArg, "the output array of rotation vectors must be 3-channel "
                "1xn or nx1 array or 1-channel nx3 or nx9 array, where n is the number of views" );
    }
    if( !tvecs.empty() )
    {
        int cn = tvecs.channels();
        int depth = tvecs.depth();
        if( (depth != CV_32F && depth != CV_64F) ||
            ((tvecs.rows != nimages || tvecs.cols*cn != 3) &&
             (tvecs.rows != 1 || tvecs.cols != nimages || cn != 3)) )
            CV_Error( cv::Error::StsBadArg, "the output array of translation vectors must be 3-channel "
                "1xn or nx1 array or 1-channel nx3 array, where n is the number of views" );
    }

    for(int k = 0; k < 2; k++ )
    {
        const Mat& points = k == 0 ? _imagePoints1 : _imagePoints2;
        const Mat& cameraMatrix = k == 0 ? _cameraMatrix1 : _cameraMatrix2;
        const Mat& distCoeffs = k == 0 ? _distCoeffs1 : _distCoeffs2;

        int depth = points.depth();
        int cn = points.channels();
        CV_Assert( (depth == CV_32F || depth == CV_64F) &&
                   ((points.rows == pointsTotal && points.cols*cn == 2) ||
                   (points.rows == 1 && points.cols == pointsTotal && cn == 2)));

        A[k] = Matx33d::eye();

        points.convertTo(imagePoints[k], CV_64F);
        imagePoints[k] = imagePoints[k].reshape(2, 1);

        if( flags & ( CALIB_FIX_INTRINSIC | CALIB_USE_INTRINSIC_GUESS |
                      CALIB_FIX_ASPECT_RATIO | CALIB_FIX_FOCAL_LENGTH ) )
            cameraMatrix.convertTo(A[k], CV_64F);

        if( flags & ( CALIB_FIX_INTRINSIC | CALIB_USE_INTRINSIC_GUESS |
                      CALIB_FIX_K1 | CALIB_FIX_K2 | CALIB_FIX_K3 | CALIB_FIX_K4 | CALIB_FIX_K5 | CALIB_FIX_K6 |
                      CALIB_FIX_TANGENT_DIST) )
        {
            Mat tdist( distCoeffs.size(), CV_MAKETYPE(CV_64F, distCoeffs.channels()), distInitial[k].val);
            distCoeffs.convertTo(tdist, CV_64F);
        }

        if( !(flags & (CALIB_FIX_INTRINSIC | CALIB_USE_INTRINSIC_GUESS)))
        {
            Mat mIntr(A[k], /* copyData = */ false);
            Mat mDist(distInitial[k], /* copyData = */ false);
            if( flags & CALIB_DISABLE_SCHUR_COMPLEMENT )
                calibrateCameraInternalBouguet(objectPoints, imagePoints[k],
                                               _npoints, imageSize, 0, mIntr, mDist,
                                               Mat(), Mat(), Mat(), Mat(), Mat(), flags, termCrit);
            else
                calibrateCameraInternalSchur(objectPoints, imagePoints[k],
                                             _npoints, imageSize, 0, mIntr, mDist,
                                             Mat(), Mat(), Mat(), Mat(), Mat(), flags, termCrit);
        }
    }

    if( flags & CALIB_SAME_FOCAL_LENGTH )
    {
        A[0](0, 0) = A[1](0, 0) = (A[0](0, 0) + A[1](0, 0))*0.5;
        A[0](0, 2) = A[1](0, 2) = (A[0](0, 2) + A[1](0, 2))*0.5;
        A[0](1, 1) = A[1](1, 1) = (A[0](1, 1) + A[1](1, 1))*0.5;
        A[0](1, 2) = A[1](1, 2) = (A[0](1, 2) + A[1](1, 2))*0.5;
    }

    if( flags & CALIB_FIX_ASPECT_RATIO )
    {
        for(int k = 0; k < 2; k++ )
            aspectRatio[k] = A[k](0, 0) / A[k](1, 1);
    }

    recomputeIntrinsics = (flags & CALIB_FIX_INTRINSIC) == 0;

    // we optimize for the inter-camera R(3),t(3), then, optionally,
    // for intrinisic parameters of each camera ((fx,fy,cx,cy,k1,k2,p1,p2) ~ 8 parameters).
    // Param mapping is:
    // - from 0 next 6: stereo pair Rt, from 6+i*6 next 6: Rt for each ith camera of nimages,
    // - from 6*(nimages+1) next NINTRINSICS: intrinsics for 1st camera: fx, fy, cx, cy, 14 x dist
    // - next NINTRINSICS: the same for for 2nd camera
    nparams = 6*(nimages+1) + (recomputeIntrinsics ? NINTRINSIC*2 : 0);

    std::vector<uchar> mask(nparams, (uchar)1);

    std::vector<double> param(nparams, 0.);

    if( recomputeIntrinsics )
    {
        size_t idx = nparams - NINTRINSIC*2;
        if( !(flags & CALIB_RATIONAL_MODEL) )
            flags |= CALIB_FIX_K4 | CALIB_FIX_K5 | CALIB_FIX_K6;
        if( !(flags & CALIB_THIN_PRISM_MODEL) )
            flags |= CALIB_FIX_S1_S2_S3_S4;
        if( !(flags & CALIB_TILTED_MODEL) )
            flags |= CALIB_FIX_TAUX_TAUY;
        if( flags & CALIB_FIX_ASPECT_RATIO )
            mask[idx + 0] = mask[idx + NINTRINSIC] = 0;
        if ( flags & CALIB_SAME_FOCAL_LENGTH)
            mask[idx + NINTRINSIC] = mask[idx + NINTRINSIC + 1] = 0;
        if( flags & CALIB_FIX_FOCAL_LENGTH )
            mask[idx + 0] = mask[idx + 1] = mask[idx + NINTRINSIC] = mask[idx + NINTRINSIC+1] = 0;
        if( flags & CALIB_FIX_PRINCIPAL_POINT )
            mask[idx + 2] = mask[idx + 3] = mask[idx + NINTRINSIC+2] = mask[idx + NINTRINSIC+3] = 0;
        if( flags & (CALIB_ZERO_TANGENT_DIST|CALIB_FIX_TANGENT_DIST) )
            mask[idx + 6] = mask[idx + 7] = mask[idx + NINTRINSIC+6] = mask[idx + NINTRINSIC+7] = 0;
        if( flags & CALIB_FIX_K1 )
            mask[idx + 4] = mask[idx + NINTRINSIC+4] = 0;
        if( flags & CALIB_FIX_K2 )
            mask[idx + 5] = mask[idx + NINTRINSIC+5] = 0;
        if( flags & CALIB_FIX_K3 )
            mask[idx + 8] = mask[idx + NINTRINSIC+8] = 0;
        if( flags & CALIB_FIX_K4 )
            mask[idx + 9] = mask[idx + NINTRINSIC+9] = 0;
        if( flags & CALIB_FIX_K5 )
            mask[idx + 10] = mask[idx + NINTRINSIC+10] = 0;
        if( flags & CALIB_FIX_K6 )
            mask[idx + 11] = mask[idx + NINTRINSIC+11] = 0;
        if( flags & CALIB_FIX_S1_S2_S3_S4 )
        {
            mask[idx + 12] = mask[idx + NINTRINSIC+12] = 0;
            mask[idx + 13] = mask[idx + NINTRINSIC+13] = 0;
            mask[idx + 14] = mask[idx + NINTRINSIC+14] = 0;
            mask[idx + 15] = mask[idx + NINTRINSIC+15] = 0;
        }
        if( flags & CALIB_FIX_TAUX_TAUY )
        {
            mask[idx + 16] = mask[idx + NINTRINSIC+16] = 0;
            mask[idx + 17] = mask[idx + NINTRINSIC+17] = 0;
        }
    }

    // storage for initial [om(R){i}|t{i}] (in order to compute the median for each component)
    std::vector<double> rtsort(nimages*6);
    /*
       Compute initial estimate of pose
       For each image, compute:
          R(om) is the rotation matrix of om
          om(R) is the rotation vector of R
          R_ref = R(om_right) * R(om_left)'
          T_ref_list = [T_ref_list; T_right - R_ref * T_left]
          om_ref_list = {om_ref_list; om(R_ref)]
       om = median(om_ref_list)
       T = median(T_ref_list)
    */
    int pos = 0;
    for(int i = 0; i < nimages; i++ )
    {
        int ni = _npoints.at<int>(i);
        Mat objpt_i = objectPoints.colRange(pos, pos + ni);
        Matx33d R[2];
        Vec3d rv, T[2];
        for(int k = 0; k < 2; k++ )
        {
            Mat imgpt_ik = imagePoints[k].colRange(pos, pos + ni);
            solvePnP(objpt_i, imgpt_ik, A[k], distInitial[k], rv, T[k], false, SOLVEPNP_ITERATIVE );
            Rodrigues(rv, R[k]);

            if( k == 0 )
            {
                // save initial om_left and T_left
                param[(i+1)*6 + 0] = rv[0];
                param[(i+1)*6 + 1] = rv[1];
                param[(i+1)*6 + 2] = rv[2];
                param[(i+1)*6 + 3] = T[0][0];
                param[(i+1)*6 + 4] = T[0][1];
                param[(i+1)*6 + 5] = T[0][2];
            }
        }
        R[0] = R[1]*R[0].t();
        T[1] -= R[0]*T[0];

        Rodrigues(R[0], rv);

        rtsort[i + nimages*0] = rv[0];
        rtsort[i + nimages*1] = rv[1];
        rtsort[i + nimages*2] = rv[2];
        rtsort[i + nimages*3] = T[1][0];
        rtsort[i + nimages*4] = T[1][1];
        rtsort[i + nimages*5] = T[1][2];

        pos += ni;
    }

    if(flags & CALIB_USE_EXTRINSIC_GUESS)
    {
        Vec3d R, T;
        matT.convertTo(T, CV_64F);

        if( matR.rows == 3 && matR.cols == 3 )
            Rodrigues(matR, R);
        else
            matR.convertTo(R, CV_64F);

        param[0] = R[0];
        param[1] = R[1];
        param[2] = R[2];
        param[3] = T[0];
        param[4] = T[1];
        param[5] = T[2];
    }
    else
    {
        // find the medians and save the first 6 parameters
        for(int i = 0; i < 6; i++ )
        {
            size_t idx = i*nimages;
            std::nth_element(rtsort.begin() + idx,
                             rtsort.begin() + idx + nimages/2,
                             rtsort.begin() + idx + nimages);
            double h = rtsort[idx + nimages/2];
            param[i] = (nimages % 2 == 0) ? (h + rtsort[idx + nimages/2 - 1]) * 0.5 : h;
        }
    }

    if( recomputeIntrinsics )
    {
        for(int k = 0; k < 2; k++ )
        {
            size_t idx = (nimages+1)*6 + k*NINTRINSIC;
            if( flags & CALIB_ZERO_TANGENT_DIST )
                distInitial[k][2] = distInitial[k][3] = 0;
            param[idx +  0] = A[k](0, 0); param[idx + 1] = A[k](1, 1); param[idx + 2] = A[k](0, 2); param[idx + 3] = A[k](1, 2);
            for (int i = 0; i < 14; i++)
            {
                param[idx + 4 + i] = distInitial[k][i];
            }
        }
    }

    // Preallocated place for callback calculations
    Mat errBuf( maxPoints*2, 1, CV_64F );
    Mat JeBuf( maxPoints*2, 6, CV_64F );
    Mat J_LRBuf( maxPoints*2, 6, CV_64F );
    Mat JiBuf( maxPoints*2, NINTRINSIC, CV_64F, Scalar(0) );

    auto lmcallback = [&, recomputeIntrinsics, nimages, flags, NINTRINSIC, _npoints]
                      (InputOutputArray _param, OutputArray JtErr_, OutputArray JtJ_, double& errnorm)
    {
        Mat_<double> param_m = _param.getMat();
        Vec3d om_LR(param_m(0), param_m(1), param_m(2));
        Vec3d T_LR(param_m(3), param_m(4), param_m(5));
        Vec3d om[2], T[2];
        Matx33d dr3dr1, dr3dr2, dt3dr2, dt3dt1, dt3dt2;
        Matx33d intrin[2];
        std::vector< std::vector<double> > distCoeffs(2, std::vector<double>(14, 0.0));

        double reprojErr = 0;

        if( recomputeIntrinsics )
        {
            int idx = (nimages+1)*6;

            if( flags & CALIB_SAME_FOCAL_LENGTH )
            {
                param_m(idx + NINTRINSIC  ) = param_m(idx + 0);
                param_m(idx + NINTRINSIC+1) = param_m(idx + 1);
            }
            if( flags & CALIB_FIX_ASPECT_RATIO )
            {
                param_m(idx + 0)          = aspectRatio[0]*param_m(idx + 1             );
                param_m(idx + NINTRINSIC) = aspectRatio[1]*param_m(idx + 1 + NINTRINSIC);
            }
            for(int k = 0; k < 2; k++ )
            {
                double fx = param_m(idx + k*NINTRINSIC+0), fy = param_m(idx + k*NINTRINSIC+1);
                double cx = param_m(idx + k*NINTRINSIC+2), cy = param_m(idx + k*NINTRINSIC+3);
                intrin[k] = Matx33d(fx,  0, cx,
                                     0, fy, cy,
                                     0,  0,  1);
                for(int j = 0; j < 14; j++)
                    distCoeffs[k][j] = param_m(idx + k*NINTRINSIC+4+j);
            }
        }
        else
        {
            for (int k = 0; k < 2; k++)
            {
                intrin[k] = A[k];
                for(int j = 0; j < 14; j++)
                    distCoeffs[k][j] = distInitial[k][j];
            }
        }

        int ptPos = 0;
        for(int i = 0; i < nimages; i++ )
        {
            int ni = _npoints.at<int>(i);

            int idx = (i+1)*6;
            om[0] = Vec3d(param_m(idx + 0), param_m(idx + 1), param_m(idx + 2));
            T[0]  = Vec3d(param_m(idx + 3), param_m(idx + 4), param_m(idx + 5));

            if( JtJ_.needed() || JtErr_.needed() )
                composeRT( om[0], T[0], om_LR, T_LR, om[1], T[1], dr3dr1, noArray(),
                           dr3dr2, noArray(), noArray(), dt3dt1, dt3dr2, dt3dt2 );
            else
                composeRT( om[0], T[0], om_LR, T_LR, om[1], T[1] );

            Mat objpt_i = objectPoints(Range::all(), Range(ptPos, ptPos + ni));
            Mat err  = errBuf (Range(0, ni*2), Range::all());
            Mat Je   = JeBuf  (Range(0, ni*2), Range::all());
            Mat J_LR = J_LRBuf(Range(0, ni*2), Range::all());
            Mat Ji   = JiBuf  (Range(0, ni*2), Range::all());

            Mat tmpImagePoints = err.reshape(2, 1);
            Mat dpdf = Ji.colRange(0, 2);
            Mat dpdc = Ji.colRange(2, 4);
            Mat dpdk = Ji.colRange(4, NINTRINSIC);
            Mat dpdrot = Je.colRange(0, 3);
            Mat dpdt = Je.colRange(3, 6);

            for(int k = 0; k < 2; k++ )
            {
                Mat imgpt_ik = imagePoints[k](Range::all(), Range(ptPos, ptPos + ni));

                if( JtJ_.needed() || JtErr_.needed() )
                    projectPoints(objpt_i, om[k], T[k], intrin[k], distCoeffs[k],
                                  tmpImagePoints, dpdrot, dpdt, dpdf, dpdc, dpdk, noArray(),
                                  (flags & CALIB_FIX_ASPECT_RATIO) ? aspectRatio[k] : 0.);
                else
                    projectPoints(objpt_i, om[k], T[k], intrin[k], distCoeffs[k], tmpImagePoints);
                subtract( tmpImagePoints, imgpt_ik, tmpImagePoints );

                if( JtJ_.needed() )
                {
                    Mat JtErr = JtErr_.getMat();
                    Mat JtJ = JtJ_.getMat();
                    int iofs = (nimages+1)*6 + k*NINTRINSIC, eofs = (i+1)*6;
                    assert( JtJ_.needed() && JtErr_.needed() );

                    if( k == 1 )
                    {
                        // d(err_{x|y}R) ~ de3
                        // convert de3/{dr3,dt3} => de3{dr1,dt1} & de3{dr2,dt2}
                        for(int p = 0; p < ni*2; p++ )
                        {
                            Matx13d de3dr3, de3dt3, de3dr2, de3dt2, de3dr1, de3dt1;
                            for(int j = 0; j < 3; j++)
                                de3dr3(j) = Je.at<double>(p, j);

                            for(int j = 0; j < 3; j++)
                                de3dt3(j) = Je.at<double>(p, 3+j);

                            for(int j = 0; j < 3; j++)
                                de3dr2(j) = J_LR.at<double>(p, j);

                            for(int j = 0; j < 3; j++)
                                de3dt2(j) = J_LR.at<double>(p, 3+j);

                            de3dr1 = de3dr3 * dr3dr1;
                            de3dt1 = de3dt3 * dt3dt1;
                            de3dr2  = de3dr3 * dr3dr2 + de3dt3 * dt3dr2;
                            de3dt2  = de3dt3 * dt3dt2;

                            for(int j = 0; j < 3; j++)
                                Je.at<double>(p, j) = de3dr1(j);

                            for(int j = 0; j < 3; j++)
                                Je.at<double>(p, 3+j) = de3dt1(j);

                            for(int j = 0; j < 3; j++)
                                J_LR.at<double>(p, j) = de3dr2(j);

                            for(int j = 0; j < 3; j++)
                                J_LR.at<double>(p, 3+j) = de3dt2(j);
                        }

                        JtJ(Rect(0, 0, 6, 6)) += J_LR.t()*J_LR;
                        JtJ(Rect(eofs, 0, 6, 6)) = J_LR.t()*Je;
                        JtErr.rowRange(0, 6) += J_LR.t()*err;
                    }

                    JtJ(Rect(eofs, eofs, 6, 6)) += Je.t()*Je;
                    JtErr.rowRange(eofs, eofs + 6) += Je.t()*err;

                    if( recomputeIntrinsics )
                    {
                        JtJ(Rect(iofs, iofs, NINTRINSIC, NINTRINSIC)) += Ji.t()*Ji;
                        JtJ(Rect(iofs, eofs, NINTRINSIC, 6)) += Je.t()*Ji;
                        if( k == 1 )
                        {
                            JtJ(Rect(iofs, 0, NINTRINSIC, 6)) += J_LR.t()*Ji;
                        }
                        JtErr.rowRange(iofs, iofs + NINTRINSIC) += Ji.t()*err;
                    }
                }

                double viewErr = norm(err, NORM_L2SQR);
                if(!perViewErr.empty())
                    perViewErr.at<double>(i, k) = std::sqrt(viewErr/ni);
                reprojErr += viewErr;
            }

            ptPos += ni;
        }
        errnorm = reprojErr;
        return true;
    };

    double reprojErr = 0;
    if (countNonZero(mask))
    {
        LevMarq solver(param, lmcallback,
                       LevMarq::Settings()
                       .setMaxIterations((unsigned int)termCrit.maxCount)
                       .setStepNormTolerance(termCrit.epsilon)
                       .setSmallEnergyTolerance(termCrit.epsilon * termCrit.epsilon),
                       mask);
        // geodesic not supported for normal callbacks
        LevMarq::Report r = solver.optimize();

        // If solver failed, then the last calculated perViewErr can be wrong & should be recalculated
        if (!r.found && !perViewErr.empty())
        {
            lmcallback(param, noArray(), noArray(), reprojErr);
        }

        reprojErr = r.energy;
    }

    // Extract optimized params from the param vector

    Vec3d om_LR(param[0], param[1], param[2]);
    Vec3d T_LR(param[3], param[4], param[5]);
    Matx33d R_LR;
    Rodrigues( om_LR, R_LR );
    if( matR.rows == 1 || matR.cols == 1 )
        om_LR.convertTo(matR, matR.depth());
    else
        R_LR.convertTo(matR, matR.depth());
    T_LR.convertTo(matT, matT.depth());

    if( recomputeIntrinsics )
    {
        for(int k = 0; k < 2; k++ )
        {
            size_t idx = (nimages+1)*6 + k*NINTRINSIC;
            A[k] = Matx33d(param[idx + 0], 0, param[idx + 2], 0, param[idx + 1], param[idx + 3], 0, 0, 1);

            Mat& cameraMatrix = k == 0 ? _cameraMatrix1 : _cameraMatrix2;
            Mat& distCoeffs = k == 0 ? _distCoeffs1 : _distCoeffs2;
            A[k].convertTo(cameraMatrix, cameraMatrix.depth());

            std::vector<double> vdist(14);
            for(int j = 0; j < 14; j++)
                vdist[j] = param[idx + 4 + j];

            Mat tdist( distCoeffs.size(), CV_MAKETYPE(CV_64F, distCoeffs.channels()), vdist.data());
            tdist.convertTo(distCoeffs, distCoeffs.depth());
        }
    }

    if( !matE.empty() || !matF.empty() )
    {
        Matx33d Tx(0, -T_LR[2], T_LR[1],
                   T_LR[2], 0, -T_LR[0],
                  -T_LR[1], T_LR[0], 0);
        Matx33d E = Tx*R_LR;
        if( !matE.empty() )
            E.convertTo(matE, matE.depth());
        if( !matF.empty())
        {
            Matx33d iA0 = A[0].inv(), iA1 = A[1].inv();
            Matx33d F = iA1.t() * E * iA0;
            F.convertTo(matF, matF.depth(), fabs(F(2,2)) > 0 ? 1./F(2,2) : 1.);
        }
    }

    Mat r1d = rvecs.empty() ? Mat() : rvecs.reshape(1, nimages);
    Mat t1d = tvecs.empty() ? Mat() : tvecs.reshape(1, nimages);
    for(int i = 0; i < nimages; i++ )
    {
        int idx = (i + 1) * 6;

        if( !rvecs.empty() )
        {
            Vec3d srcR(param[idx + 0], param[idx + 1], param[idx + 2]);
            if( rvecs.rows * rvecs.cols * rvecs.channels() == nimages * 9 )
            {
                Matx33d rod;
                Rodrigues(srcR, rod);
                rod.convertTo(r1d.row(i).reshape(1, 3), rvecs.depth());
            }
            else if (rvecs.rows * rvecs.cols * rvecs.channels() == nimages * 3 )
            {
                Mat(Mat(srcR).t()).convertTo(r1d.row(i), rvecs.depth());
            }
        }
        if( !tvecs.empty() )
        {
            Vec3d srcT(param[idx + 3], param[idx + 4], param[idx + 5]);
            Mat(Mat(srcT).t()).convertTo(t1d.row(i), tvecs.depth());
        }
    }

    return std::sqrt(reprojErr/(pointsTotal*2));
}

static double registerCamerasImpl(
        const Mat& _objectPoints1, const Mat& _objectPoints2,
        const Mat& _imagePoints1, const Mat& _imagePoints2,
        const Mat& _npoints1, const Mat& _npoints2,
        const Mat& _cameraMatrix1, const Mat& _distCoeffs1, CameraModel cameraModel1,
        const Mat& _cameraMatrix2, const Mat& _distCoeffs2, CameraModel cameraModel2,
        Mat matR, Mat matT,
        Mat matE, Mat matF,
        Mat rvecs, Mat tvecs,
        Mat perViewErr, int flags,
        TermCriteria termCrit )
{
    Matx33d A[2];
    std::vector<Mat> tdists(2);
    int pointsTotal[2], maxPoints = 0, nparams;
    pointsTotal[0] = 0;
    pointsTotal[1] = 0;

    CV_Assert( _imagePoints1.type() == _imagePoints2.type() &&
               _imagePoints1.depth() == _objectPoints1.depth() &&
               _imagePoints2.depth() == _objectPoints2.depth() );

    CV_Assert( (_npoints1.cols == 1 || _npoints1.rows == 1) &&
                _npoints1.type() == CV_32S );
    CV_Assert( (_npoints2.cols == 1 || _npoints2.rows == 1) &&
                _npoints2.type() == CV_32S );

    Mat _npoints[2];
    _npoints[0] = _npoints1;
    _npoints[1] = _npoints2;

    int nimages = (int)_npoints[0].total();
    for(int i = 0; i < nimages; i++ )
    {
        for (int k = 0; k < 2; k++) {
            int ni = _npoints[k].at<int>(i);
            maxPoints = std::max(maxPoints, ni);
            pointsTotal[k] += ni;
        }
    }

    Mat objectPoints[2];
    Mat imagePoints[2];
    _objectPoints1.convertTo(objectPoints[0], CV_64F);
    _objectPoints2.convertTo(objectPoints[1], CV_64F);
    objectPoints[0] = objectPoints[0].reshape(3, 1);
    objectPoints[1] = objectPoints[1].reshape(3, 1);

    if( !rvecs.empty() )
    {
        int cn = rvecs.channels();
        int depth = rvecs.depth();
        CV_Assert(depth == CV_32F || depth == CV_64F);
        if(((rvecs.rows != nimages || (rvecs.cols*cn != 3 && rvecs.cols*cn != 9)) &&
             (rvecs.rows != 1 || rvecs.cols != nimages || cn != 3)) )
            CV_Error( cv::Error::StsBadArg, "the output array of rotation vectors must be 3-channel "
                "1xn or nx1 array or 1-channel nx3 or nx9 array, where n is the number of views" );
    }
    if( !tvecs.empty() )
    {
        int cn = tvecs.channels();
        int depth = tvecs.depth();
        CV_Assert(depth == CV_32F || depth == CV_64F);
        if(((tvecs.rows != nimages || tvecs.cols*cn != 3) &&
             (tvecs.rows != 1 || tvecs.cols != nimages || cn != 3)) )
            CV_Error( cv::Error::StsBadArg, "the output array of translation vectors must be 3-channel "
                "1xn or nx1 array or 1-channel nx3 array, where n is the number of views" );
    }

    CameraModel cameraModels[2] = {cameraModel1, cameraModel2};
    for(int k = 0; k < 2; k++ )
    {
        const Mat& points = k == 0 ? _imagePoints1 : _imagePoints2;
        const Mat& cameraMatrix = k == 0 ? _cameraMatrix1 : _cameraMatrix2;
        const Mat& distCoeffs = k == 0 ? _distCoeffs1 : _distCoeffs2;

        int depth = points.depth();
        int cn = points.channels();
        CV_Assert( (depth == CV_32F || depth == CV_64F) &&
                   ((points.rows == pointsTotal[k] && points.cols*cn == 2) ||
                   (points.rows == 1 && points.cols == pointsTotal[k] && cn == 2)));

        points.convertTo(imagePoints[k], CV_64F);
        imagePoints[k] = imagePoints[k].reshape(2, 1);

        cameraMatrix.convertTo(A[k], CV_64F);
        distCoeffs.convertTo(tdists[k], CV_64F);
    }

    // we optimize for the inter-camera R(3),t(3)
    // Param mapping is:
    // - from 0 next 6: stereo pair Rt, from 6+i*6 next 6: Rt for each ith camera of nimages,
    nparams = 6*(nimages+1);
    std::vector<double> param(nparams, 0.);

    // storage for initial [om(R){i}|t{i}] (in order to compute the median for each component)
    std::vector<double> rtsort(nimages*6);
    /*
       Compute initial estimate of pose
       For each image, compute:
          R(om) is the rotation matrix of om
          om(R) is the rotation vector of R
          R_ref = R(om_right) * R(om_left)'
          T_ref_list = [T_ref_list; T_right - R_ref * T_left]
          om_ref_list = {om_ref_list; om(R_ref)]
       om = median(om_ref_list)
       T = median(T_ref_list)
    */
    int pos[2];
    pos[0] = 0;
    pos[1] = 0;
    for(int i = 0; i < nimages; i++ )
    {
        Matx33d R[2];
        Vec3d rv, T[2];
        for(int k = 0; k < 2; k++ )
        {
            int ni = _npoints[k].at<int>(i);

            Mat objpt_i = objectPoints[k].colRange(pos[k], pos[k] + ni);
            Mat imgpt_ik = imagePoints[k].colRange(pos[k], pos[k] + ni);
            if (cameraModels[k] == CALIB_MODEL_PINHOLE)
                solvePnP(objpt_i, imgpt_ik, A[k], tdists[k], rv, T[k], false, SOLVEPNP_ITERATIVE );
            else if (cameraModels[k] == CALIB_MODEL_FISHEYE)
                fisheye::solvePnP(objpt_i, imgpt_ik, A[k], tdists[k], rv, T[k], false, SOLVEPNP_ITERATIVE );
            else
                CV_Error(cv::Error::StsBadArg, cv::format("Camera type %d is not supported", cameraModels[k]));

            Rodrigues(rv, R[k]);

            if( k == 0 )
            {
                // save initial om_left and T_left
                param[(i+1)*6 + 0] = rv[0];
                param[(i+1)*6 + 1] = rv[1];
                param[(i+1)*6 + 2] = rv[2];
                param[(i+1)*6 + 3] = T[0][0];
                param[(i+1)*6 + 4] = T[0][1];
                param[(i+1)*6 + 5] = T[0][2];
            }
            pos[k] += ni;
        }

        R[0] = R[1]*R[0].t();
        T[1] -= R[0]*T[0];

        Rodrigues(R[0], rv);

        rtsort[i + nimages*0] = rv[0];
        rtsort[i + nimages*1] = rv[1];
        rtsort[i + nimages*2] = rv[2];
        rtsort[i + nimages*3] = T[1][0];
        rtsort[i + nimages*4] = T[1][1];
        rtsort[i + nimages*5] = T[1][2];
    }

    if(flags & CALIB_USE_EXTRINSIC_GUESS)
    {
        Vec3d R, T;
        matT.convertTo(T, CV_64F);

        if( matR.rows == 3 && matR.cols == 3 )
            Rodrigues(matR, R);
        else
        {
            CV_Assert(matR.total() == 3);
            matR.convertTo(R, CV_64F);
        }

        param[0] = R[0];
        param[1] = R[1];
        param[2] = R[2];
        param[3] = T[0];
        param[4] = T[1];
        param[5] = T[2];
    }
    else
    {
        // find the medians and save the first 6 parameters
        for(int i = 0; i < 6; i++ )
        {
            size_t idx = i*nimages;
            std::nth_element(rtsort.begin() + idx,
                             rtsort.begin() + idx + nimages/2,
                             rtsort.begin() + idx + nimages);
            double h = rtsort[idx + nimages/2];
            param[i] = (nimages % 2 == 0) ? (h + rtsort[idx + nimages/2 - 1]) * 0.5 : h;
        }
    }

    // Preallocated place for callback calculations
    Mat errBuf( maxPoints*2, 1, CV_64F );
    Mat JeBuf( maxPoints*2, 6, CV_64F );
    Mat J_LRBuf( maxPoints*2, 6, CV_64F );

    // auto lmcallback = [&, nimages, cameraModels, _npoints]
    auto lmcallback = [&, nimages]
                      (InputOutputArray _param, OutputArray JtErr_, OutputArray JtJ_, double& errnorm)
    {
        Mat_<double> param_m = _param.getMat();
        Vec3d om_LR(param_m(0), param_m(1), param_m(2));
        Vec3d T_LR(param_m(3), param_m(4), param_m(5));
        Vec3d om[2], T[2];
        Matx33d dr3dr1, dr3dr2, dt3dr2, dt3dt1, dt3dt2;
        double reprojErr = 0;

        int ptPos[2];
        ptPos[0] = 0;
        ptPos[1] = 0;
        for(int i = 0; i < nimages; i++ )
        {
            int idx = (i+1)*6;
            om[0] = Vec3d(param_m(idx + 0), param_m(idx + 1), param_m(idx + 2));
            T[0]  = Vec3d(param_m(idx + 3), param_m(idx + 4), param_m(idx + 5));

            if( JtJ_.needed() || JtErr_.needed() )
                composeRT( om[0], T[0], om_LR, T_LR, om[1], T[1], dr3dr1, noArray(),
                           dr3dr2, noArray(), noArray(), dt3dt1, dt3dr2, dt3dt2 );
            else
                composeRT( om[0], T[0], om_LR, T_LR, om[1], T[1] );

            for(int k = 0; k < 2; k++ )
            {
                int ni = _npoints[k].at<int>(i);
                Mat objpt_i = objectPoints[k](Range::all(), Range(ptPos[k], ptPos[k] + ni));
                Mat err  = errBuf (Range(0, ni*2), Range::all());
                Mat Je   = JeBuf  (Range(0, ni*2), Range::all());
                Mat J_LR = J_LRBuf(Range(0, ni*2), Range::all());

                Mat tmpImagePoints = err.reshape(2, 1);
                Mat dpdrot = Je.colRange(0, 3);
                Mat dpdt = Je.colRange(3, 6);

                Mat imgpt_ik = imagePoints[k](Range::all(), Range(ptPos[k], ptPos[k] + ni));

                if (cameraModels[k] == CALIB_MODEL_PINHOLE) {
                    if( JtJ_.needed() || JtErr_.needed() )
                        projectPoints(objpt_i, om[k], T[k], A[k], tdists[k],
                                    tmpImagePoints, dpdrot, dpdt, noArray(), noArray(), noArray(), noArray(), 0.);
                    else
                        projectPoints(objpt_i, om[k], T[k], A[k], tdists[k], tmpImagePoints);
                } else if (cameraModels[k] == CALIB_MODEL_FISHEYE) {
                    if( JtJ_.needed() || JtErr_.needed() ) {
                        Mat jacobian; // of size num_points*2  x  15 (2 + 2+ 4 + 3 + 3 + 1 ; // f, c, k, om, T, alpha)
                        fisheye::projectPoints(objpt_i, tmpImagePoints, om[k], T[k], A[k], tdists[k], 0, jacobian);
                        jacobian.colRange(8, 11).copyTo(dpdrot);
                        jacobian.colRange(11,14).copyTo(dpdt);
                    } else
                        fisheye::projectPoints(objpt_i, tmpImagePoints, om[k], T[k], A[k], tdists[k]);
                }

                subtract( tmpImagePoints, imgpt_ik, tmpImagePoints );

                if( JtJ_.needed() )
                {
                    Mat JtErr = JtErr_.getMat();
                    Mat JtJ = JtJ_.getMat();
                    int eofs = (i+1)*6;
                    assert( JtJ_.needed() && JtErr_.needed() );

                    if( k == 1 )
                    {
                        // d(err_{x|y}R) ~ de3
                        // convert de3/{dr3,dt3} => de3{dr1,dt1} & de3{dr2,dt2}
                        for(int p = 0; p < ni*2; p++ )
                        {
                            Matx13d de3dr3, de3dt3, de3dr2, de3dt2, de3dr1, de3dt1;
                            for(int j = 0; j < 3; j++)
                                de3dr3(j) = Je.at<double>(p, j);

                            for(int j = 0; j < 3; j++)
                                de3dt3(j) = Je.at<double>(p, 3+j);

                            for(int j = 0; j < 3; j++)
                                de3dr2(j) = J_LR.at<double>(p, j);

                            for(int j = 0; j < 3; j++)
                                de3dt2(j) = J_LR.at<double>(p, 3+j);

                            de3dr1 = de3dr3 * dr3dr1;
                            de3dt1 = de3dt3 * dt3dt1;
                            de3dr2  = de3dr3 * dr3dr2 + de3dt3 * dt3dr2;
                            de3dt2  = de3dt3 * dt3dt2;

                            for(int j = 0; j < 3; j++)
                                Je.at<double>(p, j) = de3dr1(j);

                            for(int j = 0; j < 3; j++)
                                Je.at<double>(p, 3+j) = de3dt1(j);

                            for(int j = 0; j < 3; j++)
                                J_LR.at<double>(p, j) = de3dr2(j);

                            for(int j = 0; j < 3; j++)
                                J_LR.at<double>(p, 3+j) = de3dt2(j);
                        }

                        JtJ(Rect(0, 0, 6, 6)) += J_LR.t()*J_LR;
                        JtJ(Rect(eofs, 0, 6, 6)) = J_LR.t()*Je;
                        JtErr.rowRange(0, 6) += J_LR.t()*err;
                    }

                    JtJ(Rect(eofs, eofs, 6, 6)) += Je.t()*Je;
                    JtErr.rowRange(eofs, eofs + 6) += Je.t()*err;
                }

                double viewErr = norm(err, NORM_L2SQR);
                if(!perViewErr.empty())
                    perViewErr.at<double>(i, k) = std::sqrt(viewErr/ni);
                reprojErr += viewErr;
                ptPos[k] += ni;
            }
        }

        errnorm = reprojErr;
        return true;
    };

    double reprojErr = 0;
    LevMarq solver(param, lmcallback,
                   LevMarq::Settings()
                    .setMaxIterations((unsigned int)termCrit.maxCount)
                    .setStepNormTolerance(termCrit.epsilon)
                    .setSmallEnergyTolerance(termCrit.epsilon * termCrit.epsilon));
    // geodesic not supported for normal callbacks
    LevMarq::Report r = solver.optimize();

    // If solver failed, then the last calculated perViewErr can be wrong & should be recalculated
    if (!r.found && !perViewErr.empty())
    {
        lmcallback(param, noArray(), noArray(), reprojErr);
    }

    reprojErr = r.energy;

    // Extract optimized params from the param vector

    Vec3d om_LR(param[0], param[1], param[2]);
    Vec3d T_LR(param[3], param[4], param[5]);
    Matx33d R_LR;
    Rodrigues( om_LR, R_LR );
    if( matR.rows == 1 || matR.cols == 1 )
        om_LR.convertTo(matR, matR.depth());
    else
        R_LR.convertTo(matR, matR.depth());
    T_LR.convertTo(matT, matT.depth());

    if( !matE.empty() || !matF.empty() )
    {
        Matx33d Tx(0, -T_LR[2], T_LR[1],
                   T_LR[2], 0, -T_LR[0],
                  -T_LR[1], T_LR[0], 0);
        Matx33d E = Tx*R_LR;
        if( !matE.empty() )
            E.convertTo(matE, matE.depth());
        if( !matF.empty())
        {
            Matx33d iA0 = A[0].inv(), iA1 = A[1].inv();
            Matx33d F = iA1.t() * E * iA0;
            F.convertTo(matF, matF.depth(), fabs(F(2,2)) > 0 ? 1./F(2,2) : 1.);
        }
    }

    Mat r1d = rvecs.empty() ? Mat() : rvecs.reshape(1, nimages);
    Mat t1d = tvecs.empty() ? Mat() : tvecs.reshape(1, nimages);
    for(int i = 0; i < nimages; i++ )
    {
        int idx = (i + 1) * 6;

        if( !rvecs.empty() )
        {
            Vec3d srcR(param[idx + 0], param[idx + 1], param[idx + 2]);
            if( rvecs.rows * rvecs.cols * rvecs.channels() == nimages * 9 )
            {
                Matx33d rod;
                Rodrigues(srcR, rod);
                rod.convertTo(r1d.row(i).reshape(1, 3), rvecs.depth());
            }
            else if (rvecs.rows * rvecs.cols * rvecs.channels() == nimages * 3 )
            {
                Mat(Mat(srcR).t()).convertTo(r1d.row(i), rvecs.depth());
            }
        }
        if( !tvecs.empty() )
        {
            Vec3d srcT(param[idx + 3], param[idx + 4], param[idx + 5]);
            Mat(Mat(srcT).t()).convertTo(t1d.row(i), tvecs.depth());
        }
    }

    return std::sqrt(reprojErr/(pointsTotal[0] + pointsTotal[1]));
}

static void collectCalibrationData( InputArrayOfArrays objectPoints,
                                    InputArrayOfArrays imagePoints1,
                                    InputArrayOfArrays imagePoints2,
                                    int iFixedPoint,
                                    OutputArray objPt, OutputArray imgPt1, OutputArray imgPt2,
                                    OutputArray npoints )
{
    int nimages = (int)objectPoints.total();
    int total = 0;
    CV_Assert(nimages > 0);
    CV_CheckEQ(nimages, (int)imagePoints1.total(), "");
    if (!imagePoints2.empty())
    {
        CV_CheckEQ(nimages, (int)imagePoints2.total(), "");
        CV_Assert(imgPt2.needed());
    }

    for (int i = 0; i < nimages; i++)
    {
        Mat objectPoint = objectPoints.getMat(i);
        if (objectPoint.empty())
            CV_Error(cv::Error::StsBadSize, "objectPoints should not contain empty vector of vectors of points");
        int numberOfObjectPoints = std::max(objectPoint.checkVector(3, CV_32F, false), objectPoint.checkVector(3, CV_64F, false));
        if (numberOfObjectPoints <= 0)
            CV_Error(cv::Error::StsUnsupportedFormat, "objectPoints should contain vector of vectors of points of type Point3f or Point3d");

        Mat imagePoint1 = imagePoints1.getMat(i);
        if (imagePoint1.empty())
            CV_Error(cv::Error::StsBadSize, "imagePoints1 should not contain empty vector of vectors of points");
        int numberOfImagePoints = std::max(imagePoint1.checkVector(2, CV_32F, false), imagePoint1.checkVector(2, CV_64F, false));
        if (numberOfImagePoints <= 0)
            CV_Error(cv::Error::StsUnsupportedFormat, "imagePoints1 should contain vector of vectors of points of type Point2f or Point2d");
        CV_CheckEQ(numberOfObjectPoints, numberOfImagePoints, "Number of object and image points must be equal");

        total += numberOfObjectPoints;
    }

    npoints.create(1, (int)nimages, CV_32S);
    objPt.create(1, (int)total, CV_64FC3);
    imgPt1.create(1, (int)total, CV_64FC2);
    Mat imgPt2Mat;

    Mat imgPt1Mat = imgPt1.getMat();
    if (!imagePoints2.empty())
    {
        imgPt2.create(1, (int)total, CV_64FC2);
        imgPt2Mat = imgPt2.getMat();
    }

    Mat nPointsMat = npoints.getMat();
    Mat objPtMat = objPt.getMat();

    for (int i = 0, j = 0; i < nimages; i++)
    {
        Mat objpt = objectPoints.getMat(i);
        Mat imgpt1 = imagePoints1.getMat(i);
        int numberOfObjectPoints = std::max(objpt.checkVector(3, CV_32F, false), objpt.checkVector(3, CV_64F, false));
        if (!objpt.isContinuous())
            objpt = objpt.clone();
        if (!imgpt1.isContinuous())
            imgpt1 = imgpt1.clone();
        nPointsMat.at<int>(i) = numberOfObjectPoints;
        Mat(1, numberOfObjectPoints, CV_MAKETYPE(objpt.depth(), 3), objpt.ptr())
            .convertTo(objPtMat.colRange(j, j + numberOfObjectPoints), CV_64F);
        Mat(1, numberOfObjectPoints, CV_MAKETYPE(imgpt1.depth(), 2), imgpt1.ptr())
            .convertTo(imgPt1Mat.colRange(j, j + numberOfObjectPoints), CV_64F);

        if (!imgPt2Mat.empty())
        {
            Mat imgpt2 = imagePoints2.getMat(i);
            int numberOfImage2Points = std::max(imgpt2.checkVector(2, CV_32F, false), imgpt2.checkVector(2, CV_64F, false));
            CV_CheckEQ(numberOfObjectPoints, numberOfImage2Points, "Number of object and image(2) points must be equal");
            if (!imgpt2.isContinuous())
                imgpt2 = imgpt2.clone();
            Mat(1, numberOfImage2Points, CV_MAKETYPE(imgpt2.depth(), 2), imgpt2.ptr())
                .convertTo(imgPt2Mat.colRange(j, j + numberOfImage2Points), CV_64F);
        }

        j += numberOfObjectPoints;
    }

    int ni = nPointsMat.at<int>(0);
    bool releaseObject = iFixedPoint > 0 && iFixedPoint < ni - 1;
    // check object points. If not qualified, report errors.
    if( releaseObject )
    {
        for (int i = 1; i < nimages; i++)
        {
            if( nPointsMat.at<int>(i) != ni )
            {
                CV_Error( cv::Error::StsBadArg, "All objectPoints[i].size() should be equal when "
                                        "object-releasing method is requested." );
            }
            Mat ocmp = objPtMat.colRange(ni * i, ni * i + ni) != objPtMat.colRange(0, ni);
            ocmp = ocmp.reshape(1);
            if( countNonZero(ocmp) )
            {
                CV_Error( cv::Error::StsBadArg, "All objectPoints[i] should be identical when object-releasing"
                                        " method is requested." );
            }
        }
    }
}

static void collectCalibrationData( InputArrayOfArrays objectPoints,
                                    InputArrayOfArrays imagePoints1,
                                    InputArrayOfArrays imagePoints2,
                                    OutputArray objPt, OutputArray imgPtMat1, OutputArray imgPtMat2,
                                    OutputArray npoints )
{
    collectCalibrationData( objectPoints, imagePoints1, imagePoints2, -1, objPt, imgPtMat1,
                            imgPtMat2, npoints );
}

static Mat prepareCameraMatrix(Mat& cameraMatrix0, int rtype, int flags)
{
    Mat cameraMatrix = Mat::eye(3, 3, rtype);
    if( cameraMatrix0.size() == cameraMatrix.size() )
        cameraMatrix0.convertTo(cameraMatrix, rtype);
    else if( flags & CALIB_USE_INTRINSIC_GUESS )
        CV_Error(Error::StsBadArg, "CALIB_USE_INTRINSIC_GUESS flag is set, but the camera matrix is not 3x3");
    return cameraMatrix;
}

Mat initCameraMatrix2D( InputArrayOfArrays objectPoints,
                        InputArrayOfArrays imagePoints,
                        Size imageSize, double aspectRatio )
{
    CV_INSTRUMENT_REGION();

    Mat objPt, imgPt, npoints, cameraMatrix;
    collectCalibrationData( objectPoints, imagePoints, noArray(),
                            objPt, imgPt, noArray(), npoints );
    initIntrinsicParams2D( objPt, imgPt, npoints, imageSize, cameraMatrix, aspectRatio );
    return cameraMatrix;
}

static Mat prepareDistCoeffs(Mat& distCoeffs0, int rtype, int outputSize)
{
    Size sz = distCoeffs0.size();
    int n = sz.area();
    if (n > 0)
        CV_Assert(sz.width == 1 || sz.height == 1);
    CV_Assert(n == 0 || n == 4 || n == 5 || n == 8 || n == 12 || n == 14);
    CV_Assert((int)distCoeffs0.total() <= outputSize);
    Mat distCoeffs = Mat::zeros(sz.width == 1 ? Size(1, outputSize) : Size(outputSize, 1), rtype);
    if( n > 0 )
    {
        distCoeffs0.convertTo(distCoeffs(Rect(Point(), sz)), rtype);
    }
    return distCoeffs;
}

CalibrationLossParams::CalibrationLossParams()
{
    lossType = DIST_L2;
    lossScale = 1.0;
}

double calibrateCamera( InputArrayOfArrays _objectPoints,
                        InputArrayOfArrays _imagePoints,
                        Size imageSize, InputOutputArray _cameraMatrix, InputOutputArray _distCoeffs,
                        OutputArrayOfArrays _rvecs, OutputArrayOfArrays _tvecs, int flags, TermCriteria criteria )
{
    CV_INSTRUMENT_REGION();

    return calibrateCamera(_objectPoints, _imagePoints, imageSize, _cameraMatrix, _distCoeffs,
                                         _rvecs, _tvecs, noArray(), noArray(), noArray(), flags, criteria);
}

double calibrateCamera(InputArrayOfArrays _objectPoints,
                       InputArrayOfArrays _imagePoints,
                       Size imageSize, InputOutputArray _cameraMatrix, InputOutputArray _distCoeffs,
                       OutputArrayOfArrays _rvecs, OutputArrayOfArrays _tvecs,
                       OutputArray stdDeviationsIntrinsics,
                       OutputArray stdDeviationsExtrinsics,
                       OutputArray _perViewErrors, int flags, TermCriteria criteria,
                       InputArrayOfArrays _weights, const CalibrationLossParams& lossParams )
{
    CV_INSTRUMENT_REGION();

    return calibrateCameraRO(_objectPoints, _imagePoints, imageSize, -1, _cameraMatrix, _distCoeffs,
                             _rvecs, _tvecs, noArray(), stdDeviationsIntrinsics, stdDeviationsExtrinsics,
                             noArray(), _perViewErrors, flags, criteria, _weights, lossParams);
}

double calibrateCameraRO(InputArrayOfArrays _objectPoints,
                         InputArrayOfArrays _imagePoints,
                         Size imageSize, int iFixedPoint, InputOutputArray _cameraMatrix,
                         InputOutputArray _distCoeffs,
                         OutputArrayOfArrays _rvecs, OutputArrayOfArrays _tvecs,
                         OutputArray newObjPoints,
                         int flags, TermCriteria criteria)
{
    CV_INSTRUMENT_REGION();

    return calibrateCameraRO(_objectPoints, _imagePoints, imageSize, iFixedPoint, _cameraMatrix,
                             _distCoeffs, _rvecs, _tvecs, newObjPoints, noArray(), noArray(),
                             noArray(), noArray(), flags, criteria);
}

static Mat collectCalibrationWeights(InputArrayOfArrays weights, const Mat& npoints)
{
    int nimages = npoints.checkVector(1, CV_32S);
    CV_CheckEQ((int)weights.total(), nimages, "weights must have one entry per view");
    Mat w(1, (int)sum(npoints)[0], CV_64FC2);
    for (int i = 0, pos = 0; i < nimages; i++)
    {
        int ni = npoints.at<int>(i);
        Mat wi = weights.getMat(i);
        int cn = 2;
        int n = std::max(wi.checkVector(2, CV_32F, false), wi.checkVector(2, CV_64F, false));
        if (n != ni)
        {
            cn = 1;
            n = std::max(wi.checkVector(1, CV_32F, false), wi.checkVector(1, CV_64F, false));
        }
        if (n != ni)
            CV_Error_(Error::StsBadArg, ("weights of view #%d must be float, one 1- or 2-channel value per point", i));
        if (!wi.isContinuous())
            wi = wi.clone();
        Mat src(1, ni, CV_MAKETYPE(wi.depth(), cn), wi.ptr());
        Mat wv = w.colRange(pos, pos + ni);
        if (cn == 2)
            src.convertTo(wv, CV_64F);
        else
        {
            Mat w1;
            src.convertTo(w1, CV_64F);
            Mat xy[] = { w1, w1 };
            merge(xy, 2, wv);
        }
        if (!checkRange(wv, true, nullptr, 0, DBL_MAX))
            CV_Error_(Error::StsBadArg, ("weights of view #%d must be finite and non-negative", i));
        pos += ni;
    }
    return w;
}

static void dropZeroWeightPoints(Mat& objPt, Mat& imgPt, Mat& npoints, Mat& w, bool releaseObject)
{
    int nimages = npoints.checkVector(1, CV_32S);
    int total = objPt.cols, nkept = 0;
    const Vec2d* wp = w.ptr<Vec2d>();
    std::vector<uchar> keep(total);
    for (int i = 0, pos = 0; i < nimages; i++)
    {
        int ni = npoints.at<int>(i), kept = 0;
        for (int j = pos; j < pos + ni; j++)
        {
            keep[j] = wp[j][0] != 0 || wp[j][1] != 0;
            kept += keep[j];
        }
        if (releaseObject && kept != ni)
            CV_Error_(Error::StsBadArg, ("view #%d has points with zero weight, which the object-releasing method does not support", i));
        if (kept < 4)
            CV_Error_(Error::StsBadArg, ("view #%d has fewer than 4 points with non-zero weight", i));
        npoints.at<int>(i) = kept;
        nkept += kept;
        pos += ni;
    }
    if (nkept == total)
        return;

    Mat objKept(1, nkept, objPt.type()), imgKept(1, nkept, imgPt.type()), wKept(1, nkept, w.type());
    for (int j = 0, k = 0; j < total; j++)
    {
        if (!keep[j])
            continue;
        objKept.at<Point3d>(k) = objPt.at<Point3d>(j);
        imgKept.at<Point2d>(k) = imgPt.at<Point2d>(j);
        wKept.at<Vec2d>(k) = wp[j];
        k++;
    }
    objPt = objKept;
    imgPt = imgKept;
    w = wKept;
}

double calibrateCameraRO(InputArrayOfArrays _objectPoints,
                         InputArrayOfArrays _imagePoints,
                         Size imageSize, int iFixedPoint, InputOutputArray _cameraMatrix,
                         InputOutputArray _distCoeffs,
                         OutputArrayOfArrays _rvecs, OutputArrayOfArrays _tvecs,
                         OutputArray newObjPoints,
                         OutputArray stdDeviationsIntrinsics,
                         OutputArray stdDeviationsExtrinsics,
                         OutputArray stdDeviationsObjPoints,
                         OutputArray _perViewErrors, int flags, TermCriteria criteria,
                         InputArrayOfArrays _weights, const CalibrationLossParams& lossParams )
{
    CV_INSTRUMENT_REGION();

    int rtype = CV_64F;

    CV_Assert( _cameraMatrix.needed() );
    CV_Assert( _distCoeffs.needed() );

    Mat cameraMatrix = _cameraMatrix.getMat();
    cameraMatrix = prepareCameraMatrix(cameraMatrix, rtype, flags);
    Mat distCoeffs = _distCoeffs.getMat();
    int dist_total = (int)distCoeffs.total();
    distCoeffs =
        (flags & CALIB_THIN_PRISM_MODEL) &&
        !(flags & CALIB_TILTED_MODEL) ?
            prepareDistCoeffs(distCoeffs, rtype, 12) :
            prepareDistCoeffs(distCoeffs, rtype, 14);
    if( !(flags & CALIB_RATIONAL_MODEL) &&
    (!(flags & CALIB_THIN_PRISM_MODEL)) &&
    (!(flags & CALIB_TILTED_MODEL)))
    {
        int out_size = (dist_total == 0) ? 5 : std::min(5, dist_total);
        distCoeffs = distCoeffs.rows == 1 ? distCoeffs.colRange(0, out_size) : distCoeffs.rowRange(0, out_size);
    }

    int nimages = int(_objectPoints.total());
    CV_Assert( nimages > 0 );
    Mat objPt, imgPt, npoints, rvecM, tvecM, stdDeviationsM, errorsM;

    bool rvecs_needed = _rvecs.needed(), tvecs_needed = _tvecs.needed(),
            stddev_needed = stdDeviationsIntrinsics.needed(), errors_needed = _perViewErrors.needed(),
            stddev_ext_needed = stdDeviationsExtrinsics.needed();
    bool newobj_needed = newObjPoints.needed();
    bool stddev_obj_needed = stdDeviationsObjPoints.needed();

    bool rvecs_mat_vec = _rvecs.isMatVector();
    bool tvecs_mat_vec = _tvecs.isMatVector();

    if( rvecs_needed )
    {
        _rvecs.create(nimages, 1, CV_64FC3);

        if(rvecs_mat_vec)
            rvecM.create(nimages, 3, CV_64F);
        else
            rvecM = _rvecs.getMat();
    }

    if( tvecs_needed )
    {
        _tvecs.create(nimages, 1, CV_64FC3);

        if(tvecs_mat_vec)
            tvecM.create(nimages, 3, CV_64F);
        else
            tvecM = _tvecs.getMat();
    }

    collectCalibrationData( _objectPoints, _imagePoints, noArray(), iFixedPoint,
                            objPt, imgPt, noArray(), npoints );
    bool releaseObject = iFixedPoint > 0 && iFixedPoint < npoints.at<int>(0) - 1;

    CalibWeights weights;
    if( !_weights.empty() )
    {
        weights.w = collectCalibrationWeights(_weights, npoints);
        dropZeroWeightPoints(objPt, imgPt, npoints, weights.w, releaseObject);
    }
    if( lossParams.lossType == DIST_HUBER )
    {
        CV_CheckGT(lossParams.lossScale, 0.0, "lossScale must be positive");
        weights.huber = true;
        weights.scale = lossParams.lossScale;
    }
    else
    {
        CV_CheckEQ(lossParams.lossType, (int)DIST_L2, "lossType must be DIST_L2 or DIST_HUBER");
    }
    weights.active = !weights.w.empty() || weights.huber;

    newobj_needed = newobj_needed && releaseObject;
    int np = npoints.at<int>( 0 );
    Mat newObjPt;
    if( newobj_needed ) {
        newObjPoints.create( 1, np, CV_MAKETYPE(_objectPoints.depth(0), 3) );
        newObjPt = newObjPoints.getMat();
    }

    stddev_obj_needed = stddev_obj_needed && releaseObject;
    bool stddev_any_needed = stddev_needed || stddev_ext_needed || stddev_obj_needed;
    if( stddev_any_needed )
    {
        int sz = nimages*6 + CALIB_NINTRINSIC + (releaseObject ? np * 3 : 0);
        stdDeviationsM.create(sz, 1, CV_64F);
    }

    if( errors_needed )
    {
        _perViewErrors.create(nimages, 1, CV_64F);
        errorsM = _perViewErrors.getMat();
    }

    double reprojErr = 0;
    if( flags & CALIB_DISABLE_SCHUR_COMPLEMENT )
    {
        reprojErr = calibrateCameraInternalBouguet(
            objPt, imgPt, npoints, imageSize, iFixedPoint,
            cameraMatrix, distCoeffs,
            rvecM, tvecM,
            newObjPt,
            stdDeviationsM,
            errorsM, flags, criteria, weights);
    }
    else
    {
        reprojErr = calibrateCameraInternalSchur(
            objPt, imgPt, npoints, imageSize, iFixedPoint,
            cameraMatrix, distCoeffs,
            rvecM, tvecM,
            newObjPt,
            stdDeviationsM,
            errorsM, flags, criteria, weights);
    }

    if( stddev_needed )
    {
        stdDeviationsM.rowRange(0, CALIB_NINTRINSIC).copyTo(stdDeviationsIntrinsics);
    }

    if ( stddev_ext_needed )
    {
        int s = CALIB_NINTRINSIC;
        stdDeviationsM.rowRange(s, s + nimages*6).copyTo(stdDeviationsExtrinsics);
    }

    if( stddev_obj_needed )
    {
        int s = CALIB_NINTRINSIC + nimages*6;
        stdDeviationsM.rowRange(s, s + np*3).copyTo(stdDeviationsObjPoints);
    }

    // overly complicated and inefficient rvec/ tvec handling to support vector<Mat>
    for(int i = 0; i < nimages; i++ )
    {
        if( rvecs_needed && rvecs_mat_vec)
        {
            _rvecs.create(3, 1, CV_64F, i, true);
            Mat rv = _rvecs.getMat(i);
            Mat(rvecM.row(i).t()).copyTo(rv);
        }
        if( tvecs_needed && tvecs_mat_vec)
        {
            _tvecs.create(3, 1, CV_64F, i, true);
            Mat tv = _tvecs.getMat(i);
            Mat(tvecM.row(i).t()).copyTo(tv);
        }
    }

    cameraMatrix.copyTo(_cameraMatrix);
    distCoeffs.copyTo(_distCoeffs);

    return reprojErr;
}

double stereoCalibrate( InputArrayOfArrays _objectPoints,
                        InputArrayOfArrays _imagePoints1,
                        InputArrayOfArrays _imagePoints2,
                        InputOutputArray _cameraMatrix1, InputOutputArray _distCoeffs1,
                        InputOutputArray _cameraMatrix2, InputOutputArray _distCoeffs2,
                        Size imageSize, OutputArray _Rmat, OutputArray _Tmat,
                        OutputArray _Emat, OutputArray _Fmat, int flags,
                        TermCriteria criteria)
{
    if (flags & CALIB_USE_EXTRINSIC_GUESS)
        CV_Error(Error::StsBadFlag, "stereoCalibrate does not support CALIB_USE_EXTRINSIC_GUESS.");

    Mat Rmat, Tmat;
    double ret = stereoCalibrate(_objectPoints, _imagePoints1, _imagePoints2, _cameraMatrix1, _distCoeffs1,
                                 _cameraMatrix2, _distCoeffs2, imageSize, Rmat, Tmat, _Emat, _Fmat,
                                 noArray(), flags, criteria);
    Rmat.copyTo(_Rmat);
    Tmat.copyTo(_Tmat);
    return ret;
}

double stereoCalibrate( InputArrayOfArrays _objectPoints,
                        InputArrayOfArrays _imagePoints1,
                        InputArrayOfArrays _imagePoints2,
                        InputOutputArray _cameraMatrix1, InputOutputArray _distCoeffs1,
                        InputOutputArray _cameraMatrix2, InputOutputArray _distCoeffs2,
                        Size imageSize, InputOutputArray _Rmat, InputOutputArray _Tmat,
                        OutputArray _Emat, OutputArray _Fmat,
                        OutputArray _perViewErrors, int flags,
                        TermCriteria criteria)
{
    return stereoCalibrate(_objectPoints, _imagePoints1, _imagePoints2, _cameraMatrix1, _distCoeffs1,
                           _cameraMatrix2, _distCoeffs2, imageSize, _Rmat, _Tmat, _Emat, _Fmat,
                           noArray(), noArray(), _perViewErrors, flags, criteria);
}

double stereoCalibrate( InputArrayOfArrays _objectPoints,
                        InputArrayOfArrays _imagePoints1,
                        InputArrayOfArrays _imagePoints2,
                        InputOutputArray _cameraMatrix1, InputOutputArray _distCoeffs1,
                        InputOutputArray _cameraMatrix2, InputOutputArray _distCoeffs2,
                        Size imageSize, InputOutputArray _Rmat, InputOutputArray _Tmat,
                        OutputArray _Emat, OutputArray _Fmat,
                        OutputArrayOfArrays _rvecs, OutputArrayOfArrays _tvecs,
                        OutputArray _perViewErrors, int flags,
                        TermCriteria criteria)
{
    int rtype = CV_64F;
    Mat cameraMatrix1 = _cameraMatrix1.getMat();
    Mat cameraMatrix2 = _cameraMatrix2.getMat();
    Mat distCoeffs1 = _distCoeffs1.getMat();
    Mat distCoeffs2 = _distCoeffs2.getMat();
    int dist1_total = (int)distCoeffs1.total();
    int dist2_total = (int)distCoeffs2.total();
    cameraMatrix1 = prepareCameraMatrix(cameraMatrix1, rtype, flags);
    cameraMatrix2 = prepareCameraMatrix(cameraMatrix2, rtype, flags);
    distCoeffs1 = prepareDistCoeffs(distCoeffs1, rtype, 14);
    distCoeffs2 = prepareDistCoeffs(distCoeffs2, rtype, 14);

    if( !(flags & CALIB_RATIONAL_MODEL) &&
    (!(flags & CALIB_THIN_PRISM_MODEL)) &&
    (!(flags & CALIB_TILTED_MODEL)))
    {
        int out_size1 = (dist1_total == 0) ? 5 : std::min(5, dist1_total);
        int out_size2 = (dist2_total == 0) ? 5 : std::min(5, dist2_total);
        distCoeffs1 = distCoeffs1.rows == 1 ? distCoeffs1.colRange(0, out_size1) : distCoeffs1.rowRange(0, out_size1);
        distCoeffs2 = distCoeffs2.rows == 1 ? distCoeffs2.colRange(0, out_size2) : distCoeffs2.rowRange(0, out_size2);
    }

    if((flags & CALIB_USE_EXTRINSIC_GUESS) == 0)
    {
        _Rmat.create(3, 3, rtype);
        _Tmat.create(3, 1, rtype);
    }

    int nimages = int(_objectPoints.total());
    CV_Assert( nimages > 0 );

    Mat objPt, imgPt, imgPt2, npoints, rvecLM, tvecLM;

    collectCalibrationData( _objectPoints, _imagePoints1, _imagePoints2,
                            objPt, imgPt, imgPt2, npoints );
    Mat matR = _Rmat.getMat(), matT = _Tmat.getMat();

    bool E_needed = _Emat.needed(), F_needed = _Fmat.needed();
    bool rvecs_needed = _rvecs.needed(), tvecs_needed = _tvecs.needed();
    bool errors_needed = _perViewErrors.needed();

    Mat matE, matF, matErr;
    if( E_needed )
    {
        _Emat.create(3, 3, rtype);
        matE = _Emat.getMat();
    }
    if( F_needed )
    {
        _Fmat.create(3, 3, rtype);
        matF = _Fmat.getMat();
    }

    bool rvecs_mat_vec = _rvecs.isMatVector();
    bool tvecs_mat_vec = _tvecs.isMatVector();

    if( rvecs_needed )
    {
        _rvecs.create(nimages, 1, CV_64FC3);

        if( rvecs_mat_vec )
            rvecLM.create(nimages, 3, CV_64F);
        else
            rvecLM = _rvecs.getMat();
    }
    if( tvecs_needed )
    {
        _tvecs.create(nimages, 1, CV_64FC3);

        if( tvecs_mat_vec )
            tvecLM.create(nimages, 3, CV_64F);
        else
            tvecLM = _tvecs.getMat();
    }

    if( errors_needed )
    {
        _perViewErrors.create(nimages, 2, CV_64F);
        matErr = _perViewErrors.getMat();
    }

    double err = stereoCalibrateImpl(objPt, imgPt, imgPt2, npoints, cameraMatrix1,
                                     distCoeffs1, cameraMatrix2, distCoeffs2, imageSize,
                                     matR, matT, matE, matF, rvecLM, tvecLM,
                                     matErr, flags, criteria);
    cameraMatrix1.copyTo(_cameraMatrix1);
    cameraMatrix2.copyTo(_cameraMatrix2);
    distCoeffs1.copyTo(_distCoeffs1);
    distCoeffs2.copyTo(_distCoeffs2);

    for(int i = 0; i < nimages; i++ )
    {
        if( rvecs_needed && rvecs_mat_vec )
        {
            _rvecs.create(3, 1, CV_64F, i, true);
            Mat rv = _rvecs.getMat(i);
            Mat(rvecLM.row(i).t()).copyTo(rv);
        }
        if( tvecs_needed && tvecs_mat_vec )
        {
            _tvecs.create(3, 1, CV_64F, i, true);
            Mat tv = _tvecs.getMat(i);
            Mat(tvecLM.row(i).t()).copyTo(tv);
        }
    }

    return err;
}

double registerCameras( InputArrayOfArrays _objectPoints1,
                        InputArrayOfArrays _objectPoints2,
                        InputArrayOfArrays _imagePoints1,
                        InputArrayOfArrays _imagePoints2,
                        InputArray _cameraMatrix1, InputArray _distCoeffs1, CameraModel cameraModel1,
                        InputArray _cameraMatrix2, InputArray _distCoeffs2, CameraModel cameraModel2,
                        InputOutputArray _Rmat, InputOutputArray _Tmat,
                        OutputArray _Emat, OutputArray _Fmat,
                        OutputArray _perViewErrors, int flags,
                        TermCriteria criteria)
{
    return registerCameras(_objectPoints1, _objectPoints2, _imagePoints1, _imagePoints2, _cameraMatrix1, _distCoeffs1, cameraModel1,
                           _cameraMatrix2, _distCoeffs2, cameraModel2, _Rmat, _Tmat, _Emat, _Fmat,
                           noArray(), noArray(), _perViewErrors, flags, criteria);
}

double registerCameras( InputArrayOfArrays _objectPoints1,
                        InputArrayOfArrays _objectPoints2,
                        InputArrayOfArrays _imagePoints1,
                        InputArrayOfArrays _imagePoints2,
                        InputArray _cameraMatrix1, InputArray _distCoeffs1, CameraModel cameraModel1,
                        InputArray _cameraMatrix2, InputArray _distCoeffs2, CameraModel cameraModel2,
                        InputOutputArray _Rmat, InputOutputArray _Tmat,
                        OutputArray _Emat, OutputArray _Fmat,
                        OutputArrayOfArrays _rvecs, OutputArrayOfArrays _tvecs,
                        OutputArray _perViewErrors, int flags,
                        TermCriteria criteria)
{
    // Only support fisheye camera model and pinhole camera model
    CV_Assert(cameraModel1 == CALIB_MODEL_FISHEYE || cameraModel1 == CALIB_MODEL_PINHOLE);
    CV_Assert(cameraModel2 == CALIB_MODEL_FISHEYE || cameraModel2 == CALIB_MODEL_PINHOLE);

    // Two cameras should contain the same number of frames
    CV_Assert(_objectPoints1.total() == _objectPoints2.total());

    int rtype = CV_64F;
    Mat cameraMatrix1 = _cameraMatrix1.getMat();
    Mat cameraMatrix2 = _cameraMatrix2.getMat();
    Mat distCoeffs1 = _distCoeffs1.getMat();
    Mat distCoeffs2 = _distCoeffs2.getMat();
    cameraMatrix1 = prepareCameraMatrix(cameraMatrix1, rtype, flags);
    cameraMatrix2 = prepareCameraMatrix(cameraMatrix2, rtype, flags);

    int paramNum1 = int(_distCoeffs1.getMat().total()), paramNum2 = int(_distCoeffs2.getMat().total());
    distCoeffs1 = prepareDistCoeffs(distCoeffs1, rtype, paramNum1);
    distCoeffs2 = prepareDistCoeffs(distCoeffs2, rtype, paramNum2);

    if(!(flags & CALIB_USE_EXTRINSIC_GUESS))
    {
        _Rmat.create(3, 3, rtype);
        _Tmat.create(3, 1, rtype);
    }

    int nimages = int(_objectPoints1.total());
    CV_Assert( nimages > 0 );

    Mat objPt1, objPt2, imgPt1, imgPt2, npoints1, npoints2, rvecLM, tvecLM;

    collectCalibrationData( _objectPoints1, _imagePoints1, noArray(),
                            objPt1, imgPt1, noArray(), npoints1 );
    collectCalibrationData( _objectPoints2, _imagePoints2, noArray(),
                            objPt2, imgPt2, noArray(), npoints2 );

    Mat matR = _Rmat.getMat(), matT = _Tmat.getMat();

    bool E_needed = _Emat.needed(), F_needed = _Fmat.needed();
    bool rvecs_needed = _rvecs.needed(), tvecs_needed = _tvecs.needed();
    bool errors_needed = _perViewErrors.needed();

    Mat matE, matF, matErr;
    if( E_needed )
    {
        _Emat.create(3, 3, rtype);
        matE = _Emat.getMat();
    }
    if( F_needed )
    {
        _Fmat.create(3, 3, rtype);
        matF = _Fmat.getMat();
    }

    bool rvecs_mat_vec = _rvecs.isMatVector();
    bool tvecs_mat_vec = _tvecs.isMatVector();

    if( rvecs_needed )
    {
        _rvecs.create(nimages, 1, CV_64FC3);

        if( rvecs_mat_vec )
            rvecLM.create(nimages, 3, CV_64F);
        else
            rvecLM = _rvecs.getMat();
    }
    if( tvecs_needed )
    {
        _tvecs.create(nimages, 1, CV_64FC3);

        if( tvecs_mat_vec )
            tvecLM.create(nimages, 3, CV_64F);
        else
            tvecLM = _tvecs.getMat();
    }

    if( errors_needed )
    {
        _perViewErrors.create(nimages, 2, CV_64F);
        matErr = _perViewErrors.getMat();
    }

    double err = registerCamerasImpl(objPt1, objPt2, imgPt1, imgPt2,
                                    npoints1, npoints2,
                                    cameraMatrix1, distCoeffs1, cameraModel1,
                                    cameraMatrix2, distCoeffs2, cameraModel2,
                                    matR, matT, matE, matF, rvecLM, tvecLM,
                                    matErr, flags, criteria);

    for(int i = 0; i < nimages; i++ )
    {
        if( rvecs_needed && rvecs_mat_vec )
        {
            _rvecs.create(3, 1, CV_64F, i, true);
            Mat rv = _rvecs.getMat(i);
            Mat(rvecLM.row(i).t()).copyTo(rv);
        }
        if( tvecs_needed && tvecs_mat_vec )
        {
            _tvecs.create(3, 1, CV_64F, i, true);
            Mat tv = _tvecs.getMat(i);
            Mat(tvecLM.row(i).t()).copyTo(tv);
        }
    }

    return err;
}
}

/* End of file. */

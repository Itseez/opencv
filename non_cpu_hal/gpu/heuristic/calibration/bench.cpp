// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// The benchmark driver of the accel GPU selection heuristic's calibration (README.md), on the first accel device.
//   bench dump <cases.tsv> <dir>            : runs each case once under "heuristic:exact=0,trust=all,dump=<dir>/<id>.tsv"
//   bench measure <plan.tsv> <out.tsv> <n>  : times each plan line, median of n synchronized calls
// cases.tsv: id op cols rows type param   (op: blur (param = ksize), warp (0 nearest, 1 linear), reduce (dim))
// plan.tsv : id op cols rows type param policy spec   (spec "-" for none; policy "default" or "heuristic[:...]")
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/accel.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace cv { namespace accel {
CV_EXPORTS void setTuning(const String& backend, const String& spec);
CV_EXPORTS void setSelectionPolicy(const String& backend, const String& name, const String& config);
} }
using namespace cv;

struct Case
{
    std::string id, op, type;
    int cols, rows, param;
};

static int parseType(const std::string& s)
{
    for (int depth : { CV_8U, CV_16U, CV_16S, CV_32F })
        for (int cn = 1; cn <= 4; cn++)
            if ("CV_" + s == typeToString(CV_MAKETYPE(depth, cn)))
                return CV_MAKETYPE(depth, cn);
    CV_Error(Error::StsBadArg, "unknown type " + s);
}

static Mat rotation(Size sz)
{
    const double a = std::cos(30 * CV_PI / 180) * 0.9, b = std::sin(30 * CV_PI / 180) * 0.9;
    const double cx = sz.width / 2., cy = sz.height / 2.;
    const double m[6] = { a, b, (1 - a) * cx - b * cy, -b, a, b * cx + (1 - a) * cy };
    return Mat(2, 3, CV_64F, (void*)m).clone();
}

struct Runner
{
    accel::Device d;
    std::map<std::string, UMat> inputs;
    UMat dst;

    UMat& input(const Case& c)
    {
        const std::string key = c.type + cv::format("_%dx%d", c.cols, c.rows);
        if (!inputs.count(key))
        {
            Mat h(c.rows, c.cols, parseType(c.type));
            randu(h, 0, 255);
            inputs[key] = h.upload(d);
        }
        return inputs[key];
    }

    void run(const Case& c)
    {
        UMat& src = input(c);
        if (c.op == "blur")
            GaussianBlur(src, dst, Size(c.param, c.param), 0);
        else if (c.op == "warp")
            warpAffine(src, dst, rotation(src.size()), src.size(), c.param ? INTER_LINEAR : INTER_NEAREST);
        else
            reduce(src, dst, c.param, REDUCE_SUM, CV_32F);
        accel::synchronize(d);
    }
};

static void setPolicy(const accel::Device& d, const std::string& policy)
{
    const size_t colon = policy.find(':');
    accel::setSelectionPolicy(d.backend(), policy.substr(0, colon),
                              colon == std::string::npos ? std::string() : policy.substr(colon + 1));
}

int main(int argc, char** argv)
{
    if (argc < 4)
        return 2;
    const std::string mode = argv[1];
    Runner r;
    r.d = accel::Device::enumerate().at(0);
    std::ifstream in(argv[2]);
    std::string line;
    if (mode == "dump")
    {
        while (std::getline(in, line))
        {
            std::stringstream ss(line);
            Case c;
            ss >> c.id >> c.op >> c.cols >> c.rows >> c.type >> c.param;
            setPolicy(r.d, std::string("heuristic:exact=0,trust=all,dump=") + argv[3] + "/" + c.id + ".tsv");
            r.run(c);
        }
        printf("%s\n", r.d.description().c_str());
        return 0;
    }
    FILE* out = fopen(argv[3], "w");
    const int n = argc > 4 ? atoi(argv[4]) : 10;
    fprintf(out, "id\tpolicy\tspec\tmedian_us\tmin_us\tondevice\n");
    std::string lastPolicy, lastCase;
    int count = 0;
    while (std::getline(in, line))
    {
        std::stringstream ss(line);
        Case c;
        std::string policy, spec;
        ss >> c.id >> c.op >> c.cols >> c.rows >> c.type >> c.param >> policy >> spec;
        if (policy != lastPolicy)
        {
            setPolicy(r.d, policy);
            lastPolicy = policy;
        }
        accel::setTuning(r.d.backend(), spec == "-" ? String() : String(spec));
        if (c.id != lastCase)
        {
            // a new input and output: settle allocations and caches before the first measurement
            for (int i = 0; i < 50; i++)
                r.run(c);
            lastCase = c.id;
        }
        std::vector<double> t(n);
        for (int i = 0; i < 2; i++)
            r.run(c);
        for (int i = 0; i < n; i++)
        {
            const auto a = std::chrono::steady_clock::now();
            r.run(c);
            t[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
        }
        const bool onDevice = r.dst.u && r.dst.u->hostCopyObsolete();
        std::sort(t.begin(), t.end());
        fprintf(out, "%s\t%s\t%s\t%.2f\t%.2f\t%d\n", c.id.c_str(), policy.c_str(), spec.c_str(), t[n / 2], t[0],
                (int)onDevice);
        if (++count % 500 == 0)
        {
            fflush(out);
            fprintf(stderr, "%d lines\n", count);
        }
    }
    accel::setTuning(r.d.backend(), String());
    fclose(out);
    printf("%s, %d lines\n", r.d.description().c_str(), count);
    return 0;
}

// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_HEURISTIC_POLICY_HPP
#define OPENCV_NON_CPU_HAL_GPU_HEURISTIC_POLICY_HPP

// Non-CPU HAL, GPU: the selection heuristic, the selection policy "heuristic" (compiled with the GPU backend). For a
// kernel it prices each compiled variant under the run-time configurations its family offers, keeps those that pass
// the validation every choice passes, and picks the one the model predicts fastest; the kernel's default stays unless
// another is predicted faster by a margin. For a choice of algorithm it prices each algorithm's whole plan, its
// launches at their best plus its workspace. Nothing is compiled, launched or measured. Choices are kept per thread,
// so a repeated call costs a lookup. Its settings come after "heuristic:" as key=value pairs separated by commas.

#include "model.hpp"
#include "profiles.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! the run-time configurations the heuristic prices per variant, at most
enum { MAX_CANDIDATES = 64, CHOICE_CACHE_SIZE = 256 };

/** @brief The settings of a heuristic policy. */
struct HeuristicSettings
{
    std::string dump;           // a file every priced candidate is appended to, with its features, for calibration
    bool reuse = true;          // keep choices per thread
    bool exact = true;          // keep the results of the kernel's default variant (TunableKernel::sameResults)
    bool trustAll = false;      // choose for every kernel, not only those its architecture's calibration trusts
    double margin = 0.02;       // how much faster than the default another choice must be predicted
    double workspaceMB = -1;    // the most temporary memory a plan may take, -1 for a quarter of the device's
    std::vector<std::pair<std::string, double> > coefficients;     // Calibration fields to replace, by name
};

//! sets the Calibration field @p name; false when there is none
inline bool setCoefficient(Calibration& c, const std::string& name, double v)
{
    double* const fields[] = { &c.dram, &c.cache, &c.memInstr, &c.shared, &c.fp, &c.integer, &c.launchUs,
                               &c.barrierCycles, &c.blockCycles, &c.workspaceUs, &c.latencyCycles, &c.cacheMB,
                               &c.latencyKB, &c.issueWarps, &c.tailWeight, &c.overlap };
    static const char* const names[] = { "dram", "cache", "memInstr", "shared", "fp", "integer", "launchUs",
                                         "barrierCycles", "blockCycles", "workspaceUs", "latencyCycles", "cacheMB",
                                         "latencyKB", "issueWarps", "tailWeight", "overlap" };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
        if (name == names[i])
        {
            *fields[i] = v;
            return true;
        }
    return false;
}

inline HeuristicSettings heuristicSettings(const std::string& config)
{
    HeuristicSettings s;
    const std::vector<std::string> parts = splitOn(config, ',');
    for (size_t i = 0; i < parts.size(); i++)
    {
        if (parts[i].empty())
            continue;
        const size_t eq = parts[i].find('=');
        if (eq == std::string::npos)
            tuningError("heuristic", "expected key=value in '" + parts[i] + "'");
        const std::string key = trimmed(parts[i].substr(0, eq)), value = trimmed(parts[i].substr(eq + 1));
        char* end = 0;
        const double number = strtod(value.c_str(), &end);
        const bool isNumber = !value.empty() && end && *end == 0;
        Calibration probe = CALIBRATIONS[0];
        if (key == "dump")
            s.dump = value;
        else if ((key == "reuse" || key == "exact") && (value == "0" || value == "1"))
            (key == "reuse" ? s.reuse : s.exact) = value == "1";
        else if (key == "trust" && value == "all")
            s.trustAll = true;
        else if (key == "margin" && isNumber && number >= 0 && number < 1)
            s.margin = number;
        else if (key == "workspaceMB" && isNumber)
            s.workspaceMB = number;
        else if (isNumber && number > 0 && setCoefficient(probe, key, number))
            s.coefficients.push_back(std::make_pair(key, number));
        else
            tuningError("heuristic", "unknown setting or value '" + parts[i] + "'");
    }
    return s;
}

//! "kernel:param=value,...,block=WxHxD,runtime=value,...", which a manual tuning takes back
inline std::string specOf(const TunableKernel& k, const kernels::KernelChoice& c)
{
    std::string s = std::string(k.name) + ":";
    const kernels::VariantInfo v = k.variant(c.variant);
    for (int i = 0; i < v.count; i++)
    {
        const kernels::Param& p = v.params[i];
        s += cv::format("%s=", p.name) + (p.labels ? std::string(p.labels[p.value]) : cv::format("%d", p.value)) + ",";
    }
    s += cv::format("block=%dx%dx%d", c.launch.blockX, c.launch.blockY, c.launch.blockZ);
    for (int i = 0; i < k.runtimeParamCount; i++)
        s += cv::format(",%s=%d", k.runtimeParams[i].name, c.launch.params[i]);
    return s;
}

inline bool sameChoice(const TunableKernel& k, const kernels::KernelChoice& a, const kernels::KernelChoice& b)
{
    if (a.variant != b.variant || a.launch.blockX != b.launch.blockX || a.launch.blockY != b.launch.blockY ||
        a.launch.blockZ != b.launch.blockZ)
        return false;
    for (int i = 0; i < k.runtimeParamCount; i++)
        if (a.launch.params[i] != b.launch.params[i])
            return false;
    return true;
}

/** @brief What a choice is kept under: the policy, the kernel, the device and the work, its detail by content. */
struct ChoiceKey
{
    unsigned long long policy = 0, detail = 0;
    const TunableKernel* kernel = 0;
    int device = -1, rows = 0, cols = 0, type = -1;

    bool operator==(const ChoiceKey& o) const
    {
        return policy == o.policy && detail == o.detail && kernel == o.kernel && device == o.device &&
               rows == o.rows && cols == o.cols && type == o.type;
    }
};

struct KeptChoice
{
    ChoiceKey key;
    bool found = false;
    kernels::KernelChoice choice;
    double seconds = 0;
};

/** @brief The lines a selection appends to the dump: a header once, then one per priced candidate. */
class CandidateDump
{
public:
    explicit CandidateDump(const std::string& path) : path_(path) {}

    bool on() const { return !path_.empty(); }

    void add(const std::string& line)
    {
        if (on())
            lines_ += line + "\n";
    }

    ~CandidateDump()
    {
        if (lines_.empty())
            return;
        static std::mutex m;
        std::lock_guard<std::mutex> lock(m);
        FILE* f = fopen(path_.c_str(), "a");
        if (!f)
            return;
        if (ftell(f) == 0)
            fputs("kind\tkernel\trows\tcols\ttype\tdetail\tspec\tstatus\tpredicted_us\tfpOps\tintOps\tmemInstr\t"
                  "cacheBytes\tdramBytes\tsharedBytes\tbarriers\tbytesInFlight\tserialLoads\tblocks\tblocksPerUnit\t"
                  "warpsPerBlock\tactiveWarps\twaves\ttailEff\tlaneEff\tunitUtil\twarpSize\tbusiestBlocks\tclockHz\t"
                  "dramBasis\tcacheBasis\tmemInstrBasis\tsharedBasis\tfpBasis\tintBasis\tcacheBytesBasis\t"
                  "workspaceBytes\tstages\tvariant\n", f);
        fputs(lines_.c_str(), f);
        fclose(f);
    }

private:
    std::string path_, lines_;
};

inline std::string workDescription(const kernels::Workload& w)
{
    std::string detail;
    const unsigned char* b = (const unsigned char*)w.detail;
    for (int i = 0; b && i < w.detailBytes; i++)
        detail += cv::format("%02x", b[i]);
    return cv::format("%d\t%d\t%s\t", w.rows, w.cols, typeToString(w.type).c_str()) + (detail.empty() ? "-" : detail);
}

class HeuristicPolicy CV_FINAL : public SelectionPolicy
{
public:
    explicit HeuristicPolicy(const std::string& config) : settings_(heuristicSettings(config)), id_(nextId()) {}

    bool choose(const TunableKernel& kernel, const DeviceInfo& device, const kernels::Workload& work,
                kernels::KernelChoice& choice) const CV_OVERRIDE
    {
        double seconds = 0;
        return best(kernel, device, work, choice, seconds);
    }

private:
    static unsigned long long nextId()
    {
        static std::atomic<unsigned long long> n(0);
        return ++n;
    }

    /* The cheapest valid choice of @p k for @p w and its predicted time; false when the heuristic cannot price k (no
       cost model) or nothing valid runs it. */
    bool best(const TunableKernel& k, const DeviceInfo& d, const kernels::Workload& w, kernels::KernelChoice& c,
              double& seconds) const
    {
        if (!k.plan && !(k.cost && k.candidates))
            return false;
        ChoiceKey key;
        KeptChoice* kept = settings_.reuse ? keptFor(k, d, w, key) : 0;
        if (kept && kept->key == key)
        {
            c = kept->choice;
            seconds = kept->seconds;
            return kept->found;
        }
        Calibration cal = calibrationOf(d.arch);
        for (size_t i = 0; i < settings_.coefficients.size(); i++)
            setCoefficient(cal, settings_.coefficients[i].first, settings_.coefficients[i].second);
        const DeviceProfile p = deviceProfile(d, cal);
        CandidateDump dump(settings_.dump);
        // a kernel its architecture does not trust keeps its default, which is kept too, so it costs a lookup
        const bool trusted = settings_.trustAll || trustedKernel(cal, k.name);
        const bool found = trusted && (k.plan ? bestPlan(k, d, p, w, c, seconds, dump)
                                              : bestLaunch(k, d, p, w, c, seconds, dump));
        if (found)
        {
            CV_LOG_DEBUG(NULL, "accel(" CV_GPU_RUNTIME ") heuristic: " << specOf(k, c) << " for " << w.rows << "x"
                         << w.cols << " " << typeToString(w.type) << ", predicted " << seconds * 1e6 << " us");
        }
        if (kept)
        {
            kept->key = key;
            kept->found = found;
            kept->choice = c;
            kept->seconds = seconds;
        }
        return found;
    }

    //! the slot of the per-thread table that keeps choices for @p key; NULL when @p w cannot be told apart by content
    KeptChoice* keptFor(const TunableKernel& k, const DeviceInfo& d, const kernels::Workload& w, ChoiceKey& key) const
    {
        if (w.detail && w.detailBytes <= 0)
            return 0;
        unsigned long long h = 1469598103934665603ull;     // FNV-1a over the detail
        const unsigned char* b = (const unsigned char*)w.detail;
        for (int i = 0; b && i < w.detailBytes; i++)
            h = (h ^ b[i]) * 1099511628211ull;
        key.policy = id_;
        key.detail = h;
        key.kernel = &k;
        key.device = d.index;
        key.rows = w.rows;
        key.cols = w.cols;
        key.type = w.type;
        unsigned long long slot = h ^ (unsigned long long)(size_t)&k ^ ((unsigned long long)w.rows << 20) ^
                                  ((unsigned long long)w.cols << 40) ^ ((unsigned long long)w.type << 8) ^
                                  ((unsigned long long)d.index << 4) ^ id_;
        slot ^= slot >> 29;
        static thread_local KeptChoice table[CHOICE_CACHE_SIZE];
        return &table[(slot * 0x9E3779B97F4A7C15ull >> 32) % CHOICE_CACHE_SIZE];
    }

    /* Prices @p c in @p seconds, its variant's calibrated factor @p factor (variantFactor()); false, and nothing
       priced, when it does not pass validation. */
    static bool price(const TunableKernel& k, const DeviceInfo& d, const DeviceProfile& p, const kernels::Workload& w,
                      const kernels::KernelChoice& c, double factor, double& seconds, CandidateDump& dump)
    {
        if (!KernelTuning::valid(k, c, d, w))
        {
            if (dump.on())
            {
                std::string why;
                KernelTuning::valid(k, c, d, w, &why);
                dump.add("launch\t" + std::string(k.name) + "\t" + workDescription(w) + "\t" + specOf(k, c) +
                         "\trejected: " + why);
            }
            return false;
        }
        const kernels::LaunchShape s = k.shape(c.variant, w, c.launch);
        kernels::KernelResources r;
        const bool known = k.resources && k.resources(w.type, c.variant, d.index, r);
        const Residency z = residency(s, known ? &r : 0, d);
        const KernelCost cost = k.cost(c.variant, w, c.launch, s, d);
        const Prediction t = predict(cost, z, p, factor);
        seconds = t.seconds;
        if (dump.on())
        {
            // the columns of the dump's header, in its order
            const double features[] = { seconds * 1e6, cost.fpOps, cost.intOps, cost.memInstructions, cost.cacheBytes,
                                        cost.dramBytes, cost.sharedBytes, cost.barriersPerBlock, cost.bytesInFlight,
                                        cost.serialLoads,
                                        z.blocks, z.blocksPerUnit, z.warpsPerBlock, z.activeWarps, z.waves,
                                        z.tailEfficiency, z.laneEfficiency, z.unitUtilization, z.warpSize,
                                        z.busiestBlocks, p.basis.clockHz,
                                        p.basis.dramBytesPerSec, p.basis.cacheBytesPerSec, p.basis.memInstrPerSec,
                                        p.basis.sharedBytesPerSec, p.basis.fpOpsPerSec, p.basis.intOpsPerSec,
                                        p.basis.cacheBytes };
            std::string line = cv::format("launch\t%s\t", k.name) + workDescription(w) + "\t" + specOf(k, c) + "\tok";
            for (double f : features)
                line += cv::format("\t%.6g", f);
            dump.add(line + "\t0\t-\t" + stableKey(k, c.variant));
        }
        return true;
    }

    /* Every compiled variant under every candidate configuration, the default first: another must be predicted
       faster than it by the margin. Ties go to the first priced, so the choice is deterministic. */
    bool bestLaunch(const TunableKernel& k, const DeviceInfo& d, const DeviceProfile& p, const kernels::Workload& w,
                    kernels::KernelChoice& c, double& seconds, CandidateDump& dump) const
    {
        kernels::LaunchConfig configs[MAX_CANDIDATES];
        const int n = std::min(k.candidates(d, w, configs, MAX_CANDIDATES), (int)MAX_CANDIDATES);
        double bar = std::numeric_limits<double>::infinity(), t = 0;
        bool found = false;
        if (price(k, d, p, w, k.defaults, variantFactor(d.arch, stableKey(k, k.defaults.variant)), t, dump))
        {
            bar = t * (1 - settings_.margin);
            c = k.defaults;
            seconds = t;
            found = true;
        }
        for (int v = 0; v < k.variantCount; v++)
        {
            if (settings_.exact && k.sameResults && !k.sameResults(k.defaults.variant, v))
                continue;
            const double factor = variantFactor(d.arch, stableKey(k, v));
            for (int i = 0; i < n; i++)
            {
                kernels::KernelChoice x;
                x.variant = v;
                x.launch = configs[i];
                if (sameChoice(k, x, k.defaults) || !price(k, d, p, w, x, factor, t, dump) || t >= bar)
                    continue;
                bar = t;
                c = x;
                seconds = t;
                found = true;
            }
        }
        return found;
    }

    /* Each algorithm the operation can run for @p w, priced as its launches at their best plus taking its workspace,
       within the workspace budget; the default algorithm first, under the margin. */
    bool bestPlan(const TunableKernel& k, const DeviceInfo& d, const DeviceProfile& p, const kernels::Workload& w,
                  kernels::KernelChoice& c, double& seconds, CandidateDump& dump) const
    {
        const double budget = settings_.workspaceMB >= 0 ? settings_.workspaceMB * (1 << 20)
                            : d.totalMemory ? d.totalMemory / 4. : std::numeric_limits<double>::infinity();
        double bar = std::numeric_limits<double>::infinity();
        bool found = false;
        for (int pass = 0; pass < 2; pass++)
            for (int v = 0; v < k.variantCount; v++)
            {
                // the default algorithm in the first pass, the others in the second
                if ((v == k.defaults.variant) != (pass == 0) ||
                    (settings_.exact && k.sameResults && !k.sameResults(k.defaults.variant, v)))
                    continue;
                AlgorithmPlan plan;
                if (!k.plan(v, w, plan) || plan.workspaceBytes > budget)
                    continue;
                double total = plan.workspaceBytes ? p.workspace : 0;
                std::string stages;
                bool priced = true;
                for (int i = 0; i < plan.stages && priced; i++)
                {
                    kernels::KernelChoice sc;
                    double st = 0;
                    priced = best(*plan.kernel[i], d, plan.work[i], sc, st);
                    total += st;
                    stages += (i ? ";" : "") + specOf(*plan.kernel[i], sc);
                }
                kernels::KernelChoice x = k.defaults;
                x.variant = v;
                if (dump.on())
                    dump.add(cv::format("plan\t%s\t", k.name) + workDescription(w) + "\t" + specOf(k, x) +
                             (priced ? cv::format("\tok\t%.4f", total * 1e6) : std::string("\tunpriced\t-")) +
                             std::string(28, '\t') + cv::format("%zu\t", plan.workspaceBytes) + stages + "\t-");
                if (!priced || total >= bar)
                    continue;
                bar = pass == 0 ? total * (1 - settings_.margin) : total;
                c = x;
                seconds = total;
                found = true;
            }
        return found;
    }

    HeuristicSettings settings_;
    unsigned long long id_;
};

std::shared_ptr<SelectionPolicy> createHeuristicPolicy(const std::string& config)
{
    return std::make_shared<HeuristicPolicy>(config);
}

//! makes the policy "heuristic" available
struct HeuristicRegistration
{
    HeuristicRegistration() { KernelTuning::get().addPolicy("heuristic", &createHeuristicPolicy); }
};

const HeuristicRegistration heuristicRegistration;

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_HEURISTIC_POLICY_HPP

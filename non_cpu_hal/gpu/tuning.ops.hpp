// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_TUNING_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_TUNING_OPS_HPP

// Non-CPU HAL, GPU: how the operations select, validate and describe the launches of their tunable kernels, and how
// the modules register their operations (compiled with the GPU backend).

#include <climits>
#include <tuple>

#include "heuristic/cost.hpp"

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! the most threads a block has on any CUDA or HIP device
const int MAX_BLOCK_THREADS = 1024;

/** @brief What selection, its validation and selection policies know about a device. Peak memory bandwidth is
2 * memoryClockKHz * memoryBusBits / 8 bytes per millisecond. */
struct DeviceInfo
{
    int index = -1;
    std::string name;                   // the runtime's name and the architecture, "NVIDIA GeForce RTX 4080 (sm_89)"
    std::string arch;                   // "sm_89", "gfx1151"
    int computeMajor = 0, computeMinor = 0;
    int computeUnits = 0;               // multiprocessors or compute units
    int clockKHz = 0;                   // the peak clock of the compute units
    int warpSize = 32;
    int maxThreadsPerBlock = MAX_BLOCK_THREADS;
    int maxBlock[3] = { MAX_BLOCK_THREADS, MAX_BLOCK_THREADS, 64 };
    int maxGrid[3] = { INT_MAX, 65535, 65535 };
    int maxThreadsPerComputeUnit = 0, maxBlocksPerComputeUnit = 0;
    int registersPerBlock = 0, registersPerComputeUnit = 0;
    size_t sharedMemPerBlock = 0, sharedMemPerComputeUnit = 0;
    size_t totalMemory = 0, l2CacheBytes = 0;
    int memoryClockKHz = 0, memoryBusBits = 0;
    bool integrated = false;
};

/** @brief A tunable kernel as selection sees it. Its address identifies it, so no lookup goes by name once it is
registered; @p name, @p version and a variant's parameters name a choice across processes (stableKey()). */
struct TunableKernel
{
    const char* name = 0;
    int version = 1;                                    // of the variant list, for keys kept across builds
    int variantCount = 0;
    kernels::VariantInfo (*variant)(int id) = 0;
    const kernels::Param* runtimeParams = 0;           // the kernel's own run-time parameters, LaunchConfig::params
    int runtimeParamCount = 0;
    kernels::KernelChoice defaults;
    //! the derived parameters of variant @p id launched as @p l for @p w
    kernels::LaunchShape (*shape)(int id, const kernels::Workload& w, const kernels::LaunchConfig& l) = 0;
    //! what variant @p id of the instance for images of @p type takes on @p device, the current one; false if unknown
    bool (*resources)(int type, int id, int device, kernels::KernelResources& r) = 0;
    //! the checks the kernel adds to the common ones, NULL when none
    bool (*accepts)(const kernels::KernelChoice& c, const DeviceInfo& d, const kernels::Workload& w) = 0;
    //! the temporary device memory a launch needs, NULL when none
    size_t (*workspace)(const kernels::KernelChoice& c, const kernels::Workload& w) = 0;

    // what the selection heuristic (heuristic/policy.hpp) knows of the kernel; it leaves a kernel without them alone

    //! the work of variant @p id launched as @p l, shaped @p s, for @p w on @p d
    KernelCost (*cost)(int id, const kernels::Workload& w, const kernels::LaunchConfig& l,
                       const kernels::LaunchShape& s, const DeviceInfo& d) = 0;
    //! the run-time configurations worth pricing for @p w on @p d, at most @p capacity into @p out; how many
    int (*candidates)(const DeviceInfo& d, const kernels::Workload& w, kernels::LaunchConfig* out, int capacity) = 0;
    //! for a choice of algorithm, which launches nothing itself: what algorithm @p id runs for @p w, false when it
    //! cannot run it
    bool (*plan)(int id, const kernels::Workload& w, AlgorithmPlan& out) = 0;
    //! whether variants @p a and @p b compute the same results, NULL when all do
    bool (*sameResults)(int a, int b) = 0;
};

template<typename Variants>
kernels::VariantInfo variantOf(int id)
{
    return kernels::variantInfo(Variants(), id);
}

/** @brief The description of @p Kernel (its Variants and shape<Config>()), which runs its first variant by default with
@p params at their defaults; the family sets the rest. */
template<typename Kernel>
TunableKernel tunableKernel(const char* name, const kernels::Param* params, int paramCount,
                            bool (*resources)(int, int, int, kernels::KernelResources&),
                            bool (*accepts)(const kernels::KernelChoice&, const DeviceInfo&, const kernels::Workload&))
{
    CV_Assert(paramCount >= 0 && paramCount <= kernels::MAX_RUNTIME_PARAMS);
    TunableKernel k;
    k.name = name;
    k.variantCount = Kernel::Variants::size;
    k.variant = &variantOf<typename Kernel::Variants>;
    k.runtimeParams = params;
    k.runtimeParamCount = paramCount;
    for (int i = 0; i < paramCount; i++)
        k.defaults.launch.params[i] = params[i].value;
    k.shape = &kernels::variantShape<Kernel>;
    k.resources = resources;
    k.accepts = accepts;
    return k;
}

/** @brief How a kernel runs where no manual tuning applies: a heuristic, a tuned table, an autotuner, ... It picks
among the compiled variants from what it knows of the device and the work and never changes a kernel; a choice that
fails validation runs the kernel's default instead. A policy registers a factory by name (KernelTuning::addPolicy)
and is chosen with accel::setSelectionPolicy() or OPENCV_ACCEL_<RUNTIME>_POLICY="name[:config]". */
class SelectionPolicy
{
public:
    virtual ~SelectionPolicy() {}
    //! true when it filled @p choice (the kernel's default on entry), false to keep the default
    virtual bool choose(const TunableKernel& kernel, const DeviceInfo& device, const kernels::Workload& work,
                        kernels::KernelChoice& choice) const = 0;
};

typedef std::shared_ptr<SelectionPolicy> (*PolicyFactory)(const std::string& config);

inline std::string trimmed(const std::string& s)
{
    const size_t b = s.find_first_not_of(" \t"), e = s.find_last_not_of(" \t");
    return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
}

inline std::vector<std::string> splitOn(const std::string& s, char sep)
{
    std::vector<std::string> parts;
    size_t b = 0;
    for (size_t e; (e = s.find(sep, b)) != std::string::npos; b = e + 1)
        parts.push_back(trimmed(s.substr(b, e - b)));
    parts.push_back(trimmed(s.substr(b)));
    return parts;
}

//! a decimal number of at most 9 digits with an optional sign into @p v; false for anything else
inline bool integer(const std::string& s, int& v)
{
    const size_t digits = s.find_first_not_of("+-") == 1 ? 1 : 0;
    if (s.size() <= digits || s.size() - digits > 9 || s.find_first_not_of("0123456789", digits) != std::string::npos)
        return false;
    v = atoi(s.c_str());
    return true;
}

//! the value @p s gives parameter @p p: a number, one of its labels, or true/false/on/off; false when none
inline bool paramValue(const kernels::Param& p, const std::string& s, int& v)
{
    for (int i = 0; i < p.labelCount; i++)
        if (s == p.labels[i])
        {
            v = i;
            return true;
        }
    if (s == "true" || s == "on" || s == "false" || s == "off")
    {
        v = s == "true" || s == "on";
        return true;
    }
    return integer(s, v);
}

//! "8UC3" or "CV_8UC3" as CV_8UC3, up to 4 channels; -1 for anything else
inline int typeFromString(const std::string& s)
{
    const std::string name = s.compare(0, 3, "CV_") == 0 ? s : "CV_" + s;
    for (int depth = 0; depth < CV_DEPTH_CURR_MAX; depth++)
        for (int cn = 1; cn <= 4; cn++)
            if (name == typeToString(CV_MAKETYPE(depth, cn)))
                return CV_MAKETYPE(depth, cn);
    return -1;
}

//! "algo=block,px=1": the parameters @p params with the values @p values, by label where they have one
inline std::string describe(const kernels::VariantInfo& params, const int* values)
{
    std::string s;
    for (int i = 0; i < params.count; i++)
    {
        const kernels::Param& p = params.params[i];
        const int v = values ? values[i] : p.value;
        s += std::string(i ? "," : "") + p.name + "=" +
             (v >= 0 && v < p.labelCount ? std::string(p.labels[v]) : cv::format("%d", v));
    }
    return s;
}

//! the name of a choice that outlives the process: kernel, version of its variant list, and the variant's parameters
inline std::string stableKey(const TunableKernel& k, int variant)
{
    return cv::format("%s/v%d/", k.name, k.version) + describe(k.variant(variant), 0);
}

CV_NORETURN inline void tuningError(const std::string& where, const std::string& what)
{
    CV_Error_(Error::StsBadArg, ("accel(" CV_GPU_RUNTIME ") tuning '%s': %s", where.c_str(), what.c_str()));
}

/** @brief Choices per kernel, type and device from a spec "kernel[@type][#device]:key=value,...;...": block (WxH or
WxHxD), the kernel's run-time parameters, and its compile-time parameters, which pick a variant. An entry for a type
overrides one for a device, which overrides the kernel's. A strict table (a manual tuning) refuses an unknown
kernel, key, value or variant; a lenient one (a shipped table) skips the entry, as a build may lack it. */
class TuningTable
{
public:
    struct Entry
    {
        int type, device;               // -1 for every type, every device
        kernels::KernelChoice choice;   // with the settings of the entries it is more specific than
    };

    TuningTable(const std::string& spec, const std::map<std::string, const TunableKernel*>& kernels, int deviceCount,
                bool strict)
    {
        std::map<Key, Settings> settings;
        const std::vector<std::string> parts = splitOn(spec, ';');
        for (size_t i = 0; i < parts.size(); i++)
            if (!parts[i].empty())
                parseEntry(parts[i], kernels, deviceCount, strict, settings);
        for (std::map<Key, Settings>::const_iterator e = settings.begin(); e != settings.end(); ++e)
            build(e->first, settings, strict);
    }

    bool empty() const { return entries_.empty(); }

    //! the most specific entry for @p k on @p device for an image of @p type, NULL when none applies
    const Entry* find(const TunableKernel& k, int type, int device) const
    {
        std::map<const TunableKernel*, std::vector<Entry> >::const_iterator i = entries_.find(&k);
        if (i == entries_.end())
            return 0;
        const Entry* best = 0;
        int bestScore = -1;
        for (size_t j = 0; j < i->second.size(); j++)
        {
            const Entry& e = i->second[j];
            if ((e.type >= 0 && e.type != type) || (e.device >= 0 && e.device != device))
                continue;
            const int score = (e.type >= 0 ? 2 : 0) + (e.device >= 0 ? 1 : 0);
            if (score > bestScore)
            {
                best = &e;
                bestScore = score;
            }
        }
        return best;
    }

private:
    typedef std::tuple<const TunableKernel*, int, int> Key;    // kernel, type and device, -1 for every one
    typedef std::vector<std::pair<std::string, std::string> > Settings;

    static void parseEntry(const std::string& entry, const std::map<std::string, const TunableKernel*>& kernels,
                           int deviceCount, bool strict, std::map<Key, Settings>& settings)
    {
        const size_t colon = entry.find(':');
        if (colon == std::string::npos)
            tuningError(entry, "expected kernel:key=value,...");
        const std::string name = trimmed(entry.substr(0, colon));
        const size_t at = name.find('@'), hash = name.find('#');
        const std::string kernel = trimmed(name.substr(0, std::min(at, hash)));
        // "@type" and "#device" each run to the other or to the end
        const std::string typeName = at == std::string::npos ? std::string()
                                   : trimmed(name.substr(at + 1, hash > at ? hash - at - 1 : std::string::npos));
        const std::string deviceIndex = hash == std::string::npos ? std::string()
                                      : trimmed(name.substr(hash + 1, at > hash ? at - hash - 1 : std::string::npos));
        int type = -1, device = -1;
        if (at != std::string::npos && (type = typeFromString(typeName)) < 0)
            tuningError(entry, "unknown type after @");
        if (hash != std::string::npos &&
            (!integer(deviceIndex, device) || device < 0 || (strict && device >= deviceCount)))
            tuningError(entry, "no such device after #");
        std::map<std::string, const TunableKernel*>::const_iterator k = kernels.find(kernel);
        if (k == kernels.end())
        {
            if (!strict)
                return;
            std::string names;
            for (std::map<std::string, const TunableKernel*>::const_iterator i = kernels.begin(); i != kernels.end();
                 ++i)
                names += (i == kernels.begin() ? "" : ", ") + i->first;
            tuningError(entry, "unknown kernel; the tunable ones are " + names);
        }
        Settings s;
        const std::vector<std::string> kvs = splitOn(entry.substr(colon + 1), ',');
        for (size_t i = 0; i < kvs.size(); i++)
        {
            const size_t eq = kvs[i].find('=');
            if (eq == std::string::npos)
                tuningError(entry, "expected key=value");
            s.push_back(std::make_pair(trimmed(kvs[i].substr(0, eq)), trimmed(kvs[i].substr(eq + 1))));
            kernels::LaunchConfig probe;
            std::vector<int> values;
            const std::string why = apply(*k->second, s.back(), probe, values);
            if (!why.empty())
            {
                if (!strict)
                    return;
                tuningError(entry, why);
            }
        }
        Settings& all = settings[Key(k->second, type, device)];
        all.insert(all.end(), s.begin(), s.end());
    }

    void build(const Key& key, const std::map<Key, Settings>& settings, bool strict)
    {
        const TunableKernel& k = *std::get<0>(key);
        const int type = std::get<1>(key), device = std::get<2>(key);
        Entry e;
        e.type = type;
        e.device = device;
        e.choice = k.defaults;
        const kernels::VariantInfo info = k.variant(k.defaults.variant);
        std::vector<int> values(info.count);
        for (int i = 0; i < info.count; i++)
            values[i] = info.params[i].value;
        // the entries this one is more specific than first, from the kernel's
        const Key order[] = { Key(&k, -1, -1), Key(&k, -1, device), Key(&k, type, -1), key };
        for (int i = 0; i < 4; i++)
        {
            bool seen = false;
            for (int j = 0; j < i; j++)
                seen = seen || order[j] == order[i];
            std::map<Key, Settings>::const_iterator s = settings.find(order[i]);
            if (seen || s == settings.end())
                continue;
            for (size_t j = 0; j < s->second.size(); j++)
                apply(k, s->second[j], e.choice.launch, values);
        }
        e.choice.variant = findVariant(k, values);
        if (e.choice.variant < 0)
        {
            if (!strict)
                return;
            std::string compiled;
            for (int v = 0; v < k.variantCount; v++)
                compiled += (v ? "; " : "") + describe(k.variant(v), 0);
            tuningError(k.name, "no variant " + describe(info, values.empty() ? 0 : &values[0]) +
                        " is compiled; there are " + compiled);
        }
        entries_[&k].push_back(e);
    }

    /* One key=value into @p l or the compile-time @p values (at the kernel's defaults when empty); empty, or why it
       is wrong. A block has positive dimensions of at most MAX_BLOCK_THREADS, checked before they are multiplied. */
    static std::string apply(const TunableKernel& k, const std::pair<std::string, std::string>& kv,
                             kernels::LaunchConfig& l, std::vector<int>& values)
    {
        const std::string& key = kv.first;
        const std::string& value = kv.second;
        if (key == "block")
        {
            const std::vector<std::string> dims = splitOn(value, 'x');
            int b[3] = { 0, 0, 1 };
            bool ok = dims.size() == 2 || dims.size() == 3;
            for (size_t i = 0; ok && i < dims.size(); i++)
                ok = integer(dims[i], b[i]) && b[i] >= 1 && b[i] <= MAX_BLOCK_THREADS;
            if (!ok)
                return cv::format("block takes WxH or WxHxD, each from 1 to %d", MAX_BLOCK_THREADS);
            if ((long long)b[0] * b[1] * b[2] > MAX_BLOCK_THREADS)
                return cv::format("a block has at most %d threads", MAX_BLOCK_THREADS);
            l.blockX = b[0];
            l.blockY = b[1];
            l.blockZ = b[2];
            return std::string();
        }
        for (int i = 0; i < k.runtimeParamCount; i++)
        {
            const kernels::Param& p = k.runtimeParams[i];
            if (key != p.name)
                continue;
            int v = 0;
            if (!paramValue(p, value, v) || v < p.minValue || v > p.maxValue)
                return cv::format("%s takes a value from %d to %d", p.name, p.minValue, p.maxValue);
            l.params[i] = v;
            return std::string();
        }
        const kernels::VariantInfo info = k.variant(0);
        if (values.empty())
            for (int i = 0; i < info.count; i++)
                values.push_back(info.params[i].value);
        for (int i = 0; i < info.count; i++)
        {
            const kernels::Param& p = info.params[i];
            if (key != p.name)
                continue;
            int v = 0;
            if (!paramValue(p, value, v))
                return std::string(p.name) + " takes a number" + (p.labelCount ? " or one of its names" : "");
            values[i] = v;
            return std::string();
        }
        std::string keys = "block";
        for (int i = 0; i < k.runtimeParamCount; i++)
            keys += std::string(", ") + k.runtimeParams[i].name;
        for (int i = 0; i < info.count; i++)
            keys += std::string(", ") + info.params[i].name;
        return "unknown key '" + key + "'; the keys are " + keys;
    }

    //! the variant of @p k with the compile-time @p values, -1 when none is compiled
    static int findVariant(const TunableKernel& k, const std::vector<int>& values)
    {
        for (int v = 0; v < k.variantCount; v++)
        {
            const kernels::VariantInfo info = k.variant(v);
            bool same = info.count == (int)values.size();
            for (int i = 0; same && i < info.count; i++)
                same = info.params[i].value == values[i];
            if (same)
                return v;
        }
        return -1;
    }

    std::map<const TunableKernel*, std::vector<Entry> > entries_;
};

/** @brief One consistent view of how kernels run: the manual tuning and the selection policy. An operation takes one
(currentTuning()) for all its launches; a new tuning or policy replaces the view, and an operation holding the old
one finishes with it. */
struct TuningSnapshot
{
    std::shared_ptr<const TuningTable> manual;
    std::shared_ptr<const SelectionPolicy> policy;
};

/** @brief The selection policy of a tuning table (policy "table"): a lenient TuningTable, such as one tuned offline per
GPU, whose entries run where they are valid and leave the kernels' defaults elsewhere. */
class TablePolicy CV_FINAL : public SelectionPolicy
{
public:
    explicit TablePolicy(const std::shared_ptr<const TuningTable>& table) : table_(table) {}

    bool choose(const TunableKernel& kernel, const DeviceInfo& device, const kernels::Workload& work,
                kernels::KernelChoice& choice) const CV_OVERRIDE
    {
        const TuningTable::Entry* e = table_->find(kernel, work.type, device.index);
        if (!e)
            return false;
        choice = e->choice;
        return true;
    }

private:
    std::shared_ptr<const TuningTable> table_;
};

/* The registered tunable kernels and selection policies, the devices, and the current TuningSnapshot. A manual tuning
   comes from OPENCV_ACCEL_<RUNTIME>_TUNING or Backend::setTuning(), a policy from OPENCV_ACCEL_<RUNTIME>_POLICY or
   Backend::setSelectionPolicy(). Selection reads the devices and a snapshot each thread keeps, checked against a
   generation count, so it neither locks nor shares a reference count; only registering and setting a tuning or a
   policy lock. */
class KernelTuning
{
public:
    static KernelTuning& get()
    {
        static KernelTuning* t = new KernelTuning();    // leaked: operations may run while the process exits
        return *t;
    }

    //! makes @p k known to tunings and policies
    void add(const TunableKernel& k)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        kernels_[k.name] = &k;
    }

    //! makes the policy @p name available, created by @p factory from its configuration
    void addPolicy(const std::string& name, PolicyFactory factory)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        policies_[name] = factory;
    }

    //! the properties of @p device, from the backend, which describes every device before an operation runs
    void setDevice(const DeviceInfo& d)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if ((int)devices_.size() <= d.index)
            devices_.resize(d.index + 1);
        devices_[d.index] = d;
    }

    const DeviceInfo& device(int index) const
    {
        CV_Assert(index >= 0 && index < (int)devices_.size());
        return devices_[index];
    }

    //! replaces the manual tuning with @p spec, or with the environment's when it is empty; a bad spec changes nothing
    void setManual(const String& spec)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        TuningSnapshot t = *snapshotLocked();
        t.manual = manualTable(spec.empty() ? utils::getConfigurationParameterString(CV_GPU_TUNING_ENV)
                                            : std::string(spec));
        publish(t);
    }

    //! replaces the selection policy with the one named @p name ("default": none) made from @p config
    void setPolicy(const std::string& name, const std::string& config)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        TuningSnapshot t = *snapshotLocked();
        t.policy = createPolicy(name, config);
        publish(t);
    }

    /** @brief The current view, valid until the calling thread's next call; the environment's tuning and policy are
    read on the first call. Each thread keeps the view it last took and takes the new one once the generation
    changes, so the common call is an uncontended load. */
    const TuningSnapshot& snapshot()
    {
        struct Kept
        {
            unsigned long long generation = 0;
            std::shared_ptr<const TuningSnapshot> view;
        };
        static thread_local Kept kept;
        const unsigned long long g = generation_.load(std::memory_order_acquire);
        if (g != 0 && g == kept.generation)
            return *kept.view;
        if (g == 0)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            snapshotLocked();
        }
        kept.generation = generation_.load(std::memory_order_acquire);
        kept.view = std::atomic_load(&snapshot_);
        return *kept.view;
    }

    /** @brief How @p k runs on @p device for @p w under @p t, into @p out: the manual tuning's choice, else the
    policy's, else the default, each validated as any choice. False when not even the default can run, for the
    operation to run another way or the CPU to run the function; a manual choice that cannot is an error. The device
    must be current (instance resources). */
    bool select(const TuningSnapshot& t, const TunableKernel& k, int device, const kernels::Workload& w,
                kernels::KernelChoice& out) const
    {
        const DeviceInfo& d = this->device(device);
        const TuningTable::Entry* e = t.manual ? t.manual->find(k, w.type, device) : 0;
        if (e)
        {
            std::string why;
            if (!valid(k, e->choice, d, w, &why))
                tuningError(k.name, why + " on " + d.name);
            CV_LOG_DEBUG(NULL, "accel(" CV_GPU_RUNTIME "): " << describeChoice(k, e->choice) << " on " << d.name
                         << ", tuned");
            out = e->choice;
            return true;
        }
        if (t.policy)
        {
            kernels::KernelChoice c = k.defaults;
            if (t.policy->choose(k, d, w, c))
            {
                std::string why;
                if (valid(k, c, d, w, &why))
                {
                    out = c;
                    return true;
                }
                CV_LOG_DEBUG(NULL, "accel(" CV_GPU_RUNTIME "): the policy's " << describeChoice(k, c) << " on "
                             << d.name << " cannot run (" << why << "); the default runs");
            }
        }
        std::string why;
        if (!valid(k, k.defaults, d, w, &why))
        {
            CV_LOG_DEBUG(NULL, "accel(" CV_GPU_RUNTIME "): the default " << describeChoice(k, k.defaults) << " on "
                         << d.name << " cannot run (" << why << "); the operation runs another way or on the CPU");
            return false;
        }
        out = k.defaults;
        return true;
    }

private:
    //! makes @p t the current view: later snapshot() calls take it
    void publish(const TuningSnapshot& t)
    {
        std::atomic_store(&snapshot_, std::shared_ptr<const TuningSnapshot>(std::make_shared<TuningSnapshot>(t)));
        generation_.fetch_add(1, std::memory_order_release);
    }

    std::shared_ptr<const TuningSnapshot> snapshotLocked()
    {
        if (!std::atomic_load(&snapshot_))
        {
            TuningSnapshot t;
            t.manual = manualTable(utils::getConfigurationParameterString(CV_GPU_TUNING_ENV));
            const std::string policy = utils::getConfigurationParameterString(CV_GPU_POLICY_ENV);
            const size_t colon = policy.find(':');
            if (!policy.empty())
                t.policy = createPolicy(trimmed(policy.substr(0, colon)),
                                        colon == std::string::npos ? std::string() : policy.substr(colon + 1));
            publish(t);
        }
        return std::atomic_load(&snapshot_);
    }

    std::shared_ptr<const TuningTable> manualTable(const std::string& spec) const
    {
        std::shared_ptr<const TuningTable> table = std::make_shared<TuningTable>(spec, kernels_, (int)devices_.size(),
                                                                                 true);
        return table->empty() ? std::shared_ptr<const TuningTable>() : table;
    }

    std::shared_ptr<const SelectionPolicy> createPolicy(const std::string& name, const std::string& config) const
    {
        if (name == "default" || name.empty())
            return std::shared_ptr<const SelectionPolicy>();
        if (name == "table")
            return std::make_shared<TablePolicy>(
                std::make_shared<TuningTable>(config, kernels_, (int)devices_.size(), false));
        std::map<std::string, PolicyFactory>::const_iterator f = policies_.find(name);
        if (f == policies_.end())
            tuningError(name, "unknown selection policy; there are default, table" + policyNames());
        return f->second(config);
    }

    std::string policyNames() const
    {
        std::string s;
        for (std::map<std::string, PolicyFactory>::const_iterator p = policies_.begin(); p != policies_.end(); ++p)
            s += ", " + p->first;
        return s;
    }

    static std::string describeChoice(const TunableKernel& k, const kernels::KernelChoice& c)
    {
        std::string s = stableKey(k, c.variant) + cv::format(", block %dx%dx%d", c.launch.blockX, c.launch.blockY,
                                                             c.launch.blockZ);
        for (int i = 0; i < k.runtimeParamCount; i++)
            s += cv::format(", %s=%d", k.runtimeParams[i].name, c.launch.params[i]);
        return s;
    }

public:
    /* Whether @p c can run @p k on @p d for @p w, and in @p why, when given, why not. A choice from any source is
       checked the same way: positive block dimensions within the device's, which are checked before they are
       multiplied; the kernel's run-time parameters within their ranges; the kernel's own rules; the grid within the
       device's; and the threads and the shared memory within what the compiled instance and the device allow. */
    static bool valid(const TunableKernel& k, const kernels::KernelChoice& c, const DeviceInfo& d,
                      const kernels::Workload& w, std::string* why = 0)
    {
        const kernels::LaunchConfig& l = c.launch;
        if (c.variant < 0 || c.variant >= k.variantCount)
            return refuse(why, "no such variant");
        if (l.blockX < 1 || l.blockY < 1 || l.blockZ < 1)
            return refuse(why, "a block dimension below 1");
        if (l.blockX > d.maxBlock[0] || l.blockY > d.maxBlock[1] || l.blockZ > d.maxBlock[2])
            return why ? refuse(why, cv::format("block %dx%dx%d beyond the device's limits", l.blockX, l.blockY,
                                                l.blockZ)) : false;
        const long long threads = (long long)l.blockX * l.blockY * l.blockZ;
        if (threads > d.maxThreadsPerBlock)
            return why ? refuse(why, cv::format("%lld threads per block, beyond the device's %d", threads,
                                                d.maxThreadsPerBlock)) : false;
        for (int i = 0; i < k.runtimeParamCount; i++)
            if (l.params[i] < k.runtimeParams[i].minValue || l.params[i] > k.runtimeParams[i].maxValue)
                return why ? refuse(why, cv::format("%s=%d outside %d to %d", k.runtimeParams[i].name, l.params[i],
                                                    k.runtimeParams[i].minValue, k.runtimeParams[i].maxValue)) : false;
        if (k.accepts && !k.accepts(c, d, w))
            return refuse(why, "the kernel does not run this configuration");
        const kernels::LaunchShape s = k.shape(c.variant, w, l);
        for (int i = 0; i < 3; i++)
            if (s.grid[i] < 1 || s.grid[i] > (unsigned)d.maxGrid[i])
                return why ? refuse(why, cv::format("grid %ux%ux%u beyond the device's limits", s.grid[0], s.grid[1],
                                                    s.grid[2])) : false;
        size_t staticShared = 0;
        kernels::KernelResources r;
        if (k.resources && k.resources(w.type, c.variant, d.index, r))
        {
            if (threads > r.maxThreadsPerBlock)
                return why ? refuse(why, cv::format("%lld threads per block, beyond the %d its compiled instance "
                                                    "takes", threads, r.maxThreadsPerBlock)) : false;
            if (s.sharedBytes > (size_t)r.maxDynamicSharedBytes)
                return why ? refuse(why, cv::format("%zu bytes of dynamic shared memory, beyond the instance's %d",
                                                    s.sharedBytes, r.maxDynamicSharedBytes)) : false;
            staticShared = r.staticSharedBytes;
        }
        if (d.sharedMemPerBlock && staticShared + s.sharedBytes > d.sharedMemPerBlock)
            return why ? refuse(why, cv::format("%zu bytes of shared memory per block, beyond the device's %zu",
                                                staticShared + s.sharedBytes, d.sharedMemPerBlock)) : false;
        return true;
    }

private:
    static bool refuse(std::string* why, const std::string& reason)
    {
        if (why)
            *why = reason;
        return false;
    }

    std::mutex mutex_;                                      // guards the registries and replacing snapshot_
    std::map<std::string, const TunableKernel*> kernels_;
    std::map<std::string, PolicyFactory> policies_;
    std::shared_ptr<const TuningSnapshot> snapshot_;        // replaced with std::atomic_store, under mutex_
    std::atomic<unsigned long long> generation_{0};        // of snapshot_, 0 before the first
    std::vector<DeviceInfo> devices_;
};

//! makes @p k known to tunings and policies; a family registers each tunable kernel when its operations are created
inline void registerKernel(const TunableKernel& k)
{
    KernelTuning::get().add(k);
}

//! the view of the tuning an operation uses for all its launches, valid until the thread's next call
inline const TuningSnapshot& currentTuning()
{
    return KernelTuning::get().snapshot();
}

//! how @p k runs on @p device for @p w under @p t (KernelTuning::select())
inline bool selectLaunch(const TuningSnapshot& t, const TunableKernel& k, int device, const kernels::Workload& w,
                         kernels::KernelChoice& out)
{
    return KernelTuning::get().select(t, k, device, w, out);
}

void setKernelTuning(const String& spec)
{
    KernelTuning::get().setManual(spec);
}

void setKernelSelectionPolicy(const String& name, const String& config)
{
    KernelTuning::get().setPolicy(name, config);
}

//! a device attribute, 0 when the runtime will not tell
inline int deviceAttribute(cvGpuDeviceAttr a, int device)
{
    int v = 0;
    if (CV_GPU(DeviceGetAttribute)(&v, a, device) != CV_GPU(Success))
    {
        (void)CV_GPU(GetLastError)();
        return 0;
    }
    return v;
}

void describeDevice(int index, const cvGpuDeviceProp& p)
{
    DeviceInfo d;
    d.index = index;
#ifdef CV_ACCEL_GPU_HIP
    const std::string arch = p.gcnArchName;
    d.arch = arch.substr(0, arch.find(':'));
#else
    d.arch = cv::format("sm_%d%d", p.major, p.minor);
#endif
    d.name = std::string(p.name) + " (" + d.arch + ")";
    d.computeMajor = p.major;
    d.computeMinor = p.minor;
    d.computeUnits = p.multiProcessorCount;
    d.clockKHz = deviceAttribute(CV_GPU_ATTR_CLOCK_RATE, index);
    d.maxBlocksPerComputeUnit = deviceAttribute(CV_GPU_ATTR_MAX_BLOCKS_PER_CU, index);
    d.warpSize = p.warpSize;
    d.maxThreadsPerBlock = p.maxThreadsPerBlock;
    for (int j = 0; j < 3; j++)
    {
        d.maxBlock[j] = p.maxThreadsDim[j];
        d.maxGrid[j] = p.maxGridSize[j];
    }
    d.registersPerBlock = p.regsPerBlock;
    d.sharedMemPerBlock = p.sharedMemPerBlock;
    d.totalMemory = p.totalGlobalMem;
    d.integrated = p.integrated != 0;
    d.maxThreadsPerComputeUnit = deviceAttribute(CV_GPU_ATTR_MAX_THREADS_PER_CU, index);
    d.registersPerComputeUnit = deviceAttribute(CV_GPU_ATTR_MAX_REGISTERS_PER_CU, index);
    d.sharedMemPerComputeUnit = (size_t)deviceAttribute(CV_GPU_ATTR_MAX_SHARED_PER_CU, index);
    d.l2CacheBytes = (size_t)deviceAttribute(CV_GPU_ATTR_L2_CACHE_SIZE, index);
    d.memoryClockKHz = deviceAttribute(CV_GPU_ATTR_MEMORY_CLOCK, index);
    d.memoryBusBits = deviceAttribute(CV_GPU_ATTR_MEMORY_BUS_WIDTH, index);
    KernelTuning::get().setDevice(d);
}

typedef Ptr<Ops> (*ModuleOpsFactory)();

//! the factories of each module's operations, which the module registers (ModuleOpsRegistration)
inline std::map<std::string, ModuleOpsFactory>& moduleOps()
{
    static std::map<std::string, ModuleOpsFactory>* m = new std::map<std::string, ModuleOpsFactory>();
    return *m;
}

/** @brief A module's operations: a module's ops.hpp registers its factory, so the backend names no module. */
struct ModuleOpsRegistration
{
    ModuleOpsRegistration(const char* module, ModuleOpsFactory create) { moduleOps()[module] = create; }
};

void createModuleOps(std::map<std::string, Ptr<Ops> >& ops)
{
    for (std::map<std::string, ModuleOpsFactory>::const_iterator m = moduleOps().begin(); m != moduleOps().end(); ++m)
        ops[m->first] = m->second();
}

/** @brief How an operation whose launches returned @p r ends, @p submitted kernels having been queued. True when all
were. False, for the CPU to run the function, only when nothing was queued because the build has no code for this
GPU. Any other failure is an error, raised once the work already queued, which still uses its buffers, is done; the
CPU never runs a function the device has started. @p r is the launch's own status, never an older error. */
inline bool finished(CV_GPU(Error_t) r, int submitted, GpuStream& s, const char* what)
{
    if (r == CV_GPU(Success))
        return true;
    if (submitted == 0 && noKernelImage(r))
    {
        (void)CV_GPU(GetLastError)();
        return false;
    }
    if (submitted > 0)
        (void)CV_GPU(StreamSynchronize)(s.s_);
    check(r, what);
    return true;
}

//! clears an error an earlier call left on the thread, so the operation's launches report their own
inline void clearStaleError()
{
    (void)CV_GPU(GetLastError)();
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_TUNING_OPS_HPP

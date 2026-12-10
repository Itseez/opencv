// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_CORE_ACCEL_GPU_JIT_IMPL_HPP
#define OPENCV_CORE_ACCEL_GPU_JIT_IMPL_HPP

#include "runtime.hpp"
#include "opencv2/core.hpp"
#include "gpu/common.hpp"
#include "opencv2/core/utils/logger.hpp"
#include "opencv2/core/utils/configuration.private.hpp"
#include "accel_jit_sources.hpp"   // generated from _accel_families: the embedded sources
#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifdef CV_ACCEL_GPU_HIP
#include <hip/hip_version.h>
typedef hipModule_t JitModule;
typedef hipFunction_t JitFunction;
#ifdef CV_ACCEL_GPU_HAVE_RTC
#include <hip/hiprtc.h>
#define CV_RTC(name) hiprtc##name
#define CV_RTC_SUCCESS HIPRTC_SUCCESS
#define CV_RTC_CODE_SIZE GetCodeSize
#define CV_RTC_CODE GetCode
#endif
#else
// The optional CUDA JIT path is enabled only with CUDA 12.8+ runtime library loading.
typedef cudaLibrary_t JitModule;
typedef cudaKernel_t JitFunction;
#ifdef CV_ACCEL_GPU_HAVE_RTC
#include <nvrtc.h>
#define CV_RTC(name) nvrtc##name
#define CV_RTC_SUCCESS NVRTC_SUCCESS
#define CV_RTC_CODE_SIZE GetCUBINSize
#define CV_RTC_CODE GetCUBIN
#endif
#endif

namespace cv { namespace accel { namespace CV_GPU_NS { namespace kernels {

enum { FAMILY_COUNT = sizeof(accel_jit_families) / sizeof(accel_jit_families[0]) };

namespace {
//! appends the name expressions of the kernel instances of @p family compiled together with @p instance, itself
//! included, or nothing when the family has no such instance (accel_jit_kernels.hpp)
void jitInstances(int family, const std::string& instance, std::vector<std::string>& names);
}

#ifdef CV_ACCEL_GPU_HAVE_RTC
// Each device owns its compiler handle. No compiler or driver library is linked into core.
class RtcApi
{
public:
#define RTC_ENTRY(name) decltype(&CV_RTC(name)) name = 0
    RTC_ENTRY(CreateProgram);
    RTC_ENTRY(DestroyProgram);
    RTC_ENTRY(AddNameExpression);
    RTC_ENTRY(CompileProgram);
    RTC_ENTRY(GetLoweredName);
    RTC_ENTRY(GetProgramLogSize);
    RTC_ENTRY(GetProgramLog);
    RTC_ENTRY(CV_RTC_CODE_SIZE);
    RTC_ENTRY(CV_RTC_CODE);
#undef RTC_ENTRY

    ~RtcApi()
    {
#ifdef _WIN32
        if (handle_) FreeLibrary(handle_);
#else
        if (handle_) dlclose(handle_);
#endif
    }

    bool load()
    {
#ifdef CV_ACCEL_GPU_HIP
        const String overridePath = utils::getConfigurationParameterString("OPENCV_ACCEL_HIPRTC_LIBRARY", "");
#ifdef _WIN32
        const String defaultPath = format("hiprtc%02d%02d.dll", HIP_VERSION_MAJOR, HIP_VERSION_MINOR);
#else
        const String defaultPath = format("libhiprtc.so.%d", HIP_VERSION_MAJOR);
#endif
#ifdef OPENCV_ACCEL_HIP_RTC_PATH
        const String toolkitPath = OPENCV_ACCEL_HIP_RTC_PATH;
#else
        const String toolkitPath;
#endif
#else
        const String overridePath = utils::getConfigurationParameterString("OPENCV_ACCEL_NVRTC_LIBRARY", "");
#ifdef _WIN32
        const String defaultPath = format("nvrtc64_%d0_0.dll", CUDART_VERSION / 1000);
#else
        const String defaultPath = format("libnvrtc.so.%d", CUDART_VERSION / 1000);
#endif
#ifdef OPENCV_ACCEL_CUDA_RTC_PATH
        const String toolkitPath = OPENCV_ACCEL_CUDA_RTC_PATH;
#else
        const String toolkitPath;
#endif
#endif
        if (!overridePath.empty())
            open(overridePath); // explicit path is authoritative, including an intentionally absent library
        else
        {
            if (!toolkitPath.empty()) open(toolkitPath);
            if (!handle_) open(defaultPath);
#if defined(CV_ACCEL_GPU_HIP) && !defined(_WIN32)
            if (!handle_) open("libhiprtc.so"); // development installations may only expose this name
#endif
        }
        if (!handle_) return false;
#define RTC_LOAD(name) name = reinterpret_cast<decltype(name)>(symbol(CVAUX_STR(CV_RTC(name)))); if (!name) return false
        RTC_LOAD(CreateProgram);
        RTC_LOAD(DestroyProgram);
        RTC_LOAD(AddNameExpression);
        RTC_LOAD(CompileProgram);
        RTC_LOAD(GetLoweredName);
        RTC_LOAD(GetProgramLogSize);
        RTC_LOAD(GetProgramLog);
        RTC_LOAD(CV_RTC_CODE_SIZE);
        RTC_LOAD(CV_RTC_CODE);
#undef RTC_LOAD
        return true;
    }
private:
    void open(const String& path)
    {
#ifdef _WIN32
        handle_ = LoadLibraryA(path.c_str());
#else
        handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    }
    void* symbol(const char* name)
    {
#ifdef _WIN32
        return reinterpret_cast<void*>(GetProcAddress(handle_, name));
#else
        return dlsym(handle_, name);
#endif
    }
#ifdef _WIN32
    HMODULE handle_ = 0;
#else
    void* handle_ = 0;
#endif
};

struct JitProgram
{
    explicit JitProgram(RtcApi& rtc) : api(rtc) {}
    ~JitProgram() { if (program) api.DestroyProgram(&program); }
    RtcApi& api;
    CV_RTC(Program) program = 0;
};
#endif // CV_ACCEL_GPU_HAVE_RTC

//! instances of one family compiled together for one device: their module and the function of each
struct JitGroup
{
    std::vector<std::string> names;                 // the name expressions of its instances
    std::once_flag once;
    JitModule module = 0;
    std::map<std::string, JitFunction> functions;   // by name expression
    bool available = false; // failed compilation/load is cached as well
};

//! the groups of one family met so far on one device, by the name expression of each of their instances
struct JitFamily
{
    std::mutex mutex;
    std::map<std::string, std::shared_ptr<JitGroup> > groups;
};

/* Owned by GpuDevice, shared with its streams. There is no process-global mutable cache. Devices live as
   long as the process, so modules are never unloaded. */
struct JitCache
{
    explicit JitCache(int dev) : device(dev) {}

    void compile(int family, JitGroup* group)
    {
        JitGroup& entry = *group;
        entry.available = compileGroup(family, entry);
        if (!entry.available)
        {
            if (entry.module)
            {
#ifdef CV_ACCEL_GPU_HIP
                (void)hipModuleUnload(entry.module);
#else
                (void)cudaLibraryUnload(entry.module);
#endif
                entry.module = 0;
            }
            (void)CV_GPU(GetLastError)();
            CV_LOG_WARNING(NULL, "accel(" CV_GPU_RUNTIME "): JIT of " << accel_jit_families[family][0]
                           << " failed on device " << device << "; the CPU runs it");
        }
    }

    bool compileGroup(int family, JitGroup& entry)
    {
#ifdef CV_ACCEL_GPU_HAVE_RTC
        std::call_once(compilerOnce, [this] { compilerAvailable = api.load(); });
        if (!compilerAvailable) return false;
        cvGpuDeviceProp prop;
        if (CV_GPU(GetDeviceProperties)(&prop, device) != CV_GPU(Success)) return false;
        std::ostringstream arch;
#ifdef CV_ACCEL_GPU_HIP
        arch << "--gpu-architecture=" << prop.gcnArchName;
#else
        arch << "--gpu-architecture=sm_" << prop.major << prop.minor;
#endif
        const std::string architecture = arch.str();
        const char* options[] = { "--std=c++17", architecture.c_str() };
        // the device code tells the runtimes apart by CV_ACCEL_GPU_HIP, as the AOT translation units do
        const std::string source = std::string(
#ifdef CV_ACCEL_GPU_HIP
            "#define CV_ACCEL_GPU_HIP\n"
#endif
            "#define CV_ACCEL_GPU_JIT_DEVICE\n#define CV_GPU_NS ") + CVAUX_STR(CV_GPU_NS) +
            "\ntypedef decltype(sizeof(0)) size_t;\n" + constants_hpp + primitives_hpp + accel_jit_families[family][1];
        JitProgram program(api);
        if (api.CreateProgram(&program.program, source.c_str(), accel_jit_families[family][0], 0, 0, 0) != CV_RTC_SUCCESS)
            return false;
        // The instances of the group in one compilation: each compilation costs a fixed ~180 ms with hiprtc,
        // while an instance adds ~4 ms for flip or transpose, ~50 ms for bilateralFilter and ~130 ms for boxFilter.
        const std::vector<std::string>& names = entry.names;
        for (size_t i = 0; i < names.size(); ++i)
            if (api.AddNameExpression(program.program, names[i].c_str()) != CV_RTC_SUCCESS) return false;
        if (api.CompileProgram(program.program, 2, options) != CV_RTC_SUCCESS)
        {
            size_t size = 0;
            if (api.GetProgramLogSize(program.program, &size) == CV_RTC_SUCCESS && size)
            {
                std::vector<char> log(size, 0);
                if (api.GetProgramLog(program.program, log.data()) == CV_RTC_SUCCESS)
                {
                    CV_LOG_DEBUG(NULL, "accel(" CV_GPU_RUNTIME ") JIT: " << log.data());
                }
            }
            return false;
        }
        size_t size = 0;
        if (api.CV_RTC_CODE_SIZE(program.program, &size) != CV_RTC_SUCCESS || !size) return false;
        std::vector<char> code(size);
        if (api.CV_RTC_CODE(program.program, code.data()) != CV_RTC_SUCCESS) return false;
#ifdef CV_ACCEL_GPU_HIP
        if (hipModuleLoadData(&entry.module, code.data()) != hipSuccess) return false;
#else
        if (cudaLibraryLoadData(&entry.module, code.data(), 0, 0, 0, 0, 0, 0) != cudaSuccess) return false;
#endif
        for (size_t i = 0; i < names.size(); ++i)
        {
            const char* lowered = 0;
            JitFunction function = 0;
            if (api.GetLoweredName(program.program, names[i].c_str(), &lowered) != CV_RTC_SUCCESS) return false;
#ifdef CV_ACCEL_GPU_HIP
            if (hipModuleGetFunction(&function, entry.module, lowered) != hipSuccess) return false;
#else
            if (cudaLibraryGetKernel(&function, entry.module, lowered) != cudaSuccess) return false;
#endif
            entry.functions[names[i]] = function;
        }
        return true;
#else
        CV_UNUSED(family); CV_UNUSED(entry);
        return false;
#endif
    }

    const int device;
    std::array<JitFamily, FAMILY_COUNT> families;
#ifdef CV_ACCEL_GPU_HAVE_RTC
    RtcApi api;
    std::once_flag compilerOnce;
    bool compilerAvailable = false;
#endif
};

std::shared_ptr<JitCache> createJitCache(int device)
{
    return std::make_shared<JitCache>(device);
}

namespace {

//! @p name qualified as a member of cv::accel::<runtime>::kernels, as name expressions need it
inline std::string jitQualified(const std::string& name)
{
    return "cv::accel::" CVAUX_STR(CV_GPU_NS) "::kernels::" + name;
}

/** @brief Launches the kernel instance @p instance (a name expression its family lists) of @p family,
compiling it, with the instances its family compiles together with it, for the device of @p cache on first use.
@p sharedBytes is its dynamic shared memory. */
CV_GPU(Error_t) jitLaunch(JitCache* cache, const char* family, const std::string& instance,
                          dim3 grid, dim3 block, void** args, CV_GPU(Stream_t) stream, size_t sharedBytes = 0)
{
    int familyIndex = -1;
    for (int i = 0; i < FAMILY_COUNT; ++i)
        if (std::strcmp(family, accel_jit_families[i][0]) == 0) { familyIndex = i; break; }
    CV_Assert(cache && familyIndex >= 0 && "kernel family missing from _accel_families in modules/core/CMakeLists.txt");
    JitFamily& entry = cache->families[familyIndex];
    std::shared_ptr<JitGroup> group;
    {
        // held only to find or add the group: launches do not wait for the compilation of another group
        std::lock_guard<std::mutex> lock(entry.mutex);
        const std::map<std::string, std::shared_ptr<JitGroup> >::const_iterator known = entry.groups.find(instance);
        if (known != entry.groups.end())
            group = known->second;
        else
        {
            group = std::make_shared<JitGroup>();
            jitInstances(familyIndex, instance, group->names);
            CV_Assert(std::find(group->names.begin(), group->names.end(), instance) != group->names.end() &&
                      "kernel instance missing from its family's <family>JitInstances()");
            for (size_t i = 0; i < group->names.size(); ++i)
                entry.groups.emplace(group->names[i], group);
        }
    }
    std::call_once(group->once, &JitCache::compile, cache, familyIndex, group.get());
    if (!group->available) return CV_GPU_ERROR_NO_KERNEL_IMAGE;
    const std::map<std::string, JitFunction>::const_iterator found = group->functions.find(instance);
    CV_Assert(found != group->functions.end());
    const JitFunction function = found->second;
#ifdef CV_ACCEL_GPU_HIP
    return hipModuleLaunchKernel(function, grid.x, grid.y, grid.z, block.x, block.y, block.z, (unsigned)sharedBytes,
                                 stream, args, 0);
#else
    return cudaLaunchKernel(reinterpret_cast<const void*>(function), grid, block, args, sharedBytes, stream);
#endif
}

} // namespace
}}}} // namespace cv::accel::CV_GPU_NS::kernels

#define CV_ACCEL_GPU_JIT_HOST
#include "gpu/primitives.hpp"
#include "accel_jit_kernels.hpp"   // generated from _accel_families: the families' launchers and instance lists

#ifdef CV_ACCEL_GPU_HAVE_RTC
#undef CV_RTC
#undef CV_RTC_SUCCESS
#undef CV_RTC_CODE_SIZE
#undef CV_RTC_CODE
#endif
#endif

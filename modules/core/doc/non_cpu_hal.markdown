Non-CPU HAL: accelerators behind cv:: functions {#non_cpu_hal}
===============================================

UMat data can be placed on an accelerator, such as a discrete GPU, an integrated GPU or an NPU.
A cv:: function with an accelerator hook (cv::flip and cv::transpose in this version, and
cv::boxFilter and cv::bilateralFilter on HIP devices) runs on the device of its input UMat if the
device's backend implements it, and on the CPU otherwise. Either
way its output is created on the device, so a pipeline of such functions stays where its data
is. Functions without a hook run on the CPU and create regular UMats for their outputs.

This first version is deliberately small: explicit placement, computation that follows its input,
one stream per device and CPU thread, and backends built into OpenCV.

Using it
--------

```cpp
#include <opencv2/core/accel.hpp>

cv::accel::Device gpu = cv::accel::Device::find("cuda:0");   // empty when there is none

cv::UMat src = frame.upload(gpu);     // copies the Mat to the GPU
cv::UMat flipped, rotated;
cv::flip(src, flipped, 1);            // runs on the GPU, flipped is created there
cv::transpose(flipped, rotated);      // runs on the GPU
cv::Mat result = rotated.getMat(cv::ACCESS_READ);   // waits for the GPU, then downloads
```

Placement is always explicit:

* `UMat::createOn(device, shape, type)` allocates a UMat on a device, or keeps its data when it is
  already there with that shape and type. Data on another device is released, as data of another
  size would be.
* `Mat::upload(device)` copies a Mat to a device. It returns once the Mat has been read, so the
  Mat can be changed or released right after.
* `UMat::upload(device)` returns the UMat itself when its data is already on that device, and a
  copy otherwise. A copy between two devices happens only when it is asked for this way.
* `UMat::clone()` makes its copy on the device that holds the original.
* An empty `Device` stands for the CPU: `upload(cv::accel::Device())` brings data back into a
  regular UMat.

`cv::accel::getDevice(umat)` tells where a UMat's data is. `Device::enumerate()` lists the
devices, `Device::find("cuda")` finds one by name.

Where a call runs
-----------------

A function with an accelerator hook runs on the device that holds its input UMat. There is no
device preference and no automatic placement: data moves between devices only through `upload()`.

The output is created on that device with `createOn()`, unless it is a region of a larger UMat or
a fixed-size array that lives elsewhere: such an output stays where it is and the CPU writes it.
A region or fixed-size array of another size or type is left to the CPU code, which reports the
mismatch as it does for any UMat.
If the device's backend does not implement the operation, or declines this particular call, the
function goes on to its OpenCL and CPU code. The OpenCL code declines memory it does not own, so
the CPU runs the call through `UMat::getMat()`, and the output is still on the device.

Streams and threads
-------------------

Device work is queued on a stream and the call returns before it has finished. Each CPU thread
has its own stream on each device (`Device::threadStream()`), created on first use, so the work
of one thread runs in order.

The CPU waits for the work of its own thread where it needs the data: `UMat::getMat()`, copies
to host memory, and `cv::accel::synchronize(device)`. Work queued by different threads is not
ordered against each other. A thread that hands device data to another thread calls
`cv::accel::synchronize(device)` first, as with the per-thread queues of OpenCL.

The buffers an operation uses stay alive until its work has finished, even when the caller
releases its UMats at once. A stream keeps a reference to them (`Stream::retain()`), as the
OpenCL backend does for the UMats of a running kernel, and drops it the next time the thread
waits for the stream or queues more work after that work is done. When a thread exits, its
streams finish their work and release what they kept. An allocation that runs out of device
memory waits for the calling thread's stream and tries again; buffers kept by other threads'
streams are not reclaimed there.

A device error surfaces where the CPU next waits for that work, for example in `getMat()` or
`synchronize()`.

Memory
------

Each UMatData keeps its device in `UMatData::allocatorContext`; the allocator is one per backend.

Memory the CPU cannot address (a discrete GPU's) gets a host copy on the first CPU access.
`getMat()` downloads into it when it is stale, and releasing the last Mat view uploads what the
CPU wrote. A read stays a read: `getMat(ACCESS_READ)` does not mark the device copy stale, so a
CPU fallback reads its inputs without uploading them back. A buffer that nothing has written yet
is not downloaded.

Memory the CPU addresses (an integrated GPU's, when the backend says so with
`Backend::hostAddress()`) is used in place: `getMat()` waits for the thread's device work and
returns the device's own bytes.

Writing a backend
-----------------

A backend implements `cv::accel::Backend` (`opencv2/core/private/accel_backend.hpp`, a header
that is not installed) and is built into OpenCV behind its own build flag. It provides device memory, copies, streams and events, and one
operations interface per module:

```cpp
class MyBackend : public cv::accel::Backend
{
public:
    cv::String name() const override { return "mynpu"; }
    int deviceCount() const override;
    cv::String deviceDescription(int device) const override;
    void* allocate(int device, size_t size) override;           // NULL when out of memory
    void deallocate(int device, void* handle) override;         // once the work using it is done
    void copy(int device, cv::accel::CopyKind kind, cv::accel::DeviceRef dst, size_t dstStep,
              cv::accel::DeviceRef src, size_t srcStep, size_t widthBytes, size_t rows,
              cv::accel::Stream& stream) override;
    cv::Ptr<cv::accel::Stream> createStream(int device) override;
    cv::accel::Ops* ops(const char* module) override;           // &myCoreOps for "core"
};

class MyCoreOps : public cv::accel::CoreOps
{
public:
    bool flip(const cv::UMat& src, cv::UMat& dst, int flipCode, cv::accel::Stream& stream) override
    {
        if (src.depth() != CV_8U || src.u->refcount || dst.u->refcount)
            return false;                   // not this one: the CPU runs it
        const void* s = (const uchar*)src.handle(cv::ACCESS_READ) + src.offset;
        void* d = (uchar*)dst.handle(cv::ACCESS_WRITE) + dst.offset;
        launchFlip(s, src.step[0], d, dst.step[0], ..., stream);
        stream.retain({ src, dst });        // alive until the flip has run
        return true;
    }
};
```

The rules:

* An operation returns false, before it queues anything, when it cannot run that call. One case
  every operation declines is a Mat view of an argument being alive (`u->refcount`), because
  `UMat::handle()` needs the CPU to be done with the data.
* `UMat::handle()` gives the device memory and does the T-API bookkeeping: `ACCESS_WRITE` marks
  the host copy stale. Errors are thrown.
* The output may be the input itself. Each operation handles that as suits it, for example an
  in-place flip that swaps mirrored elements, or declines it.
* `copy()` queues on the stream after the work before it. Copies between host and device memory
  have finished when it returns; device-to-device copies may still run.
* Methods are called from any thread.

A built-in backend registers itself in `registry.cpp`; tests register theirs with
`cv::accel::registerBackend()`.

### Backends in OpenCV

* CUDA (`src/accel/backend_cuda.cpp`), built in when OpenCV is built with CUDA. Discrete GPUs use
  device memory from a stream-ordered pool of the backend's own, which keeps freed memory for reuse
  while the pool holds less than a quarter of the device's memory; integrated GPUs from Xavier on
  use pinned host memory mapped into the GPU, which the CPU uses in place. It implements `flip`
  and `transpose`, in place too. Its devices, memory and streams (`src/accel/gpu/`) are written once for the
  CUDA and HIP runtimes, and so are its kernels and operations, which live in the non-CPU HAL,
  `non_cpu_hal/gpu/`, one folder per module laid out like the CPU HAL in `hal/ipp/`. A family of a
  module (`flip`, `transpose`, `box`, `bilateral`) has three files in its `src/`:
  `<family>.hpp`, what its kernels and its operation share; `<family>.kernels.hpp`, its kernels,
  compiled in a translation unit of their own for AOT (`src/cuda/accel_<module>_<family>.cu`,
  `src/hip/accel_<module>_<family>.hip`) or embedded for JIT; and `<family>.ops.hpp`, its operation, compiled with the GPU
  backend as a mixin the module combines. A module's `src/common.hpp`, `kernels.hpp` and `ops.hpp`
  have what its families share, and the top-level `ops.hpp` constructs the module's operations directly. `non_cpu_hal/gpu/`
  also contains `constants.hpp` (shared host/device constants) and `primitives.hpp` (device helpers). A module's GPU code is built only when the module is, still into
  `opencv_core`, which holds the runtimes, devices and memory the operations need.
* HIP (`src/accel/backend_hip.cpp`), built in when OpenCV is configured with `WITH_HIP=ON`, which
  compiles its kernels at run time by default. `opencv_core` links `libamdhip64`, so ROCm must be installed
  wherever that build runs. It has the operations of the CUDA backend, from the same sources, and
  for imgproc `boxFilter` and `bilateralFilter`, which have HIP kernels only. boxFilter runs in one
  pass of tiles: the sums along rows of a tile and of the rows its windows reach go to shared
  memory, and each thread then sums down its columns from there, sliding its window one row at a
  time. Its integer sums are the CPU's, and so is the fixed-point division of 8-bit windows of up to
  256 pixels, so those results are bit-exact; larger normalized windows are scaled in float, as the
  CPU's vector loops do. bilateralFilter runs a thread per output pixel, with the CPU's weight
  tables built in the shared memory of each block and its sums taken in the CPU's order; its 8-bit
  results are within one of the CPU's own code. Both copy the input first when the output is
  elsewhere in its buffer. The JIT families of such HIP-only kernels are listed in
  `_accel_hip_families`.
  How the kernels are compiled, and when they fall back to the CPU, is described below.

### GPU kernel compilation

The GPU kernels are compiled at run time by default, for the GPU the program runs on: with NVRTC on
CUDA 12.8 or newer, whose runtime can load device libraries without the driver API, and with hiprtc
on HIP, which then needs neither the HIP language in CMake nor build-time architectures. Runtime
compilation uses C++17, including with ROCm 10. CUDA JIT compiles SASS for the active GPU rather
than PTX. The legacy FindCUDA path reuses the selected toolkit's headers and paths; the
first-class-language path reuses the toolkit it already detected.

`OPENCV_ACCEL_AOT=ON` compiles the kernels ahead of time instead: with nvcc for the configured CUDA
architectures, PTX forward compatibility included, and with hipcc, which needs CMake 3.21 or newer
and a HIP device compiler. HIP AOT uses the generic GPU-family targets by default;
`CMAKE_HIP_ARCHITECTURES=native` restricts that build to the build machine's GPUs. CUDA older than
12.8, or a toolkit without the NVRTC headers, is compiled ahead of time whatever the option says.

JIT sources are embedded in core; installed builds do not need the source tree. NVRTC and hiprtc
are opened lazily on first use and are not core link dependencies. Missing hiprtc headers at build
time, or a missing or incompatible runtime compiler, make those operations run on the CPU. Explicit runtime
library paths can be set with `OPENCV_ACCEL_NVRTC_LIBRARY` and `OPENCV_ACCEL_HIPRTC_LIBRARY`.
On Windows, HIP JIT uses the detected SDK's versioned HIPRTC DLL by default. JIT adds first-use
compilation latency (about 350 ms for flip with hiprtc on gfx1151, 17 ms once ROCm's compiler cache
has it); AOT avoids that cost.

Each device owns its JIT cache and loaded modules. A kernel instance compiles on its first launch on a
device, in one compilation with the instances its family's `<family>JitInstances()` names for it. A
compilation has a fixed cost (about 180 ms with hiprtc on gfx1151, 15-30 ms with NVRTC), and an instance
adds about 4 ms for flip or transpose, so these compile all their instances at once, and so does
bilateralFilter, whose four instances took 0.35 s together on a gfx1151 with an empty compiler cache
against 0.2 s for one. An instance of boxFilter adds about 0.13 s and all 24 took 3.3 s, so boxFilter
compiles the one instance a call launches (0.25-0.32 s on first use).
Different instances/devices can compile concurrently; launches of already compiled instances do not wait
for an unrelated compile. Compilation and load failures are cached and warn once per compilation and
device before CPU fallback. Actual
launch errors retain the runtime's error code. Devices live as long as the process, and so do their
modules.

Adding an operation
-------------------

1. Add a virtual method, returning false by default, to the module's interface (`CoreOps` for
   core, `ImgprocOps` for imgproc).
2. Add the hook to the function, before `CV_OCL_RUN`:

```cpp
static bool accel_flip(InputArray _src, OutputArray _dst, int flipCode)
{
    if (!_src.isUMat() || !_dst.isUMat() || _src.empty())
        return false;

    const UMat src = _src.getUMat();
    accel::Device device = accel::getDevice(src);
    if (device.empty() || !accelOutputUsable(_dst, device, src.size(), src.type()))
        return false;

    UMat& dst = _dst.getUMatRef();
    dst.createOn(device, src.shape(), src.type());

    accel::CoreOps* ops = device.ops<accel::CoreOps>("core");
    if (!ops)
        return false;   // CPU fallback; the output is already on the device

    return ops->flip(src, dst, flipCode, device.threadStream());
}
...
if (accel_flip(_src, _dst, flip_mode))
    return;
```

   For a 2-D image, `cv::accel::run()` does all of this, so the hook is one statement that runs only
   for a UMat input. The operation then takes the function's own arguments, as a CPU HAL function
   does:

```cpp
CV_ACCEL_RUN(_src.isUMat(),
             accel::run(&accel::ImgprocOps::boxFilter, "imgproc", _src, _dst, _src.size(),
                        CV_MAKETYPE(ddepth < 0 ? _src.depth() : ddepth, _src.channels()), ksize, anchor, normalize,
                        borderType))
```

3. Implement it in the backends that can. For the GPU backends, a new family has its three files in
   `non_cpu_hal/gpu/<module>/src/`, a translation unit of its kernels in core's `src/cuda/` and `src/hip/`,
   its declarations listed in the module's `src/common.hpp`, and its mixin in the module's `src/ops.hpp`.
   For JIT, its launchers pass `jitLaunch()` the name expression of the instance they launch, and its
   `<family>JitInstances()` names the instances compiled together with each of them. Add
   `<module>/<family>` to `_accel_families` in `modules/core/CMakeLists.txt`; this generates its
   embedded source, its runtime lookup entry and the includes of its launchers together. An unknown family or instance is an assertion failure.
4. Write the body of each GPU kernel as a `__device__ __forceinline__` function that takes where it runs as a
   `ThreadContext2D` (block, thread, block size, grid size) and any shared memory as a pointer. The `__global__`
   kernel only builds that context with `currentThreadContext2D()`, declares the shared memory and calls the body.
   Inlined, the kernel's code is what it would be with the body written in it, and a fused kernel can call several
   bodies over its own share of the grid, each with its part of the shared memory.

Not in this version
-------------------

These are left for later, once the basic model has been tried on real backends and pipelines:
user-selected streams and execution scopes, dma-buf import and export, memory kinds chosen per
buffer, pinned-memory budgets, larger allocation caches, automatic placement across devices, and
backends loaded as plugins.

Tests
-----

`modules/core/test/test_accel.cpp` registers an emulated backend with three devices: memory at
addresses the CPU cannot use, memory the CPU addresses, and a second device of the first kind for
transfers between devices. Its streams run work on a thread of their own, after an optional
delay, so a missing wait shows up as wrong data, and work on freed memory or on another device's
memory is counted. The `Core_Accel_GPU` tests run once for each GPU backend of the build (CUDA,
HIP), on its first device when one is present, and `perf_accel.cpp` measures flip and transpose
on the first CUDA or HIP device. The `Imgproc_Accel` tests compare boxFilter, out of place and in
place, and bilateralFilter with the CPU on every device whose backend has imgproc operations (HIP),
for every type the kernels take; bilateralFilter against the CPU's own code with IPP off, as IPP
computes it differently. imgproc's `perf_accel.cpp` measures them on the first such device, with the
host's cost per call (16x16 images) and a pipeline waited for once. Both fail when the CPU ran
instead of the device.

Run the GPU regressions in both modes on CUDA discrete GPUs, Jetson, and ROCm APUs. In addition to
normal operation, run missing-compiler fallback in a fresh process (compiler failures are cached):

```sh
OPENCV_ACCEL_HIPRTC_LIBRARY=/nonexistent/hiprtc.so ./bin/opencv_test_core --gtest_filter='HIP/Core_Accel_GPU.failed_jit_runs_on_the_cpu/*'
OPENCV_ACCEL_NVRTC_LIBRARY=/nonexistent/nvrtc.so ./bin/opencv_test_core --gtest_filter='CUDA/Core_Accel_GPU.failed_jit_runs_on_the_cpu/*'
```

The missing-compiler cases require a JIT build (the default; CUDA 12.8+ on CUDA). Both tests require an explicitly invalid compiler path
and skip otherwise. The `kernels_are_launched` GPU test requires successful direct backend launches,
so shared-memory flags cannot disguise CPU fallback. Tests that require hardware skip when it is absent; a CPU-only run
does not validate shared-memory coherency on an APU or Jetson.

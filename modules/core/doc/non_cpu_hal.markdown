Non-CPU HAL: accelerators behind cv:: functions {#non_cpu_hal}
===============================================

UMat data can be placed on an accelerator, such as a discrete GPU, an integrated GPU or an NPU.
A cv:: function with an accelerator hook (cv::flip, cv::transpose, cv::GaussianBlur and
cv::warpAffine in this version) runs on the device of its input UMat if the device's backend
implements it, and on the CPU otherwise. Either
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
returns the device's own bytes. On an integrated GPU a kernel that reads lines the CPU still caches
runs up to three times as slow, read after read. Uploads therefore write this memory past the CPU
caches. What the CPU writes through a Mat view is flushed from its caches before the device's third
read, because a flush costs about two such reads, so data read once or twice is cheaper left alone.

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
  use pinned host memory mapped into the GPU, which the CPU uses in place. Pinning and mapping a
  block costs milliseconds, so freed blocks are kept for reuse, up to
  `OPENCV_ACCEL_SHARED_BUFFERPOOL_LIMIT` bytes per device (1 GiB by default), and a request takes
  the smallest kept block that wastes less than an eighth. Temporary memory of an operation (GaussianBlur's
  row buffer) comes from the pool ordered on the operation's stream, so neither taking nor giving it back
  waits for the device. It implements `flip`, `transpose` and `reduce` (CV_32F into a row or a column),
  and for imgproc `GaussianBlur` (bit-exact with the CPU for 8U and 16U) and `warpAffine` with nearest
  and linear interpolation. GaussianBlur runs in one pass of tiles, each filtered along rows into shared
  memory and then down its columns from there, which saves writing and reading a row buffer the size of
  the image; it runs in two passes through such a buffer when the output is the input or a tile does
  not fit the device's shared memory. Its devices, memory and streams (`src/accel/gpu/`) are written once for the
  CUDA and HIP runtimes, and so are its kernels and operations, which live in the non-CPU HAL,
  `non_cpu_hal/gpu/`, one folder per module laid out like the CPU HAL in `hal/ipp/`. A family of a
  module (`flip`, `transpose`, `reduce`, `smooth`, `warp`) has three files in its `src/`:
  `<family>.hpp`, what its kernels and its operation share; `<family>.kernels.hpp`, its kernels,
  compiled in a translation unit of their own on the runtime (`src/cuda/accel_<module>_<family>.cu`,
  `src/hip/accel_<module>_<family>.hip`); and `<family>.ops.hpp`, its operation, compiled with the GPU
  backend as a mixin the module combines. A module's `src/common.hpp`, `kernels.hpp` and `ops.hpp`
  have what its families share, and its `ops.hpp` registers the module's operations, so the backend
  names no module; `non_cpu_hal/gpu/` has the same three for every module, `tuning*.hpp` (how tunable
  kernels are selected and launched) and `primitives.hpp` (device helpers, and the differences between
  the runtimes, in `ArchTraits`). A module's GPU code is built only when the module is, still into
  `opencv_core`, which holds the runtimes, devices and memory the operations need.
* HIP (`src/accel/backend_hip.cpp`), built in when OpenCV is configured with `WITH_HIP=ON`, which
  needs CMake 3.21 or newer. `opencv_core` then links `libamdhip64`, so ROCm must be installed
  wherever that build runs. It has the operations of the CUDA backend, from the same sources.
  Integrated GPUs use pinned host memory as on CUDA, allocated coarse-grained: on fine-grained
  memory every GPU access looks into the CPU caches, up to ten times slower, while the CPU and the
  GPU need to agree only when a stream is synchronized, which is when the CPU may use the data. By
  default the kernels are built for the generic target of each GPU family (`gfx11-generic` and
  the like); `CMAKE_HIP_ARCHITECTURES=native` builds them only for the GPUs of the build machine.
  On a GPU the build has no code for, operations run on the CPU.

### Tuning the GPU kernels

A launch of a tunable kernel (GaussianBlur's `blurTiled` or its two passes `blurRows` and `blurCols`,
`warpAffine`, and `reduce`'s `reduceToRow` and `reduceToColumn`) has five kinds of parameters:

* compile-time tunables: a configuration type the kernel template takes. A kernel is compiled ahead of time
  for the few configurations it lists, its variants, each an instance per type; a parameter may be a number,
  a boolean or an enumeration, such as an algorithm.
* run-time tunables, `LaunchConfig`: the block, and up to 8 parameters the kernel declares, with defaults
  and ranges. Any value works without a rebuild.
* derived ones, `LaunchShape`: the grid, the block and the dynamic shared memory, from the others.
* the work: one argument struct the kernel takes as it is, which selection sees as a `Workload` (the
  output's size and type, and a struct of the kernel's own).
* the device's properties, `DeviceInfo`, and what a compiled instance needs, `KernelResources`.

| Kernel | Compile-time | Run-time | Default |
|---|---|---|---|
| `gaussianBlur` | `algo`: `tiled` (`blurTiled`), `twopass` (`blurRows`, then `blurCols`) | | tiled |
| `blurTiled` | `px`, `py`: 2x4, 1x4, 2x2, 1x8 | `block`, `loopy` | 2x4, 16x16, 1 |
| `blurRows` | `px`, `py`: 1x1, 1x4 | `block`, `loopy` (patches a thread covers down the image) | 1x1, 32x8, 1 |
| `blurCols` | `px`, `py`: 1x1, 4x1, 2x2, 1x4 | `block`, `loopy` | 1x1, 32x8, 1 |
| `warpAffine` | `px`, `py`: 1x1, 2x1 | `block`, `loopy` | 1x1, 32x8, 1 |
| `reduceToRow` | `algo`: `thread` (an output per thread), `block` (per block) | `block` (1-D) | thread, 256x1 |
| `reduceToColumn` | `algo`: `thread`, `block` | `block` (1-D) | block, 256x1 |

`gaussianBlur` launches nothing itself: it chooses the algorithm, and the chosen kernels are then tuned as their
own. The patch shapes are those that win somewhere in sweeps on an RTX 4080 and a Radeon 8060S (gfx1151). The
arithmetic, which keeps GaussianBlur's 8U and 16U and reduce's thread algorithm into a row bit-exact, is not
tunable.

A launch runs as a manual tuning says, else as a selection policy says, else as the kernel's default. Each
choice is checked the same way, whatever chose it: positive block dimensions within the device's (checked
one by one before they are multiplied), run-time parameters within their ranges, the kernel's own rules
(patch kernels take 2-D blocks, reduce's block algorithm a power of two), the grid within the device's, and
the threads and shared memory within what the device and the compiled instance allow. A manual choice that
fails is an error; a policy's runs the default instead; when not even the default can run, the CPU does.

`OPENCV_ACCEL_CUDA_TUNING` and `OPENCV_ACCEL_HIP_TUNING` give a backend's manual tuning as
`kernel[@type][#device]:key=value,...` entries separated by `;`. An entry for a type overrides one for a
device, which overrides the kernel's:

```
OPENCV_ACCEL_HIP_TUNING="blurTiled:block=32x16;blurTiled@8UC4:px=1,py=8,block=16x8;reduceToRow#0:algo=block"
```

Tests and tuning runs call `cv::accel::setTuning("hip", spec)` (`opencv2/core/private/accel_backend.hpp`),
and an empty spec goes back to the variable's. A manual tuning is strict: the kernel, its keys, values, the
device and a compiled variant must exist, checked where it is set or at the first call that reads the
variable.

A selection policy is chosen by name with `cv::accel::setSelectionPolicy("hip", name, config)` or
`OPENCV_ACCEL_HIP_POLICY="name[:config]"`. This version has `default` (the kernels' defaults); `table`,
a tuning table in the syntax above, such as one tuned offline per GPU, which is lenient: an entry for a
kernel, variant or key the build lacks is skipped; and `heuristic`, which predicts (below). Another policy is a
`SelectionPolicy` that registers its factory (`KernelTuning::addPolicy`). A choice that outlives the process is named by
`stableKey()`, the kernel, the version of its variant list and the variant's parameters, never by position.

An operation takes one view of the tuning and the policy for all its launches, without locking, so a change
meanwhile never splits it. Every launch of an operation is resolved before the first is queued. A failure
after that waits for the work already queued and is an error: the CPU runs a function only when the device
has queued nothing because the build has no code for it. `cv::accel::injectLaunchFailure()` makes a launch
fail, for tests.

The machinery (`non_cpu_hal/gpu/tuning*.hpp`) knows no kernel, and the kernels never see how their
configuration was chosen. To make a kernel tunable, its family:

1. gives the kernel one argument struct, and a compile-time configuration type with a static `info()`
   that names its parameters;
2. lists the variants it is compiled for as a `VariantList`, the default first, and describes the kernel
   in `<family>.hpp` (its `Variants` and `shape<Config>()`);
3. in `<family>.kernels.hpp`, describes its instances (`Args` and `function<Config>()`) for
   `launchVariant()`, and gives their resources (`variantResources()`);
4. in `<family>.ops.hpp`, describes it with `tunableKernel<Kernel>(name, runtime parameters, resources,
   accepts)`, registers that when its operations are created, and calls `selectLaunch()` with the
   operation's `currentTuning()`.

### The selection heuristic

The policy `heuristic` (`non_cpu_hal/gpu/heuristic/`) picks a launch by predicting its time, without compiling,
launching or measuring anything. For a kernel it takes every compiled variant under the run-time configurations its
family offers, drops those that fail the validation every choice passes, prices the rest and keeps the fastest; the
kernel's default stays unless another is predicted faster by a margin. For a choice of algorithm, such as
GaussianBlur's, it prices each algorithm's whole plan: its launches at their best, plus taking its workspace, within a
workspace budget, and never the tiled pass for an output that is the input.

A family describes what a launch costs, `KernelCost` (`<family>.cost.hpp`): its arithmetic, global loads and stores and
the cache lines they touch, its distinct DRAM bytes, shared-memory traffic, barriers, and the loads a thread waits for
in turn. The model (`model.hpp`) turns that into time on a device: its theoretical throughputs (compute units, clock,
memory bus, the lanes of its architecture), the launch's residency (blocks per compute unit as threads, registers and
shared memory allow, how evenly the blocks spread, idle units), a roofline of DRAM, cache, load/store, shared-memory
and arithmetic time softened so that more than the slowest counts, and the costs of launching, starting blocks and
barriers. Occupancy is an input, not the objective.

The model's coefficients and a factor per compiled variant, for what the model does not see (registers, the
parallelism of a larger patch), are fitted per architecture to measurements and shipped in `profiles.hpp`, with the
kernels the heuristic is trusted with on it: those for which, on sizes and kernels the fit never saw, it was no worse
than the defaults. The other kernels, and every kernel of a GPU without a row, keep their defaults.
`non_cpu_hal/gpu/heuristic/calibration/` measures, fits, validates and writes a row. Fitted on 25,000 timed launches
per GPU and measured end to end on held-out cases, the heuristic's choices are, against the fastest measured
candidate, 6.2% slower in the median and 17.6% at the 95th percentile on an RTX 4080 (the defaults: 8.4% and 30.0%),
and 4.7% and 36.2% on a Radeon 8060S (the defaults: 11.5% and 43.3%). A choice is kept per thread and work, so a
repeated call costs a lookup, about 0.1 us; the first call of a GaussianBlur workload prices about 240 candidates in
about 50 us.

Its settings follow its name, `heuristic:key=value,...`:

| Setting | Meaning |
|---|---|
| `trust=all` | choose for every kernel, not only those its architecture's row trusts |
| `exact=0` | allow variants that compute other results than the default's, such as reduce's block algorithm into a row |
| `margin=0.02` | how much faster than the default another choice must be predicted |
| `workspaceMB=N` | the most temporary memory a plan may take (a quarter of the device's by default) |
| `reuse=0` | price every call again instead of keeping choices |
| `dump=<file>` | append every priced candidate and its features to a file, for calibration and diagnostics |
| `<coefficient>=v` | replace a coefficient of the architecture's row, such as `dram=0.8`, for calibration runs |

To let the heuristic choose for a kernel, its family gives the `TunableKernel` a `cost` (`variantCost<Kernel, Model>`
of a model with a `cost<Config>()`), the `candidates` worth pricing, and, where they apply, a `plan` per algorithm and
`sameResults`; a new kernel is then calibrated as above.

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
    if (device.empty() || !accel::outputUsable(_dst, device, src.size(), src.type()))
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
CV_ACCEL_RUN(_src.isUMat() && borderType != BORDER_TRANSPARENT,
             accel::run(&accel::ImgprocOps::warpAffine, "imgproc", _src, _dst, dsize.empty() ? _src.size() : dsize,
                        _src.type(), _M0, flags, borderType, borderValue))
```

3. Implement it in the backends that can. For the GPU backends, a new family has its three files in
   `non_cpu_hal/gpu/<module>/src/`, a translation unit of its kernels in core's `src/cuda/` and `src/hip/`,
   its declarations listed in the module's `src/common.hpp`, and its mixin in the module's `src/ops.hpp`.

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
HIP), on its first device when one is present, and cover reduce with both algorithms;
`perf_accel.cpp` measures flip, transpose and reduce on the first CUDA or HIP device. The
`Imgproc_Accel` tests compare GaussianBlur (with both algorithms) and warpAffine with the CPU on every
device of the build, for every compiled variant and type, manual tunings, selection policies, concurrent calls while the
tuning changes, and launches made to fail. imgproc's `perf_accel.cpp` measures them on the first
device, with the host's cost per call (16x16 images) and a pipeline waited for once; every perf test
fails when the CPU ran instead of the device.

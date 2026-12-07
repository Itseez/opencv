// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_CORE_SRC_ACCEL_GPU_RUNTIME_HPP
#define OPENCV_CORE_SRC_ACCEL_GPU_RUNTIME_HPP

// CUDA and HIP backends are one source: HIP when CV_ACCEL_GPU_HIP is defined, CUDA otherwise.
// CV_GPU(X) is cudaX or hipX; names that differ by more than the prefix are spelled out here.

#ifdef CV_ACCEL_GPU_HIP
#  include <hip/hip_runtime.h>
#  define CV_GPU(name) hip##name
#  define CV_GPU_NS hip_impl
#  define CV_GPU_RUNTIME "hip"
#  define CV_GPU_TUNING_ENV "OPENCV_ACCEL_HIP_TUNING"
#  define CV_GPU_POLICY_ENV "OPENCV_ACCEL_HIP_POLICY"
#  define CV_GPU_ATTR_MAX_THREADS_PER_CU hipDeviceAttributeMaxThreadsPerMultiProcessor
#  define CV_GPU_ATTR_MAX_REGISTERS_PER_CU hipDeviceAttributeMaxRegistersPerMultiprocessor
#  define CV_GPU_ATTR_MAX_SHARED_PER_CU hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#  define CV_GPU_ATTR_L2_CACHE_SIZE hipDeviceAttributeL2CacheSize
#  define CV_GPU_ATTR_MEMORY_CLOCK hipDeviceAttributeMemoryClockRate
#  define CV_GPU_ATTR_MEMORY_BUS_WIDTH hipDeviceAttributeMemoryBusWidth
#  define CV_GPU_ATTR_CLOCK_RATE hipDeviceAttributeClockRate
#  define CV_GPU_ATTR_MAX_BLOCKS_PER_CU hipDeviceAttributeMaxBlocksPerMultiProcessor
#  define CV_GPU_ERROR_OUT_OF_MEMORY hipErrorOutOfMemory
#  define CV_GPU_ERROR_NO_KERNEL_IMAGE hipErrorNoBinaryForGpu
#  define CV_GPU_ATTR_MEMORY_POOLS hipDeviceAttributeMemoryPoolsSupported
#  define CV_GPU_HOST_ALLOC hipHostMalloc
#  define CV_GPU_HOST_FREE hipHostFree
// coarse-grained: on fine-grained memory every GPU access snoops the CPU caches
#  define CV_GPU_HOST_ALLOC_SHARED (hipHostMallocMapped | hipHostMallocPortable | hipHostMallocNonCoherent)
typedef hipDeviceProp_t cvGpuDeviceProp;
typedef hipDeviceAttribute_t cvGpuDeviceAttr;
#else
#  include <cuda_runtime.h>
#  define CV_GPU(name) cuda##name
#  define CV_GPU_NS cuda_impl
#  define CV_GPU_RUNTIME "cuda"
#  define CV_GPU_TUNING_ENV "OPENCV_ACCEL_CUDA_TUNING"
#  define CV_GPU_POLICY_ENV "OPENCV_ACCEL_CUDA_POLICY"
#  define CV_GPU_ATTR_MAX_THREADS_PER_CU cudaDevAttrMaxThreadsPerMultiProcessor
#  define CV_GPU_ATTR_MAX_REGISTERS_PER_CU cudaDevAttrMaxRegistersPerMultiprocessor
#  define CV_GPU_ATTR_MAX_SHARED_PER_CU cudaDevAttrMaxSharedMemoryPerMultiprocessor
#  define CV_GPU_ATTR_L2_CACHE_SIZE cudaDevAttrL2CacheSize
#  define CV_GPU_ATTR_MEMORY_CLOCK cudaDevAttrMemoryClockRate
#  define CV_GPU_ATTR_MEMORY_BUS_WIDTH cudaDevAttrGlobalMemoryBusWidth
#  define CV_GPU_ATTR_CLOCK_RATE cudaDevAttrClockRate
#  define CV_GPU_ATTR_MAX_BLOCKS_PER_CU cudaDevAttrMaxBlocksPerMultiprocessor
#  define CV_GPU_ERROR_OUT_OF_MEMORY cudaErrorMemoryAllocation
#  define CV_GPU_ERROR_NO_KERNEL_IMAGE cudaErrorNoKernelImageForDevice
#  define CV_GPU_ATTR_MEMORY_POOLS cudaDevAttrMemoryPoolsSupported
#  define CV_GPU_HOST_ALLOC cudaHostAlloc
#  define CV_GPU_HOST_FREE cudaFreeHost
#  define CV_GPU_HOST_ALLOC_SHARED (cudaHostAllocMapped | cudaHostAllocPortable)
typedef cudaDeviceProp cvGpuDeviceProp;
typedef cudaDeviceAttr cvGpuDeviceAttr;
#endif

// stream-ordered memory pools came with CUDA 11.2; older toolkits allocate with Malloc
#if defined(CV_ACCEL_GPU_HIP) || CUDART_VERSION >= 11020
#  define CV_ACCEL_GPU_HAVE_POOLS 1
#endif

#endif // OPENCV_CORE_SRC_ACCEL_GPU_RUNTIME_HPP

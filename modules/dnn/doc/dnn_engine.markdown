# DNN Engine Selection {#api_dnn_engine_selection}

## Detailed Description

OpenCV 5 introduces a selectable inference backend for the DNN module, referred to as the *engine*. All engines share the same public API - `cv::dnn::readNet()`, `net.forward()`, and related functions - so switching between them requires changing at most a single argument.

The engine is specified at model-load time and cannot be changed after the model has been loaded, as each engine uses a different internal graph representation.

### ENGINE_AUTO

`ENGINE_AUTO` is the default value for the engine parameter on all `readNet*()` functions. It lets OpenCV pick the engine: it currently resolves to `ENGINE_OPENCV`. The resolution is intentionally an implementation detail and may change as more engines are added, so code that does not need a specific engine should leave the default in place.

Because `ENGINE_AUTO` is the default, existing code that does not pass an engine argument requires no modification.

### ENGINE_OPENCV

`ENGINE_OPENCV` is OpenCV's built-in DNN engine, a ground-up rewrite of the inference graph introduced in OpenCV 5. It is built around a typed operation graph with shape inference, constant folding, and operator fusion, covering approximately 75-80% of the ONNX operator specification. Models that failed to load under OpenCV 4.x due to dynamic shapes or unsupported operators will typically load and run correctly under this engine.

The engine performs automatic attention fusion: the `MatMul` → `Softmax` → `MatMul` subgraph common to transformer architectures is recognised and collapsed into a single fused operation at load time, with no changes required to the model or calling code.

`ENGINE_OPENCV` also introduces native support for Large Language Models and Vision-Language Models. Built-in tokenizers, attention layers, decoding blocks, and KV-caching allow models such as Qwen, Gemma, and PaliGemma to run end-to-end through the standard `Net` API, with no external runtime required.

OpenCV 5.1 introduces initial GPU support for `ENGINE_OPENCV` through a CUDA backend. This work is still in progress: layer coverage and performance are being extended, and layers without a CUDA implementation run on CPU. In OpenCV 5.0 the new engine (then `ENGINE_NEW`) was CPU-only, and CUDA inference required the classic engine, which has since been removed. The CUDA backend is built when OpenCV is configured with CUDA, cuBLAS and either cuDNN (`WITH_CUDNN`) or the cuDNN graph API (`WITH_CUDNNJIT`). To try it, call `net.setPreferableBackend(DNN_BACKEND_CUDA)` and `net.setPreferableTarget(DNN_TARGET_CUDA)` or `DNN_TARGET_CUDA_FP16`.

@note The Darknet, Caffe and TensorFlow parsers have been removed in OpenCV 5; ONNX is the recommended format. TFLite models are still supported and are executed via `ENGINE_OPENCV`.

### ENGINE_ORT

`ENGINE_ORT` routes inference through a bundled ONNX Runtime (ORT) wrapper. OpenCV uses its own ONNX parser to construct the ORT graph internally, so only the ORT library is required at runtime, not the standalone onnx package. It applies to ONNX models only.

`ENGINE_ORT` must be enabled at compile time:

```bash
# CPU only
cmake -DWITH_ONNXRUNTIME=ON ..

# With NVIDIA GPU execution providers
cmake -DWITH_ONNXRUNTIME=ON -DDOWNLOAD_ONNXRUNTIME_GPU=ON ..
```

ORT execution providers are supported, including CUDA for NVIDIA hardware. This makes `ENGINE_ORT` the recommended choice for GPU-accelerated inference while GPU support for `ENGINE_OPENCV` is still in development.

### ENGINE_OPENVINO

`ENGINE_OPENVINO` hands the whole ONNX model to the OpenVINO runtime, which reads, compiles and runs it. OpenCV only passes the inputs in and the outputs back. It applies to ONNX models given by file path; loading from a memory buffer is not supported.

`ENGINE_OPENVINO` must be enabled at compile time, with OpenVINO linked into the dnn module:

```bash
cmake -DWITH_OPENVINO=ON -DOpenVINO_DIR=<openvino>/runtime/cmake ..
```

The model is compiled on the first `forward()`, or by `finalizeNet()`. Without a target it is compiled for OpenVINO's `AUTO` device, and OpenVINO chooses the device. With its default settings, AUTO leaves out the NPU and GPUs that are not Intel GPUs, prefers a discrete Intel GPU, then an integrated one, then the CPU, and runs the first inferences on the CPU while the model is still compiling for the GPU.

`setPreferableTarget()` fixes the device instead:

| Target | OpenVINO device |
|---|---|
| none | AUTO |
| `DNN_TARGET_CPU` | CPU |
| `DNN_TARGET_OPENCL` | GPU |
| `DNN_TARGET_OPENCL_FP16` | GPU |
| `DNN_TARGET_NPU` | NPU |

OpenCV does not set a precision: each device runs at OpenVINO's default inference precision, which is FP16 on the GPU (for both GPU targets) and FP32 on most CPUs (BF16 on CPUs with AMX). With AUTO, the first results can therefore come from the CPU in FP32 and later ones from a GPU in FP16. "GPU" is OpenVINO's first GPU, which is the Intel integrated GPU when there is one. Other targets, and devices that OpenVINO does not find (or a first GPU that is not an Intel GPU), fall back to `DNN_TARGET_CPU` with a warning. Changing the target after the model was compiled compiles it again on the next `forward()` for the new device, without reading the ONNX file again. The backend set with `setPreferableBackend()` is ignored. When OpenVINO is built as a DNN plugin (`DNN_PLUGIN_LIST=openvino`), `DNN_BACKEND_INFERENCE_ENGINE` is available but `ENGINE_OPENVINO` is not, and models fall back to `ENGINE_OPENCV` with a warning.

### Selecting an Engine

The engine parameter is accepted by the `readNet*()` family of functions.

@add_toggle_cpp
@code{.cpp}
// ENGINE_AUTO is the default (resolves to ENGINE_OPENCV)
cv::dnn::Net net = cv::dnn::readNetFromONNX("model.onnx");

// Explicitly select OpenCV's built-in engine
cv::dnn::Net net = cv::dnn::readNetFromONNX("model.onnx", cv::dnn::ENGINE_OPENCV);

// Use ONNX Runtime (ONNX models only, requires WITH_ONNXRUNTIME=ON)
cv::dnn::Net net = cv::dnn::readNetFromONNX("model.onnx", cv::dnn::ENGINE_ORT);

// Use the OpenVINO runtime (ONNX models only, requires WITH_OPENVINO=ON)
cv::dnn::Net net = cv::dnn::readNetFromONNX("model.onnx", cv::dnn::ENGINE_OPENVINO);
@endcode
@end_toggle

@add_toggle_python
@code{.py}
import cv2

# ENGINE_AUTO is the default (resolves to ENGINE_OPENCV)
net = cv2.dnn.readNetFromONNX("model.onnx")

# Explicitly select OpenCV's built-in engine
net = cv2.dnn.readNetFromONNX("model.onnx", engine=cv2.dnn.ENGINE_OPENCV)

# Use ONNX Runtime (ONNX models only, requires WITH_ONNXRUNTIME=ON)
net = cv2.dnn.readNetFromONNX("model.onnx", engine=cv2.dnn.ENGINE_ORT)

# Use the OpenVINO runtime (ONNX models only, requires WITH_OPENVINO=ON)
net = cv2.dnn.readNetFromONNX("model.onnx", engine=cv2.dnn.ENGINE_OPENVINO)
@endcode
@end_toggle

The engine cannot be changed after a model has been loaded. To use a different engine, the model must be reloaded with the new engine argument.

### Engine Selection via Environment Variable

The engine can be overridden at the process level using the `OPENCV_FORCE_DNN_ENGINE` environment variable. The integer values correspond directly to the `EngineType` enum: 0 for `ENGINE_AUTO`, 1 for `ENGINE_OPENCV`, 2 for `ENGINE_ORT`, and 3 for `ENGINE_OPENVINO`. Leaving the variable unset (or set to `ENGINE_AUTO`) does not force any engine, so the value passed to `readNet*()` is honored.

```bash
# Linux / macOS
OPENCV_FORCE_DNN_ENGINE=1 python3 inference.py

# Windows
set OPENCV_FORCE_DNN_ENGINE=1
python inference.py
```

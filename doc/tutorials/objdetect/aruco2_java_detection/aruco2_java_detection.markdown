Detection of ArUco2 Markers in Java {#tutorial_aruco2_java_detection}
===================================

@prev_tutorial{tutorial_aruco2_pose}
@next_tutorial{tutorial_py_aruco2_detection}

|    |    |
| -: | :- |
| Original author | Rafael Muñoz-Salinas |
| Compatibility    | OpenCV >= 5.0.0 |

Goals
-----

In this tutorial you will learn:
- How to generate ArUco2 markers with Java.
- How to detect ArUco2 markers in an image using Java.
- How to handle multiple dictionaries in a single pass.
- How to configure detection parameters.
- How to detect ArUco2 Grid Boards.
- How to detect ArUco2 Diamonds.
- How to detect ArUco2 Fractal Markers.

Introduction
------------

The `aruco2` module is a modern, high-performance replacement for the legacy `aruco` module in OpenCV 5. It is designed to be faster, more robust, and easier to use.

Key benefits of `aruco2`:
- **Speed**: Detection engine based on ArUco Nano @cite GARRIDOJURADO2026102690.
- **Robustness**: Better error correction and lower false positive rates.
- **Modern API**: Simplified functions that return easy-to-use objects.
- **Multi-dictionary support**: Detect markers from different families (e.g., ArUco and AprilTag) simultaneously.

The Java API for `aruco2` is generated automatically from the C++ API, as for the rest of OpenCV. Functions of the `cv::aruco2` namespace are static methods of the `org.opencv.objdetect.Objdetect` class with an `aruco2_` prefix, which keeps them apart from the legacy `aruco` API (as the `fisheye_` prefix does, e.g. `Geometry.fisheye_projectPoints()`), e.g. `Objdetect.aruco2_detectFiducialMarkers()`, and so are the enum values (e.g. `Objdetect.aruco2_DICT_ARUCO_MIP_36h12`). The structures are classes of the same package with the same prefix (`aruco2_FiducialMarker`, `aruco2_DetectionParameters`, `aruco2_FiducialGridBoard`, `aruco2_Diamond`, `aruco2_FractalMarker`), and `std::vector` results are returned as `java.util.List`.

Prerequisites
-------------

Make sure you have the OpenCV Java library loaded in your application:

@code{.java}
System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
@endcode

Source Code
-----------

Download the source code from
[here](https://raw.githubusercontent.com/opencv/opencv/5.x/samples/java/tutorial_code/objdetect/aruco2/Aruco2Detection.java).

@include java/tutorial_code/objdetect/aruco2/Aruco2Detection.java

Marker Creation
---------------

Before detection, you need to generate and print markers. In Java, use `Objdetect.aruco2_getFiducialMarkerImage()` for this. The output image is passed as an empty `Mat` object.

@snippet java/tutorial_code/objdetect/aruco2/Aruco2Detection.java generate_marker

The parameters are:
- The output image (`Mat`).
- The dictionary type (e.g., `Objdetect.aruco2_DICT_ARUCO_MIP_36h12`).
- The marker ID (must be valid for the chosen dictionary).
- The size of each bit in pixels (`bitSize`).
- Whether to add an external white border (`externalBorder`).

Marker Detection
----------------

Detection is done with a single call to `Objdetect.aruco2_detectFiducialMarkers()`. It returns a `List<aruco2_FiducialMarker>` containing all detected markers.

@snippet java/tutorial_code/objdetect/aruco2/Aruco2Detection.java detect_single

Each `aruco2_FiducialMarker` in the list provides:
- `get_id()`: the marker identifier.
- `get_corners()`: the four corner points in the image.
- `get_dictionary()`: the dictionary the marker was found in.

Drawing Detected Markers
------------------------

To visualize the detection results, convert the grayscale image to BGR and call `Objdetect.aruco2_drawFiducialMarkers()`. The image is modified in-place.

@snippet java/tutorial_code/objdetect/aruco2/Aruco2Detection.java draw_markers

Multi-Dictionary Detection
--------------------------

One of the most powerful features of `aruco2` is detecting markers from multiple dictionaries at once. In Java, pass a `MatOfInt` containing the dictionary constants.

@snippet java/tutorial_code/objdetect/aruco2/Aruco2Detection.java multi_dictionary

Advanced: Detection Parameters
------------------------------

You can tune the detection process using `aruco2_DetectionParameters`. Create an instance, adjust the fields, and pass it to `detectFiducialMarkers()`.

@snippet java/tutorial_code/objdetect/aruco2/Aruco2Detection.java params

Key parameters include:
- `boxFilterSize`: size of the adaptive thresholding kernel (must be odd).
- `thres`: threshold offset applied after box filtering.
- `errorCorrectionRate`: fraction of error-correction capacity to use (0 = no errors tolerated).
- `detectColorMode`: 0 detects black-on-white markers, 1 white-on-black markers and 2 both.

Grid Board Detection
--------------------

`aruco2` also supports grid boards for more robust pose estimation. Generate a board image with `getFiducialGridBoardImage()`, then detect it with `detectFiducialGridBoard()`.

@snippet java/tutorial_code/objdetect/aruco2/Aruco2Detection.java grid_board

`detectFiducialGridBoard()` returns an `aruco2_FiducialGridBoard`. Its detected markers are accessed via `get_markers()`, which is empty when no board marker was found.

For pose estimation, use `Objdetect.aruco2_getSolvePnpPoints(board, objPoints, imgPoints, markerSize)` to obtain 3D-2D correspondences suitable for `Calib3d.solvePnP()`.

Diamond Detection
-----------------

An ArUco2 diamond marker is a 2x2 block of ArUco markers following the ChArUco2 design. Detection is handled by the `Objdetect.aruco2_detectDiamonds()` function.

@snippet java/tutorial_code/objdetect/aruco2/Aruco2Detection.java diamonds

Each `aruco2_Diamond` object contains the constituent markers and their IDs.

Fractal Marker Detection
------------------------

Fractal markers are nested ArUco-like markers designed for extreme robustness and high-precision pose estimation.

@snippet java/tutorial_code/objdetect/aruco2/Aruco2Detection.java fractals

`Objdetect.aruco2_detectFractals()` returns a list of `aruco2_FractalMarker` objects. You can visualize them with `Objdetect.aruco2_drawFractals()`.

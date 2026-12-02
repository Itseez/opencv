Detection of Nested ArUco Markers {#tutorial_aruco_nested_detection}
=================================

@prev_tutorial{tutorial_charuco_diamond_detection}
@next_tutorial{tutorial_aruco_calibration}

|    |    |
| -: | :- |
| Original author | Jonas Perolini |
| Compatibility   | OpenCV >= 5.2.0 |

Why nested markers
------------------

A fiducial marker of a single size has a bounded working range: a large marker is identifiable
from far away but stops fitting the camera view up close, a small one only works near the
camera. Nested markers extend this range by printing a small marker inside a cell block of a
large one.

One common use case is autonomous landing, or any rendezvous where the camera moves toward a known target. From far away the drone sees the large marker. As it gets closer, the inner markers start being detected. In the final approach, the small inner markers keep the target visible.

![Drone landing with continuous nested marker detection](images/nested_landing.png)

Non-binary dictionaries
------------------

A cell from the host marker that contains an inner marker is neither black nor white. A
`cv::aruco::DICT_ENCODING_CELL_RATIO` dictionary stores the expected white pixel ratio of each
cell in percent, and identification uses `|observed - expected| <= validBitIdThreshold` per cell
after normalizing the stored percentages to [0, 1], exactly like binary markers. Describing the
host cells exactly keeps them matching at strict thresholds and lets the separation distance
(see "Details") account for them.

Ratio dictionaries are a general concept: any composed marker can be described this way, and you
can build your own (see "Custom composed markers" at the end).

The image below shows a nested ArUco marker with an
inner inverted marker. On the right: the nested marker with its bit encoding in the
center. The cell boundaries are in red and the area considered for identification is in green.
On the left: a zoom on the inner marker with the non-binary encoding corresponding to the ratio of
white pixels inside the green squares. The figure leaves out a cell margin
(`DetectorParameters::perspectiveRemoveIgnoredMarginPerCell`); with the default parameters this
margin is 0 pixels.

![Nested marker with non-binary encoding](images/nested_marker_cell_ratio.png)

Tutorial overview
-----------------

This tutorial uses one specific layout: nested marker pairs. Their helpers are part of the tutorial samples,
not of the library, so you can copy and adapt them. It walks through the full workflow:

1. pick a dictionary and print a marker,
2. detect it with your camera,
3. estimate its pose, alone or combined into a board.

The pairs are intentionally simple. They cover one level of nesting: one inner marker inside one outer marker. The inner id is tied to the outer id (`2k` and `2k + 1`), so only pairs such as `(0, 1)`, `(2, 3)` and `(4, 5)` have generated object points in one shared frame. The dictionaries are also small by design to keep a large separation distance between entries. Deeper nesting, larger marker sets and mixed combinations can still be modeled with a custom dictionary and a custom `cv::aruco::Board`, but the pair helpers do not define those layouts for you.

Nested marker pairs
-------------------

The pair dictionaries follow four rules. Everything else (detection, boards, pose)
is standard ArUco:

1. **Even ids are outer markers, odd ids are inner markers, and consecutive ids form one
   physical pair**: the printed marker of pair `k` shows outer id `2k` with inner id `2k + 1`
   nested inside it.
2. The outer pattern contains **exactly one uniform 2x2 cell block, always white**.
3. The inner marker is printed **rotated 45 degrees**, centered on the corner point shared by
   the block's 4 cells. Its half diagonal spans 0.7 outer cells, which makes the inner marker
   about 6 times smaller than the outer one. The rotation allows to keep the inner marker large while changing only small corner triangles of the outer marker cells.
4. Both patterns have **at least 4 cells of each color**, so a uniformly dark or bright square
   differs from every entry in at least 4 cells. The dictionaries in the table below correct at
   most 1 cell, so such a square is never accepted with `validBitIdThreshold <= 0.49` and
   `errorCorrectionRate <= 1`.

Because of rule 2, the printed image is fully determined by the dictionary entry and
`innerHalfDiagonal` (0.7 by default): the image generator only needs to
locate the single white block and place the rotated inner marker there.

![A printable pair: outer id 0 and inner id 1](images/nested_pair.png)

`generateNestedDictionary()` builds a pair dictionary, and the same arguments always give the
same markers. The samples use 10 pairs. Pick the smallest dictionary that fits your number of
physical targets, it gives the largest safety margins:

| generator call | pairs | ids | min separation distance |
| :- | :- | :- | :- |
| `generateNestedDictionary(5, 4, 4, 0.7f, 1)` | 5  | 0..9  | 4 |
| `generateNestedDictionary(10, 4, 3)`         | 10 | 0..19 | 3 |
| `generateNestedDictionary(24, 4, 2)`         | 24 | 0..47 | 2 |

Other sizes only need other arguments. The "Details" section below explains how the separation
distance is computed and why it prevents inter-marker confusion. The image below shows the 10
pairs used by the samples.

![The 10 pairs used by the samples](images/nested_dict_4x4_10.png)

Source code
-----------

The samples start with the pair helpers: `generateNestedDictionary()`, `generateImageMarkerNested()`
and `getNestedMarkerObjectPoints()` in C++, the same functions in snake case in Python. Both versions
give the same markers.

@add_toggle_cpp
-   **Downloadable code**: Click
    [here](https://github.com/opencv/opencv/tree/5.x/samples/cpp/tutorial_code/objectDetection/detect_nested_markers.cpp)
@end_toggle

@add_toggle_python
-   **Downloadable code**: Click
    [here](https://github.com/opencv/opencv/tree/5.x/samples/python/tutorial_code/objectDetection/aruco_nested_detection.py)
@end_toggle

Step 1: create and print the markers
------------------------------------

@add_toggle_cpp
@snippet samples/cpp/tutorial_code/objectDetection/detect_nested_markers.cpp nested_marker_create_cpp
@end_toggle

@add_toggle_python
@snippet samples/python/tutorial_code/objectDetection/aruco_nested_detection.py nested_marker_create_py
@end_toggle

Printing checklist:

1. Print the image at 20 cm or more. The inner marker is about 6 times smaller than the outer one, so it ends up around 3.3 cm wide.
2. Keep a white margin of at least one cell (1/6 of the marker side) around the marker.

Step 2: detect with your camera
-------------------------------

Only one detector parameter changes: `cv::aruco::DetectorParameters::detectNestedMarkers`. It
keeps surrounding candidates after an inner marker is identified, allowing both markers to be
detected.

Keep the default `borderBits=1` when generating the pair and `markerBorderBits=1` in the detector
to detect both markers with one detector. `generateImageMarkerNested()` applies `borderBits`
only to the outer marker; the inner marker always has a one-cell border. A detector uses the
same `markerBorderBits` value for all candidates.

@add_toggle_cpp
@snippet samples/cpp/tutorial_code/objectDetection/detect_nested_markers.cpp nested_marker_detect_cpp
@end_toggle

@add_toggle_python
@snippet samples/python/tutorial_code/objectDetection/aruco_nested_detection.py nested_marker_detect_py
@end_toggle

Point the camera at your print. From across the room you should see id 0. Walk closer and id 1
appears next to it. Very close, only id 1 remains. All other parameters keep their defaults.

Step 3: estimate the pose
-------------------------

Each detected marker returns its four corners, so each one is a pose landmark on its own. To use
them together, put both markers of a pair in one `cv::aruco::Board`.
`getNestedMarkerObjectPoints()` returns their corners in a common frame: origin at the
outer marker top left corner, x right, y down, z = 0.

The code below assumes `cameraMatrix` and `distCoeffs` (Python: `camera_matrix` and `dist_coeffs`)
come from your camera calibration. Run the C++ sample with
`-mode=pose -c=camera_parameters.yml`, or the Python sample with
`--step pose --camera-parameters camera_parameters.yml`. The file must contain the
`camera_matrix` and `distortion_coefficients` entries. Set `sideLength` (Python: `side_length`)
to the measured outer marker side, excluding the white margin, in meters.

@add_toggle_cpp
@snippet samples/cpp/tutorial_code/objectDetection/detect_nested_markers.cpp nested_marker_pose_cpp
@end_toggle

@add_toggle_python
@snippet samples/python/tutorial_code/objectDetection/aruco_nested_detection.py nested_marker_pose_py
@end_toggle

`matchImagePoints()` uses whatever is visible: 4 points far away (outer only), 4 points up close
(inner only), 8 points in between. The pose code does not change with the distance, and the drawn
axis lets you see the fused board pose update as the visible marker changes.

Several pairs can be combined into one board. Measure where each pair sits on your object, shift
its object points accordingly and add everything to a single `cv::aruco::Board`:

![Detection of a board of three pairs: six markers and the fused board pose](images/nested_board_detection.png)

Details
-------

This section explains the design. It is not needed to use the markers.

### How a marker is identified

The detector warps each square candidate to a canonical image and computes one number per cell:
the observed white pixel ratio `o`, between 0 and 1. A cell matches its expected value `r` when

    |o - r| <= T          with T = DetectorParameters::validBitIdThreshold (default 0.49)

The candidate is accepted for a dictionary entry when at most `c` cells mismatch, where
`c = floor(maxCorrectionBits * errorCorrectionRate)`. Binary markers are the special case where every
`r` is 0 or 1.

### The separation distance

Could one candidate match two different entries? Take one cell whose expected value is `r1` for entry A and `r2` for entry B. If one observation `o` matches both entries, both tests are true:

    |o - r1| <= T
    |o - r2| <= T

The difference between the two expected values is bounded by:

    |r1 - r2| = |(r1 - o) + (o - r2)|
              <= |r1 - o| + |o - r2|
              <= T + T
              = 2T

The middle step is the triangle inequality: a sum can never be larger in absolute value than the
sum of the absolute values. So if two expected values are further apart than `2T`, no single
observation can match both. Such a cell is called **separating**. When
the two expected values are at most `2T` apart, an observation halfway between them matches both entries.

The **separation distance** `D` between two entries is the number of separating cells, taking
the minimum over the 4 relative rotations, because the detector tries all 4 rotations of a
candidate. Every separating cell forces at least one error on A or on B, so a candidate accepted
by both entries would need `errors_A + errors_B >= D` while acceptance allows at most `c` errors
each. Therefore

    D >= 2c + 1   =>   no observation is ever accepted for both entries.

This is the quantity in the dictionary table above. `generateNestedDictionary()` enforces it
between all entries, and between each entry and its own rotations so the orientation is never
ambiguous. It sets `maxCorrectionBits = (minDistance - 1) / 2`, so the guarantee holds for
`errorCorrectionRate` up to 1 and `validBitIdThreshold` up to the default 0.49. For binary
markers `D` is the Hamming distance.

### Host cells and range behavior

The inner marker covers a corner triangle of each of the 4 host cells. Its size is set by
`innerHalfDiagonal`, the half diagonal of the inner marker square in outer cell units: rotated 45
degrees, the diagonals align with the cell grid and the covered triangle has area
`innerHalfDiagonal^2 / 2`. With the default 0.7 that is at most `0.245` of the cell, so a host
cell keeps at least 75% white pixels. A smaller inner marker changes less of each host cell and
can make the outer marker easier to detect at a distance, but the inner marker is then detected
only closer to the camera. The bound `sqrt(0.5)` on `innerHalfDiagonal` limits the covered area
to a quarter of the cell.

### Orientation and corner order

`detectMarkers()` always returns the four corners in the marker's canonical order: corner 0 is
the top left corner of the marker as defined in the dictionary, whatever the rotation in the
image. For the inner marker, which is printed rotated 45 degrees, the canonical corners map to
the vertices of the rotated square: corner 0 is the left vertex, then top, right and bottom.
`getNestedMarkerObjectPoints()` returns them in exactly this order, so detected corners and
object points always correspond one to one.

### False positives

A false positive is a random square in the scene (a window, a screen, a
picture frame) that gets accepted as a marker. Host cells accept a wider range of observations than binary cells, so nested dictionaries are more exposed to false positives than a binary dictionary of the same size. In practice: keep the dictionary small. With `validBitIdThreshold <= 0.49` and `errorCorrectionRate <= 1`, which the defaults satisfy, uniform bright or dark squares are never accepted by the dictionaries of the table (rule 4).

You can also tighten `validBitIdThreshold` from its default 0.49 to 0.4. Each cell then accepts
a subset of the observations it accepted before, so this cannot add false positives or weaken
the separation guarantees. The cost is range: distant or blurred markers are rejected sooner.

### Custom composed markers

`cv::aruco::Dictionary::getCellRatiosFromImage()` measures the white pixel ratio of every cell of
a marker image that includes its border. Use it to describe any composed marker: compose the
image, measure its cells and store them in a `DICT_ENCODING_CELL_RATIO` dictionary with
`cv::aruco::Dictionary::getRatioListFromCellRatios()`. The example below nests marker 1 of
`DICT_4X4_50` in a white cell of marker 0 and writes the dictionary and the printable image
(`--step custom` in the Python sample):

@snippet samples/python/tutorial_code/objectDetection/aruco_nested_detection.py nested_custom_create_py

To detect the printed marker, read the dictionary and use it with the detector of Step 2
(`--step detect --dictionary custom_nested.yml` in the Python sample):

@snippet samples/python/tutorial_code/objectDetection/aruco_nested_detection.py nested_custom_read_py

At the default threshold `T = 0.49`, the number of separating cells
between entries `i` and `j` at rotation `r` is
`dictionary.getDistanceToId(dictionary.getMarkerBits(j, r), i, false, 2 * T)`.
For custom thresholds, rounding can make this count too high when two expected ratios differ by just over `2T`.

Nested markers with a black border, as in this example, are detected with
`DetectorParameters::detectNestedMarkers` enabled and all other parameters at their defaults.
Inverted nested markers also need `DetectorParameters::detectInvertedMarker`, which
keeps the smallest of several close contours: black-bordered markers in the same image can then
get less accurate corners.

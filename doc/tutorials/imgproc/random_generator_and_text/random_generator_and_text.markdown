Random generator and text with OpenCV {#tutorial_random_generator_and_text}
=====================================

@tableofcontents

@prev_tutorial{tutorial_basic_geometric_drawing}
@next_tutorial{tutorial_gausian_median_blur_bilateral_filter}

|    |    |
| -: | :- |
| Original author | Ana Huamán |
| Compatibility | OpenCV >= 3.0 |

Goals
-----

- Use @ref cv::RNG in C++ or NumPy's random number generator in Python to choose drawing parameters.
- Draw text on an image with @ref cv::putText.

Code
----

The previous tutorial used fixed positions and colors for geometric shapes. These samples generate
positions, colors, and other drawing parameters in loops to fill the image with shapes and text.

@add_toggle_cpp
[Download the C++ sample](https://raw.githubusercontent.com/opencv/opencv/4.x/samples/cpp/tutorial_code/ImgProc/basic_drawing/Drawing_2.cpp).
@include samples/cpp/tutorial_code/ImgProc/basic_drawing/Drawing_2.cpp
@end_toggle

@add_toggle_python
[Download the Python sample](https://raw.githubusercontent.com/opencv/opencv/4.x/samples/python/drawing.py).
Run it with `python drawing.py`.
@include samples/python/drawing.py
@end_toggle

Explanation
-----------

### Create a canvas

Each sample starts with a black, three-channel image and displays it in a window.

@add_toggle_cpp
The C++ sample seeds a @ref cv::RNG with a fixed value.
@snippet cpp/tutorial_code/ImgProc/basic_drawing/Drawing_2.cpp setup
@end_toggle

@add_toggle_python
The Python sample creates the canvas with `numpy.zeros`, using `uint8` for the channel values.
@snippet python/drawing.py setup
@end_toggle

### Draw random lines

Each iteration chooses two endpoints and a thickness. The integer generators take an inclusive
lower bound and an exclusive upper bound. Colors use three channel values in BGR order. The same
approach applies to the center of a circle or the vertices of a polygon. After each draw, the
sample displays the updated image and checks for a key press.

@add_toggle_cpp
@snippet cpp/tutorial_code/ImgProc/basic_drawing/Drawing_2.cpp lines
@end_toggle

@add_toggle_python
The Python sample uses `numpy.random.randint` and chooses between `cv.line` and `cv.arrowedLine`.
@snippet python/drawing.py lines
@end_toggle

### Draw random text

@ref cv::putText draws a string at the chosen position. The origin is the bottom-left corner of the
text. Each iteration also chooses a font, scale, color, and thickness.

@add_toggle_cpp
@snippet cpp/tutorial_code/ImgProc/basic_drawing/Drawing_2.cpp random_text
@end_toggle

@add_toggle_python
@snippet python/drawing.py random_text
@end_toggle

### Draw the final message

@ref cv::getTextSize measures the text before drawing so the sample can position the message near
the center of the image.

@add_toggle_cpp
The C++ sample subtracts the same value from each channel before drawing the message. Values
below zero are clamped to zero.
@snippet cpp/tutorial_code/ImgProc/basic_drawing/Drawing_2.cpp final_text
@end_toggle

@add_toggle_python
The Python sample subtracts from a NumPy `uint8` array. Values below zero wrap around.
@snippet python/drawing.py final_text
@end_toggle

Result
------

The C++ sample produces the following sequence. The Python sample draws a similar sequence with
arrows and markers among its shapes.

-#  First a random set of *NUMBER* lines will appear on screen such as it can be seen in this
    screenshot:

    ![](images/Drawing_2_Tutorial_Result_0.jpg)

-#  Then, a new set of figures, these time *rectangles* will follow.
-#  Now some ellipses will appear, each of them with random position, size, thickness and arc
    length:

    ![](images/Drawing_2_Tutorial_Result_2.jpg)

-#  Now, *polylines* with 03 segments will appear on screen, again in random configurations.

    ![](images/Drawing_2_Tutorial_Result_3.jpg)

-#  Filled polygons (in this example triangles) will follow.
-#  The last geometric figure to appear: circles!

    ![](images/Drawing_2_Tutorial_Result_5.jpg)

-#  Near the end, the text *"Testing Text Rendering"* will appear in a variety of fonts, sizes,
    colors and positions.
-#  And the big end (which by the way expresses a big truth too):

    ![](images/Drawing_2_Tutorial_Result_big.jpg)

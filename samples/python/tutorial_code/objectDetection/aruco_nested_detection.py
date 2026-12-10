#!/usr/bin/env python3

"""Code for the Nested ArUco Markers tutorial.

Usage:
  python3 aruco_nested_detection.py --step create
  python3 aruco_nested_detection.py --step detect [--dictionary custom_nested.yml]
  python3 aruco_nested_detection.py --step pose --camera-parameters camera_parameters.yml
  python3 aruco_nested_detection.py --step custom
"""

import argparse
import numpy as np
import cv2 as cv

# Nested marker pairs. This is sample code, not library API: pair k is one printed marker that
# shows an outer marker (id 2k) hosting a smaller inner marker (id 2k + 1). The inner marker is
# rotated 45 degrees and centered on the corner shared by the 4 cells of the outer marker's only
# white 2x2 cell block. These helpers match the C++ sample, so both print the same markers.

# cells whose expected ratios differ by more than twice the default validBitIdThreshold, in percent
_SEPARATING_PERCENT = int(200 * cv.aruco.DetectorParameters().validBitIdThreshold)


class _CvRng:
    """Same sequence as cv::RNG, so that the C++ and Python samples generate the same markers."""

    def __init__(self, seed):
        self.state = (seed & 0xFFFFFFFFFFFFFFFF) or 0xFFFFFFFF

    def bits(self, count):
        """count values of cv::RNG::uniform(0, 2)"""
        state, values = self.state, []
        for _ in range(count):
            # cv::RNG::next(), multiply with carry with CV_RNG_COEFF = 4164903690
            state = (state & 0xFFFFFFFF) * 4164903690 + (state >> 32)
            values.append(state & 1)
        self.state = state
        return values


def _random_marker(marker_size, rng):
    """Random binary marker as a list of rows, drawn in the same order as the C++ sample."""
    bits = rng.bits(marker_size * marker_size)
    return [bits[row * marker_size:(row + 1) * marker_size] for row in range(marker_size)]


def _find_single_white_block(bits):
    """Top left cell (x, y) of the only uniform 2x2 cell block, None if not exactly one or not white."""
    size = len(bits)
    blocks = [(x, y) for y in range(size - 1) for x in range(size - 1)
              if bits[y][x] == bits[y][x + 1] == bits[y + 1][x] == bits[y + 1][x + 1]]
    if len(blocks) == 1 and bits[blocks[0][1]][blocks[0][0]]:
        return blocks[0]
    return None


def _rotations(ratio_list):
    """Cell ratios of the 4 rotations of a dictionary row, one row per rotation."""
    return ratio_list.reshape(4, -1).astype(np.int16)


def _separation_distances(entry, others, first_rotation=0):
    """Separation distance between an entry and each of others: the minimum number of separating
    cells over the rotations of the other entry from first_rotation (1 compares an entry with itself)."""
    separating = np.abs(entry[0] - others[:, first_rotation:]) > _SEPARATING_PERCENT
    return separating.sum(axis=2).min(axis=1)


def _nested_cell_ratios(outer, inner, block, inner_half_diagonal):
    """Outer cell ratios in percent with the 4 host cells rasterized like the C++ sample."""
    k = 120  # rasterization pixels per cell
    r2 = 2 * round(float(np.float32(inner_half_diagonal) * np.float32(k)))  # doubled half diagonal
    inner_total = inner.shape[0] + 2  # inner marker plus its 1 cell border
    # doubled pixel center coordinates relative to the block center
    dv, du = np.mgrid[0:2 * k, 0:2 * k] * 2 - 2 * k + 1
    inside = np.abs(du) + np.abs(dv) <= r2
    # rotate 45 degrees into the inner marker frame; the sqrt(2) factors cancel
    col = np.minimum(inner_total * (du - dv + r2) // (2 * r2), inner_total - 1)
    row = np.minimum(inner_total * (du + dv + r2) // (2 * r2), inner_total - 1)
    inner_cell = inside & (row > 0) & (col > 0) & (row < inner_total - 1) & (col < inner_total - 1)
    white = ~inside
    white[inner_cell] = inner[row[inner_cell] - 1, col[inner_cell] - 1] != 0

    ratios = outer * np.uint8(100)
    for cy in range(2):
        for cx in range(2):
            count = int(np.count_nonzero(white[cy * k:(cy + 1) * k, cx * k:(cx + 1) * k]))
            ratios[block[1] + cy, block[0] + cx] = (200 * count + k * k) // (2 * k * k)
    return ratios


def generate_nested_dictionary(n_pairs, marker_size, min_distance=3, inner_half_diagonal=0.7,
                               random_seed=0):
    """Dictionary of n_pairs nested pairs, with the same rules as generateNestedDictionary() in C++."""
    assert n_pairs > 0 and marker_size >= 3 and min_distance >= 1
    assert 0.2 <= inner_half_diagonal and inner_half_diagonal ** 2 <= 0.5 + 1.2e-7

    rng = _CvRng(random_seed)
    total_cells = marker_size * marker_size
    min_color_cells = 4
    rows = []
    accepted = np.zeros((0, 4, total_cells), np.int16)  # host cells as 50 percent
    attempts = 0
    while len(rows) < 2 * n_pairs:
        attempts += 1
        if attempts > 2000000:
            raise RuntimeError("cannot generate the requested number of pairs, "
                               "reduce n_pairs or min_distance")

        outer = _random_marker(marker_size, rng)
        block = _find_single_white_block(outer)
        if block is None:
            continue
        white = sum(map(sum, outer))
        if min(white, total_cells - white) < min_color_cells:
            continue
        # search on a proxy where the 4 host cells are 50 percent: any exact host ratio separates at
        # least as well, so the distances on the proxy are a lower bound of the exact ones
        outer = np.array(outer, np.uint8)
        proxy = outer * np.uint8(100)
        proxy[block[1]:block[1] + 2, block[0]:block[0] + 2] = 50
        proxy_rotations = _rotations(cv.aruco.Dictionary.getRatioListFromCellRatios(proxy))
        if _separation_distances(proxy_rotations, proxy_rotations[None], 1)[0] < min_distance:
            continue

        inner = _random_marker(marker_size, rng)
        white = sum(map(sum, inner))
        if min(white, total_cells - white) < min_color_cells:
            continue
        inner = np.array(inner, np.uint8)
        inner_list = cv.aruco.Dictionary.getRatioListFromCellRatios(inner * np.uint8(100))
        inner_rotations = _rotations(inner_list)
        if _separation_distances(inner_rotations, inner_rotations[None], 1)[0] < min_distance:
            continue
        if _separation_distances(proxy_rotations, inner_rotations[None])[0] < min_distance:
            continue
        if len(accepted) and min(_separation_distances(proxy_rotations, accepted).min(),
                                 _separation_distances(inner_rotations, accepted).min()) < min_distance:
            continue

        rows.append(cv.aruco.Dictionary.getRatioListFromCellRatios(
            _nested_cell_ratios(outer, inner, block, inner_half_diagonal)))
        rows.append(inner_list)
        accepted = np.concatenate([accepted, [proxy_rotations, inner_rotations]])
    return cv.aruco.Dictionary(np.concatenate(rows), marker_size, (min_distance - 1) // 2,
                               cv.aruco.DICT_ENCODING_CELL_RATIO)


def _cell_ratios(dictionary, marker_id):
    return np.rint(dictionary.getMarkerBits(marker_id) * 100).astype(np.uint8)


def _find_host_block(ratios):
    """Top left cell (x, y) of the 2x2 block of non binary cells of an outer entry."""
    ys, xs = np.nonzero((ratios != 0) & (ratios != 100))
    if len(xs) != 4 or set(zip(xs, ys)) != {(xs[0] + dx, ys[0] + dy) for dy in (0, 1) for dx in (0, 1)}:
        raise ValueError("the dictionary entry is not the outer marker of a nested pair")
    return int(xs[0]), int(ys[0])


def _cell_pixel_boundary(cell, side_pixels, total_cells):
    """First pixel of a cell: pixel p belongs to cell floor(p * total_cells / side_pixels)."""
    return (cell * side_pixels + total_cells - 1) // total_cells


def generate_image_marker_nested(dictionary, outer_id, side_pixels, border_bits=1,
                                 inner_half_diagonal=0.7):
    """Printable image of the pair with the outer id outer_id (even) and inner id outer_id + 1."""
    assert dictionary.dictEncoding == cv.aruco.DICT_ENCODING_CELL_RATIO
    assert outer_id >= 0 and outer_id % 2 == 0 and outer_id + 1 < len(dictionary.bytesList)
    assert border_bits > 0
    assert 0.2 <= inner_half_diagonal and inner_half_diagonal ** 2 <= 0.5 + 1.2e-7
    marker_size = dictionary.markerSize
    assert marker_size + 2 * border_bits <= side_pixels
    total_cells = marker_size + 2 * border_bits

    outer = _cell_ratios(dictionary, outer_id)
    inner = _cell_ratios(dictionary, outer_id + 1)
    block = _find_host_block(outer)
    host_white = outer[block[1], block[0]] >= 50

    cell_pixels = side_pixels / total_cells
    center_x = (border_bits + block[0] + 1) * cell_pixels
    center_y = (border_bits + block[1] + 1) * cell_pixels
    half_diag = float(np.float32(inner_half_diagonal)) * cell_pixels
    inner_total = marker_size + 2  # inner marker plus its 1 cell border

    img = np.zeros((side_pixels, side_pixels), np.uint8)
    for y in range(marker_size):
        y0 = _cell_pixel_boundary(border_bits + y, side_pixels, total_cells)
        y1 = _cell_pixel_boundary(border_bits + y + 1, side_pixels, total_cells)
        for x in range(marker_size):
            if outer[y, x] >= 50:
                x0 = _cell_pixel_boundary(border_bits + x, side_pixels, total_cells)
                x1 = _cell_pixel_boundary(border_bits + x + 1, side_pixels, total_cells)
                img[y0:y1, x0:x1] = 255

    # only the pixels in the bounding box of the inner marker need the rotated coordinates
    start_x, end_x = max(0, int(center_x - half_diag)), min(side_pixels, int(center_x + half_diag) + 1)
    start_y, end_y = max(0, int(center_y - half_diag)), min(side_pixels, int(center_y + half_diag) + 1)
    ys, xs = np.mgrid[start_y:end_y, start_x:end_x]
    u = xs + 0.5 - center_x
    v = ys + 0.5 - center_y
    inside = np.abs(u) + np.abs(v) <= half_diag
    # rotate 45 degrees into the inner marker frame; the sqrt(2) factors cancel
    col = np.minimum((inner_total * (u - v + half_diag) / (2 * half_diag)).astype(np.int32), inner_total - 1)
    row = np.minimum((inner_total * (u + v + half_diag) / (2 * half_diag)).astype(np.int32), inner_total - 1)
    inner_cell = inside & (row > 0) & (col > 0) & (row < inner_total - 1) & (col < inner_total - 1)
    white = np.zeros(inside.shape, bool)
    white[inner_cell] = inner[row[inner_cell] - 1, col[inner_cell] - 1] >= 50
    if not host_white:
        white = ~white
    box = img[start_y:end_y, start_x:end_x]
    box[inside] = np.where(white[inside], 255, 0)
    return img


def get_nested_marker_object_points(dictionary, outer_id, outer_side_length, border_bits=1,
                                    inner_half_diagonal=0.7):
    """Corners of both markers of a pair in one frame: origin at the outer top left corner,
    x right, y down, z = 0, in the corner order of the detector."""
    assert dictionary.dictEncoding == cv.aruco.DICT_ENCODING_CELL_RATIO
    assert outer_id >= 0 and outer_id % 2 == 0 and outer_id + 1 < len(dictionary.bytesList)
    assert outer_side_length > 0 and border_bits > 0
    assert 0.2 <= inner_half_diagonal and inner_half_diagonal ** 2 <= 0.5 + 1.2e-7
    block = _find_host_block(_cell_ratios(dictionary, outer_id))

    side = np.float32(outer_side_length)
    outer_corners = np.array([[0, 0, 0], [side, 0, 0], [side, side, 0], [0, side, 0]], np.float32)
    # the inner marker is centered on the corner shared by the 4 host cells; its corners are the
    # left, top, right and bottom vertices of the rotated square
    cell = side / np.float32(dictionary.markerSize + 2 * border_bits)
    cx = np.float32(border_bits + block[0] + 1) * cell
    cy = np.float32(border_bits + block[1] + 1) * cell
    r = np.float32(inner_half_diagonal) * cell
    inner_corners = np.array([[cx - r, cy, 0], [cx, cy - r, 0], [cx + r, cy, 0], [cx, cy + r, 0]],
                             np.float32)
    return outer_corners, inner_corners


def create_marker():
    ## [nested_marker_create_py]
    dictionary = generate_nested_dictionary(10, 4, 3)  # 10 pairs of 4x4 markers
    marker = generate_image_marker_nested(dictionary, 0, 1200)  # outer id 0, inner id 1
    cv.imwrite("pair_0.png", marker)
    ## [nested_marker_create_py]


def detect_markers(dictionary):
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("could not open camera 0")
    ## [nested_marker_detect_py]
    params = cv.aruco.DetectorParameters()
    params.detectNestedMarkers = True
    detector = cv.aruco.ArucoDetector(dictionary, params)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        corners, ids, _ = detector.detectMarkers(frame)
        cv.aruco.drawDetectedMarkers(frame, corners, ids)
        cv.imshow("nested markers", frame)
        if cv.waitKey(1) == 27:
            break
    ## [nested_marker_detect_py]
    cv.destroyAllWindows()


def estimate_pose(camera_matrix, dist_coeffs):
    dictionary = generate_nested_dictionary(10, 4, 3)
    params = cv.aruco.DetectorParameters()
    params.detectNestedMarkers = True
    detector = cv.aruco.ArucoDetector(dictionary, params)
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("could not open camera 0")
    ## [nested_marker_pose_py]
    side_length = 0.20  # printed outer side in meters
    outer_pts, inner_pts = get_nested_marker_object_points(dictionary, 0, side_length)
    board = cv.aruco.Board([outer_pts, inner_pts], dictionary, np.array([0, 1]))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        corners, ids, _ = detector.detectMarkers(frame)
        cv.aruco.drawDetectedMarkers(frame, corners, ids)
        if ids is not None and len(ids) > 0:
            obj_points, img_points = board.matchImagePoints(corners, ids)
            if len(obj_points) >= 4:
                ok, rvec, tvec = cv.solvePnP(obj_points, img_points, camera_matrix, dist_coeffs)
                if ok:
                    cv.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, side_length * 0.5)
        cv.imshow("nested marker pose", frame)
        if cv.waitKey(1) == 27:
            break
    ## [nested_marker_pose_py]
    cv.destroyAllWindows()


def create_custom_dictionary():
    ## [nested_custom_create_py]
    # nest marker 1 of DICT_4X4_50, half a cell wide, in the top left cell of marker 0 (a white cell)
    binary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    cell = 240  # pixels per cell, the marker has 4 cells plus a one cell border on each side
    outer = cv.aruco.generateImageMarker(binary, 0, 6 * cell)
    inner = cv.aruco.generateImageMarker(binary, 1, cell // 2)
    outer[5 * cell // 4:7 * cell // 4, 5 * cell // 4:7 * cell // 4] = inner

    # store the white pixel ratio of every cell: id 0 is the outer marker, id 1 the inner one
    ratios = [cv.aruco.Dictionary.getCellRatiosFromImage(image, 4) for image in (outer, inner)]
    rows = [cv.aruco.Dictionary.getRatioListFromCellRatios(r) for r in ratios]
    dictionary = cv.aruco.Dictionary(np.concatenate(rows), 4, 0, cv.aruco.DICT_ENCODING_CELL_RATIO)

    storage = cv.FileStorage("custom_nested.yml", cv.FILE_STORAGE_WRITE)
    dictionary.writeDictionary(storage)
    storage.release()
    cv.imwrite("custom_nested.png", outer)
    ## [nested_custom_create_py]


def read_dictionary(path):
    ## [nested_custom_read_py]
    dictionary = cv.aruco.Dictionary()
    storage = cv.FileStorage(path, cv.FILE_STORAGE_READ)
    if not storage.isOpened() or not dictionary.readDictionary(storage.root()):
        raise RuntimeError("could not read the dictionary from " + path)
    ## [nested_custom_read_py]
    return dictionary


def main():
    parser = argparse.ArgumentParser(description="Code for the Nested ArUco Markers tutorial.")
    parser.add_argument("--step", choices=("create", "detect", "pose", "custom"), default="create")
    parser.add_argument("--dictionary", help="custom dictionary file for the detect step")
    parser.add_argument("--camera-parameters", help="camera calibration file for the pose step")
    args = parser.parse_args()

    if args.step == "create":
        create_marker()
    elif args.step == "custom":
        create_custom_dictionary()
    elif args.step == "detect":
        if args.dictionary:
            detect_markers(read_dictionary(args.dictionary))
        else:
            detect_markers(generate_nested_dictionary(10, 4, 3))
    else:
        if args.camera_parameters is None:
            parser.error("--step pose requires --camera-parameters")
        storage = cv.FileStorage(args.camera_parameters, cv.FILE_STORAGE_READ)
        camera_matrix = storage.getNode("camera_matrix").mat()
        dist_coeffs = storage.getNode("distortion_coefficients").mat()
        if camera_matrix is None or dist_coeffs is None:
            parser.error("could not read camera_matrix and distortion_coefficients")
        estimate_pose(camera_matrix, dist_coeffs)


if __name__ == "__main__":
    main()

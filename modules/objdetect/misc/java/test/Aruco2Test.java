package org.opencv.test.aruco2;

import java.util.List;
import org.opencv.test.OpenCVTestCase;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfInt;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.Objdetect;
import org.opencv.objdetect.aruco2_DetectionParameters;
import org.opencv.objdetect.aruco2_Diamond;
import org.opencv.objdetect.aruco2_FiducialMarker;
import org.opencv.objdetect.aruco2_FractalMarker;
import org.opencv.objdetect.aruco2_FiducialGridBoard;

public class Aruco2Test extends OpenCVTestCase {

    public void testDetection() {
        aruco2_DetectionParameters params = new aruco2_DetectionParameters();
        params.set_boxFilterSize(5);

        Mat img = new Mat();
        Objdetect.aruco2_getFiducialMarkerImage(img, Objdetect.aruco2_DICT_4X4_50, 0, 20, true);
        assertFalse(img.empty());

        List<aruco2_FiducialMarker> markers = Objdetect.aruco2_detectFiducialMarkers(img, Objdetect.aruco2_DICT_4X4_50, params);
        assertEquals(1, markers.size());
        assertEquals(0, markers.get(0).get_id());
        assertEquals(Objdetect.aruco2_DICT_4X4_50, markers.get(0).get_dictionary());
    }

    public void testGenerateMarker() {
        Mat img = new Mat();
        Objdetect.aruco2_getFiducialMarkerImage(img, Objdetect.aruco2_DICT_4X4_50, 1, 20, false);
        assertFalse(img.empty());
        assertEquals(120, img.rows());
        assertEquals(120, img.cols());
    }

    public void testFiducialGridBoard() {
        Mat img = new Mat();
        Size gridSize = new Size(3, 3);
        Objdetect.aruco2_getFiducialGridBoardImage(img, gridSize, Objdetect.aruco2_DICT_4X4_50);
        assertFalse(img.empty());
    }

    public void testDrawFiducialMarkers() {
        Mat img = new Mat();
        Objdetect.aruco2_getFiducialMarkerImage(img, Objdetect.aruco2_DICT_ARUCO_MIP_36h12, 42, 20, true);
        assertFalse(img.empty());

        List<aruco2_FiducialMarker> markers = Objdetect.aruco2_detectFiducialMarkers(img, Objdetect.aruco2_DICT_ARUCO_MIP_36h12);
        assertEquals(1, markers.size());

        Mat colorImg = new Mat();
        Imgproc.cvtColor(img, colorImg, Imgproc.COLOR_GRAY2BGR);
        Objdetect.aruco2_drawFiducialMarkers(colorImg, markers);
        assertFalse(colorImg.empty());
    }

    public void testDetectFiducialMarkersMultiDict() {
        Mat img = new Mat();
        Objdetect.aruco2_getFiducialMarkerImage(img, Objdetect.aruco2_DICT_4X4_50, 0, 20, true);
        assertFalse(img.empty());

        MatOfInt dicts = new MatOfInt(Objdetect.aruco2_DICT_4X4_50, Objdetect.aruco2_DICT_4X4_100);
        List<aruco2_FiducialMarker> markers = Objdetect.aruco2_detectFiducialMarkers(img, dicts, new aruco2_DetectionParameters());
        assertEquals(1, markers.size());
        assertEquals(0, markers.get(0).get_id());
    }

    public void testDrawAxis() {
        Mat img = new Mat();
        Objdetect.aruco2_getFiducialMarkerImage(img, Objdetect.aruco2_DICT_ARUCO_MIP_36h12, 42, 20, true);
        Mat colorImg = new Mat();
        Imgproc.cvtColor(img, colorImg, Imgproc.COLOR_GRAY2BGR);

        Mat cameraMatrix = new Mat(3, 3, CvType.CV_64F);
        cameraMatrix.put(0, 0, 500, 0, 200, 0, 500, 200, 0, 0, 1);
        Mat distCoeffs = Mat.zeros(4, 1, CvType.CV_64F);
        Mat rvec = Mat.zeros(3, 1, CvType.CV_64F);
        Mat tvec = new Mat(3, 1, CvType.CV_64F);
        tvec.put(0, 0, 0, 0, 1);

        Objdetect.aruco2_drawAxis(colorImg, cameraMatrix, distCoeffs, rvec, tvec, 0.1f);
        assertFalse(colorImg.empty());
    }

    public void testGetSolvePnpPointsFiducialMarker() {
        Mat img = new Mat();
        Objdetect.aruco2_getFiducialMarkerImage(img, Objdetect.aruco2_DICT_ARUCO_MIP_36h12, 100, 20, false);
        Mat canvas = new Mat(img.rows() * 2, img.cols() * 2, CvType.CV_8UC1, new Scalar(255));
        img.copyTo(canvas.submat(img.rows() / 2, img.rows() / 2 + img.rows(),
                                 img.cols() / 2, img.cols() / 2 + img.cols()));

        List<aruco2_FiducialMarker> markers = Objdetect.aruco2_detectFiducialMarkers(canvas, Objdetect.aruco2_DICT_ARUCO_MIP_36h12);
        assertEquals(1, markers.size());

        Mat objPoints = new Mat();
        Mat imgPoints = new Mat();
        Objdetect.aruco2_getSolvePnpPoints(markers.get(0), objPoints, imgPoints);
        assertEquals(4, objPoints.total());
        assertEquals(4, imgPoints.total());
    }

    public void testDetectAndDrawFiducialGridBoard() {
        Mat boardImg = new Mat();
        Size gridSize = new Size(3, 2);
        Objdetect.aruco2_getFiducialGridBoardImage(boardImg, gridSize, Objdetect.aruco2_DICT_ARUCO_MIP_36h12, 20);
        Mat canvas = new Mat(boardImg.rows() + 100, boardImg.cols() + 100, CvType.CV_8UC1, new Scalar(255));
        boardImg.copyTo(canvas.submat(50, 50 + boardImg.rows(), 50, 50 + boardImg.cols()));

        aruco2_FiducialGridBoard board = Objdetect.aruco2_detectFiducialGridBoard(canvas, gridSize, Objdetect.aruco2_DICT_ARUCO_MIP_36h12);
        assertEquals(Objdetect.aruco2_DICT_ARUCO_MIP_36h12, board.get_dictionary());
        assertEquals(6, board.get_markers().size()); // 3x2 = 6 markers

        Mat colorCanvas = new Mat();
        Imgproc.cvtColor(canvas, colorCanvas, Imgproc.COLOR_GRAY2BGR);
        Objdetect.aruco2_drawFiducialGridBoard(colorCanvas, board);
        assertFalse(colorCanvas.empty());
    }

    public void testGetSolvePnpPointsFiducialGridBoard() {
        Mat boardImg = new Mat();
        Size gridSize = new Size(3, 2);
        Objdetect.aruco2_getFiducialGridBoardImage(boardImg, gridSize, Objdetect.aruco2_DICT_ARUCO_MIP_36h12, 20);
        Mat canvas = new Mat(boardImg.rows() + 100, boardImg.cols() + 100, CvType.CV_8UC1, new Scalar(255));
        boardImg.copyTo(canvas.submat(50, 50 + boardImg.rows(), 50, 50 + boardImg.cols()));

        aruco2_FiducialGridBoard board = Objdetect.aruco2_detectFiducialGridBoard(canvas, gridSize, Objdetect.aruco2_DICT_ARUCO_MIP_36h12);
        assertFalse(board.empty());
        assertFalse(board.get_markers().isEmpty());

        Mat objPoints = new Mat();
        Mat imgPoints = new Mat();
        Objdetect.aruco2_getSolvePnpPoints(board, objPoints, imgPoints, 0.05f);
        // 3x2 board -> (3+1)x(2+1) = 12 intersection corners
        assertEquals(12, objPoints.total());
        assertEquals(12, imgPoints.total());
    }

    public void testFiducialGridBoardNotFound() {
        Mat blank = new Mat(300, 400, CvType.CV_8UC1, new Scalar(255));
        aruco2_FiducialGridBoard board = Objdetect.aruco2_detectFiducialGridBoard(blank, new Size(3, 2), Objdetect.aruco2_DICT_ARUCO_MIP_36h12);
        assertTrue(board.empty());
        assertTrue(board.get_markers().isEmpty());
        assertTrue(new aruco2_FiducialGridBoard().empty());
    }

    public void testDiamondWorkflow() {
        Mat diamondImg = new Mat();
        int[] ids = {5, 10, 15, 20};
        Objdetect.aruco2_getDiamondImage(diamondImg, Objdetect.aruco2_DICT_ARUCO_MIP_36h12, ids, 20);
        assertFalse(diamondImg.empty());

        Mat canvas = new Mat(diamondImg.rows() + 100, diamondImg.cols() + 100, CvType.CV_8UC1, new Scalar(255));
        diamondImg.copyTo(canvas.submat(50, 50 + diamondImg.rows(), 50, 50 + diamondImg.cols()));

        List<aruco2_Diamond> diamonds = Objdetect.aruco2_detectDiamonds(canvas, Objdetect.aruco2_DICT_ARUCO_MIP_36h12);
        assertEquals(1, diamonds.size());
        assertEquals(Objdetect.aruco2_DICT_ARUCO_MIP_36h12, diamonds.get(0).get_dictionary());

        Mat colorCanvas = new Mat();
        Imgproc.cvtColor(canvas, colorCanvas, Imgproc.COLOR_GRAY2BGR);
        Objdetect.aruco2_drawDiamonds(colorCanvas, diamonds, new Scalar(0, 255, 0), false);
        assertFalse(colorCanvas.empty());

        Mat objPoints = new Mat();
        Mat imgPoints = new Mat();
        Objdetect.aruco2_getSolvePnpPoints(diamonds.get(0), objPoints, imgPoints, 0.1f);
        // aruco2_Diamond returns a 3x3 grid of 9 points
        assertEquals(9, objPoints.total());
        assertEquals(9, imgPoints.total());
    }

    public void testFractalWorkflow() {
        Mat fractalImg = new Mat();
        Objdetect.aruco2_getFractalMarkerImage(fractalImg, Objdetect.aruco2_FRACTAL_2L_6, 0, 40);
        assertFalse(fractalImg.empty());
        assertEquals(fractalImg.rows(), fractalImg.cols());

        Mat canvas = new Mat(fractalImg.rows() + 100, fractalImg.cols() + 100, CvType.CV_8UC1, new Scalar(255));
        fractalImg.copyTo(canvas.submat(50, 50 + fractalImg.rows(), 50, 50 + fractalImg.cols()));

        List<aruco2_FractalMarker> fractals = Objdetect.aruco2_detectFractals(canvas, Objdetect.aruco2_FRACTAL_2L_6);
        assertEquals(1, fractals.size());

        Mat colorCanvas = new Mat();
        Imgproc.cvtColor(canvas, colorCanvas, Imgproc.COLOR_GRAY2BGR);
        Objdetect.aruco2_drawFractals(colorCanvas, fractals, new Scalar(0, 255, 0), true);
        assertFalse(colorCanvas.empty());

        Mat objPoints = new Mat();
        Mat imgPoints = new Mat();
        Objdetect.aruco2_getSolvePnpPoints(fractals.get(0), objPoints, imgPoints, 0.2f);
        assertTrue(objPoints.total() >= 4);
        assertEquals(objPoints.total(), imgPoints.total());
    }

    public void testRArucoWorkflow() {
        Mat rarucoImg = new Mat();
        Objdetect.aruco2_getRArucoMarkerImage(rarucoImg, Objdetect.aruco2_DICT_APRILTAG_16h5, 0, 2, 5, 2, true);
        assertFalse(rarucoImg.empty());

        Mat canvas = new Mat(rarucoImg.rows() + 100, rarucoImg.cols() + 100, CvType.CV_8UC1, new Scalar(255));
        rarucoImg.copyTo(canvas.submat(50, 50 + rarucoImg.rows(), 50, 50 + rarucoImg.cols()));

        List<aruco2_FiducialMarker> markers = Objdetect.aruco2_detectRArucoMarkers(canvas, Objdetect.aruco2_DICT_APRILTAG_16h5);
        assertTrue(markers.size() >= 1);
    }
}

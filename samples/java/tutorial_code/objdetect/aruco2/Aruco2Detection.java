import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.Objdetect;
import org.opencv.objdetect.aruco2_FiducialGridBoard;
import org.opencv.objdetect.aruco2_DetectionParameters;
import org.opencv.objdetect.aruco2_FiducialMarker;
import org.opencv.objdetect.aruco2_Diamond;
import org.opencv.objdetect.aruco2_FractalMarker;

import java.util.List;

class Aruco2DetectionRun {
    public void run() {
        //! [generate_marker]
        Mat markerImg = new Mat();
        Objdetect.aruco2_getFiducialMarkerImage(markerImg, Objdetect.aruco2_DICT_ARUCO_MIP_36h12, 42, 20, true);
        //! [generate_marker]

        System.out.println("Generated marker size: " + markerImg.cols() + "x" + markerImg.rows());

        // Create a scene with the marker on a white background
        Mat scene = new Mat(300, 300, CvType.CV_8UC1, new Scalar(255));
        markerImg.copyTo(scene.submat(50, 50 + markerImg.rows(), 50, 50 + markerImg.cols()));

        //! [detect_single]
        List<aruco2_FiducialMarker> markers = Objdetect.aruco2_detectFiducialMarkers(scene, Objdetect.aruco2_DICT_ARUCO_MIP_36h12);
        //! [detect_single]

        System.out.println("Detected " + markers.size() + " marker(s)");
        for (aruco2_FiducialMarker m : markers) {
            System.out.println("  Marker ID: " + m.get_id() + " (Dict: " + m.get_dictionary() + ")");
        }

        // Draw detected markers for visualization
        Mat colorScene = new Mat();
        Imgproc.cvtColor(scene, colorScene, Imgproc.COLOR_GRAY2BGR);

        //! [draw_markers]
        Objdetect.aruco2_drawFiducialMarkers(colorScene, markers);
        //! [draw_markers]

        // Multi-dictionary detection
        //! [multi_dictionary]
        MatOfInt dictionaries = new MatOfInt(Objdetect.aruco2_DICT_ARUCO_MIP_36h12, Objdetect.aruco2_DICT_APRILTAG_36h11);
        List<aruco2_FiducialMarker> multiMarkers = Objdetect.aruco2_detectFiducialMarkers(scene, dictionaries, new aruco2_DetectionParameters());
        //! [multi_dictionary]

        System.out.println("Multi-dictionary detection found " + multiMarkers.size() + " marker(s)");

        // Detection parameters
        //! [params]
        aruco2_DetectionParameters params = new aruco2_DetectionParameters();
        params.set_boxFilterSize(15);
        params.set_thres(3);
        params.set_errorCorrectionRate(0.0);

        List<aruco2_FiducialMarker> paramsMarkers = Objdetect.aruco2_detectFiducialMarkers(scene, Objdetect.aruco2_DICT_ARUCO_MIP_36h12, params);
        //! [params]

        System.out.println("Custom parameters detection found " + paramsMarkers.size() + " marker(s)");

        // Grid board detection
        //! [grid_board]
        Mat boardImg = new Mat();
        Size gridSize = new Size(3, 2);
        Objdetect.aruco2_getFiducialGridBoardImage(boardImg, gridSize, Objdetect.aruco2_DICT_ARUCO_MIP_36h12, 20);

        Mat boardScene = new Mat(boardImg.rows() + 100, boardImg.cols() + 100, CvType.CV_8UC1, new Scalar(255));
        boardImg.copyTo(boardScene.submat(50, 50 + boardImg.rows(), 50, 50 + boardImg.cols()));

        aruco2_FiducialGridBoard board = Objdetect.aruco2_detectFiducialGridBoard(boardScene, gridSize, Objdetect.aruco2_DICT_ARUCO_MIP_36h12);
        //! [grid_board]

        if (!board.empty()) {
            System.out.println("Board detected with " + board.get_markers().size() + " markers");
        }

        // aruco2_Diamond detection
        //! [diamonds]
        Mat diamondImg = new Mat();
        int[] diamondIds = {0, 1, 2, 3};
        Objdetect.aruco2_getDiamondImage(diamondImg, Objdetect.aruco2_DICT_ARUCO_MIP_36h12, diamondIds, 20);

        List<aruco2_Diamond> diamonds = Objdetect.aruco2_detectDiamonds(diamondImg, Objdetect.aruco2_DICT_ARUCO_MIP_36h12);
        Objdetect.aruco2_drawDiamonds(diamondImg, diamonds, new Scalar(255, 0, 0), true);
        //! [diamonds]

        System.out.println("Detected " + diamonds.size() + " diamond(s)");

        // Fractal detection
        //! [fractals]
        Mat fractalImg = new Mat();
        Objdetect.aruco2_getFractalMarkerImage(fractalImg, Objdetect.aruco2_FRACTAL_2L_6, 0, 20);

        List<aruco2_FractalMarker> fractals = Objdetect.aruco2_detectFractals(fractalImg, Objdetect.aruco2_FRACTAL_2L_6);
        Objdetect.aruco2_drawFractals(fractalImg, fractals, new Scalar(255, 0, 0), true);
        //! [fractals]

        System.out.println("Detected " + fractals.size() + " fractal(s)");
    }
}

public class Aruco2Detection {
    public static void main(String[] args) {
        System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
        new Aruco2DetectionRun().run();
    }
}

"""Camera calibration from photos of a ChArUco board.

:class:`Calibration` finds the board in each photo and fits a
:class:`geopyv_dev.CameraModel` with OpenCV. ``Plane`` is the flat object
surface a camera model maps onto.
"""

import numpy as np

import geopyv_dev._geopyv_dev as _core
from ._geopyv_dev import _calibration

Plane = _calibration.Plane
from . import plots
from ._objects import _Object, _result, _method, _plot

__all__ = ["Calibration", "Plane"]


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Calibration needs OpenCV: pip install \"geopyv_dev[calibration]\"") from exc
    return cv2


class Calibration(_Object):
    """Camera calibration from photos of a ChArUco board.

    Parameters
    ----------
    image_dir : str
        Folder holding the board photos.
    prefix : str
        Use the photos whose names start with this (``""``: all).
    board_columns, board_rows : int
        Squares across and down the board.
    square_length, marker_length : float
        Side of a chessboard square and of an ArUco marker, in ``units``.
    extension : str
        Photo file extension.
    units : str
        Unit of the two lengths and of every calibrated result.
    aruco_dictionary : str
        The board's ArUco dictionary, OpenCV's ``DICT_<name>`` (e.g.
        ``"5X5_1000"``).
    """

    _core_types = (_core.Calibration,)

    def __init__(self, image_dir, prefix="", *, board_columns, board_rows, square_length, marker_length,
                 extension=".png", units="mm", aruco_dictionary="5X5_1000"):
        self._inner = _core.Calibration(image_dir, prefix, board_columns=board_columns, board_rows=board_rows,
                                        square_length=square_length, marker_length=marker_length,
                                        extension=extension, units=units, aruco_dictionary=aruco_dictionary)

    save = _method()

    image_dir = _result()
    prefix = _result()
    extension = _result()
    board_columns = _result()
    board_rows = _result()
    square_length = _result()
    marker_length = _result()
    units = _result()
    aruco_dictionary = _result()
    solved = _result()
    object_plane_image_index = _result()
    binarisation_threshold = _result()
    min_corners = _result()
    camera_model = _result()
    accepted_images = _result()
    image_size = _result()

    # used by solve and the plots
    _image_paths = _result()
    _corners = _result()
    _ids = _result()
    _reprojected_corners = _result()
    _distortion = _method()
    _reprojection_error = _method()
    _set_solution = _method()

    def _board(self):
        cv2 = _cv2()
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, "DICT_" + self.aruco_dictionary))
        return cv2.aruco.CharucoBoard((self.board_columns, self.board_rows), self.square_length,
                                      self.marker_length, dictionary)

    def solve(self, *, object_plane_image_index=None, binarisation_threshold=None, min_corners=50):
        """Find the board in each photo and fit the camera model.

        Parameters
        ----------
        object_plane_image_index : int, optional
            Position among :attr:`accepted_images` of the photo taken with the
            board on the specimen face; that board sets the object plane and
            its coordinates (default: the last).
        binarisation_threshold : float, optional
            Grey level to binarise the photos at before detection (default:
            not binarised).
        min_corners : int
            Fewest board corners a photo needs to be used.
        """
        cv2 = _cv2()
        board = self._board()
        # CharucoDetector.detectBoard replaces the free functions
        # detectMarkers/interpolateCornersCharuco removed in OpenCV 4.7+.
        detector = cv2.aruco.CharucoDetector(board)
        corners, ids, accepted, image_size = [], [], [], None
        for path in self._image_paths:
            gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"cannot read {path}")
            image_size = gray.shape[:2]
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            if binarisation_threshold is not None:
                _, gray = cv2.threshold(gray, binarisation_threshold, 255, cv2.THRESH_BINARY)
            found, found_ids, _, _ = detector.detectBoard(gray)
            if found is not None and found_ids is not None and len(found) > min_corners:
                corners.append(found.reshape(-1, 2).astype(np.float64))
                ids.append(found_ids.flatten().astype(np.int32))
                accepted.append(path)
        if not accepted:
            raise RuntimeError("calibration failed: no photo had more than "
                               f"min_corners={min_corners} corners detected")
        if object_plane_image_index is None:
            object_plane_image_index = len(accepted) - 1
        if not 0 <= object_plane_image_index < len(accepted):
            raise ValueError(f"object_plane_image_index {object_plane_image_index} out of range "
                             f"({len(accepted)} accepted images)")

        # board.matchImagePoints + cv2.calibrateCamera replace the removed
        # calibrateCameraCharuco.
        h, w = image_size
        object_points, image_points = [], []
        for c, i in zip(corners, ids):
            objp, imgp = board.matchImagePoints(c.reshape(-1, 1, 2).astype(np.float32), i.reshape(-1, 1))
            object_points.append(objp)
            image_points.append(imgp)
        k0 = np.array([[1000.0, 0.0, w / 2.0], [0.0, 1000.0, h / 2.0], [0.0, 0.0, 1.0]])
        _, k, dist, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, (w, h), k0, np.zeros((5, 1)))
        dist = np.asarray(dist, dtype=np.float64).flatten()[:5]

        # each photo's board corners reprojected through its own pose
        board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float64)
        reprojected = []
        for n in range(len(accepted)):
            proj, _ = cv2.projectPoints(board_corners[ids[n]], rvecs[n], tvecs[n], k, dist)
            reprojected.append(proj.reshape(-1, 2).astype(np.float64))

        extrinsic = np.eye(4)
        extrinsic[:3, :3], _ = cv2.Rodrigues(rvecs[object_plane_image_index])
        extrinsic[:3, 3] = np.asarray(tvecs[object_plane_image_index]).flatten()
        camera_model = _core.CameraModel(np.asarray(k, dtype=np.float64), dist, Plane(extrinsic), units=self.units)
        self._set_solution(camera_model, object_plane_image_index, binarisation_threshold, min_corners,
                           corners, ids, accepted, tuple(image_size), reprojected)

    inspect = _plot(plots.inspect_calibration)
    coverage = _plot(plots.coverage_calibration)
    contour = _plot(plots.contour_calibration)
    board = _plot(plots.board_calibration)

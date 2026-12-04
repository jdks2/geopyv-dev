"""Demo 7 - Calibration: from pixels to millimetres.

Everything so far is in pixels, and a camera lens bends straight lines a
little (most near the edges of the picture). Calibration measures the camera
from photographs of a printed ChArUco board - a chessboard with a coded
marker in every white square, so each corner can be identified even when
part of the board is hidden. From the known board size it finds:

  * the INTRINSIC parameters: focal length and image centre, in px;
  * the lens DISTORTION: how far the lens moves each point;
  * the EXTRINSIC pose: where the board (and so the specimen face) is.

With these, image positions convert to millimetres on the specimen face.

Take at least 10 photographs of the board, tilted and moved about, through
the viewing window at the test's focus, aperture and zoom, and do not touch
the camera settings afterwards. One photograph with the board flat on the
specimen face sets the object coordinates (object_plane_image_index).

Needs OpenCV: pip install "geopyv_dev[calibration]". images/calibration/
holds example board photographs; replace them with your own.
"""

import sys
from pathlib import Path

import numpy as np

import geopyv_dev as gp

HERE = Path(__file__).resolve().parent
CALIBRATION = HERE / "images" / "calibration"
OUTPUT = HERE / "output"
OUTPUT.mkdir(exist_ok=True)
if not CALIBRATION.is_dir() or not any(CALIBRATION.iterdir()):
    sys.exit("images/calibration/ is empty - add ChArUco board images first.")

# ---------------------------------------------------------------------------
# 1. Describe the printed board
# ---------------------------------------------------------------------------
print("=== 1. The board ===")
cal = gp.Calibration(
    str(CALIBRATION),
    "",  # Use images whose names start with this ("" = all).
    board_columns=29,  # Squares across.
    board_rows=18,  # Squares down.
    square_length=10,  # Side of a chessboard square ...
    marker_length=8,  # ... and of a marker, in `units`.
    units="mm",  # The unit of the two lengths and of every calibrated result.
    extension=".jpg",  # These example photos are JPEG (a warning says so); PNG is the default.
)
cal.board()  # The board these settings describe: compare it with the printed one.

# ---------------------------------------------------------------------------
# 2. Solve
# ---------------------------------------------------------------------------
print("=== 2. Solving (finding the board in every image, then fitting the camera) ===")
cal.solve(
    object_plane_image_index=None,  # Position among the accepted photos of the board-on-specimen one (None: the last).
    binarisation_threshold=110,  # Grey level to binarise at before finding markers (None: off).
    min_corners=50,  # Images with fewer corners found are left out.
)
camera = cal.camera_model  # The result: lens + the specimen-face plane, in mm.
k = camera.intrinsic_matrix
print(f"  photos used:    {len(cal.accepted_images)}")
print(f"  focal length:   {k[0, 0]:.0f}, {k[1, 1]:.0f} px")
print(f"  image centre:   {k[0, 2]:.0f}, {k[1, 2]:.0f} px")
print(f"  lens distortion k1, k2, p1, p2, k3: {np.round(camera.distortion_coefficients, 4)}")

cal.inspect(image_index=0)  # The corners found in one image.
cal.coverage()  # Corners from every image: they should cover the whole frame.
cal.contour("distortion_magnitude")  # How far the lens moves each corner, px.
cal.contour("reprojection_error_magnitude")  # Found corner vs. where the model puts it: should be small.

# ---------------------------------------------------------------------------
# 3. Use it
# ---------------------------------------------------------------------------
print("\n=== 3. Pixels to millimetres ===")
img_pts = np.array([[500.0, 500.0], [1500.0, 1000.0]])
obj_pts = camera.image_to_object(img_pts)  # image -> object (mm); object_to_image goes back.
for a, b in zip(img_pts, obj_pts):
    print(f"  pixel ({a[0]:.0f}, {a[1]:.0f}) -> ({b[0]:.2f}, {b[1]:.2f}) mm")
print(f"  round trip error: {np.abs(camera.object_to_image(obj_pts) - img_pts).max():.1e} px")
print("A Field solved with field.solve(calibration=cal) has its positions and")
print('displacements in mm; mesh.contour("u", calibration=cal) plots a mesh\'s')
print("displacements in mm.")

path = OUTPUT / "calibration.pyv"
cal.save(str(path))
print("\nSaved to output/calibration.pyv - the GUI's Calibration tab can import it.")

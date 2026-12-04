"""Demo 6 - Validation: how accurate is it?

The demo images are synthetic: gp.Speckle moved the sand by a known amount,
stored in images/shear/speckle_shear.pyv. Validation compares, particle by
particle and image by image, the APPLIED (true) displacement and strain with
the MEASURED ones. Doing this on synthetic images like your own - same grain
size, subset size and mesh - tells you what accuracy to expect in a test.

Run 3_sequence.py and 5_field.py first.
"""

import sys
from pathlib import Path

import geopyv_dev as gp

HERE = Path(__file__).resolve().parent
IMAGES = HERE / "images" / "shear"
OUTPUT = HERE / "output"
if not (OUTPUT / "field.pyv").exists():
    sys.exit("output/field.pyv not found - run 3_sequence.py then 5_field.py first.")

speckle = gp.load(str(IMAGES / "speckle_shear.pyv"))
field = gp.load(str(OUTPUT / "field.pyv"))

# ---------------------------------------------------------------------------
# Compare applied and measured
# ---------------------------------------------------------------------------
print("=== Validation ===")
val = gp.Validation(speckle, field, label="demo")
val.solve(basis="total")  # "total": from image 0; "step": from the previous image.

error = val.measured_displacements - val.true_displacements  # (particles, images, 2), px
print(f"{val.n_particles} particles compared over {val.n_images} images")
for k in range(1, val.n_images):
    du, dv = abs(error[:, k, 0]), abs(error[:, k, 1])
    print(f"  image {k}: mean |u error| {du.mean():.4f} px, mean |v error| {dv.mean():.4f} px")
print("Errors of thousandths of a pixel, as here, are typical for clean synthetic")
print("images; camera noise, blur and larger strains make them bigger.")

fig, ax = val.error("u", statistic="std", show=False)  # Spread of the u error, image by image.
val.error("u", statistic="mean", ax=ax, label="demo (mean)")  # Bias of the u error, on the same axes.
val.error("gamma_max")  # Spread of the shear strain error.
val.contour("displacement_magnitude", image_index=val.n_images - 1)  # Where the errors are.
print("\nNext: 7_calibration.py converts pixels into millimetres.")

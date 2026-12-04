"""Demo 4 - Particle: the history of one point of material.

A mesh gives displacements at fixed places in the image. Soil mechanics
usually wants the history of a piece of soil: where it went and how much it
strained. A Particle starts at a point, is carried along by the measured
displacements from image to image, and adds up its strain on the way.

STRAIN is the change of shape: eps_xx, eps_yy stretching along x and y
(negative = shortening), eps_xy shear. Volumetric strain is the change of
area (in 2-D, with a fixed depth).

Run 3_sequence.py first.
"""

import sys
from pathlib import Path

import geopyv_dev as gp

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
if not (OUTPUT / "sequence.pyv").exists():
    sys.exit("output/sequence.pyv not found - run 3_sequence.py first.")

sequence = gp.load(str(OUTPUT / "sequence.pyv"))

# ---------------------------------------------------------------------------
# 1. Build and solve
# ---------------------------------------------------------------------------
print("=== 1. Following one point ===")
particle = gp.Particle(
    sequence,  # A solved Sequence (or a single Mesh).
    [400.0, 650.0],  # Where it starts, px; it need not be a mesh node.
    description="lagrangian",  # Follow the material; "eulerian": stay at this spot.
)
particle.solve()
print(particle)
print("One row per image; row 0 is the first image.")
# Strains are worked out from the measured steps when asked for:
# measure "true" (default), "small", "green_lagrange" or "hencky";
# frame "cartesian" [eps_xx, eps_yy, eps_xy, eps_vol] or "principal"
# [eps_1, eps_2, gamma_max, theta_principal, eps_vol]. Compression is positive.
eps = particle.strain(measure="true", frame="cartesian")
xy = particle.initial_position + particle.displacements  # Lagrangian, so it moves with the material
for i in range(len(eps)):
    print(f"  image {i}: at ({xy[i, 0]:7.2f}, {xy[i, 1]:7.2f}) px, shear strain eps_xy = {eps[i, 2]: .5f}")
print(f"Final volumetric strain: {eps[-1, 3]:.1e} (shear alone hardly changes the area)")
print(f"Final deformation gradient F:\n{particle.deformation_gradients[-1].round(4)}")
print("The images were sheared so that eps_xy reaches 0.01 in size; see the last row.")

particle.inspect()  # Where it starts, on the reference image.
particle.history(["u", "v"])  # Displacement against time.
particle.history(["eps_xx_rate", "eps_yy_rate", "eps_xy_rate"])  # Strain rates, /s, image to image.
particle.trace("eps_xy")  # Its path, each step coloured by the shear strain over that step.
particle.trace("time")  # ... or by when it got there.

# ---------------------------------------------------------------------------
# 2. Save and reload
# ---------------------------------------------------------------------------
path = OUTPUT / "particle.pyv"
particle.save(str(path))
particle = gp.load(str(path))
print(f"\nLoaded from output/particle.pyv: {particle}")
print("\nNext: 5_field.py does the same for points spread over the whole area.")

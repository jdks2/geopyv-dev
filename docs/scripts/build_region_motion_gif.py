"""Build region_motion.gif for docs/tutorials/01_images_and_masks.rst.

Shows how a region moves under each ``tracking`` value. Inside a Sequence the
tracking is done by the solve; here the same motions are applied to a real
``CircleRegion``'s vertices: "flexible" moves every vertex with its own
displacement (a drift plus a squash and relax), "rigid" turns and moves the
whole outline as one body, "static" never moves, and "defined" reads back a
real ``PathRegion(tracking="defined")`` given a polygon for every image.

Every panel is a periodic function of the image index, so the gif loops with
no seam.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from common import REPO_ROOT, GIF_DIR, fig_to_rgba, save_gif

sys.path.insert(0, REPO_ROOT)
import geopyv_dev as gp

N_FRAMES = 24
RADIUS = 1.0
LIM = 2.0


def _base_positions(tracking):
    region = gp.CircleRegion([0.0, 0.0], radius=RADIUS, vertex_spacing=0.15, tracking=tracking)
    return np.asarray(region.positions), np.asarray(region.centre)


def _flexible_history():
    """Every vertex moved by the displacement at it: a small drift plus a
    squash-then-relax (x shrinks, y grows and back)."""
    vertices, centre = _base_positions("flexible")
    history = []
    for i in range(N_FRAMES):
        e = 0.5 * (1 - np.cos(2 * np.pi * i / N_FRAMES))       # 0 -> 1 -> 0
        sx, sy = 1 - 0.22 * e, 1 + 0.22 * e
        drift = np.array([0.5, 0.25]) * np.sin(2 * np.pi * i / N_FRAMES)
        local = vertices - centre
        history.append(centre + drift + np.column_stack((local[:, 0] * sx, local[:, 1] * sy)))
    return history


def _rigid_history():
    """The whole outline turned and moved as one body: a steady spin about its
    centre, which itself moves round a small circle."""
    vertices, centre = _base_positions("rigid")
    history = []
    for i in range(N_FRAMES):
        theta = 2 * np.pi * i / N_FRAMES
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        moved_centre = centre + 0.4 * np.array([np.cos(theta) - 1, np.sin(theta)])
        history.append(moved_centre + (vertices - centre) @ rotation.T)
    return history


def _static_history():
    vertices, _ = _base_positions("static")
    return [vertices for _ in range(N_FRAMES)]


def _defined_history():
    """A polygon given for every image (a three-lobed wobble, not reducible to
    the flexible squash or the rigid spin), read back from the region."""
    vertices, centre = _base_positions("static")
    theta = np.arctan2(vertices[:, 1] - centre[1], vertices[:, 0] - centre[0])
    r = np.hypot(vertices[:, 0] - centre[0], vertices[:, 1] - centre[1])
    polygons = []
    for i in range(N_FRAMES):
        rr = r + 0.15 * np.sin(2 * np.pi * i / N_FRAMES + 3 * theta)
        polygons.append(np.column_stack((centre[0] + rr * np.cos(theta), centre[1] + rr * np.sin(theta))))
    region = gp.PathRegion(np.stack(polygons), tracking="defined")
    return list(np.asarray(region.positions))


def build_region_motion_gif():
    panels = {
        'tracking="flexible"': _flexible_history(),
        'tracking="rigid"': _rigid_history(),
        'tracking="static"': _static_history(),
        'tracking="defined"': _defined_history(),
    }
    frames = []
    for i in range(N_FRAMES):
        fig, axes = plt.subplots(2, 2, figsize=(5.2, 5.2), dpi=130)
        for ax, (label, history) in zip(axes.flat, panels.items()):
            vertices = history[i]
            centre = vertices.mean(axis=0)
            xs = np.append(vertices[:, 0], vertices[0, 0])
            ys = np.append(vertices[:, 1], vertices[0, 1])
            ax.fill(xs, ys, facecolor="#1f77b4", alpha=0.35, edgecolor="#1f77b4", linewidth=1.8)
            # Spoke from centre to vertex 0 — otherwise a near-circular shape
            # makes rotation (rigid) invisible against a squash (flexible).
            ax.plot([centre[0], vertices[0, 0]], [centre[1], vertices[0, 1]],
                    color="#d62728", linewidth=1.8)
            ax.plot(*centre, "+", color="black", markersize=7, markeredgewidth=1.5)
            ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM)
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(label, fontsize=10, pad=3)
        plt.tight_layout(pad=0.4)
        frames.append(fig_to_rgba(fig))
        plt.close(fig)
    out = os.path.join(GIF_DIR, "region_motion.gif")
    save_gif(frames, out, duration_ms=90, colors=32)
    return out


if __name__ == "__main__":
    build_region_motion_gif()

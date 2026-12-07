"""Build the Mesh::solve layered reliability-guided propagation flow diagram for
docs/tutorials/03_mesh.rst.

Static box/arrow diagram (no gif) — reflects the actual control flow in
src/mesh.rs::Mesh::solve, not the simplified textbook description.
"""
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from common import (
    IMG_DIR, save_png, flow_box as box, flow_diamond as diamond, flow_arrow as arrow,
    FLOW_LOOP_COLOR as LOOP_COLOR, FLOW_ERR_COLOR as ERR_COLOR, FLOW_ERR_EDGE as ERR_EDGE,
    FLOW_TEXT_SIZE as TEXT_SIZE,
)


def build():
    fig, ax = plt.subplots(figsize=(7.5, 11.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(2.5, 24)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    cx = 5.0

    b_seed = box(ax, (cx, 23), 6.6, 1.3,
                 "Seed subset solve\nnearest subset to seed_position, from seed_displacement,\nagainst seed_min_c_zncc; queued by its C_ZNCC")
    b_round = box(ax, (cx, 20.8), 6.6, 1.5,
                  "Take the best queued subset, and every other queued one\nwithin 2 % of its C_ZNCC (up to 4 × threads)",
                  color=LOOP_COLOR)
    b_solve_nb = box(ax, (cx, 18.3), 6.6, 2.1,
                     "Solve their unsolved neighbours in parallel,\nin groups that share no element edge\n"
                     "start: ≥ 3 solved neighbours → least-squares fit\nof their displacements; 1–2 → projected from the best",
                     color=LOOP_COLOR)
    b_push = box(ax, (cx, 16.1), 4.4, 0.9, "Queue the newly solved\nsubsets by C_ZNCC", color=LOOP_COLOR)

    b_corr = box(ax, (cx, 14.0), 6.6, 1.9,
                 "Corrections pass (once the queue is empty)\nLane 1: re-solve IQR-low-C_ZNCC outliers,\n  keep only if strictly improved\nLane 2: re-solve flow/size IQR outliers,\n  always overwrite")

    d_quality = diamond(ax, (cx, 11.4), 5.4, 2.0,
                        "Every subset converged\nand above min_c_zncc?\n(or accept_low_correlation\nin a Sequence)")
    b_err1 = box(ax, (8.85, 11.4), 2.1, 1.1, "Err:\nmesh unsolvable", color=ERR_COLOR, edge=ERR_EDGE)

    b_adapt = box(ax, (cx, 9.2), 6.6, 1.0,
                  "subset_adaptivity=True: adaptive masking\n(screen, tests, cut / move / order 2); skipped otherwise", color="#f4f4f4")

    d_compat = diamond(ax, (cx, 7.1), 5.0, 1.9, "Every element's\nJacobian\ndeterminant > 0?")
    b_err2 = box(ax, (8.85, 7.1), 2.1, 1.1, "Err:\nelement fold-over", color=ERR_COLOR, edge=ERR_EDGE)

    b_done = box(ax, (cx, 4.8), 6.6, 1.3,
                 "Mesh solved\npositions, displacements, displacement_gradients,\nc_zncc, elements, element_areas", color="#e7f3ff")

    # main spine
    arrow(ax, (cx, 22.35), (cx, 21.55))
    arrow(ax, (cx, 20.05), (cx, 19.35))
    arrow(ax, (cx, 17.25), (cx, 16.55))
    # loop back from queue -> round, routed clear of every box's left edge
    x_loop = cx - 4.3
    round_left = b_round[0] - b_round[2] / 2
    push_left = b_push[0] - b_push[2] / 2
    arrow(ax, (x_loop, 16.1), (x_loop, 20.8), rad=0.0, color="#4a7a4a")
    ax.plot([x_loop, push_left], [16.1, 16.1], color="#4a7a4a", linewidth=1.1)
    ax.plot([x_loop, round_left], [20.8, 20.8], color="#4a7a4a", linewidth=1.1)
    ax.text(x_loop - 0.3, 18.45, "queue not empty",
            ha="center", va="center", fontsize=TEXT_SIZE - 1, color="#4a7a4a", rotation=90)

    arrow(ax, (cx, 15.65), (cx, 14.95))
    arrow(ax, (cx, 13.05), (cx, 12.35))
    arrow(ax, (7.7, 11.4), (b_err1[0] - b_err1[2] / 2, 11.4))
    ax.text(7.75, 11.4 + 0.25, "no", ha="center", va="bottom", fontsize=TEXT_SIZE - 1, color="#333333")
    arrow(ax, (cx, 10.45), (cx, 9.7), text="yes", text_dx=0.3)
    arrow(ax, (cx, 8.7), (cx, 8.05))
    arrow(ax, (7.5, 7.1), (b_err2[0] - b_err2[2] / 2, 7.1))
    ax.text(7.65, 7.1 + 0.25, "no", ha="center", va="bottom", fontsize=TEXT_SIZE - 1, color="#333333")
    arrow(ax, (cx, 6.15), (cx, 5.45), text="yes", text_dx=0.3)

    ax.set_title("Mesh.solve — layered reliability-guided propagation", fontsize=11, pad=14)
    return fig


if __name__ == "__main__":
    fig = build()
    save_png(fig, os.path.join(IMG_DIR, "mesh_solve_flow.png"))

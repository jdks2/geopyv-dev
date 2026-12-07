"""Build the Sequence.solve per-pair flow diagram for docs/tutorials/04_sequence.rst.

Static box/arrow diagram — reflects src/sequence.rs::Sequence::solve, including the
reference fallback after a failed pair (whatever ``reference_updating`` is) and the
stop on a failure against the previous image.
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
    fig, ax = plt.subplots(figsize=(9.5, 12.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 25)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    cx = 5.2

    box(ax, (cx, 24), 7.2, 1.1, "Start: reference = image 0, target = image 1")
    b_mesh = box(ax, (cx, 21.65), 7.6, 2.9,
                 "Mesh.solve(reference, target)\n"
                 "warm_start=\"temporal\": every subset starts from its own history,\n"
                 "all solved at once; any that fail are solved from those that didn't\n"
                 "(\"spatial\", the first pair, or after a reference update:\n"
                 "the layered reliability-guided solve of 03_mesh.rst)\n"
                 "same mesh while the reference is unchanged; at a reference update\n"
                 "a fresh mesh over the tracked region (or the subsets carried forward)",
                 color=LOOP_COLOR)
    d_ok = diamond(ax, (cx, 18.6), 5.4, 1.7, "Pair solved?\n(\"residual\": and its residual\nwithin 1.5× the still pair's)")

    d_seq = diamond(ax, (2.6, 15.9), 4.6, 1.7, "reference_updating\n== \"every\"?")
    b_adv = box(ax, (2.3, 13.3), 3.0, 1.1,
                "Move the reference on:\nreference = this target")
    b_hold = box(ax, (5.6, 13.3), 3.0, 1.1, "Keep the reference")
    b_next = box(ax, (2.6, 11.1), 3.6, 1.0, "target += 1")

    d_more = diamond(ax, (2.6, 8.9), 4.6, 1.7, "target <\nn_images?")

    b_done = box(ax, (3.3, 6.3), 5.2, 1.6,
                 "Sequence solved\nmesh_at(i), reference_image_indices,\n"
                 "low_correlation_pairs, boundary_positions",
                 color="#e7f3ff")

    d_consec = diamond(ax, (9.8, 15.9), 5.2, 2.1,
                        "Reference already\nthe previous image?")
    b_curtail = box(ax, (9.8, 12.7), 5.0, 1.7,
                     "Stop the sequence\nunsolvable = True\n(the pairs so far are kept)",
                     color=ERR_COLOR, edge=ERR_EDGE)
    b_fallback = box(ax, (9.8, 9.3), 5.4, 2.3,
                      "Move the reference to the previous image\n"
                      "(whatever reference_updating is)\n"
                      "reference = target − 1\n"
                      "accept_low_correlation=True → that retry\n"
                      "  accepts subsets below min_c_zncc",
                      color=LOOP_COLOR)

    # main spine: init -> mesh -> ok?
    arrow(ax, (cx, 23.45), (cx, 23.12))
    arrow(ax, (cx, 20.2), (cx, 19.45))

    # yes -> sequential branch
    arrow(ax, (d_ok[0] - d_ok[2] / 2, 18.6), (d_seq[0], 16.75), text="yes", text_dx=0.15)
    arrow(ax, (d_seq[0] - d_seq[2] / 2 + 0.6, 15.6), (b_adv[0], 13.85), text="yes", text_dx=0.2)
    arrow(ax, (d_seq[0] + d_seq[2] / 2, 15.9), (b_hold[0], 13.85), text="no", text_dx=0.2)
    arrow(ax, (b_adv[0], 12.75), (b_next[0] - 0.5, 11.6))
    arrow(ax, (b_hold[0], 12.75), (b_next[0] + 0.9, 11.6))
    arrow(ax, (2.6, 10.6), (2.6, 9.75))

    # loop back to Mesh::solve if more pairs, else done
    arrow(ax, (d_more[0] - d_more[2] / 2, 8.9), (0.4, 8.9), rad=0.0)
    ax.plot([0.4, 0.4], [8.9, 21.7], color="#333333", linewidth=1.1)
    arrow(ax, (0.4, 21.7), (b_mesh[0] - b_mesh[2] / 2, 21.7))
    ax.text(0.15, 15.0, "yes — next pair", ha="center", va="center",
            fontsize=TEXT_SIZE - 1, rotation=90, color="#333333")

    arrow(ax, (2.6, 8.05), (2.6, 7.1), text="no", text_dx=0.2)

    # no -> consecutive-failure check
    arrow(ax, (d_ok[0] + d_ok[2] / 2, 18.6), (d_consec[0] - 1.0, 16.95), text="no", text_dx=0.15)
    arrow(ax, (d_consec[0] - 1.2, 15.05), (b_curtail[0] - 1.2, 13.55), text="yes", text_dx=-0.35)
    arrow(ax, (d_consec[0] + 1.9, 15.05), (b_fallback[0] + 1.9, 10.45), rad=0.28)
    ax.text(11.9, 14.3, "no", ha="center", va="center", fontsize=TEXT_SIZE - 1, color="#333333")

    # fallback retries the same pair
    ax.plot([12.7, 12.7], [9.3, 21.7], color="#333333", linewidth=1.1)
    arrow(ax, (b_fallback[0] + b_fallback[2] / 2, 9.3), (12.7, 9.3), rad=0.0)
    arrow(ax, (12.7, 21.7), (b_mesh[0] + b_mesh[2] / 2, 21.7))
    ax.text(12.95, 15.0, "retry the same target", ha="center", va="center",
            fontsize=TEXT_SIZE - 1, rotation=90, color="#333333")

    ax.set_title("Sequence.solve — per-pair loop", fontsize=11, pad=14)
    return fig


if __name__ == "__main__":
    fig = build()
    save_png(fig, os.path.join(IMG_DIR, "sequence_solve_flow.png"))

import functools
import inspect
import re
import warnings


import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.tri as tri
from matplotlib.collections import LineCollection

from . import _geopyv_dev as _core

plt.rcParams["mathtext.fontset"] = "stix"
matplotlib.rcParams["font.family"] = "STIXGeneral"

def _imshow_or_blank(ax, img_path, **kwargs):
    """Helper: show image from path, or blank background if path is None."""
    kwargs.setdefault("cmap", "gist_gray")
    if img_path is not None:
        import cv2
        img_gs = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        ax.imshow(img_gs, **kwargs)
    else:
        blank = np.zeros((50, 50), dtype=np.uint8)
        ax.imshow(blank, **kwargs)


def _show_save_close(fig, show, block, save, owned=True):
    if save:
        plt.savefig(save, dpi=600)
    if show:
        plt.show(block=block)
    elif owned:
        plt.close(fig)


def _require_solved(obj):
    """Raise RuntimeError if `obj` has not been solved yet.

    Defense-in-depth: most solve-dependent attribute access already raises
    via the underlying Rust getters, but this catches paths (e.g. a
    `quantity` that only reads always-available fields) that wouldn't
    otherwise error on unsolved data.
    """
    if not getattr(obj, 'solved', False):
        raise RuntimeError(
            f"{type(obj).__name__} has not been solved; call solve() first"
        )


def inspect_subset(subset, ax=None, show=True, block=True, save=None,
                    residual=False, colorbar=True, seams=False, **kwargs):
    """Visualise a solved ``Subset``.

    ``residual=True`` shows the converged per-pixel zero-normalised image
    residual (recomputed on demand via ``Subset.residual_map()`` -- never
    persisted, see ``omitted_mode_diagnostic`` in `src/subset.rs`) instead of
    the reference-image crop, on a diverging colormap centred at zero. This
    is the map the warp-adequacy score ``eta_u``/``eta_v`` is a projection
    of: a spatially coherent patch of large residual within an otherwise
    quiet subset is the signature the "partial masking" follow-up work
    (`mds/...` -- see the plan) would cluster on.

    A subset solved with ``subset_adaptivity=True`` shows its
    cut line(s) in red and the masked side in grey; ``seams=True`` adds each
    pass's scores against their alarm levels and the decision.
    """
    coord = subset.position
    f_coords = np.asarray(subset._f_coords)
    f = np.asarray(subset._f)
    sssig = subset._sssig
    sigma_intensity = subset.pixel_intensity_std

    f_img_path = getattr(subset, 'reference_image_path', None)
    local_mask = getattr(subset, 'local_mask', None)
    template_size = local_mask.size if local_mask is not None else None
    template_shape = local_mask.shape if local_mask is not None else None
    if template_size is None:
        template_size = int(np.ceil(np.sqrt(len(f) / np.pi)))

    if residual:
        values = np.asarray(subset._residual_map())
        xi = f_coords[:, 0]
        yi = f_coords[:, 1]
        x_min = int(np.floor(xi.min()))
        y_min = int(np.floor(yi.min()))
        x_max = int(np.ceil(xi.max()))
        y_max = int(np.ceil(yi.max()))
        h = y_max - y_min + 1
        w = x_max - x_min + 1
        display = np.full((h, w), np.nan)
        for k in range(len(values)):
            ix = int(round(float(xi[k]))) - x_min
            iy = int(round(float(yi[k]))) - y_min
            if 0 <= iy < h and 0 <= ix < w:
                display[iy, ix] = float(values[k])
        vmax = np.nanmax(np.abs(display)) if np.isfinite(display).any() else 1.0
        imshow_kwargs = {"cmap": "coolwarm", "vmin": -vmax, "vmax": vmax}
        imshow_kwargs.update(kwargs)

        owned = ax is None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()
        im = ax.imshow(display, **imshow_kwargs)
        if colorbar:
            fig.colorbar(im, ax=ax, label="Residual (zn)")
        eta_u = getattr(subset, '_eta_u', None)
        eta_v = getattr(subset, '_eta_v', None)
        if eta_u is not None and eta_v is not None:
            label = f"η_u = {eta_u:.4f}; η_v = {eta_v:.4f}"
        else:
            label = "η not available (unsolved, or unsupported subset_order)"
        ax.text(0.5, -0.05, label, transform=ax.transAxes, ha="center")
        ax.set_axis_off()
        plt.tight_layout()
        _show_save_close(fig, show, block, save, owned=owned)
        return fig, ax

    # Build display image (square crop centred on subset)
    if f_img_path is not None:
        import cv2
        img = cv2.imread(f_img_path, cv2.IMREAD_COLOR)
        img_gs = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
        x, y = coord
        r = template_size
        x0, x1 = max(0, int(round(x)) - r), min(img_gs.shape[1], int(round(x)) + r + 1)
        y0, y1 = max(0, int(round(y)) - r), min(img_gs.shape[0], int(round(y)) + r + 1)
        display = img_gs[y0:y1, x0:x1].astype(float)
    else:
        xi = f_coords[:, 0]
        yi = f_coords[:, 1]
        x_min = int(np.floor(xi.min()))
        y_min = int(np.floor(yi.min()))
        x_max = int(np.ceil(xi.max()))
        y_max = int(np.ceil(yi.max()))
        h = y_max - y_min + 1
        w = x_max - x_min + 1
        display = np.full((h, w), float(np.mean(f)))
        for k in range(len(f)):
            ix = int(round(float(xi[k]))) - x_min
            iy = int(round(float(yi[k]))) - y_min
            if 0 <= iy < h and 0 <= ix < w:
                display[iy, ix] = float(f[k])

    # For circular templates, mask pixels outside the circle with NaN
    if template_shape == "circle":
        h, w = display.shape
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        row_idx, col_idx = np.ogrid[:h, :w]
        outside = (row_idx - cy) ** 2 + (col_idx - cx) ** 2 > template_size ** 2
        display = display.copy()
        display[outside] = np.nan

    imshow_kwargs = {"cmap": "gist_gray"}
    imshow_kwargs.update(kwargs)

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    rec = getattr(subset, "_seams", None)
    if seams and rec is None:
        _seams_of(subset)
    r = template_size
    cx, cy = float(coord[0]), float(coord[1])
    ax.imshow(display, extent=[cx - r - 0.5, cx + r + 0.5, cy + r + 0.5, cy - r - 0.5], **imshow_kwargs)
    _draw_seam_overlay(ax, rec, coord, template_size)
    caption = f"Size: {template_size} px; \u03c3_s = {sigma_intensity:.2f}; SSSIG = {sssig:.2E}"
    if seams:
        caption += "\n" + f"action: {rec['action']}" + "\n" + _seam_score_text(rec)
    ax.text(0.5, -0.05, caption, transform=ax.transAxes, ha="center", va="top")
    ax.set_axis_off()
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


# ---------------------------------------------------------------------------
# Adaptive masking (seams) helpers
# ---------------------------------------------------------------------------

# Action -> (label, colour); "unsent" is a node the screen did not send on.
_SEAM_ACTIONS = {
    "unsent": ("not sent on", "#c8c8c8"),
    "nothing": ("tested, left", "#4a6fa5"),
    "order2": ("order 2", "#2a9d8f"),
    "cut": ("cut", "#e76f51"),
    "cutorder2": ("cut + order 2", "#9b5de5"),
    "cut2": ("two cuts", "#d62828"),
}


def _seams_of(obj):
    seams = getattr(obj, "_seams", None)
    if seams is None:
        raise ValueError(f"{type(obj).__name__} was not solved with subset_adaptivity=True")
    return seams


def _seam_segment(centre, theta, c, half):
    """End points of the line x cos(theta) + y sin(theta) = c (offsets from
    ``centre``), ``half`` px either side of its closest point to the centre."""
    n = np.array([np.cos(theta), np.sin(theta)])
    t = np.array([-n[1], n[0]])
    mid = np.asarray(centre, float) + c * n
    return mid - half * t, mid + half * t


def _draw_seam_overlay(ax, rec, centre, size):
    """Cut lines (red) and the masked side (grey) of one subset's seam record
    on a crop centred on ``centre`` (absolute coordinates)."""
    if rec is None or not rec["lines"]:
        return
    r = int(size)
    xs = np.arange(-r, r + 1)
    X, Y = np.meshgrid(xs, xs)
    masked = np.zeros(X.shape, bool)
    for line in rec["lines"]:
        s_ = np.cos(line["theta"]) * X + np.sin(line["theta"]) * Y
        c = line["c"]
        keep = s_ < c - rec["gap"] if c > 0 else s_ > c + rec["gap"]
        masked |= ~keep
    masked &= X ** 2 + Y ** 2 <= r ** 2
    overlay = np.zeros(X.shape + (4,))
    overlay[masked] = (0.6, 0.6, 0.6, 0.75)
    cx, cy = float(centre[0]), float(centre[1])
    ax.imshow(overlay, extent=[cx - r - 0.5, cx + r + 0.5, cy + r + 0.5, cy - r - 0.5], zorder=5)
    for line in rec["lines"]:
        a, b = _seam_segment(centre, line["theta"], line["c"], r)
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#d62828", lw=1.5, zorder=7)


_STAGE_NAMES = {"pass1": "pass 1", "pass1jolted": "pass 1 after jolt", "pass2": "pass 2 (cut, moved)"}


def _seam_score_text(rec):
    """One line per pass: the three scores against their alarm levels."""
    rows = []
    for ps in rec["passes"]:
        lv = rec["levels"]["pass2" if ps["stage"] == "pass2" else "pass1"]
        th = ps["hinge"]["T"] if ps["hinge"] else 0.0
        tj = ps["jump"]["T"] if ps["jump"] else 0.0
        rows.append(f"{_STAGE_NAMES.get(ps['stage'], ps['stage'])}: bend {ps['T_bend']:.0f}/{lv['bend']:.0f}, "
                    f"hinge {th:.0f}/{lv['hinge']:.0f}, jump {tj:.0f}/{lv['jump']:.0f} "
                    f"-> {ps['decision'].replace('_', ' ')}")
    return "\n".join(rows)


def _picked_pass1(rec, lv):
    """(T_edge, T_bend) of the pass-1 decision."""
    ps = [p for p in rec["passes"] if p["stage"] != "pass2"][-1]
    th = ps["hinge"]["T"] if ps["hinge"] else 0.0
    tj = ps["jump"]["T"] if ps["jump"] else 0.0
    te = tj if tj / lv["jump"] > th / lv["hinge"] else th
    return te, ps["T_bend"]


def _load_img_gs(img_path):
    """Grayscale reference image as float ndarray, or None if no path."""
    if img_path is None:
        return None
    import cv2
    return cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(float)


def _render_template_crop(ax, img_gs, coord, size, shape):
    """Draw a subset template as a square crop of ``img_gs`` centred on
    ``coord`` (absolute ``[x, y]``); ``circle`` / ``semicircle`` templates
    are masked to their own shape.

    Mirrors :func:`inspect_subset`'s crop rendering; kept separate because
    that function also has an image-less (f/f_coords) path meshes never hit.
    """
    x, y = float(coord[0]), float(coord[1])
    r = int(size)
    if img_gs is None:
        blank = np.zeros((2 * r + 1, 2 * r + 1))
        x0, y0 = int(round(x)) - r, int(round(y)) - r
        x1, y1 = x0 + blank.shape[1], y0 + blank.shape[0]
        display = blank
    else:
        h, w = img_gs.shape
        x0, x1 = max(0, int(round(x)) - r), min(w, int(round(x)) + r + 1)
        y0, y1 = max(0, int(round(y)) - r), min(h, int(round(y)) + r + 1)
        display = img_gs[y0:y1, x0:x1].astype(float).copy()

    hh, ww = display.shape
    cy, cx = y - y0, x - x0
    if shape in ("circle", "semicircle"):
        row_idx, col_idx = np.ogrid[:hh, :ww]
        outside = (row_idx - cy) ** 2 + (col_idx - cx) ** 2 > r ** 2
        if shape == "semicircle":
            outside = outside | (row_idx < cy)  # keep y-offset >= 0 (bottom half)
        display[outside] = np.nan

    ax.imshow(display, cmap="gist_gray", extent=[x0, x1, y1, y0])
    ax.scatter([x], [y], color="red", s=40, marker="x", zorder=6)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_axis_off()


def inspect_mesh(mesh, subset_index=None, show_areas=False, ax=None,
                 show=True, block=True, save=None, seams=None, sent=False, **kwargs):
    """Render the mesh over its reference image.

    Parameters
    ----------
    subset_index : int, optional
        Show one subset: a crop of the image under its local mask (like
        ``subset.inspect()``), with its cut line(s) and masked side after an
        adaptive solve.
    show_areas : bool, optional
        Shade a 10 px circle round every subset.
    seams : {"actions", "scores"}, optional
        After ``subset_adaptivity=True``. ``"actions"``: subsets coloured by
        what was done (left, order 2, cut, cut + order 2, two cuts), cut lines
        in red, moved subsets linked to where they started; ``sent=True`` also
        rings the subsets the screen sent on. ``"scores"``: edge score against
        bending score for every subset sent on, with the alarm and margin
        lines.
    """
    if seams is not None:
        if seams == "actions":
            return _inspect_mesh_actions(mesh, sent, ax, show, block, save, **kwargs)
        if seams == "scores":
            return _inspect_mesh_scores(mesh, ax, show, block, save, **kwargs)
        raise ValueError(f"seams must be 'actions' or 'scores', got {seams!r}")
    nodes = np.asarray(mesh.positions)
    elements = np.asarray(mesh.elements)
    f_img_path = getattr(mesh, 'reference_image_path', None)
    tmpl_shape = getattr(mesh, 'local_mask', None)
    tmpl_sizes = getattr(mesh, 'local_mask_sizes', None)
    if tmpl_sizes is not None:
        tmpl_sizes = np.asarray(tmpl_sizes)

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    has_idx = subset_index is not None and 0 <= subset_index < len(nodes)

    # --- Per-subset template crop -----------------------------------------
    if has_idx and tmpl_shape is not None and tmpl_sizes is not None:
        coord = nodes[subset_index]
        size = int(tmpl_sizes[subset_index])
        img_gs = _load_img_gs(f_img_path)
        caption = f"Subset {subset_index}: {tmpl_shape} r={size}"
        _render_template_crop(ax, img_gs, coord, size, str(tmpl_shape))
        rec = (getattr(mesh, "_seams", None) or {}).get("records", [None] * len(nodes))[subset_index]
        _draw_seam_overlay(ax, rec, coord, size)
        if rec is not None:
            caption += f"; action: {rec['action']}"
        ax.text(0.5, -0.06, caption, transform=ax.transAxes, ha="center")
        plt.tight_layout()
        _show_save_close(fig, show, block, save, owned=owned)
        return fig, ax

    # --- Full-mesh view --------------------------------------------------
    imshow_kwargs = {"cmap": "gist_gray"}
    imshow_kwargs.update(kwargs)
    _imshow_or_blank(ax, f_img_path, **imshow_kwargs)

    # Element edges -- one LineCollection, not tens of thousands of
    # ax.plot() calls (an 8000-node mesh has ~16k elements).
    tri = nodes[elements[:, :3]]                   # (M, 3, 2)
    segs = np.concatenate(
        [tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=0)
    ax.add_collection(LineCollection(
        segs, colors="b", linewidths=0.5 if len(elements) <= 2000 else 0.2))

    if len(elements) <= 400:
        # Element index annotations (skipped on a dense mesh, where 10^4
        # labels are unreadable and slow anyway).
        for i, elem in enumerate(elements):
            cx = nodes[elem[:3], 0].mean()
            cy = nodes[elem[:3], 1].mean()
            ax.text(cx, cy, str(i), ha='center', va='center', color='red', fontsize=8)

    if show_areas:
        from matplotlib.patches import Circle as MplCircle
        radius = 10
        for nd in nodes:
            ax.add_patch(MplCircle((nd[0], nd[1]), radius, alpha=0.2, color='blue'))

    if has_idx:
        node = nodes[subset_index]
        ax.scatter([node[0]], [node[1]], color='red', s=60, zorder=10)

    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


def _seam_action_per_node(sm):
    act = np.array(["unsent"] * len(sm["sent"]), dtype=object)
    for i, a in enumerate(sm["action"]):
        if a is not None:
            act[i] = a
    return act


def _inspect_mesh_actions(mesh, sent, ax, show, block, save, **kwargs):
    _require_solved(mesh)
    sm = _seams_of(mesh)
    nodes = np.asarray(mesh.positions)
    plain = np.asarray(sm["plain_nodes"])
    elements = np.asarray(mesh.elements)
    act = _seam_action_per_node(sm)
    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    _imshow_or_blank(ax, getattr(mesh, "reference_image_path", None), alpha=0.6)
    t = nodes[elements[:, :3]]
    ax.add_collection(LineCollection(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]),
                                     colors="k", linewidths=0.1, alpha=0.3))
    for key, (label, colour) in _SEAM_ACTIONS.items():
        m = act == key
        if m.any():
            ax.scatter(nodes[m, 0], nodes[m, 1], s=2 if key == "unsent" else 6, color=colour,
                       label=f"{label} ({int(m.sum())})", zorder=4 if key == "unsent" else 6, lw=0)
    if sent:
        m = np.asarray(sm["sent"])
        ax.scatter(nodes[m, 0], nodes[m, 1], s=24, facecolors="none", edgecolors="k", lw=0.4,
                   label=f"sent on ({int(m.sum())})", zorder=5)
    size = int(np.asarray(mesh.local_mask_sizes)[0]) if getattr(mesh, "local_mask_sizes", None) is not None else 10
    segs = []
    for i, rec in enumerate(sm["records"]):
        if rec is not None:
            for line in rec["lines"]:
                segs.append(_seam_segment(nodes[i], line["theta"], line["c"], 0.5 * size))
    if segs:
        ax.add_collection(LineCollection(segs, colors="#d62828", linewidths=0.8, zorder=7))
    moved = np.hypot(*(nodes - plain).T) > 0
    if moved.any():
        ax.add_collection(LineCollection(np.stack([plain[moved], nodes[moved]], axis=1),
                                         colors="k", linewidths=0.8, zorder=8))
        ax.scatter(plain[moved, 0], plain[moved, 1], s=10, facecolors="none", edgecolors="k",
                   lw=0.6, zorder=8, label=f"moved from ({int(moved.sum())})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, markerscale=2, frameon=False)
    ax.set_title(f"Noise: {sm['noise_source']}", fontsize=9)
    ax.set_axis_off()
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


def _inspect_mesh_scores(mesh, ax, show, block, save, **kwargs):
    _require_solved(mesh)
    sm = _seams_of(mesh)
    recs = [(i, r) for i, r in enumerate(sm["records"]) if r is not None and r["passes"]]
    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    if not recs:
        ax.text(0.5, 0.5, "no node was sent on", ha="center", transform=ax.transAxes)
    else:
        lv = recs[0][1]["levels"]["pass1"]
        te, tb, acts = [], [], []
        for _, r in recs:
            e, b = _picked_pass1(r, lv)
            te.append(max(e, 1e-1))
            tb.append(max(b, 1e-1))
            acts.append(r["action"])
        te, tb, acts = np.array(te), np.array(tb), np.array(acts)
        for key, (label, colour) in _SEAM_ACTIONS.items():
            m = acts == key
            if m.any():
                ax.scatter(tb[m], te[m], s=6, color=colour, label=f"{label} ({int(m.sum())})", lw=0)
        lo = 0.5 * min(te.min(), tb.min(), lv["bend"])
        hi = 2.0 * max(te.max(), tb.max(), lv["edge"] + lv["margin"])
        x = np.geomspace(lo, hi, 200)
        ax.axhline(lv["edge"], color="k", ls="--", lw=0.8, label="edge alarm")
        ax.axvline(lv["bend"], color="k", ls=":", lw=0.8, label="bending alarm")
        ax.plot(x, x + lv["margin"], color="#d62828", lw=0.8, label="cut margin")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(r"Bending score, $T_{bend}$ (-)")
        ax.set_ylabel(r"Edge score, $T_{edge}$ (-)")
        ax.legend(fontsize=7, markerscale=2, framealpha=0.8)
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


def inspect_sequence(sequence, mesh_index, subset_index=None, show_areas=False, ax=None, show=True, block=True,
                     save=None, seams=None, sent=False, **kwargs):
    """``inspect_mesh`` of pair ``mesh_index`` (``sequence.mesh_at(mesh_index)``)."""
    return inspect_mesh(sequence.mesh_at(mesh_index), subset_index=subset_index, show_areas=show_areas, ax=ax,
                        show=show, block=block, save=save, seams=seams, sent=sent, **kwargs)


def inspect_particle(particle, ax=None, show=True, block=True, save=None, **kwargs):
    """The particle's starting position over the first image."""
    initial = np.asarray(particle.initial_position)
    img_path = getattr(particle, '_first_image_path', None)

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    _imshow_or_blank(ax, img_path)
    ax.scatter([initial[0]], [initial[1]], marker='x', color='red', s=100, zorder=10, **kwargs)
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


def inspect_field(field, particle_index=None, ax=None, show=True, block=True, save=None, **kwargs):
    """The particles' starting positions over the first image;
    ``particle_index`` highlights one."""
    coords = np.asarray(field.initial_positions)
    img_path = getattr(field, '_first_image_path', None)

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    _imshow_or_blank(ax, img_path)
    ax.scatter(coords[:, 0], coords[:, 1], **kwargs)
    if particle_index is not None:
        ax.scatter([coords[particle_index, 0]], [coords[particle_index, 1]],
                   color='red', s=100, zorder=10)
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


def convergence_subset(subset, axes=None, show=True, block=True, save=None, **kwargs):
    """``update_norm`` and ``c_zncc`` per iteration of a solved subset, with the
    solve's ``max_update_norm`` and ``min_c_zncc`` as dashed lines."""
    _require_solved(subset)
    history = subset.history
    norms = np.asarray(history["update_norm"])
    znccs = np.asarray(history["c_zncc"])
    iters = np.arange(1, len(norms) + 1)

    owned = axes is None
    if axes is None:
        fig, axes = plt.subplots(2, 1, sharex=True)
    else:
        fig = axes[0].get_figure()
    ax = axes
    ax[0].semilogy(iters, norms, marker="o", **kwargs)
    ax[0].semilogy([min(iters), max(iters)], [subset.max_update_norm] * 2, "--r")
    ax[0].set_ylabel(r"$\Delta$ Norm (-)")
    ax[1].plot(iters, znccs, marker="o", **kwargs)
    ax[1].plot([min(iters), max(iters)], [subset.min_c_zncc] * 2, "--r")
    ax[1].set_ylabel(r"$C_{ZNCC}$ (-)")
    ax[1].set_xlabel("Iteration (-)")
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, np.array(axes)


# Per-subset quality quantities: getter name -> (axis label, the solve setting
# drawn as a threshold line, or None).
_QUALITY = {
    "c_zncc": (r"$C_{ZNCC}$ (-)", "min_c_zncc"),
    "iterations": ("Iterations (-)", None),
    "update_norms": (r"Update norm, $\|\Delta p\|$ (-)", "max_update_norm"),
}


def _quality_values(mesh, quantity):
    if quantity not in _QUALITY:
        raise ValueError(f"quantity must be one of {list(_QUALITY)!r}, got {quantity!r}")
    return np.asarray(getattr(mesh, quantity), dtype=float)


def _quality_histogram(data, quantity, threshold, ax, show, block, save, **kwargs):
    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    ax.hist(data, **kwargs)
    label, setting = _QUALITY[quantity]
    if threshold is not None:
        ax.axvline(threshold, color="r", linestyle="--", label=f"{setting} = {threshold:g}")
        ax.legend()
    ax.set_xlabel(label)
    ax.set_ylabel("Count (-)")
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


def convergence_mesh(mesh, quantity="c_zncc", ax=None, show=True, block=True, save=None, **kwargs):
    """Histogram of a per-subset quality quantity over the mesh: ``"c_zncc"``,
    ``"iterations"`` or ``"update_norms"``, with the solve's ``min_c_zncc`` or
    ``max_update_norm`` as a dashed line."""
    _require_solved(mesh)
    data = _quality_values(mesh, quantity)
    setting = _QUALITY[quantity][1]
    threshold = getattr(mesh, setting) if setting else None
    return _quality_histogram(data, quantity, threshold, ax, show, block, save, **kwargs)


_NO_TIME_MSG = (
    "rates need image times, and this solution has none: pass time= (a time "
    "increment, or one time per image) to the Sequence/Mesh, or use image file names "
    "that carry a timestamp, then re-solve"
)


def contour_sequence(sequence, quantity, mesh_index, rate=False, ax=None, show=True, block=True, save=None,
                     mesh_overlay=False, calibration=None, **kwargs):
    """Contour pair ``mesh_index``. ``u``, ``v`` and ``displacement_magnitude``
    are the step into the pair's target image from the previous image
    (``sequence.mesh_at(mesh_index).contour`` shows the pair's own
    displacement, from its reference image); ``rate=True`` divides by that
    step's time (velocity, px/s). Other quantities as ``contour_mesh``."""
    _require_solved(sequence)
    mesh = sequence.mesh_at(mesh_index)
    if quantity in _DISPLACEMENT_QUANTITIES:
        displacements, dt = sequence._increment_displacements(mesh_index)
    else:
        displacements, dt = None, None
    return _contour_mesh(mesh, quantity, None if displacements is None else np.asarray(displacements), dt, rate,
                         ax=ax, show=show, block=block, save=save, mesh_overlay=mesh_overlay,
                         calibration=calibration, **kwargs)


def convergence_sequence(sequence, mesh_index=None, quantity="c_zncc",
                         ax=None, show=True, block=True, save=None, **kwargs):
    """``convergence_mesh`` of pair ``mesh_index``, or (``None``) of every
    pair pooled, with the threshold line when every pair used the same
    setting."""
    _require_solved(sequence)
    if mesh_index is not None:
        return convergence_mesh(sequence.mesh_at(mesh_index), quantity, ax=ax, show=show, block=block,
                                save=save, **kwargs)
    meshes = [sequence.mesh_at(i) for i in range(sequence.n_pairs)]
    data = np.concatenate([_quality_values(m, quantity) for m in meshes])
    setting = _QUALITY[quantity][1]
    values = {getattr(m, setting) for m in meshes} if setting else set()
    threshold = values.pop() if len(values) == 1 else None
    return _quality_histogram(data, quantity, threshold, ax, show, block, save, **kwargs)


# Adaptive-masking quantities for ``Mesh.contour``.
_SEAM_QUANTITIES = ("_noise", "_still_mismatch", "_correction")
_DISPLACEMENT_QUANTITIES = ("u", "v", "displacement_magnitude")


def _seam_quantity(mesh, quantity):
    sm = _seams_of(mesh)
    if quantity == "_noise":
        return np.asarray(sm["noise_scale"])
    if quantity == "_still_mismatch":
        if sm["still_mismatch"] is None:
            raise ValueError("still_mismatch needs a still pair (Mesh(..., still_pair=...) or a "
                             f"Sequence); this mesh used {sm['noise_source']}")
        return np.asarray(sm["still_mismatch"])
    d = np.asarray(mesh.displacements) - np.asarray(sm["plain_p"])[:, :2]
    return np.hypot(d[:, 0], d[:, 1])


def contour_mesh(mesh, quantity, rate=False, ax=None, show=True, block=True, save=None,
                 mesh_overlay=False, calibration=None, **kwargs):
    """Contour a per-subset quantity of a solved mesh: ``"c_zncc"``,
    ``"iterations"``, ``"update_norms"`` (the getter names), ``"u"``, ``"v"``
    or ``"displacement_magnitude"``. ``rate=True`` plots the displacements
    as velocities: displacement / (``g_time - f_time``), in px/s.
    ``calibration=`` (a ``CameraModel`` or solved ``Calibration``) converts
    the displacements to its units; ``mesh_overlay=True`` draws the elements."""
    _require_solved(mesh)
    displacements = np.asarray(mesh.displacements) if quantity in _DISPLACEMENT_QUANTITIES else None
    dt = None if mesh.time is None else mesh.time[1] - mesh.time[0]
    return _contour_mesh(mesh, quantity, displacements, dt, rate, ax=ax, show=show, block=block, save=save,
                         mesh_overlay=mesh_overlay, calibration=calibration, **kwargs)


def _contour_mesh(mesh, quantity, displacements, dt, rate, ax=None, show=True, block=True,
                  save=None, mesh_overlay=False, calibration=None, **kwargs):
    _require_solved(mesh)
    if quantity not in (*_QUALITY, *_DISPLACEMENT_QUANTITIES, *_SEAM_QUANTITIES):
        raise ValueError(f"quantity must be one of {[*_QUALITY, *_DISPLACEMENT_QUANTITIES]!r}, got {quantity!r}")
    if calibration is not None and quantity not in _DISPLACEMENT_QUANTITIES:
        raise ValueError(
            f"calibration only applies to quantity in {list(_DISPLACEMENT_QUANTITIES)!r}, not {quantity!r}"
        )
    if rate and quantity not in _DISPLACEMENT_QUANTITIES:
        raise ValueError(f"rate only applies to quantity in {list(_DISPLACEMENT_QUANTITIES)!r}, not {quantity!r}")
    if rate and dt is None:
        raise ValueError(_NO_TIME_MSG)

    nodes = np.asarray(mesh.positions)
    elements = np.asarray(mesh.elements)
    if calibration is not None:
        calibration = getattr(calibration, "camera_model", calibration)
        # Node positions stay in pixel space (the background image and mesh layout are
        # never re-projected — lens distortion means "calibrated positions" would be a
        # nonlinear warp, not just a scale, and would no longer align with the image).
        # Only the displacement values plotted are converted, per node.
        displacements = (calibration.image_to_object(nodes + displacements)
                         - calibration.image_to_object(nodes))

    unit = calibration.units if calibration is not None else "px"
    if rate:
        displacements = displacements / dt if dt != 0 else np.full_like(displacements, np.nan)
    if quantity in _QUALITY:
        values = _quality_values(mesh, quantity)
        label = _QUALITY[quantity][0]
    elif quantity in _DISPLACEMENT_QUANTITIES:
        values = {"u": displacements[:, 0], "v": displacements[:, 1],
                  "displacement_magnitude": np.hypot(displacements[:, 0], displacements[:, 1])}[quantity]
        label = _quantity_label(quantity + ("_rate" if rate else ""), unit)
    else:
        values = _seam_quantity(mesh, quantity)
        label = {"_noise": "Mismatch noise (px)", "_still_mismatch": "Frame 0\u20131 mismatch (px)",
                 "_correction": "Change from the plain solve (px)"}[quantity]

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    f_img_path = getattr(mesh, 'reference_image_path', None)
    _imshow_or_blank(ax, f_img_path)

    tri_obj = tri.Triangulation(nodes[:, 0], nodes[:, 1], elements[:, :3])
    cf = ax.tricontourf(tri_obj, values, **kwargs)
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label(label)

    if mesh_overlay:
        ax.triplot(tri_obj, color="k", alpha=0.25, linewidth=0.5)

    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


# Plot quantities: a base name, optionally "_accumulated" and/or "_rate".
_QUANTITY_LABELS = {
    "u": (r"$u$", "displacement"),
    "v": (r"$v$", "displacement"),
    "displacement_magnitude": (r"$|u|$", "displacement"),
    "eps_xx": (r"$\epsilon_{xx}$", "strain"),
    "eps_yy": (r"$\epsilon_{yy}$", "strain"),
    "eps_xy": (r"$\epsilon_{xy}$", "strain"),
    "eps_vol": (r"$\epsilon_{vol}$", "strain"),
    "eps_1": (r"$\epsilon_{1}$", "strain"),
    "eps_2": (r"$\epsilon_{2}$", "strain"),
    "gamma_max": (r"$\gamma_{max}$", "strain"),
    "theta_principal": (r"$\theta_{p}$", "angle"),
    "rotation": (r"$\omega$", "rotation"),
    "gamma_max_gradient": (r"$|\nabla\gamma_{max}|$", "gradient"),
}


def _split_quantity(quantity):
    """``(base, accumulated, rate)`` of a plot quantity name."""
    rest, rate = (quantity[:-5], True) if quantity.endswith("_rate") else (quantity, False)
    rest, accumulated = (rest[:-12], True) if rest.endswith("_accumulated") else (rest, False)
    if rest not in _QUANTITY_LABELS:
        raise ValueError(f"quantity must be one of {sorted(_QUANTITY_LABELS)!r}, optionally "
                         f"followed by '_accumulated' and/or '_rate', got {quantity!r}")
    return rest, accumulated, rate


def _length_unit(obj):
    """Length unit of a Particle's or Field's results: its camera model's
    units when solved with one, else px."""
    camera_model = getattr(obj, "calibration", None)
    return "px" if camera_model is None else camera_model.units


def _quantity_label(quantity, length="px"):
    """Axis/colour-bar label of a plot quantity, with its unit (``length``:
    the unit of positions and displacements)."""
    base, accumulated, rate = _split_quantity(quantity)
    symbol, kind = _QUANTITY_LABELS[base]
    unit = {"displacement": length, "strain": "-", "angle": "rad", "rotation": "deg",
            "gradient": f"/{length}"}[kind]
    if rate:
        unit = "/s" if unit == "-" else f"{unit}/s"
    prefix = "accumulated " if accumulated else ""
    if base == "theta_principal" and rate:
        return r"$\theta_{p}$ of the strain rate ($rad$)"
    return f"{prefix}{symbol} (${unit}$)"


def _check_rate_time(obj, quantities):
    if any(q.endswith("_rate") for q in quantities) and getattr(obj, "time", None) is None:
        raise ValueError(_NO_TIME_MSG)


def _time_axis(obj, n):
    """``(x, xlabel)``: the image times when stored, else image number."""
    t = getattr(obj, "time", None)
    if t is not None:
        return np.asarray(t)[:n], r"Time, $t$ ($s$)"
    return np.arange(n, dtype=float), r"Image Number, $i$ ($-$)"


def _image_range(image_range, n_images):
    """``image_range`` ``(start, stop)`` (half-open; negative counts from the
    end) as concrete indices, or ``None`` for every image."""
    if image_range is None:
        return None
    start, stop = image_range
    start, stop, step = slice(start, stop).indices(n_images)
    return (start, stop)


def history_particle(particle, quantity, image_range=None, measure="true",
                     ax=None, show=True, block=True, save=None,
                     xlim=None, ylim=None, **kwargs):
    """Plot one or more quantities of a particle against time (image number
    without stored times).

    ``quantity``: a name or a list of names (see ``Field.contour``). Without
    ``_rate``, each image of ``image_range`` (default: all) shows the change
    since the range's first image (``_accumulated``: the sum of the step
    sizes). With ``_rate``, each step from the previous image, per second,
    drawn as steps. Strains are in ``measure`` (``"true"``, ``"small"``,
    ``"green_lagrange"``, ``"hencky"``)."""
    _require_solved(particle)
    quantities = [quantity] if isinstance(quantity, str) else list(quantity)
    for q in quantities:
        _split_quantity(q)
    _check_rate_time(particle, quantities)
    rng = _image_range(image_range, particle.n_images)

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    x, xlabel = _time_axis(particle, particle.n_images)
    length = _length_unit(particle)
    for q in quantities:
        rows, y = particle._history_values(q, rng, measure)
        rows, y = np.asarray(rows), np.asarray(y)
        label = _quantity_label(q, length)
        if q.endswith("_rate"):
            if len(rows):
                ax.stairs(y, x[rows[0] - 1:rows[-1] + 1], label=label, baseline=None, **kwargs)
        else:
            ax.plot(x[rows], y, label=label, **kwargs)
    ax.set_ylabel(_quantity_label(quantities[0], length) if len(quantities) == 1 else "Value")
    if len(quantities) > 1:
        ax.legend()
    ax.set_xlabel(xlabel)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


def history_field(field, quantity, particle_index, image_range=None, measure="true",
                  ax=None, show=True, block=True, save=None, xlim=None, ylim=None, **kwargs):
    """``history_particle`` for particle ``particle_index`` of a field."""
    _require_solved(field)
    return history_particle(field.particle_at(particle_index), quantity, image_range=image_range, measure=measure,
                            ax=ax, show=show, block=block, save=save, xlim=xlim, ylim=ylim, **kwargs)


def _segments(positions, rng):
    """Path segments ``(n, 2, 2)`` of one particle's positions ``(n_images, 2)``."""
    if rng is not None:
        positions = positions[rng[0]:rng[1]]
    pts = positions.reshape(-1, 1, 2)
    return np.concatenate([pts[:-1], pts[1:]], axis=1)


def _segment_times(obj, rng, n_images):
    x, _ = _time_axis(obj, n_images)
    start, stop = rng if rng is not None else (0, n_images)
    return x[start + 1:stop]


def _draw_trace(obj, segments, values, label, imshow, ax, show, block, save, xlim, ylim, **kwargs):
    norm = plt.Normalize(np.nanmin(values), np.nanmax(values))
    lc = LineCollection(segments, cmap="viridis", norm=norm, **kwargs)
    lc.set_array(values)

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    if imshow:
        _imshow_or_blank(ax, getattr(obj, "_first_image_path", None))
    else:
        ax.set_aspect("equal", "box")
    ax.add_collection(lc)
    if not imshow:
        ax.autoscale_view()
    fig.colorbar(lc, ax=ax, label=label)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


def trace_particle(particle, quantity, image_range=None, measure="true",
                   imshow=True, ax=None, show=True, block=True, save=None,
                   xlim=None, ylim=None, **kwargs):
    """Draw the particle's path through ``image_range`` (default: all images),
    each segment coloured by ``quantity`` over that step (from the previous
    image; see ``history_particle``), or by the time it ends at
    (``quantity="time"``)."""
    _require_solved(particle)
    n = particle.n_images
    rng = _image_range(image_range, n)
    segments = _segments(np.asarray(particle._coordinates()), rng)
    if quantity == "time":
        values = _segment_times(particle, rng, n)
        label = _time_axis(particle, 1)[1]
    else:
        _split_quantity(quantity)
        _check_rate_time(particle, [quantity])
        values = np.asarray(particle._step_values(quantity, rng, measure))
        label = _quantity_label(quantity, _length_unit(particle))
    return _draw_trace(particle, segments, values, label, imshow, ax, show, block, save, xlim, ylim, **kwargs)


def trace_field(field, quantity, image_range=None, measure="true",
                imshow=True, ax=None, show=True, block=True, save=None,
                xlim=None, ylim=None, **kwargs):
    """Every particle's path, coloured as in ``trace_particle``."""
    _require_solved(field)
    if field.n_particles == 0:
        raise ValueError("field has no particles")
    n = field.n_images
    rng = _image_range(image_range, n)
    positions = np.asarray(field._positions())
    segments = np.concatenate([_segments(p, rng) for p in positions], axis=0)
    if quantity == "time":
        values = np.tile(_segment_times(field, rng, n), field.n_particles)
        label = _time_axis(field, 1)[1]
    else:
        _split_quantity(quantity)
        _check_rate_time(field, [quantity])
        values = np.asarray(field._step_values(quantity, rng, measure)).ravel()
        label = _quantity_label(quantity, _length_unit(field))
    return _draw_trace(field, segments, values, label, imshow, ax, show, block, save, xlim, ylim, **kwargs)


def contour_field(field, quantity, image_range=None, deformed=False, measure="true", ax=None,
                  show=True, block=True, save=None, **kwargs):
    """Filled contour of one value per particle.

    ``quantity``: ``u``, ``v``, ``displacement_magnitude``, ``eps_xx``,
    ``eps_yy``, ``eps_xy``, ``eps_vol``, ``eps_1``, ``eps_2``, ``gamma_max``,
    ``theta_principal``, ``rotation`` (rigid rotation, deg, anticlockwise) or
    ``gamma_max_gradient``, optionally followed by
    ``_accumulated`` (the sum of the size of every step instead of the net
    change) and/or ``_rate`` (per second), e.g. ``"gamma_max_accumulated_rate"``.

    The value is the change over ``image_range`` (half-open ``(start, stop)``;
    default: every image, i.e. the total); a range of one image gives that
    image's own value, and ``(k - 1, k + 1)`` the step into image ``k``.
    Steps are measured from the previous image. Rates divide by the time
    between the range's first and last images: velocities in px/s
    (``displacement_magnitude`` the speed); the principal quantities are then
    those of the strain-rate tensor.

    ``deformed=True`` draws at the particle positions at the range's last
    image (same triangles). Strains are in ``measure`` (``"true"``,
    ``"small"``, ``"green_lagrange"``, ``"hencky"``). The triangulation covers
    only the field's region (exclusions and concave boundary sections left
    empty).
    """
    _require_solved(field)
    _split_quantity(quantity)
    _check_rate_time(field, [quantity])
    rng = _image_range(image_range, field.n_images)
    values = np.asarray(field._contour_values(quantity, rng, measure))
    coords = np.asarray(field._contour_positions(deformed, rng))
    triangles = np.asarray(field._contour_triangles())

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    _imshow_or_blank(ax, getattr(field, "_first_image_path", None))

    if len(triangles) > 0:
        mpl_tri = tri.Triangulation(coords[:, 0], coords[:, 1], triangles)
        cf = ax.tricontourf(mpl_tri, values, **kwargs)
    else:
        cf = ax.scatter(coords[:, 0], coords[:, 1], c=values, **kwargs)

    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label(_quantity_label(quantity, _length_unit(field)))

    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


# ---------------------------------------------------------------------------
# Validation plots
# ---------------------------------------------------------------------------

_STATISTIC_NAMES = {"std": "Standard deviation", "mean": "Mean", "rms": "RMS"}


def _validation_error_label(quantity):
    """Label of the error in ``quantity`` (measured minus true)."""
    if quantity == "rotation":
        return r"error in rotation, $\theta$ ($deg$)"
    if quantity == "displacement_magnitude":
        return r"displacement error, $|\Delta u|$ ($px$)"
    return "error in " + _quantity_label(quantity)


def error_validation(validation, quantity, statistic="std", measure="true", label=None,
                     log_axes=True, style="scatter", xlim=None, ylim=None,
                     ax=None, show=True, block=True, save=None, **kwargs):
    """Plot ``statistic`` of the error (measured minus true) in ``quantity``
    against the nominal applied value, one point per image after the first.

    ``quantity``: ``u``, ``v``, ``displacement_magnitude`` (the size of the
    displacement error), ``eps_xx``, ``eps_yy``, ``eps_xy``, ``eps_vol``,
    ``gamma_max`` or ``rotation`` (deg); measured from image 0 or the
    previous image as the solve's ``basis`` says, strains in ``measure``.
    ``statistic``: ``"std"``, ``"mean"`` or ``"rms"`` over the particles
    (less the solve's ``exclude_worst``). The x-axis is the Speckle's
    nominal applied value (its label says which).

    Pass ``ax=`` to add this validation as another series: colours come from
    the axes' colour cycle (override with ``color=``/``marker=``), the series
    is labelled ``label`` (default: the validation's ``label``), and the
    legend is redrawn to list every series. ``style``: ``"scatter"`` or
    ``"line"``.
    """
    _require_solved(validation)
    if style not in ("scatter", "line"):
        raise ValueError(f"style must be 'scatter' or 'line', got {style!r}")
    y = np.asarray(validation._error(quantity, statistic, measure))[1:]
    x, xlabel = validation._nominal()
    x = np.asarray(x)[1:]
    if label is None:
        label = validation.label

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    if style == "scatter":
        ax.scatter(x, y, label=label, **kwargs)
    else:
        kwargs.setdefault("marker", "o")
        ax.plot(x, y, label=label, **kwargs)
    if log_axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{_STATISTIC_NAMES.get(statistic, statistic)} of {_validation_error_label(quantity)}")
    handles, labels = ax.get_legend_handles_labels()
    if any(lab and not lab.startswith("_") for lab in labels):
        ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


def contour_validation(validation, quantity, image_index, measure="true",
                       ax=None, show=True, block=True, save=None, **kwargs):
    """Filled contour of every particle's error (measured minus true) in
    ``quantity`` at ``image_index``, drawn at the initial particle positions
    over the first image, as ``Field.contour``. Quantities, ``measure`` and
    the basis as :func:`error_validation`; every particle is shown, including
    those ``exclude_worst`` leaves out of the statistics.
    """
    _require_solved(validation)
    errors = np.asarray(validation._errors(quantity, measure))
    if not -errors.shape[1] <= image_index < errors.shape[1]:
        raise ValueError(f"image_index {image_index} out of range ({errors.shape[1]} images)")
    values = errors[:, image_index]
    coords = np.asarray(validation.positions)[:, 0, :]
    triangles = np.asarray(validation._contour_triangles())

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    _imshow_or_blank(ax, getattr(validation, "_first_image_path", None))
    if len(triangles) > 0:
        cf = ax.tricontourf(tri.Triangulation(coords[:, 0], coords[:, 1], triangles), values, **kwargs)
    else:
        cf = ax.scatter(coords[:, 0], coords[:, 1], c=values, **kwargs)
    cbar = fig.colorbar(cf, ax=ax)
    lab = _validation_error_label(quantity)
    cbar.set_label(lab[0].upper() + lab[1:])
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


# ---------------------------------------------------------------------------
# Calibration plots
# ---------------------------------------------------------------------------

def inspect_calibration(calibration, image_index=0, ax=None, show=True, block=True, save=None):
    """One accepted calibration photo with its detected board corners."""
    _require_solved(calibration)
    import cv2

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    paths = calibration.accepted_images
    if not 0 <= image_index < len(paths):
        raise ValueError(f"image_index {image_index} out of range ({len(paths)} accepted images)")
    path = paths[image_index]
    ax.imshow(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB))
    corners = calibration._corners[image_index]
    ax.scatter(corners[:, 0], corners[:, 1], color="r", s=12)
    ax.set_title(path)
    ax.set_axis_off()
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


def coverage_calibration(calibration, ax=None, show=True, block=True, save=None):
    """Detected board corners of every accepted photo on one image frame:
    where in the field of view the lens model is supported."""
    _require_solved(calibration)

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    for corners in calibration._corners:
        ax.scatter(corners[:, 0], corners[:, 1], color="r", s=6, alpha=0.6)
    h, w = calibration.image_size
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)  # row-down image convention
    ax.set_aspect("equal")
    ax.set_title("Detected board corners, all accepted photos")
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


_CALIBRATION_QUANTITIES = {
    "distortion_u": (r"Lens distortion, $u$ ($px$)", "_distortion", 0),
    "distortion_v": (r"Lens distortion, $v$ ($px$)", "_distortion", 1),
    "distortion_magnitude": (r"Lens distortion magnitude ($px$)", "_distortion", None),
    "reprojection_error_u": (r"Reprojection error, $u$ ($px$)", "_reprojection_error", 0),
    "reprojection_error_v": (r"Reprojection error, $v$ ($px$)", "_reprojection_error", 1),
    "reprojection_error_magnitude": (r"Reprojection error magnitude ($px$)", "_reprojection_error", None),
}


def contour_calibration(calibration, quantity="reprojection_error_magnitude", points=True, colorbar=True,
                        ticks=None, alpha=0.75, levels=None, axis=True, xlim=None, ylim=None,
                        ax=None, show=True, block=True, save=None):
    """A per-corner quantity contoured over the image frame, all accepted
    photos together. ``quantity``: ``distortion_u``, ``distortion_v``,
    ``distortion_magnitude`` (how far the lens model moves each detected
    corner from where a distortion-free lens would put it, independent of
    the board's pose), or ``reprojection_error_u``, ``reprojection_error_v``,
    ``reprojection_error_magnitude`` (the fitted model's reprojection of each
    corner minus its detection)."""
    _require_solved(calibration)
    if quantity not in _CALIBRATION_QUANTITIES:
        raise ValueError(f"quantity must be one of {sorted(_CALIBRATION_QUANTITIES)!r}, got {quantity!r}")
    label, source, column = _CALIBRATION_QUANTITIES[quantity]
    delta = np.asarray(getattr(calibration, source)())
    values = np.hypot(delta[:, 0], delta[:, 1]) if column is None else delta[:, column]
    image_points = np.concatenate(calibration._corners, axis=0)

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    cf = ax.tricontourf(image_points[:, 0], image_points[:, 1], values,
                        alpha=alpha, levels=levels, extend="both")
    if points:
        ax.scatter(image_points[:, 0], image_points[:, 1], color="k", s=4)
    if not axis:
        ax.set_axis_off()
    ax.set_aspect("equal")
    h, w = calibration.image_size
    ax.set_xlim(xlim if xlim is not None else (0, w))
    ax.set_ylim(ylim if ylim is not None else (h, 0))
    if colorbar:
        fig.colorbar(cf, ax=ax, label=label, ticks=ticks)
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


def board_calibration(calibration, ax=None, show=True, block=True, save=None):
    """The ChArUco board the calibration expects (works before solve), to
    check the settings against the printed board."""
    import cv2

    owned = ax is None
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    square = 40  # px per square
    image = calibration._board().generateImage((calibration.board_columns * square,
                                                calibration.board_rows * square))
    ax.imshow(image, cmap="gray", interpolation="nearest")
    ax.set_title(f"{calibration.board_columns} x {calibration.board_rows} squares of "
                 f"{calibration.square_length:g} {calibration.units}, markers "
                 f"{calibration.marker_length:g} {calibration.units}, {calibration.aruco_dictionary}")
    ax.set_axis_off()
    plt.tight_layout()
    _show_save_close(fig, show, block, save, owned=owned)
    return fig, ax


__all__ = [
    "inspect_subset",
    "inspect_mesh",
    "inspect_sequence",
    "inspect_particle",
    "inspect_field",
    "convergence_subset",
    "convergence_mesh",
    "contour_sequence",
    "convergence_sequence",
    "contour_mesh",
    "history_particle",
    "history_field",
    "trace_particle",
    "trace_field",
    "contour_field",
    "error_validation",
    "contour_validation",
    "inspect_calibration",
    "coverage_calibration",
    "contour_calibration",
    "board_calibration",
]


# ---------------------------------------------------------------------------
# Unrecognised arguments
# ---------------------------------------------------------------------------

# Extra keyword arguments are passed on to matplotlib, which rejects unknown
# ones with a message about one of its own classes (or, for contours, only
# warns). Both are reported as one error naming the plot's own arguments.
_UNKNOWN = re.compile(r"(?:(\w+)\.set\(\) got an unexpected keyword argument|"
                      r"kwargs were not used by (contour)):? '(\w+)'")


def _unrecognised(func, match):
    own = [p.name for p in inspect.signature(func).parameters.values()
           if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    artist = match.group(1) or match.group(2)
    return TypeError(f"{func.__name__}(): argument {match.group(3)!r} not recognised. "
                     f"Recognised arguments: {', '.join(own)}, and the keyword arguments "
                     f"of matplotlib's {artist}.")


def _check_arguments(func):
    @functools.wraps(func)
    def checked(*args, **kwargs):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="The following kwargs were not used by contour")
                return func(*args, **kwargs)
        except (AttributeError, TypeError, UserWarning) as e:
            m = _UNKNOWN.search(str(e))
            if m and m.group(3) in kwargs:
                raise _unrecognised(func, m) from None
            raise
    return checked


for _name in __all__:
    globals()[_name] = _check_arguments(globals()[_name])

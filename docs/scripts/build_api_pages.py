"""Write the API reference pages (docs/api/*.rst), one per object.

    python docs/scripts/build_api_pages.py

Each page lists the object's members from the installed package, grouped as
Construct / Solve / Results / Plots (a getter that returns a constructor or
solve argument sits with that argument), so the pages follow the API; rerun after
changing a public class. ``tests/python/api/test_docs.py`` fails when a public
member is missing from every page.
"""

import inspect
import os

import geopyv_dev as gp
import geopyv_dev.calibration  # noqa: F401
import geopyv_dev.speckle.deformation  # noqa: F401
import geopyv_dev.speckle.material  # noqa: F401

API_DIR = os.path.join(os.path.dirname(__file__), "..", "api")

PLOTS = {"inspect", "convergence", "contour", "history", "trace", "error", "coverage", "board"}

# page: (title, intro, [dotted class paths])
PAGES = {
    "image": ("Image and Mask",
              "Loaded images and the masks that shape a subset; see :doc:`../tutorials/01_images_and_masks`.",
              ["geopyv_dev.Image", "geopyv_dev.Mask"]),
    "regions": ("Regions",
                "The boundary of a mesh and the exclusions from it, and how they follow the specimen "
                "through a sequence; see :doc:`../tutorials/01_images_and_masks`.",
                ["geopyv_dev.PathRegion", "geopyv_dev.CircleRegion"]),
    "subset": ("Subset", "Correlation at one point; see :doc:`../tutorials/02_subset`.",
               ["geopyv_dev.Subset"]),
    "mesh": ("Mesh", "Subsets over a region, solved outward from a seed; see :doc:`../tutorials/03_mesh`.",
             ["geopyv_dev.Mesh"]),
    "sequence": ("Sequence", "Every image pair of a test; see :doc:`../tutorials/04_sequence`.",
                 ["geopyv_dev.Sequence"]),
    "particle": ("Particle", "One material point followed through a solved sequence; see "
                 ":doc:`../tutorials/05_particle` and :doc:`quantities`.",
                 ["geopyv_dev.Particle"]),
    "field": ("Field", "Particles over the whole region; see :doc:`../tutorials/06_field` and "
              ":doc:`quantities`.", ["geopyv_dev.Field"]),
    "speckle": ("Speckle", "Synthetic image series with a known deformation; see "
                ":doc:`../tutorials/01_images_and_masks`.",
                ["geopyv_dev.Speckle",
                 "geopyv_dev.speckle.material.Sand", "geopyv_dev.speckle.material.Clay",
                 "geopyv_dev.speckle.material.Synthetic",
                 "geopyv_dev.speckle.deformation.Uniform", "geopyv_dev.speckle.deformation.Rotation",
                 "geopyv_dev.speckle.deformation.ShearBand",
                 "geopyv_dev.speckle.deformation.CircularShear"]),
    "validation": ("Validation", "A solved field compared with the deformation its Speckle applied; see "
                   ":doc:`../tutorials/07_validation`.", ["geopyv_dev.Validation"]),
    "calibration": ("Calibration", "Camera calibration from ChArUco board photographs, and the camera "
                    "model that converts results to object units; see :doc:`../tutorials/08_calibration`.",
                    ["geopyv_dev.Calibration", "geopyv_dev.CameraModel", "geopyv_dev.calibration.Plane"]),
}


def resolve(path):
    module, name = path.rsplit(".", 1)
    obj = gp
    for part in module.split(".")[1:]:
        obj = getattr(obj, part)
    return getattr(obj, name)


def arguments(callable_):
    try:
        return set(inspect.signature(callable_).parameters)
    except (TypeError, ValueError):
        return set()


def groups(cls):
    """``{group: [member names]}`` of a class's public members, in definition
    order. Getters of a constructor or solve argument go with it."""
    construct = arguments(cls.__dict__.get("__init__", cls))
    solve = arguments(getattr(cls, "solve", None)) if hasattr(cls, "solve") else set()
    out = {"Construct": [], "Solve": [], "Results": [], "Plots": []}
    for name in vars(cls):
        if name.startswith("_"):
            continue
        if name == "solve":
            out["Solve"].insert(0, name)
        elif name in PLOTS:
            out["Plots"].append(name)
        elif name in construct and is_attribute(cls, name):
            out["Construct"].append(name)
        elif name in solve and is_attribute(cls, name):
            out["Solve"].append(name)
        else:
            out["Results"].append(name)
    return out


def is_attribute(cls, name):
    member = vars(cls)[name]
    return isinstance(member, property) or inspect.isgetsetdescriptor(member) or inspect.ismemberdescriptor(member)


def underline(text, char):
    return f"{text}\n{char * len(text)}\n"


def class_section(path, several):
    cls = resolve(path)
    name = path.rsplit(".", 1)[1]
    lines = [underline(name, "-") + "\n" if several else ""]
    lines.append(f".. currentmodule:: {path.rsplit('.', 1)[0]}\n\n")
    for group, members in groups(cls).items():
        if group != "Construct" and not members:
            continue
        lines.append(underline(group, "~" if several else "-") + "\n")
        if group == "Construct":
            lines.append(f".. autoclass:: {name}\n   :no-members:\n\n")
        for m in members:
            kind = "autoproperty" if is_attribute(cls, m) else "automethod"
            lines.append(f".. {kind}:: {name}.{m}\n")
        lines.append("\n")
    return "".join(lines)


def write_page(page, title, intro, paths):
    text = [underline(title, "="), "\n", intro, "\n\n"]
    for path in paths:
        text.append(class_section(path, len(paths) > 1))
    with open(os.path.join(API_DIR, f"{page}.rst"), "w") as f:
        f.write("".join(text).rstrip() + "\n")


def main():
    for page, (title, intro, paths) in PAGES.items():
        write_page(page, title, intro, paths)
        print("wrote", f"docs/api/{page}.rst")


if __name__ == "__main__":
    main()

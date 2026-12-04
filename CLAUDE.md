# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Build & develop

```bash
# Build the Rust core library only
cargo build

# Build the Python extension (debug)
cargo build -p geopyv-dev-python

# Build and install the Python package into the venv (required after any Rust change)
source .venv/bin/activate
maturin develop --manifest-path python/Cargo.toml

# Run all Rust unit tests
cargo test

# Run a single Rust test by name
cargo test test_solve_icgn_order1_golden

# Run Python tests
source .venv/bin/activate
pytest tests/python/

# Run a single Python test file
pytest tests/python/mesh/test_mesh.py

# Run the demo scripts (demo/0_images.py ... 7_calibration.py; own images in demo/images/)
source .venv/bin/activate && python demo/3_sequence.py
```

### Type stubs

`geopyv_dev/**/*.pyi` (what IDEs and type checkers read) are generated, never
edited by hand. After changing any public class, method or signature:

```bash
source .venv/bin/activate
maturin develop --release --manifest-path python/Cargo.toml
python tools/generate_stubs.py      # runs the stub_gen binary, then writes the .pyi files
pytest tests/python/api/test_stubs.py
pyright                             # checks the demos against the stubs (pip install pyright)
```

The generator combines the compiled module's typed stubs (`python/src/bin/stub_gen.rs`,
from the `#[gen_stub_*]` annotations on every public PyO3 class) with the runtime
signatures and docstrings. PyO3 array arguments are taken as `Bound<PyArrayN<T>>`
and borrowed with `try_readonly()`, because pyo3-stub-gen 0.6 has no type for
`PyReadonlyArray`.

### Build the GUI

```bash
cargo build -p geopyv-gui
cargo run -p geopyv-gui
```

`geopyv-gui` is a library (`geopyv_gui::run` / `run_with`) plus a thin binary.
The Python extension links it (cargo feature `gui`, on by default) and exposes
`run_gui`, which calls `run_with` with a `CalibrationBackend` that solves
ChArUco calibrations through `geopyv_dev.calibration.Calibration` (OpenCV);
the standalone binary (`cargo run`) can only import calibrations.
`pyproject.toml` installs a `geopyv-gui` console script (`geopyv_dev/gui.py`),
so after `maturin develop` or `pip install geopyv-dev` users just run
`geopyv-gui`. The GUI is a thin front-end: solving, defaults and derived
quantities belong in the core.

Read the Docs builds the extension without the GUI
(`MATURIN_PEP517_ARGS="--no-default-features"`, see `.readthedocs.yaml`) to
stay inside its 15-minute limit; the GUI's dependencies are most of the
compile time.

Rust tests: `cargo test -p geopyv-dev -p geopyv-gui` (not `--workspace`: the
PyO3 extension crate cannot link a test binary).

### Publishing a release to PyPI

The `.github/workflows/release.yml` workflow triggers **only on version tags** — pushing a branch does nothing. Steps:

1. Update the version string in all four places (they must match):
   - `Cargo.toml` (workspace root) — `version = "x.y.z"`
   - `pyproject.toml` — `version = "x.y.z"`
   - `python/Cargo.toml` — `version = "x.y.z"`
   - `geopyv-gui/Cargo.toml` — `version = "x.y.z"`

2. Commit the version bump and push the branch:
   ```bash
   git add Cargo.toml pyproject.toml python/Cargo.toml geopyv-gui/Cargo.toml
   git commit -m "Bump version to x.y.z"
   git push origin <branch>
   ```

3. Create and push the version tag:
   ```bash
   git tag vx.y.z
   git push origin vx.y.z
   ```

The tag push triggers the workflow: it builds manylinux + aarch64 + Windows wheels (Python 3.10–3.13) and an sdist, then publishes everything to PyPI via trusted publishing (no API token needed).

## Architecture

### Three-crate workspace

```
geopyv-dev/          ← workspace root
  src/               ← Rust core library (crate: geopyv-dev)
  python/src/        ← PyO3 extension (crate: geopyv-dev-python → _geopyv_dev.so)
  geopyv-gui/src/    ← egui desktop app (crate: geopyv-gui)
  geopyv_dev/        ← Python package (imports .so + adds wrappers/plots)
  tests/python/      ← pytest suite for the Python API
```

The Python package that users import (`geopyv_dev`) is **not** the `.so` directly. It lives in `geopyv_dev/` and consists of:
- `__init__.py` — re-exports `_geopyv_dev.*`, then shadows the raw Rust classes (`Subset`, `Mesh`, `Sequence`, `Field`, `Particle`, `Validation`) with thin Python classes that add `.solve()`, `.inspect()`, `.convergence()`, `.contour()`. Each declares every compiled member explicitly (`_result()` getters, `_method()` methods; no `__getattr__` forwarding); a compiled object returned by a member comes back as its Python class.
- `_objects.py` — the shared `_Object` base and `_result` / `_method` / `_wrap` helpers. `tests/python/api/test_parity.py` fails if a compiled member is neither declared nor listed in the class's `_internal`.
- `plots.py` — all matplotlib visualisation functions.
- `_geopyv_dev.cpython-*.so` — the compiled Rust extension.

The installed `.so` is also shadowed: `maturin` writes to `geopyv_dev/_geopyv_dev.so` directly, which means `maturin develop` + the existing `geopyv_dev/` package are the runtime. `pyproject.toml` sets `python-source = "."`, so maturin packages `geopyv_dev/` directly.

### Rust core → PyO3 boundary

Each domain module in `src/` has a corresponding `python/src/py_*.rs` wrapper:

| Core (`src/`) | Wrapper (`python/src/`) | Python class |
|---|---|---|
| `image.rs` | `py_image.rs` | `Image` |
| `templates.rs` | `py_templates.rs` | `Template` |
| `geometry/` | `py_geometry.rs` | `CircleRegion`, `PathRegion`, free fns |
| `subset.rs` | `py_subset.rs` | `Subset` |
| `mesh.rs` | `py_mesh.rs` | `Mesh`, `MeshSolution` |
| `sequence.rs` | `py_sequence.rs` | `Sequence`, `SequenceSolution` |
| `particle.rs` | `py_particle.rs` | `Particle`, `ParticleSolution` |
| `field.rs` | `py_field.rs` | `Field`, `FieldSolution` |
| `io.rs` | `py_io.rs` | `save`, `load` |
| `validation.rs` | `py_validation.rs` | free validation fns |

Error bridging: `geopyv_dev::Error` cannot implement `From<PyErr>` directly (orphan rule). The `python/src/lib.rs` newtype `Error(geopyv_dev::Error)` bridges via two `From` impls. Every wrapper method uses `.map_err(Error::from)?`.

### Data flow: DIC solve

`Image::from_file` → FFT → B-spline coefficients C (stored on `Image`; the per-pixel QCQT blocks are applied on the fly) → `Subset::new` takes the reference image + template coordinates + centre → computes `f`, `f_m`, `delta_f`, `grad_f` → `solve_icgn` / `solve_fagn` takes the target image + initial warp → returns `SolveResult`.

At the Python level: `gp.Image(path=...)` → `gp.Mask(mask_type="local", ...)` → `gp.Subset(position, local_mask, reference_image, target_image)` → `subset.solve()`.

### Mesh pipeline

`Mesh.generate(borders, segments, curves, ...)` calls `spade` (Delaunay/CDT) internally. `borders`/`segments`/`curves` are produced by `define_roi` (in `geometry/meshing.rs` / `py_geometry.rs`), which takes raw boundary nodes and exclusion-region node arrays and computes the constraint topology. `Mesh.solve(f_img, g_img, template, seed_coord, seed_warp)` runs reliability-guided propagation across all nodes, calling `Subset::new` + `solve_icgn/fagn` per node.

### Serialisation

`.pyv` files: 4-byte magic `GPYV` + 1-byte version `0x01` + bincode-v2 encoded `GeopyvObject` (a serde enum over `MeshSolution`, `FieldSolution`, `SequenceSolution`, `SubsetSolution`, `ParticleSolution`). Incompatible with the Python `geopyv` pickle format.

### Coordinate convention

`coord[0]` = x (column), `coord[1]` = y (row). `bspline_eval` uses `coords[:,0]` as the column index and `coords[:,1]` as the row index. This matches `_subset.cpp` in the original Python package.

### Tolerance tiers (used in test names and comments)

- **Tier A** `atol = 1e-12` — pure matrix algebra, no floating-point chains.
- **Tier B** `rtol = 1e-8` — FFT / B-spline coefficient computation.
- **Tier C** `rtol = 1e-5` — solver outputs (ZNCC, converged warp).

### Original Python package reference

The Rust code is a rewrite of `geopyv` (Python). C++ extension functions (`_subset.cpp`, etc.) are the numerical ground-truth. Comments throughout `src/` note which Python/C++ function each Rust function matches (e.g. `// Matches _intensity in _subset.cpp`). Golden test values come from running the Python package on the same inputs. The Python test images live at `geopyv/tests/ref.jpg` and `tar.jpg` relative to `CARGO_MANIFEST_DIR`; integration tests skip gracefully if the files are absent.

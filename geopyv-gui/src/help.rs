//! Hover descriptions of the form inputs, keyed by their label text. Taken
//! from the Python docstrings of the argument each input sets, so the GUI and
//! the API describe a setting the same way.

/// The description shown on hovering the input labelled `label`.
pub fn tip(label: &str) -> &'static str {
    match label {
        "Name:" => "File name the result is saved under (in this project's folder for its type)",
        "Reference image:" | "Ref image:" => "The image the subsets are defined in (reference_image)",
        "Target image:" => "The image the subsets are found in (target_image)",
        "Sequence:" => "The solved Sequence whose displacements are followed",
        "Shape:" => "Shape of each subset (the local Mask's shape): circle or square",
        "Size (radius or half side, px):" => {
            "The local Mask's size: the radius of a circle, or half the side of a square, in \
             pixels. 20 gives a circle 41 px across"
        }
        "Solver:" => "solver: inverse compositional (icgn, default) or forward additive (fagn) Gauss-Newton",
        "Subset order:" => {
            "subset_order: how each subset may deform. 1 = translate, stretch, shear and \
             rotate (default), 2 = also bend. (Python also offers 0, translation only)"
        }
        "Max update norm:" => "max_update_norm: a subset has converged when an update is smaller than this. Default 1e-5",
        "Max iterations:" => "max_iterations: iteration limit per subset. Default 50",
        "Min C_ZNCC:" => {
            "min_c_zncc: lowest correlation (C_ZNCC, 1 = perfect match) accepted for a subset. \
             Default 0.75"
        }
        "Subset adaptivity:" => {
            "subset_adaptivity: after the plain solve, subsets whose neighbours disagree \
             beyond noise are investigated and corrected (moved off a line through their \
             centre, cut along it, or re-solved at order 2). Lossless images only; needs \
             subset order 1. Default off"
        }
        "Rigid grains:" => {
            "rigid_grains: the speckles are rigid grains (moving with the material but keeping \
             their shape) rather than painted speckle; each reference subset is corrected for \
             the mismatch this leaves. Default off"
        }
        "Still pair:" => {
            "still_pair: an image of the specimen not moving, so subset adaptivity can measure \
             the image noise; without one it is estimated near the seed"
        }
        "Mesh order:" => "mesh_order: 1 (straight-sided triangles, default) or 2 (curved, six-node triangles)",
        "Element size, min:" => "element_size: smallest element edge allowed, in pixels",
        "Element size, max:" => "element_size: largest element edge allowed, in pixels",
        "Target subsets:" => "target_number_subsets: about how many subsets the mesh should have",
        "Start (1-based):" => "First image of the sequence, counting the project's images from 1",
        "End (1-based):" => "Last image of the sequence, counting the project's images from 1",
        "Reference updating:" => {
            "reference_updating: when the reference image moves on. correlation (default): \
             only when a pair against an older reference cannot be solved. every: after every \
             pair. residual: also when a solved pair's residual is more than 1.5 times the \
             still pair's (images 0 to 1)"
        }
        "Camera noise:" => {
            "camera_noise: raw camera noise (grey levels) allowed per image for residual \
             reference updating. Default 1.0"
        }
        "Warm start:" => {
            "warm_start: where each subset's starting guess comes from. temporal (default): \
             its own history, all subsets at once. spatial: reliability-guided from the seed, \
             each subset from its best solved neighbour"
        }
        "Strain method:" => {
            "strain_method: which subsets give a particle its displacement and gradient. \
             overlapping subsets (default): every subset whose local mask holds the particle, \
             averaged (nearer weigh more). element subsets: the subsets at the corners of the \
             particle's element, blended with the element weights"
        }
        "Boundary tracking:" => {
            "tracking: how the region follows the specimen through the sequence. flexible \
             (default): every vertex moves with the measured displacement. rigid: it \
             translates and rotates as one body, registered by its own subset (a circle of \
             radius 25) at its centre. static: it stays where it was drawn"
        }
        "Spacing (px):" => "Distance between the particles of the starting grid, in pixels",
        "Particles:" => "Number of particles in the starting grid",
        "Depth:" => "depth: out-of-plane thickness used for the particles' volumes. Default 1",
        "Units:" => "calibration: pixels, or a calibration's units (e.g. mm) for positions, displacements and strains",
        "Opacity:" | "opacity" => "How opaque the colours are over the image (0 = invisible, 1 = solid)",
        "Colormap:" => "Colour scale of the plot",
        "Range:" => "Auto: the data's range. Manual: the colour scale's limits typed below",
        "Min:" => "Lowest value of the colour scale",
        "Max:" => "Highest value of the colour scale",
        "Speed:" => "Images per second when animating",
        _ => "",
    }
}

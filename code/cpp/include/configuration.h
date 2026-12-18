#pragma once

#include <array>

// Settings of the binaries. Edit here, then rebuild. Coordinates: u across the
// strip, v along the loop (swapped relative to manuscript.tex).
namespace configuration {

// Initial band: width L and radius R of the core circle (manuscript, Sec. 2.2).
inline constexpr double mobius_width = 0.12;
inline constexpr double mobius_radius = 0.08;

// Slope s of the oblique phases psi_0..psi_2 (manuscript, Eq. 20).
inline constexpr double phase_s = 0.25;

// Grid intervals per direction.
inline constexpr int intervals = 768;

// Fraction of the defect corrected by the stage, 0 < rho < 1.
inline constexpr double rho = 1.0 / 400.0;

// Frequencies N_0..N_3 of the four phases. N_3 must be a half-integer.
inline constexpr std::array<double, 4> frequencies = {1.0, 4.0, 16.0, 100.5};

// CUDA device ordinal used by the GPU binaries and tests (see `nvidia-smi -L`).
inline constexpr int cuda_device = 0;

// Settings of the jet stage, used by flatmobius_jet and by the stage figures.
// The stage corrects D_0 - margin * I exactly (pointwise jets, no grid), so
// the frequencies can grow geometrically.
namespace jet {

inline constexpr double rho = 1.0;
// Must stay below the smallest eigenvalue of D_0.
inline constexpr double margin = 0.03;
// Phase applied by each wave, in order of application. psi_3 has a
// half-integer frequency.
inline constexpr std::array<int, 4> order = {3, 0, 1, 2};
inline constexpr std::array<double, 4> frequencies = {400.5, 1.2e5, 3.6e7, 1.08e10};
// Points of the low-discrepancy sequence used to estimate the suprema.
inline constexpr long long samples = 1LL << 24;

} // namespace jet

// Settings of flatmobius_figures (PNG figures with transparent background).
namespace figures {

// Image size in pixels and supersampling factor per axis.
inline constexpr int width = 2400;
inline constexpr int height = 1800;
inline constexpr int supersample = 3;

// Camera: rotation about x, then about z (radians). All full views share it.
inline constexpr double tilt = -0.95;
inline constexpr double spin = 0.55;
// Empty border around the band, as a fraction of the image size.
inline constexpr double margin = 0.05;

// Surface color (sRGB, 0..1).
inline constexpr std::array<double, 3> color = {0.30, 0.56, 0.82};

// Single corrugations psi_0..psi_3 of the initial band.
inline constexpr double phase_rho = 0.1;
inline constexpr std::array<double, 4> phase_frequencies = {16.0, 16.0, 16.0, 16.5};
// Grid samples per period of the corrugation.
inline constexpr int samples_per_period = 32;

// Zoom views of the jet stage. Zoom l shows a square of side
// cascade_start / cascade_factor^(l - 1), centered at zoom_center = (u, v).
// Zooms stop once the last wave has cascade_last_ripples ripples on the square.
inline constexpr std::array<double, 2> zoom_center = {0.37, 0.75};
inline constexpr double zoom_tilt = -0.9;
inline constexpr double zoom_spin = 0.5;
inline constexpr double cascade_start = 0.03;
inline constexpr double cascade_factor = 12.0;
inline constexpr double cascade_last_ripples = 10.0;
// A wave is drawn when its ripples are at least this many pixels wide
// (full_min_pixels on the full view). Finer waves are left out.
inline constexpr double cascade_min_pixels = 24.0;
inline constexpr double full_min_pixels = 6.0;
// A drawn wave is a visible corrugation in stage_zooms.json when at least this
// many of its ripples span the square; otherwise it only bends the surface.
inline constexpr double corrugation_min_ripples = 3.0;
// Width in pixels of the red and green outlines of the squares.
inline constexpr double outline_width = 9.0;
// Width used only to choose the zoom center and camera. It is fixed so that the
// views do not depend on outline_width.
inline constexpr double selection_outline_width = 5.0;
// If a square is hidden by a fold, the center moves by at most
// center_candidates steps along the second wave, until each square shows at
// least visible_pixels pixels on a small preview.
inline constexpr int center_candidates = 8;
inline constexpr long visible_pixels = 100;
// Mesh density of the PNG zooms, in grid intervals per ripple.
inline constexpr int cascade_samples_per_period = 12;
inline constexpr int cascade_min_intervals = 256;
inline constexpr int cascade_max_intervals = 4096;

// PLY export for the web. Meshes are lighter than the PNG ones.
inline constexpr int ply_samples_per_period = 16;
inline constexpr int ply_min_intervals = 96;
inline constexpr int ply_max_intervals = 384;
inline constexpr int ply_full_samples_per_period = 5;
inline constexpr int ply_full_intervals_u = 24;
// Outline band width, as a fraction of the largest mesh extent.
inline constexpr double ply_outline_width = 0.007;

} // namespace figures

} // namespace configuration

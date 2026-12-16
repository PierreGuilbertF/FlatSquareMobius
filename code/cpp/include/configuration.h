#pragma once

#include <array>

// Hyperparameters of the corrugation stage run by the `flatmobius` binary.
// Edit the values here and rebuild. Coordinates follow the C++ code: u across
// the strip, v along the loop (swapped relative to manuscript.tex).
namespace configuration {

// Initial strictly short Mobius band: width L and radius R of the core circle
// (manuscript, Sec. 2.2). Shared by every binary. The band is short and
// embedded for 2 pi (R + L / 2) < 1 and L < 2 R; this choice maximizes the
// smallest eigenvalue of the initial defect D_0 (0.19), which bounds the
// margin of the jet stage below.
inline constexpr double mobius_width = 0.12;
inline constexpr double mobius_radius = 0.08;

// Slope s of the three oblique phases psi_0..psi_2 (manuscript Eq. 20).
// The weights stay positive for s < sqrt(2 min A / C), about 0.622 here.
inline constexpr double phase_s = 0.25;

// Grid cells per direction (the grid has intervals + 1 points).
inline constexpr int intervals = 768;

// Fraction of the defect corrected by the stage, 0 < rho < 1.
// The injectivity proposition requires rho < 1/396.
inline constexpr double rho = 1.0 / 400.0;

// Frequencies N_0..N_3 of the four phases. N_3 must be a half-integer.
inline constexpr std::array<double, 4> frequencies = {1.0, 4.0, 16.0, 100.5};

// CUDA device ordinal used by the GPU binaries and tests (see `nvidia-smi -L`).
inline constexpr int cuda_device = 0;

// Stage of `flatmobius_jet` and of the stage figures (exact pointwise
// derivatives, no grid, so the frequencies can grow geometrically). Instead
// of a small fraction rho of the defect, it corrects D_0 - margin * I
// entirely and leaves about margin * I + error, which must stay positive
// (the surface stays short). The error of a wave scales like
// rho * N_previous / N, hence the ratios of about 200 between frequencies.
namespace jet {

// Smallest defect in one stage: rho = 1, margin 0.03, frequency ratios ~300
// give ||D|| 0.986 -> 0.046, still short (min eig D = +0.014). Gentler
// schedules show the ripples better but correct less: rho = 0.5 with
// {20.5, 164, 1968, 23616} gives ||D|| -> 0.685.
inline constexpr double rho = 1.0;
// Must stay below the smallest eigenvalue of D_0 (0.19 for this band).
inline constexpr double margin = 0.03;
// Phase applied by each wave: the longitudinal phase psi_3 first, so the
// frequency of the first wave is the half-integer one.
inline constexpr std::array<int, 4> order = {3, 0, 1, 2};
inline constexpr std::array<double, 4> frequencies = {400.5, 1.2e5, 3.6e7, 1.08e10};
// Points of the low-discrepancy sequence used to estimate the suprema.
inline constexpr long long samples = 1LL << 24;

} // namespace jet

// Settings of `flatmobius_figures` (PNG figures with transparent background).
namespace figures {

// Output image size in pixels and supersampling factor per axis
// (supersample^2 samples per pixel; the alpha channel stores the coverage).
inline constexpr int width = 2400;
inline constexpr int height = 1800;
inline constexpr int supersample = 3;

// Camera: rotation about the x axis, then about the z axis (radians), like the
// viewer. All full views share the framing computed from the initial band.
inline constexpr double tilt = -0.95;
inline constexpr double spin = 0.55;
// Empty border around the band, as a fraction of the image size.
inline constexpr double margin = 0.05;

// Base color of the surface (sRGB, 0..1).
inline constexpr std::array<double, 3> color = {0.30, 0.56, 0.82};

// Single corrugations psi_0..psi_3 of the initial band (one figure each):
// fraction rho of the initial defect and frequencies N_j (N_3 half-integer).
inline constexpr double phase_rho = 0.1;
inline constexpr std::array<double, 4> phase_frequencies = {16.0, 16.0, 16.0, 16.5};
// Grid samples per period of the corrugation (>= 16 recommended).
inline constexpr int samples_per_period = 32;

// Jet stage (namespace jet above): full view after the four waves, then
// nested zooms centered at zoom_center = (u, v), viewed from zoom_tilt /
// zoom_spin relative to the tangent plane. Zoom l shows a square of physical
// side cascade_start / cascade_factor^(l - 1), down to cascade_last_ripples
// ripples of the last wave; each image outlines the square of the next zoom
// (outline_width pixels). A wave is drawn once its ripples span
// cascade_min_pixels (full_min_pixels on the full view; finer waves are
// sub-pixel and left out), meshed with cascade_samples_per_period intervals
// per ripple.
inline constexpr std::array<double, 2> zoom_center = {0.37, 0.75};
inline constexpr double zoom_tilt = -0.9;
inline constexpr double zoom_spin = 0.5;
inline constexpr double cascade_start = 0.03;
inline constexpr double cascade_factor = 12.0;
inline constexpr double full_min_pixels = 6.0;
inline constexpr double outline_width = 5.0;
// Inside a curl of a wave, the next squares can be hidden from every side:
// the center is then moved by k / center_candidates periods of the second
// wave (k < center_candidates) until every square shows visible_pixels
// pixels on a quarter-size preview.
inline constexpr int center_candidates = 8;
inline constexpr long visible_pixels = 100;
inline constexpr double cascade_last_ripples = 10.0;
inline constexpr double cascade_min_pixels = 24.0;
inline constexpr int cascade_samples_per_period = 12;
inline constexpr int cascade_min_intervals = 256;
inline constexpr int cascade_max_intervals = 4096;

// PLY export for the web (figures/ply): lighter meshes than the PNG ones.
// A zoom is meshed with ply_samples_per_period intervals per ripple, clamped
// to [ply_min_intervals, ply_max_intervals] per direction; the full band
// with ply_full_samples_per_period along v and at least ply_full_intervals_u
// across. The squares are drawn as bands of width ply_outline_width (fraction
// of the largest extent of the mesh) laid on both sides of the surface.
inline constexpr int ply_samples_per_period = 16;
inline constexpr int ply_min_intervals = 96;
inline constexpr int ply_max_intervals = 384;
inline constexpr int ply_full_samples_per_period = 5;
inline constexpr int ply_full_intervals_u = 24;
inline constexpr double ply_outline_width = 0.004;

} // namespace figures

} // namespace configuration

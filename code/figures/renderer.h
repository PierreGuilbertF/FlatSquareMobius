#pragma once

#include <array>
#include <cstdint>
#include <vector>

struct Float3 {
  float x, y, z;
};

// Structured mesh over the parameter square: (nu + 1) * (nv + 1) vertices, u
// fastest. Each cell (i, j) is split into the triangles (a, b, c) and
// (b, d, c) with a = (i, j), b = (i + 1, j), c = (i, j + 1), d = (i + 1, j + 1).
// Normals are unit vectors; the sign is irrelevant (surfaces are shaded on
// both sides, which a Mobius band requires).
struct GridMesh {
  int nu = 0, nv = 0;
  std::vector<Float3> position;
  std::vector<Float3> normal;
};

// Orthographic camera looking down the -z axis of the camera frame.
struct Camera {
  std::array<float, 9> rotation; // row-major, world -> camera
  float center_x, center_y;      // projected center, camera units
  float scale;                   // output pixels per world unit
};

// Rotation about x by `tilt` after rotation about z by `spin`, scaled and
// centered so that all meshes fit in width x height with the given margin.
Camera FitCamera(const std::vector<const GridMesh *> &meshes, double tilt, double spin,
                 int width, int height, double margin);
// Same, with `base` (row-major, world -> local frame) applied first.
Camera FitCamera(const std::vector<const GridMesh *> &meshes, const std::array<double, 9> &base,
                 double tilt, double spin, int width, int height, double margin);

// Rectangle {i0, i1, j0, j1} in fractions of the grid (i along nu, j along
// nv), drawn `width` output pixels wide across its sides.
struct Outline {
  std::array<double, 4> box;
  double width;
};

struct RenderSettings {
  int width = 1200, height = 900;
  int supersample = 3;
  std::array<double, 3> color = {0.30, 0.56, 0.82}; // sRGB
  // Rectangles drawn on the surface (hidden where the surface hides them).
  std::vector<Outline> outlines;
  // sRGB colors of the sides i = i0, i1 and of the sides j = j0, j1.
  std::array<std::array<double, 3>, 2> outline_colors = {{{0.88, 0.12, 0.10},
                                                          {0.10, 0.70, 0.22}}};
};

// Returns width * height RGBA bytes (straight alpha, top row first). Pixels
// not covered by the surface are fully transparent; edge pixels carry the
// fraction of covered samples in the alpha channel.
std::vector<uint8_t> Render(const GridMesh &mesh, const Camera &camera,
                            const RenderSettings &settings);

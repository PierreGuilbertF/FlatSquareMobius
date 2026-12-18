// flatmobius_figures: renders the figures of the article as PNG files (transparent
// background) and PLY meshes for a web viewer.
//
//   flatmobius_figures [output_dir] [--only initial|phases|stage|ply]
//                      [--width L] [--radius R] [--margin DELTA] [--order 3012]
//                      [--first-frequency N --ratio r | --frequencies N0,N1,N2,N3]
//
// The options override the band and the stage of configuration.h. Existing files in
// output_dir are overwritten. stage_zooms.json indexes the zoom levels.

#include "configuration.h"
#include "corrugation.h"
#include "differential.h"
#include "geometry.h"
#include "image_png.h"
#include "mobius.h"
#include "parallel.h"
#include "phase.h"
#include "renderer.h"
#include "stage_point.h"

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double Seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// Builds a renderable mesh from grid points (u fastest, rows from v = 0 to 1).
// Normals come from the fourth-order Jacobean, which handles the free edges
// and the half-twist seam; their sign flips across the seam, which the
// two-sided shading takes care of.
GridMesh MeshFromPoints(const std::vector<Eigen::Vector3d> &points, int nu, int nv) {
  GridMesh mesh;
  mesh.nu = nu;
  mesh.nv = nv;
  mesh.position.resize(points.size());
  mesh.normal.resize(points.size());
  const SurfaceEvaluator sample = [&](double u, double v) {
    return points[size_t(std::lround(v * nv)) * (nu + 1) + std::lround(u * nu)];
  };
  ParallelFor(size_t(nv) + 1, [&](size_t j, size_t) {
    for (int i = 0; i <= nu; ++i) {
      const size_t index = j * (nu + 1) + i;
      const auto J = NumericalJacobean(sample, i, int(j), nu, nv);
      const Eigen::Vector3d n = J.col(0).cross(J.col(1)).normalized();
      const Eigen::Vector3d &p = points[index];
      mesh.position[index] = {float(p.x()), float(p.y()), float(p.z())};
      mesh.normal[index] = {float(n.x()), float(n.y()), float(n.z())};
    }
  }, 1);
  return mesh;
}

// Band and stage settings: configuration.h, overridden by the command line.
struct Setup {
  double width = configuration::mobius_width;
  double radius = configuration::mobius_radius;
  double margin = configuration::jet::margin;
  std::array<int, 4> order = configuration::jet::order;
  std::array<double, 4> frequencies = configuration::jet::frequencies;
  // Zooms stop once the last wave has fewer ripples than this across the square.
  double last_ripples = configuration::figures::cascade_last_ripples;
};
Setup g_setup;

Mobius InitialBand() {
  return Mobius(g_setup.width, g_setup.radius);
}

GridMesh InitialMesh() {
  const Mobius mobius = InitialBand();
  const int nu = 64, nv = 768;
  std::vector<Eigen::Vector3d> points((nu + 1) * (nv + 1));
  ParallelFor(size_t(nv) + 1, [&](size_t j, size_t) {
    for (int i = 0; i <= nu; ++i)
      points[j * (nu + 1) + i] = mobius.Evaluate(double(i) / nu, double(j) / nv);
  }, 1);
  return MeshFromPoints(points, nu, nv);
}

// Stage made of the single corrugation psi_j, applied to the initial band.
stage_point::Parameters SinglePhaseParameters(int j) {
  namespace fig = configuration::figures;
  stage_point::Parameters P{fig::phase_rho, {}, configuration::phase_s,
                            g_setup.width, g_setup.radius};
  P.order[0] = j;
  P.frequency[0] = fig::phase_frequencies[j];
  int slot = 1;
  for (int other = 0; other < 4; ++other)
    if (other != j) {
      P.order[slot] = other;
      P.frequency[slot++] = fig::phase_frequencies[other];
    }
  return P;
}

stage_point::Parameters JetParameters() {
  stage_point::Parameters P{configuration::jet::rho, {}, configuration::phase_s,
                            g_setup.width, g_setup.radius};
  P.margin = g_setup.margin;
  for (int k = 0; k < 4; ++k) {
    P.frequency[k] = g_setup.frequencies[k];
    P.order[k] = g_setup.order[k];
  }
  return P;
}

stage_point::PointSample EvaluateJet(const stage_point::Parameters &P, double u, double v) {
  stage_point::PointSample sample;
  if (!stage_point::EvaluatePoint(P, u, v, sample))
    throw std::domain_error("The stage left the admissible region at a sample");
  return sample;
}

Eigen::Vector3d Vector(const double x[3]) { return {x[0], x[1], x[2]}; }

// Grid of surface k (0 = initial band, k = after wave k) over [u0, u1] x [v0, v1],
// with exact normals. Positions are relative to `origin`, so tiny windows keep
// their precision in single precision.
GridMesh StageMesh(const stage_point::Parameters &P, int k, int nu, int nv, double u0, double u1,
                   double v0, double v1, const Eigen::Vector3d &origin) {
  GridMesh mesh;
  mesh.nu = nu;
  mesh.nv = nv;
  mesh.position.resize(size_t(nu + 1) * (nv + 1));
  mesh.normal.resize(mesh.position.size());
  ParallelFor(size_t(nv) + 1, [&](size_t j, size_t) {
    const double v = v0 + (v1 - v0) * double(j) / nv;
    for (int i = 0; i <= nu; ++i) {
      const auto &x = EvaluateJet(P, u0 + (u1 - u0) * double(i) / nu, v).surface[k];
      const Eigen::Vector3d p = Vector(x.position) - origin;
      const Eigen::Vector3d n = Vector(x.ju).cross(Vector(x.jv)).normalized();
      const size_t index = j * (nu + 1) + i;
      mesh.position[index] = {float(p.x()), float(p.y()), float(p.z())};
      mesh.normal[index] = {float(n.x()), float(n.y()), float(n.z())};
    }
  }, 1);
  return mesh;
}

// ---------------------------------------------------------------------------
// PLY export
// ---------------------------------------------------------------------------

struct PlyMesh {
  std::vector<float> position, normal;
  std::vector<uint8_t> color;
  std::vector<uint32_t> triangle;
  size_t Vertices() const { return position.size() / 3; }
};

// Maps world coordinates to PLY ones: camera rotation of the PNG, then centered
// and scaled so the mesh has extent 2.
struct PlyFrame {
  Eigen::Matrix3d rotation;
  Eigen::Vector3d center;
  double scale = 1.0, extent = 1.0; // extent in world units
  Eigen::Vector3d Position(const Eigen::Vector3d &p) const { return scale * (rotation * p - center); }
  Eigen::Vector3d Direction(const Eigen::Vector3d &d) const { return rotation * d; }
};

PlyFrame MakePlyFrame(const GridMesh &mesh, const std::array<float, 9> &rotation) {
  PlyFrame frame;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      frame.rotation(r, c) = rotation[3 * r + c];
  Eigen::Vector3d low = Eigen::Vector3d::Constant(std::numeric_limits<double>::max()),
                  high = Eigen::Vector3d::Constant(std::numeric_limits<double>::lowest());
  for (const Float3 &p : mesh.position) {
    const Eigen::Vector3d q = frame.rotation * Eigen::Vector3d(p.x, p.y, p.z);
    low = low.cwiseMin(q);
    high = high.cwiseMax(q);
  }
  frame.center = 0.5 * (low + high);
  frame.extent = (high - low).maxCoeff();
  frame.scale = 2.0 / frame.extent;
  return frame;
}

void PushVertex(PlyMesh &ply, const PlyFrame &frame, const Eigen::Vector3d &position,
                const Eigen::Vector3d &normal, const std::array<uint8_t, 3> &color) {
  const Eigen::Vector3d p = frame.Position(position), n = frame.Direction(normal);
  for (int c = 0; c < 3; ++c) {
    ply.position.push_back(float(p[c]));
    ply.normal.push_back(float(n[c]));
    ply.color.push_back(color[c]);
  }
}

void AddGrid(PlyMesh &ply, const GridMesh &mesh, const PlyFrame &frame,
             const std::array<uint8_t, 3> &color) {
  const uint32_t base = uint32_t(ply.Vertices());
  for (size_t i = 0; i < mesh.position.size(); ++i) {
    const Float3 p = mesh.position[i], n = mesh.normal[i];
    PushVertex(ply, frame, {p.x, p.y, p.z}, {n.x, n.y, n.z}, color);
  }
  const uint32_t stride = uint32_t(mesh.nu) + 1;
  for (int j = 0; j < mesh.nv; ++j)
    for (int i = 0; i < mesh.nu; ++i) {
      const uint32_t a = base + uint32_t(j) * stride + i, b = a + 1, c = a + stride, d = c + 1;
      for (uint32_t v : {a, b, c, b, d, c})
        ply.triangle.push_back(v);
    }
}

// Ribbon of half-width `half` along a curve, offset by +/- offset along the normal
// so that it is visible from both sides.
void AddStrip(PlyMesh &ply, const PlyFrame &frame, const std::vector<Eigen::Vector3d> &point,
              const std::vector<Eigen::Vector3d> &normal, const std::vector<Eigen::Vector3d> &tangent,
              double half, double offset, const std::array<uint8_t, 3> &color) {
  for (int side = 0; side < 2; ++side) {
    const double sign = side == 0 ? 1.0 : -1.0;
    const uint32_t base = uint32_t(ply.Vertices());
    for (size_t i = 0; i < point.size(); ++i) {
      const Eigen::Vector3d width = normal[i].cross(tangent[i]);
      const Eigen::Vector3d center = point[i] + sign * offset * normal[i];
      PushVertex(ply, frame, center - half * width, sign * normal[i], color);
      PushVertex(ply, frame, center + half * width, sign * normal[i], color);
    }
    for (uint32_t i = 0; i + 1 < point.size(); ++i) {
      const uint32_t a = base + 2 * i, b = a + 1, c = a + 2, d = a + 3;
      // (a, c, b) and (b, c, d) face +normal; reversed on the back copy.
      const uint32_t front[6] = {a, c, b, b, c, d};
      for (int k = 0; k < 6; ++k)
        ply.triangle.push_back(side == 0 ? front[k] : front[(k / 3) * 3 + (2 - k % 3)]);
    }
  }
}

void WritePly(const std::filesystem::path &path, const PlyMesh &ply,
              const std::vector<std::string> &comments) {
  std::ofstream out(path, std::ios::binary);
  if (!out)
    throw std::runtime_error("Cannot write " + path.string());
  out << "ply\nformat binary_little_endian 1.0\n";
  for (const std::string &comment : comments)
    out << "comment " << comment << '\n';
  out << "element vertex " << ply.Vertices() << "\nproperty float x\nproperty float y\n"
      << "property float z\nproperty float nx\nproperty float ny\nproperty float nz\n"
      << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
      << "element face " << ply.triangle.size() / 3
      << "\nproperty list uchar uint vertex_indices\nend_header\n";
  for (size_t i = 0; i < ply.Vertices(); ++i) {
    out.write(reinterpret_cast<const char *>(&ply.position[3 * i]), 12);
    out.write(reinterpret_cast<const char *>(&ply.normal[3 * i]), 12);
    out.write(reinterpret_cast<const char *>(&ply.color[3 * i]), 3);
  }
  for (size_t t = 0; t < ply.triangle.size(); t += 3) {
    const uint8_t count = 3;
    out.write(reinterpret_cast<const char *>(&count), 1);
    out.write(reinterpret_cast<const char *>(&ply.triangle[t]), 12);
  }
}

#ifndef FLATMOBIUS_FIGURES_DIR
#define FLATMOBIUS_FIGURES_DIR "figures"
#endif

struct Options {
  std::filesystem::path directory = FLATMOBIUS_FIGURES_DIR;
  std::string only; // empty = everything
  bool png = true, ply = true;
};

class Figures {
public:
  explicit Figures(const Options &options) : options_(options) {
    std::filesystem::create_directories(options_.directory);
    settings_.width = configuration::figures::width;
    settings_.height = configuration::figures::height;
    settings_.supersample = configuration::figures::supersample;
    settings_.color = configuration::figures::color;

    // All full views share this framing.
    initial_ = InitialMesh();
    camera_ = FitCamera({&initial_}, configuration::figures::tilt, configuration::figures::spin,
                        settings_.width, settings_.height, configuration::figures::margin);
  }

  void Save(const GridMesh &mesh, const std::string &name) { Save(mesh, name, camera_); }

  void Save(const GridMesh &mesh, const std::string &name, const Camera &camera) {
    Save(mesh, name, camera, settings_);
  }

  void Save(const GridMesh &mesh, const std::string &name, const Camera &camera,
            const RenderSettings &settings) {
    const auto start = Clock::now();
    const auto image = Render(mesh, camera, settings);
    const auto path = (options_.directory / (name + ".png")).string();
    WritePng(path, settings.width, settings.height, image);
    std::cout << "  " << path << "  (" << mesh.nu << " x " << mesh.nv << " cells, render "
              << Seconds(start) << " s)\n";
  }

  void Initial() { Save(initial_, "initial"); }

  void Phases() {
    std::cout << "Single corrugations: rho = " << configuration::figures::phase_rho << '\n';
    // Refine the grid along the oscillation direction.
    for (int j = 0; j < 4; ++j) {
      const auto start = Clock::now();
      const int resolved = int(std::ceil(configuration::figures::samples_per_period *
                                         configuration::figures::phase_frequencies[j]));
      const int nu = j == 3 ? 192 : resolved;
      const int nv = j == 3 ? resolved : 3 * resolved;
      const GridMesh mesh = StageMesh(SinglePhaseParameters(j), 1, nu, nv, 0.0, 1.0, 0.0, 1.0,
                                      Eigen::Vector3d::Zero());
      std::cout << "psi" << j << ": N = " << configuration::figures::phase_frequencies[j]
                << ", geometry " << Seconds(start) << " s\n";
      Save(mesh, "psi" + std::to_string(j));
    }
  }

  void Stage() {
    namespace fig = configuration::figures;
    const stage_point::Parameters P = JetParameters();
    std::cout << "Stage: rho = " << P.rho << ", margin = " << P.margin << ", waves";
    for (int k = 0; k < 4; ++k)
      std::cout << " psi" << P.order[k] << " (N = " << P.frequency[k] << ")";
    std::cout << '\n';
    // Remove the files of the former grid stage.
    for (int k = 1; k <= 4; ++k)
      std::filesystem::remove(options_.directory / ("stage_" + std::to_string(k) + ".png"));

    // Gradient of the phase of wave k (1-based).
    auto gradient = [&](int k, double v) {
      const int j = P.order[k - 1];
      return j == 3 ? Eigen::Vector2d(0.0, 1.0)
                    : Eigen::Vector2d(1.0, P.s * std::cos(M_PI * v + 2.0 * M_PI * j / 3.0));
    };
    // Camera in the tangent frame (d/du, normal x d/du, normal); `flip` views from -normal.
    auto camera = [&](const GridMesh &mesh, const stage_point::SurfaceSample &x, bool flip) {
      const Eigen::Vector3d e1 = Vector(x.ju).normalized();
      const Eigen::Vector3d normal = (flip ? -1.0 : 1.0) * e1.cross(Vector(x.jv)).normalized();
      const Eigen::Vector3d e2 = normal.cross(e1);
      const std::array<double, 9> frame = {e1.x(), e1.y(), e1.z(), e2.x(), e2.y(), e2.z(),
                                           normal.x(), normal.y(), normal.z()};
      return FitCamera({&mesh}, frame, fig::zoom_tilt, fig::zoom_spin, settings_.width,
                       settings_.height, fig::margin);
    };

    // Zoom levels: squares of side sigma, divided by cascade_factor per level.
    // Waves finer than a pixel are left out; waves longer than the square only bend it.
    struct Level {
      double sigma, u0, du, v0, dv;
      int smooth, shown, intervals[2];
      double ripples[5], most[2]; // most: ripples across the square, per axis
      GridMesh mesh;
      Camera camera;
      RenderSettings settings;
    };
    struct Plan {
      double u, v;
      stage_point::PointSample center;
      double periods[5];
      std::vector<Level> levels;
      long visible; // fewest preview pixels of a square, over the levels
    };
    // Outlines the square of `next` on a mesh; `border` also outlines the mesh itself.
    auto outlined = [&](const Level *next, double u0, double du, double v0, double dv,
                        bool border) {
      RenderSettings settings = settings_;
      if (next)
        settings.outlines.push_back({{(next->u0 - u0) / du, (next->u0 + next->du - u0) / du,
                                      (next->v0 - v0) / dv, (next->v0 + next->dv - v0) / dv},
                                     fig::outline_width});
      // Only the inner half of the border lies on the mesh.
      if (border) settings.outlines.push_back({{0.0, 1.0, 0.0, 1.0}, 2.0 * fig::outline_width});
      return settings;
    };
    // Writes ply/<name>.ply: the mesh of surface k, with the outlines as bands
    // (u = const red, v = const green).
    std::filesystem::create_directories(options_.directory / "ply");
    auto ExportPly = [&](const std::string &name, const stage_point::Parameters &Q,
                         const GridMesh &mesh, const std::array<float, 9> &rotation, int k,
                         const Eigen::Vector3d &origin, double u0, double du, double v0, double dv,
                         const Level *next, bool border) {
      PlyMesh ply;
      const PlyFrame frame = MakePlyFrame(mesh, rotation);
      const auto byte = [](double c) { return uint8_t(std::lround(255.0 * c)); };
      AddGrid(ply, mesh, frame,
              {byte(fig::color[0]), byte(fig::color[1]), byte(fig::color[2])});
      const double half = fig::ply_outline_width * frame.extent, offset = 1.5 * half;
      const auto &colors = settings_.outline_colors;
      const std::array<uint8_t, 3> red = {byte(colors[0][0]), byte(colors[0][1]), byte(colors[0][2])},
                                   green = {byte(colors[1][0]), byte(colors[1][1]),
                                            byte(colors[1][2])};
      // Side of the parameter square with m intervals, on surface k.
      auto side = [&](double ua, double va, double ub, double vb, int m,
                      const std::array<uint8_t, 3> &color) {
        std::vector<Eigen::Vector3d> point, normal, tangent;
        for (int i = 0; i <= m; ++i) {
          const double s = double(i) / m;
          const auto &x = EvaluateJet(Q, ua + s * (ub - ua), va + s * (vb - va)).surface[k];
          const Eigen::Vector3d n = Vector(x.ju).cross(Vector(x.jv)).normalized();
          const Eigen::Vector3d tau = Vector(x.ju) * (ub - ua) + Vector(x.jv) * (vb - va);
          point.push_back(Vector(x.position) - origin);
          normal.push_back(n);
          tangent.push_back(tau.normalized());
        }
        AddStrip(ply, frame, point, normal, tangent, half, offset, color);
      };
      auto rectangle = [&](double ua, double ub, double va, double vb) {
        const int mv = std::max(32, int(std::ceil(2.0 * mesh.nv * (vb - va) / dv)));
        const int mu = std::max(32, int(std::ceil(2.0 * mesh.nu * (ub - ua) / du)));
        side(ua, va, ua, vb, mv, red);
        side(ub, va, ub, vb, mv, red);
        side(ua, va, ub, va, mu, green);
        side(ua, vb, ub, vb, mu, green);
      };
      if (next) rectangle(next->u0, next->u0 + next->du, next->v0, next->v0 + next->dv);
      if (border) rectangle(u0, u0 + du, v0, v0 + dv);
      const auto path = options_.directory / "ply" / (name + ".ply");
      const auto number = [](double x) {
        std::ostringstream out;
        out << std::setprecision(15) << x;
        return out.str();
      };
      WritePly(path, ply,
               {"Flat Mobius band, one corrugation stage (rho = " + number(Q.rho) +
                    ", margin = " + number(Q.margin) + "), surface after wave " +
                    std::to_string(k) + " of 4",
                "parameter window u in [" + number(u0) + ", " + number(u0 + du) + "], v in [" +
                    number(v0) + ", " + number(v0 + dv) + "]",
                "1 unit = " + number(frame.extent / 2.0) +
                    " surface units; default view is that of the PNG",
                "red bands: u = const, green bands: v = const"});
      std::cout << "  " << path.string() << "  (" << mesh.nu << " x " << mesh.nv << " cells, "
                << ply.Vertices() << " vertices, " << ply.triangle.size() / 3 << " triangles, "
                << std::filesystem::file_size(path) / 1024 << " kB)\n";
    };
    auto plan = [&](double uc, double vc) {
      Plan result{uc, vc, EvaluateJet(P, uc, vc)};
      // Physical period of wave k at the center: 1 / (N |grad psi|), in the metric before the wave.
      for (int k = 1; k <= 4; ++k) {
        const auto &before = result.center.surface[k - 1];
        Eigen::Matrix2d g;
        g << Vector(before.ju).squaredNorm(), Vector(before.ju).dot(Vector(before.jv)),
            Vector(before.ju).dot(Vector(before.jv)), Vector(before.jv).squaredNorm();
        const Eigen::Vector2d d = gradient(k, vc);
        result.periods[k] = 1.0 / (P.frequency[k - 1] * std::sqrt(d.dot(g.inverse() * d)));
      }
      auto &levels = result.levels;
      for (double sigma = fig::cascade_start;; sigma /= fig::cascade_factor) {
        Level level{sigma};
        level.smooth = 0;
        for (int k = 1; k <= 4; ++k)
          if (result.periods[k] > sigma) level.smooth = k;
        const auto &reference = result.center.surface[level.smooth];
        level.du = std::min(1.0, sigma / Vector(reference.ju).norm());
        level.dv = std::min(1.0, sigma / Vector(reference.jv).norm());
        level.u0 = std::clamp(uc - 0.5 * level.du, 0.0, 1.0 - level.du);
        level.v0 = std::clamp(vc - 0.5 * level.dv, 0.0, 1.0 - level.dv);
        // Ripples of each wave across the square, counted in the parameters.
        double ripples[5][2] = {};
        level.shown = 0;
        for (int k = 1; k <= 4; ++k) {
          for (int axis = 0; axis < 2; ++axis)
            ripples[k][axis] = P.frequency[k - 1] * std::abs(gradient(k, vc)[axis]) *
                               (axis == 0 ? level.du : level.dv);
          level.ripples[k] = std::max(ripples[k][0], ripples[k][1]);
          if (settings_.width / level.ripples[k] >= fig::cascade_min_pixels) level.shown = k;
        }
        if (level.ripples[4] < g_setup.last_ripples) break;
        for (int axis = 0; axis < 2; ++axis) {
          double most = 1.0;
          for (int k = 1; k <= level.shown; ++k) most = std::max(most, ripples[k][axis]);
          level.most[axis] = most;
          level.intervals[axis] =
              std::clamp(int(std::ceil(fig::cascade_samples_per_period * most)),
                         fig::cascade_min_intervals, fig::cascade_max_intervals);
        }
        level.mesh = StageMesh(P, level.shown, level.intervals[0], level.intervals[1], level.u0,
                               level.u0 + level.du, level.v0, level.v0 + level.dv,
                               Vector(result.center.surface[level.shown].position));
        levels.push_back(std::move(level));
      }
      // A fold can hide the next square: keep the camera that shows most of it on a preview.
      result.visible = std::numeric_limits<long>::max();
      for (size_t l = 0; l < levels.size(); ++l) {
        Level &level = levels[l];
        const Level *next = l + 1 < levels.size() ? &levels[l + 1] : nullptr;
        level.settings = outlined(next, level.u0, level.du, level.v0, level.dv, true);
        level.camera = camera(level.mesh, result.center.surface[level.smooth], false);
        if (!next) continue;
        RenderSettings preview = outlined(next, level.u0, level.du, level.v0, level.dv, false);
        preview.width = settings_.width / 4;
        preview.height = settings_.height / 4;
        preview.supersample = 1;
        preview.outlines[0].width = std::max(1.0, fig::selection_outline_width / 4);
        long most = -1;
        for (int frame : {level.smooth, level.shown})
          for (bool flip : {false, true}) {
            const Camera candidate = camera(level.mesh, result.center.surface[frame], flip);
            Camera small = candidate;
            small.scale /= 4;
            const auto image = Render(level.mesh, small, preview);
            long marked = 0;
            for (size_t p = 0; p < image.size(); p += 4)
              marked += image[p + 3] > 0 && std::max(image[p], image[p + 1]) > image[p + 2] + 40;
            if (marked > most) {
              most = marked;
              level.camera = candidate;
            }
          }
        result.visible = std::min(result.visible, most);
      }
      return result;
    };

    // Move the center slightly until every square is visible.
    auto start = Clock::now();
    Plan best{};
    best.visible = -1;
    for (int t = 0; t < fig::center_candidates; ++t) {
      Plan candidate = plan(fig::zoom_center[0] + t / (fig::center_candidates * P.frequency[1]),
                            fig::zoom_center[1]);
      std::cout << "center (" << candidate.u << ", " << candidate.v << "): smallest square "
                << candidate.visible << " preview pixels\n";
      if (candidate.visible > best.visible) best = std::move(candidate);
      if (best.visible >= fig::visible_pixels) break;
    }
    std::cout << "zoom center (" << best.u << ", " << best.v << "), plan " << Seconds(start)
              << " s; physical periods:";
    for (int k = 1; k <= 4; ++k) std::cout << " psi" << P.order[k - 1] << " " << best.periods[k];
    std::cout << '\n';

    // Full view with the square of the first zoom.
    int full_shown = 0;
    {
      start = Clock::now();
      int shown = 0;
      for (int k = 1; k <= 4; ++k)
        if (best.periods[k] * camera_.scale >= fig::full_min_pixels) shown = k;
      full_shown = shown;
      double ripples[2] = {1.0, 1.0};
      for (int k = 1; k <= shown; ++k) {
        const bool longitudinal = P.order[k - 1] == 3;
        ripples[0] = std::max(ripples[0], longitudinal ? 0.0 : P.frequency[k - 1]);
        ripples[1] = std::max(ripples[1], (longitudinal ? 1.0 : P.s) * P.frequency[k - 1]);
      }
      const int nu = std::clamp(int(std::ceil(fig::cascade_samples_per_period * ripples[0])),
                                128, fig::cascade_max_intervals);
      const int nv = std::clamp(int(std::ceil(fig::cascade_samples_per_period * ripples[1])),
                                768, 2 * fig::cascade_max_intervals);
      const GridMesh full = StageMesh(P, shown, nu, nv, 0.0, 1.0, 0.0, 1.0, Eigen::Vector3d::Zero());
      std::cout << "full view: waves";
      for (int k = 1; k <= shown; ++k) std::cout << " psi" << P.order[k - 1];
      std::cout << ", geometry " << Seconds(start) << " s\n";
      if (options_.png)
        Save(full, "stage", camera_,
             outlined(best.levels.empty() ? nullptr : &best.levels[0], 0.0, 1.0, 0.0, 1.0, false));
      if (options_.ply) {
        const int ply_nu = std::clamp(int(std::ceil(fig::ply_full_samples_per_period * ripples[0])),
                                      fig::ply_full_intervals_u, fig::ply_max_intervals);
        const int ply_nv = std::clamp(int(std::ceil(fig::ply_full_samples_per_period * ripples[1])),
                                      fig::ply_min_intervals, 4096);
        const GridMesh light =
            StageMesh(P, shown, ply_nu, ply_nv, 0.0, 1.0, 0.0, 1.0, Eigen::Vector3d::Zero());
        ExportPly("stage", P, light, camera_.rotation, shown, Eigen::Vector3d::Zero(), 0.0, 1.0, 0.0,
                  1.0, best.levels.empty() ? nullptr : &best.levels[0], false);
      }
    }

    for (const auto &entry : std::filesystem::directory_iterator(options_.directory)) {
      const std::string name = entry.path().filename().string();
      if (options_.png && (name.rfind("stage_zoom_", 0) == 0 || name.rfind("stage_detail_", 0) == 0 ||
                           name.rfind("stage_cascade_", 0) == 0))
        std::filesystem::remove(entry.path());
    }
    if (options_.ply)
      for (const auto &entry : std::filesystem::directory_iterator(options_.directory / "ply"))
        if (entry.path().filename().string().rfind("stage_zoom_", 0) == 0)
          std::filesystem::remove(entry.path());
    for (size_t l = 0; l < best.levels.size(); ++l) {
      const Level &level = best.levels[l];
      std::cout << "zoom " << l + 1 << ": side " << level.sigma << ", waves";
      for (int k = 1; k <= level.shown; ++k)
        std::cout << " psi" << P.order[k - 1] << " (" << level.ripples[k] << " ripples)";
      std::cout << '\n';
      char name[32];
      std::snprintf(name, sizeof(name), "stage_zoom_%02zu", l + 1);
      if (options_.png)
        Save(level.mesh, name, level.camera, level.settings);
      if (options_.ply) {
        const int ply_nu = std::clamp(int(std::ceil(fig::ply_samples_per_period * level.most[0])),
                                      fig::ply_min_intervals, fig::ply_max_intervals);
        const int ply_nv = std::clamp(int(std::ceil(fig::ply_samples_per_period * level.most[1])),
                                      fig::ply_min_intervals, fig::ply_max_intervals);
        const Eigen::Vector3d origin = Vector(best.center.surface[level.shown].position);
        const GridMesh light = StageMesh(P, level.shown, ply_nu, ply_nv, level.u0,
                                         level.u0 + level.du, level.v0, level.v0 + level.dv, origin);
        ExportPly(name, P, light, level.camera.rotation, level.shown, origin, level.u0, level.du,
                  level.v0, level.dv, l + 1 < best.levels.size() ? &best.levels[l + 1] : nullptr,
                  true);
      }
    }
    WriteZoomIndex(P, best.u, best.v, best.periods, full_shown, best.levels.size(),
                   [&](size_t l, double &sigma, double window[4], int &smooth, int &shown,
                       const double *&ripples) {
                     const Level &level = best.levels[l];
                     sigma = level.sigma;
                     window[0] = level.u0;
                     window[1] = level.du;
                     window[2] = level.v0;
                     window[3] = level.dv;
                     smooth = level.smooth;
                     shown = level.shown;
                     ripples = level.ripples;
                   });
  }

  // Writes stage_zooms.json: file names, window and status of each wave per level.
  // Statuses: "corrugation" (visible ripples), "bend" (drawn, too few ripples),
  // "too_fine" (not drawn).
  template <class Fetch>
  void WriteZoomIndex(const stage_point::Parameters &P, double u, double v, const double *periods,
                      int full_shown, size_t levels, Fetch level) {
    namespace fig = configuration::figures;
    const auto path = options_.directory / "stage_zooms.json";
    std::ofstream json(path);
    json << std::setprecision(10);
    auto quote = [](const std::string &s) { return "\"" + s + "\""; };
    auto png = [&](const std::string &name) {
      return options_.png ? ",\n      \"png\": " + quote(name + ".png") : std::string();
    };
    auto ply = [&](const std::string &name) {
      return options_.ply ? ",\n      \"ply\": " + quote("ply/" + name + ".ply") : std::string();
    };
    auto state = [&](int k, int shown, double ripples) {
      if (k > shown) return "too_fine";
      return ripples >= fig::corrugation_min_ripples ? "corrugation" : "bend";
    };
    auto zoom_name = [](size_t l) {
      char name[32];
      std::snprintf(name, sizeof(name), "stage_zoom_%02zu", l);
      return std::string(name);
    };
    auto wave = [&](int k, const char *status, double ripples, double pixels) {
      const int j = P.order[k - 1];
      std::ostringstream out;
      out << std::setprecision(10) << "{\"wave\": " << k << ", \"phase\": \"psi" << j
          << "\", \"frequency\": " << P.frequency[k - 1] << ", \"status\": \"" << status
          << "\", \"ripples_across_square\": " << ripples
          << ", \"pixels_per_ripple\": " << pixels << "}";
      return out.str();
    };

    json << "{\n  \"description\": \"Zoom levels of the stage figures: file names, parameter window "
            "and visibility of each wave (see 'status' in notes)\",\n";
    json << "  \"notes\": {\n"
         << "    \"corrugation\": \"wave drawn with at least " << fig::corrugation_min_ripples
         << " ripples across the square: the corrugation seen at this level\",\n"
         << "    \"bend\": \"wave drawn with fewer ripples across the square: it only bends and "
            "tilts the surface\",\n"
         << "    \"too_fine\": \"ripples below the pixel threshold: wave left out of the figure\",\n"
         << "    \"pixels_per_ripple\": \"zooms: image width divided by the ripples across the "
            "square, a wave is drawn from " << fig::cascade_min_pixels
         << " px; full view: physical period at the center times the camera scale, drawn from "
         << fig::full_min_pixels << " px\",\n"
         << "    \"outlines\": \"red: sides u = const, green: sides v = const; they delimit the "
            "next zoom (and the border of the window on the zooms)\"\n  },\n";
    json << "  \"stage\": {\"rho\": " << P.rho << ", \"margin\": " << P.margin
         << ", \"phase_slope_s\": " << P.s << ", \"band_width_L\": " << g_setup.width
         << ", \"band_radius_R\": " << g_setup.radius << ", \"zoom_center_uv\": [" << u << ", "
         << v << "], \"cascade_factor\": " << fig::cascade_factor << ", \"waves\": [\n";
    for (int k = 1; k <= 4; ++k) {
      const int j = P.order[k - 1];
      json << "    {\"wave\": " << k << ", \"phase\": \"psi" << j
           << "\", \"frequency\": " << P.frequency[k - 1]
           << ", \"physical_period_at_center\": " << periods[k] << ", \"ripples_run_along\": "
           << (j == 3 ? "\"v (along the loop)\"" : "\"u (across the strip, tilted by s)\"") << "}"
           << (k < 4 ? "," : "") << "\n";
    }
    json << "  ]},\n  \"views\": [\n";

    // Full view: ripples over the whole band.
    json << "    {\n      \"level\": 0,\n      \"name\": \"stage\"" << png("stage") << ply("stage")
         << ",\n      \"kind\": \"full view\",\n      \"square_side\": null"
         << ",\n      \"window_u\": [0, 1],\n      \"window_v\": [0, 1]"
         << ",\n      \"outlines_next_zoom\": " << (levels ? quote(zoom_name(1)) : "null")
         << ",\n      \"waves\": [\n";
    for (int k = 1; k <= 4; ++k) {
      // Ripples over [0, 1]: frequency N for every wave.
      const double ripples = P.frequency[k - 1];
      const double pixels = periods[k] * camera_.scale;
      json << "        " << wave(k, state(k, full_shown, ripples), ripples, pixels)
           << (k < 4 ? "," : "") << "\n";
    }
    json << "      ]\n    }";

    for (size_t l = 0; l < levels; ++l) {
      double sigma, window[4];
      int smooth, shown;
      const double *ripples;
      level(l, sigma, window, smooth, shown, ripples);
      const std::string name = zoom_name(l + 1);
      json << ",\n    {\n      \"level\": " << l + 1 << ",\n      \"name\": " << quote(name)
           << png(name) << ply(name) << ",\n      \"kind\": \"zoom\",\n      \"square_side\": "
           << sigma << ",\n      \"window_u\": [" << window[0] << ", " << window[0] + window[1]
           << "],\n      \"window_v\": [" << window[2] << ", " << window[2] + window[3]
           << "],\n      \"outlines_next_zoom\": "
           << (l + 1 < levels ? quote(zoom_name(l + 2)) : "null")
           << ",\n      \"waves_longer_than_the_square\": " << smooth
           << ",\n      \"waves\": [\n";
      for (int k = 1; k <= 4; ++k) {
        const double pixels = ripples[k] > 0 ? settings_.width / ripples[k] : 0.0;
        json << "        " << wave(k, state(k, shown, ripples[k]), ripples[k], pixels)
             << (k < 4 ? "," : "") << "\n";
      }
      json << "      ]\n    }";
    }
    json << "\n  ]\n}\n";
    std::cout << "  " << path.string() << '\n';
  }

  void Run() {
    if (options_.only.empty() || options_.only == "initial")
      Initial();
    if (options_.only.empty() || options_.only == "phases")
      Phases();
    if (options_.only.empty() || options_.only == "stage" || options_.only == "ply")
      Stage();
  }

private:
  Options options_;
  RenderSettings settings_;
  GridMesh initial_;
  Camera camera_{};
};

constexpr const char *kUsage =
    "Usage: flatmobius_figures [output_dir] [--only initial|phases|stage|ply]\n"
    "         [--width L] [--radius R] [--margin DELTA] [--order 3012|0123|...]\n"
    "         [--frequencies N0,N1,N2,N3 | --first-frequency N --ratio r] [--last-ripples K]\n"
    "  --order gives the phase applied by each wave, in order of application.\n"
    "  --first-frequency/--ratio set the frequencies N r^k (k = 0..3) of the waves in order\n"
    "  of application; the wave carrying psi_3 takes the half-integer floor(N r^k) + 1/2.";

std::array<int, 4> ParseOrder(const std::string &text) {
  std::array<int, 4> order{};
  std::array<bool, 4> seen{};
  if (text.size() != 4) throw std::invalid_argument("--order expects a permutation of 0123");
  for (int k = 0; k < 4; ++k) {
    const int j = text[k] - '0';
    if (j < 0 || j > 3 || seen[j])
      throw std::invalid_argument("--order expects a permutation of 0123");
    seen[j] = true;
    order[k] = j;
  }
  return order;
}

Options ParseArguments(int argc, char **argv) {
  Options options;
  double first = 0.0, ratio = 0.0;
  bool explicit_frequencies = false;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    const bool has_value = i + 1 < argc;
    if (argument == "--only" && has_value) {
      options.only = argv[++i];
      if (options.only != "initial" && options.only != "phases" && options.only != "stage" &&
          options.only != "ply")
        throw std::invalid_argument("--only expects initial, phases, stage or ply");
      options.png = options.only != "ply";
    } else if (argument == "--width" && has_value) {
      g_setup.width = std::stod(argv[++i]);
    } else if (argument == "--radius" && has_value) {
      g_setup.radius = std::stod(argv[++i]);
    } else if (argument == "--margin" && has_value) {
      g_setup.margin = std::stod(argv[++i]);
    } else if (argument == "--last-ripples" && has_value) {
      g_setup.last_ripples = std::stod(argv[++i]);
    } else if (argument == "--order" && has_value) {
      g_setup.order = ParseOrder(argv[++i]);
    } else if (argument == "--first-frequency" && has_value) {
      first = std::stod(argv[++i]);
    } else if (argument == "--ratio" && has_value) {
      ratio = std::stod(argv[++i]);
    } else if (argument == "--frequencies" && has_value) {
      std::stringstream list(argv[++i]);
      std::string item;
      for (int k = 0; k < 4; ++k) {
        if (!std::getline(list, item, ','))
          throw std::invalid_argument("--frequencies expects four comma-separated values");
        g_setup.frequencies[k] = std::stod(item);
      }
      explicit_frequencies = true;
    } else if (!argument.empty() && argument[0] != '-') {
      options.directory = argument;
    } else {
      throw std::invalid_argument(kUsage);
    }
  }
  if (first > 0.0 || ratio > 0.0) {
    if (explicit_frequencies || first <= 0.0 || ratio <= 0.0)
      throw std::invalid_argument("--first-frequency and --ratio go together, without --frequencies");
    for (int k = 0; k < 4; ++k) {
      double value = first * std::pow(ratio, k);
      if (g_setup.order[k] == 3) value = std::floor(value) + 0.5;
      g_setup.frequencies[k] = value;
    }
  }
  // psi_3 needs a half-integer frequency.
  for (int k = 0; k < 4; ++k)
    if (g_setup.order[k] == 3 && std::fmod(g_setup.frequencies[k], 1.0) != 0.5)
      throw std::invalid_argument("The wave carrying psi_3 needs a half-integer frequency");
  return options;
}

} // namespace

int main(int argc, char **argv) {
  try {
    Figures(ParseArguments(argc, argv)).Run();
  } catch (const std::exception &error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
  return 0;
}

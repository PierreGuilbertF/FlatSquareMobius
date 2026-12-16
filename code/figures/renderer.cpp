#include "renderer.h"

#include "parallel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

struct V3 {
  float x, y, z;
};
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator*(float s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline float Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 Normalize(V3 a) {
  const float length = std::sqrt(Dot(a, a));
  return length > 1e-20f ? (1.0f / length) * a : V3{0.0f, 0.0f, 1.0f};
}

struct Rgb {
  float r, g, b;
};

float SrgbToLinear(float c) {
  return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}
float LinearToSrgb(float c) {
  c = std::clamp(c, 0.0f, 1.0f);
  return c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

// Soft shoulder instead of a hard clip so highlights keep their shape.
float Shoulder(float c) {
  constexpr float knee = 0.75f, range = 1.0f - knee;
  return c < knee ? c : knee + range * std::tanh((c - knee) / range);
}

// Studio lighting in the camera frame (x right, y up, z towards the viewer):
// a warm key light, a cool fill, a sky/ground hemisphere and a Fresnel rim.
// `n` is the interpolated surface normal in the camera frame.
Rgb Shade(V3 n, const Rgb &albedo) {
  n = Normalize(n);
  if (n.z < 0.0f) // two-sided: always shade the side facing the viewer
    n = (-1.0f) * n;
  const V3 view = {0.0f, 0.0f, 1.0f};
  const V3 key = Normalize({-0.50f, 0.70f, 0.60f});
  const V3 fill = Normalize({0.80f, -0.10f, 0.45f});

  // Wrapped Lambert keeps the terminator soft and avoids black crevices.
  auto wrapped = [](float d, float wrap) { return std::max((d + wrap) / (1.0f + wrap), 0.0f); };
  const float key_diffuse = wrapped(Dot(n, key), 0.30f);
  const float fill_diffuse = wrapped(Dot(n, fill), 0.20f);

  const float up = 0.5f + 0.5f * n.y;
  const Rgb sky = {0.70f, 0.80f, 0.95f}, ground = {0.34f, 0.31f, 0.30f};
  Rgb ambient = {0.40f * (ground.r + up * (sky.r - ground.r)) * 0.9f,
                 0.40f * (ground.g + up * (sky.g - ground.g)) * 0.9f,
                 0.40f * (ground.b + up * (sky.b - ground.b)) * 0.9f};

  Rgb light = {1.05f * key_diffuse * 1.00f + 0.35f * fill_diffuse * 0.60f + ambient.r,
               1.05f * key_diffuse * 0.97f + 0.35f * fill_diffuse * 0.70f + ambient.g,
               1.05f * key_diffuse * 0.92f + 0.35f * fill_diffuse * 0.90f + ambient.b};
  Rgb color = {albedo.r * light.r, albedo.g * light.g, albedo.b * light.b};

  // Blinn-Phong highlights: a tight lobe plus a broad sheen, Fresnel weighted.
  const V3 half_key = Normalize(key + view);
  const float n_h = std::max(Dot(n, half_key), 0.0f);
  const float v_h = std::max(Dot(view, half_key), 0.0f);
  const float fresnel = 0.04f + 0.96f * std::pow(1.0f - v_h, 5.0f);
  const float specular = (0.55f * std::pow(n_h, 90.0f) + 0.10f * std::pow(n_h, 14.0f)) *
                         (0.45f + 4.0f * fresnel);
  const V3 half_fill = Normalize(fill + view);
  const float fill_specular = 0.10f * std::pow(std::max(Dot(n, half_fill), 0.0f), 40.0f);
  color.r += specular * 1.00f + fill_specular * 0.70f;
  color.g += specular * 0.97f + fill_specular * 0.80f;
  color.b += specular * 0.92f + fill_specular * 1.00f;

  // Rim light: grazing surfaces pick up a little sky color.
  const float rim = std::pow(1.0f - n.z, 3.0f) * 0.30f * (0.4f + 0.6f * up);
  color.r += rim * 0.75f;
  color.g += rim * 0.85f;
  color.b += rim * 1.00f;

  return {Shoulder(color.r), Shoulder(color.g), Shoulder(color.b)};
}

constexpr uint32_t kEmpty = 0xFFFFFFFFu;

} // namespace

Camera FitCamera(const std::vector<const GridMesh *> &meshes, double tilt, double spin,
                 int width, int height, double margin) {
  return FitCamera(meshes, {1, 0, 0, 0, 1, 0, 0, 0, 1}, tilt, spin, width, height, margin);
}

Camera FitCamera(const std::vector<const GridMesh *> &meshes, const std::array<double, 9> &base,
                 double tilt, double spin, int width, int height, double margin) {
  const double ct = std::cos(tilt), st = std::sin(tilt);
  const double cs = std::cos(spin), ss = std::sin(spin);
  // R = Rx(tilt) * Rz(spin) * base
  const double rz[3][3] = {{cs, -ss, 0}, {ss, cs, 0}, {0, 0, 1}};
  const double rx[3][3] = {{1, 0, 0}, {0, ct, -st}, {0, st, ct}};
  double rxz[3][3];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      rxz[r][c] = 0.0;
      for (int k = 0; k < 3; ++k)
        rxz[r][c] += rx[r][k] * rz[k][c];
    }
  Camera camera{};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      double value = 0.0;
      for (int k = 0; k < 3; ++k)
        value += rxz[r][k] * base[3 * k + c];
      camera.rotation[3 * r + c] = static_cast<float>(value);
    }

  float min_x = std::numeric_limits<float>::max(), max_x = std::numeric_limits<float>::lowest();
  float min_y = min_x, max_y = max_x;
  for (const GridMesh *mesh : meshes) {
    for (const Float3 &p : mesh->position) {
      const float x = camera.rotation[0] * p.x + camera.rotation[1] * p.y + camera.rotation[2] * p.z;
      const float y = camera.rotation[3] * p.x + camera.rotation[4] * p.y + camera.rotation[5] * p.z;
      min_x = std::min(min_x, x);
      max_x = std::max(max_x, x);
      min_y = std::min(min_y, y);
      max_y = std::max(max_y, y);
    }
  }
  if (!(max_x > min_x && max_y > min_y))
    throw std::invalid_argument("Cannot fit a camera to an empty mesh");
  camera.center_x = 0.5f * (min_x + max_x);
  camera.center_y = 0.5f * (min_y + max_y);
  const double usable = 1.0 - 2.0 * margin;
  camera.scale = static_cast<float>(
      std::min(usable * width / (max_x - min_x), usable * height / (max_y - min_y)));
  return camera;
}

std::vector<uint8_t> Render(const GridMesh &mesh, const Camera &camera,
                            const RenderSettings &settings) {
  const int S = settings.supersample, W = settings.width, H = settings.height;
  if (S < 1 || W < 1 || H < 1 || mesh.nu < 1 || mesh.nv < 1 ||
      mesh.position.size() != size_t(mesh.nu + 1) * (mesh.nv + 1) ||
      mesh.normal.size() != mesh.position.size())
    throw std::invalid_argument("Invalid render input");
  const int SW = W * S, SH = H * S;
  const size_t stride = size_t(mesh.nu) + 1;
  const size_t count = mesh.position.size();
  const auto &R = camera.rotation;

  // Project vertices to sample coordinates; depth is the camera z (larger = nearer).
  std::vector<double> sx(count), sy(count);
  std::vector<float> sz(count);
  std::vector<V3> normal(count);
  ParallelFor(count, [&](size_t i, size_t) {
    const Float3 p = mesh.position[i];
    const float x = R[0] * p.x + R[1] * p.y + R[2] * p.z;
    const float y = R[3] * p.x + R[4] * p.y + R[5] * p.z;
    sz[i] = R[6] * p.x + R[7] * p.y + R[8] * p.z;
    sx[i] = (double(x) - camera.center_x) * camera.scale * S + 0.5 * SW;
    sy[i] = 0.5 * SH - (double(y) - camera.center_y) * camera.scale * S;
    const Float3 n = mesh.normal[i];
    normal[i] = {R[0] * n.x + R[1] * n.y + R[2] * n.z, R[3] * n.x + R[4] * n.y + R[5] * n.z,
                 R[6] * n.x + R[7] * n.y + R[8] * n.z};
  }, 4096);

  auto triangle = [&](uint32_t t, size_t &a, size_t &b, size_t &c) {
    const size_t cell = t >> 1;
    const size_t i = cell % mesh.nu, j = cell / mesh.nu;
    const size_t v00 = j * stride + i;
    if ((t & 1) == 0) {
      a = v00;
      b = v00 + 1;
      c = v00 + stride;
    } else {
      a = v00 + 1;
      b = v00 + 1 + stride;
      c = v00 + stride;
    }
  };

  // Bin triangles by horizontal bands of output rows.
  constexpr int kBandRows = 16;
  const int band_height = kBandRows * S;
  const int bands = (SH + band_height - 1) / band_height;
  const size_t threads = ThreadCount();
  std::vector<std::vector<std::vector<uint32_t>>> bins(
      threads, std::vector<std::vector<uint32_t>>(bands));
  ParallelFor(size_t(mesh.nv), [&](size_t j, size_t thread) {
    for (size_t i = 0; i < size_t(mesh.nu); ++i) {
      for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t t = static_cast<uint32_t>((j * mesh.nu + i) * 2 + half);
        size_t a, b, c;
        triangle(t, a, b, c);
        const double min_x = std::min({sx[a], sx[b], sx[c]});
        const double max_x = std::max({sx[a], sx[b], sx[c]});
        const double min_y = std::min({sy[a], sy[b], sy[c]});
        const double max_y = std::max({sy[a], sy[b], sy[c]});
        if (max_x < 0 || min_x >= SW || max_y < 0 || min_y >= SH)
          continue;
        const int first = std::max(0, int(std::floor(min_y)) / band_height);
        const int last = std::min(bands - 1, int(std::floor(max_y)) / band_height);
        for (int band = first; band <= last; ++band)
          bins[thread][band].push_back(t);
      }
    }
  });

  std::vector<uint8_t> output(size_t(W) * H * 4, 0);
  const Rgb albedo = {SrgbToLinear(float(settings.color[0])), SrgbToLinear(float(settings.color[1])),
                      SrgbToLinear(float(settings.color[2]))};
  Rgb outline_albedo[2];
  for (int side = 0; side < 2; ++side)
    outline_albedo[side] = {SrgbToLinear(float(settings.outline_colors[side][0])),
                            SrgbToLinear(float(settings.outline_colors[side][1])),
                            SrgbToLinear(float(settings.outline_colors[side][2]))};
  // Which sides of the outlines (0: i = i0, i1; 1: j = j0, j1; -1: none) a
  // sample of triangle t with barycentric weights (u1, u2) lies on, within
  // width / 2 output pixels measured with the screen-space gradient of the
  // grid fractions over the triangle.
  auto on_outline = [&](uint32_t t, float u1, float u2) {
    size_t a, b, c;
    triangle(t, a, b, c);
    const double ia = double(a % stride), ja = double(a / stride);
    const double di1 = double(b % stride) - ia, dj1 = double(b / stride) - ja;
    const double di2 = double(c % stride) - ia, dj2 = double(c / stride) - ja;
    const double fi = (ia + u1 * di1 + u2 * di2) / mesh.nu;
    const double fj = (ja + u1 * dj1 + u2 * dj2) / mesh.nv;
    const double e1x = sx[b] - sx[a], e1y = sy[b] - sy[a];
    const double e2x = sx[c] - sx[a], e2y = sy[c] - sy[a];
    const double area = e1x * e2y - e1y * e2x;
    if (std::abs(area) < 1e-12)
      return -1;
    const double dw1_dx = e2y / area, dw1_dy = -e2x / area;
    const double dw2_dx = -e1y / area, dw2_dy = e1x / area;
    // Change of the grid fractions per sample, along i and along j.
    const double gi = std::hypot(di1 * dw1_dx + di2 * dw2_dx, di1 * dw1_dy + di2 * dw2_dy) / mesh.nu;
    const double gj = std::hypot(dj1 * dw1_dx + dj2 * dw2_dx, dj1 * dw1_dy + dj2 * dw2_dy) / mesh.nv;
    for (const Outline &outline : settings.outlines) {
      const auto &box = outline.box;
      const double half = 0.5 * outline.width * S;
      const double ti = half * gi, tj = half * gj;
      const double ni = std::min(std::abs(fi - box[0]), std::abs(fi - box[1]));
      const double nj = std::min(std::abs(fj - box[2]), std::abs(fj - box[3]));
      const bool in_i = fi > box[0] - ti && fi < box[1] + ti;
      const bool in_j = fj > box[2] - tj && fj < box[3] + tj;
      const bool near_i = ni < ti && in_j, near_j = nj < tj && in_i;
      if (near_i && near_j)
        return ni / ti < nj / tj ? 0 : 1;
      if (near_i)
        return 0;
      if (near_j)
        return 1;
    }
    return -1;
  };

  ParallelFor(size_t(bands), [&](size_t band, size_t) {
    const int y_begin = int(band) * band_height;
    const int rows = std::min(band_height, SH - y_begin);
    const size_t samples = size_t(SW) * rows;
    std::vector<float> depth(samples, -std::numeric_limits<float>::infinity());
    std::vector<uint32_t> id(samples, kEmpty);
    std::vector<float> w1(samples), w2(samples);

    for (size_t thread = 0; thread < threads; ++thread) {
      for (uint32_t t : bins[thread][band]) {
        size_t a, b, c;
        triangle(t, a, b, c);
        const double x0 = sx[a], y0 = sy[a];
        const double e1x = sx[b] - x0, e1y = sy[b] - y0;
        const double e2x = sx[c] - x0, e2y = sy[c] - y0;
        const double area = e1x * e2y - e1y * e2x;
        if (std::abs(area) < 1e-12)
          continue;
        const double inverse = 1.0 / area;
        const double min_x = std::min({sx[a], sx[b], sx[c]}), max_x = std::max({sx[a], sx[b], sx[c]});
        const double min_y = std::min({sy[a], sy[b], sy[c]}), max_y = std::max({sy[a], sy[b], sy[c]});
        // Sample centers at (x + 0.5, y + 0.5).
        const int px0 = std::max(0, int(std::ceil(min_x - 0.5)));
        const int px1 = std::min(SW - 1, int(std::floor(max_x - 0.5)));
        const int py0 = std::max(y_begin, int(std::ceil(min_y - 0.5)));
        const int py1 = std::min(y_begin + rows - 1, int(std::floor(max_y - 0.5)));
        if (px0 > px1 || py0 > py1)
          continue;
        // Barycentric weights of vertices b and c; a gets the remainder.
        const double dw1_dx = e2y * inverse, dw1_dy = -e2x * inverse;
        const double dw2_dx = -e1y * inverse, dw2_dy = e1x * inverse;
        const double start_x = px0 + 0.5 - x0;
        constexpr double eps = 1e-9;
        for (int py = py0; py <= py1; ++py) {
          const double dy = py + 0.5 - y0;
          double u1 = start_x * dw1_dx + dy * dw1_dy;
          double u2 = start_x * dw2_dx + dy * dw2_dy;
          size_t index = size_t(py - y_begin) * SW + px0;
          for (int px = px0; px <= px1; ++px, ++index, u1 += dw1_dx, u2 += dw2_dx) {
            const double u0 = 1.0 - u1 - u2;
            if (u0 < -eps || u1 < -eps || u2 < -eps)
              continue;
            const float z = float(u0 * sz[a] + u1 * sz[b] + u2 * sz[c]);
            if (z > depth[index]) {
              depth[index] = z;
              id[index] = t;
              w1[index] = float(u1);
              w2[index] = float(u2);
            }
          }
        }
      }
    }

    // Shade the visible samples and resolve to output pixels in linear light.
    const int out_rows = rows / S;
    std::vector<float> accumulated(size_t(W) * out_rows * 4, 0.0f);
    for (int y = 0; y < rows; ++y) {
      for (int x = 0; x < SW; ++x) {
        const size_t index = size_t(y) * SW + x;
        if (id[index] == kEmpty)
          continue;
        size_t a, b, c;
        triangle(id[index], a, b, c);
        const float u1 = w1[index], u2 = w2[index], u0 = 1.0f - u1 - u2;
        const V3 n = u0 * normal[a] + u1 * normal[b] + u2 * normal[c];
        const int side = settings.outlines.empty() ? -1 : on_outline(id[index], u1, u2);
        const Rgb color = Shade(n, side < 0 ? albedo : outline_albedo[side]);
        float *pixel = &accumulated[(size_t(y / S) * W + x / S) * 4];
        pixel[0] += color.r;
        pixel[1] += color.g;
        pixel[2] += color.b;
        pixel[3] += 1.0f;
      }
    }
    const float total = float(S * S);
    for (int y = 0; y < out_rows; ++y) {
      for (int x = 0; x < W; ++x) {
        const float *pixel = &accumulated[(size_t(y) * W + x) * 4];
        if (pixel[3] == 0.0f)
          continue;
        uint8_t *out = &output[(size_t(int(band) * kBandRows + y) * W + x) * 4];
        out[0] = uint8_t(std::lround(255.0f * LinearToSrgb(pixel[0] / pixel[3])));
        out[1] = uint8_t(std::lround(255.0f * LinearToSrgb(pixel[1] / pixel[3])));
        out[2] = uint8_t(std::lround(255.0f * LinearToSrgb(pixel[2] / pixel[3])));
        out[3] = uint8_t(std::lround(255.0f * pixel[3] / total));
      }
    }
  });
  return output;
}

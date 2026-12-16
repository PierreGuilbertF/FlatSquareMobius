#define GL_SILENCE_DEPRECATION
#define GL_GLEXT_PROTOTYPES
#include <SDL.h>
#include <SDL_opengl.h>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "geometry.h"
#include "mobius.h"
#include "corrugation.h"
#include "automatic_corrugation.h"
#include "stage.h"
#include "differential.h"
#include <string>

namespace {
struct Mesh {
  std::vector<std::array<float, 3>> positions;
  std::vector<std::array<float, 3>> metric_uv;
  std::vector<GLuint> indices;
};

constexpr double rho = 0.1;
constexpr std::array<double, 4> frequencies = {16.0, 16.0, 16.0, 16.5};

Mesh BuildMesh(const std::vector<Eigen::Vector3d> &points, int width_steps,
               int rings, bool initial = false) {
  Mobius mobius;
  SurfaceEvaluator sample = [&](double u, double v) {
    return points[std::lround(v * rings) * (width_steps + 1) + std::lround(u * width_steps)];
  };
  Mesh mesh;
  mesh.positions.reserve(points.size());
  mesh.metric_uv.reserve(points.size());
  mesh.indices.reserve(6 * width_steps * rings);
  for (int j = 0; j < rings; ++j) {
    for (int i = 0; i <= width_steps; ++i) {
      const double u = double(i) / width_steps;
      const double v = double(j) / rings;
      const auto p = sample(u, v);
      const Eigen::Matrix2d g = PullbackMetric(initial
          ? mobius.Jacobean(u, v) : NumericalJacobean(sample, i, j, width_steps, rings));
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(g, Eigen::EigenvaluesOnly);
      mesh.metric_uv.push_back({float(solver.eigenvalues().maxCoeff()), float(u), float(v)});
      mesh.positions.push_back({float(p.x()), float(p.y()), float(p.z())});
    }
  }
  // Duplicate the seam with local UVs so interpolation reaches v = 1.
  for (int i = 0; i <= width_steps; ++i) {
    const int source = width_steps - i;
    const auto position = mesh.positions[source];
    mesh.positions.push_back(position);
    mesh.metric_uv.push_back({mesh.metric_uv[source][0], float(i) / width_steps, 1.0f});
  }
  auto index = [&](int i, int j) -> GLuint {
    return j * (width_steps + 1) + i;
  };
  for (int j = 0; j < rings; ++j) {
    for (int i = 0; i < width_steps; ++i) {
      const GLuint a = index(i, j), b = index(i + 1, j);
      const GLuint c = index(i, j + 1), d = index(i + 1, j + 1);
      mesh.indices.insert(mesh.indices.end(), {a, b, c, b, d, c});
    }
  }
  return mesh;
}

Mesh SampleMesh(const SurfaceEvaluator &surface, int width_steps, int rings,
                bool initial = false) {
  std::vector<Eigen::Vector3d> points;
  points.reserve((width_steps + 1) * (rings + 1));
  for (int j = 0; j <= rings; ++j) {
    for (int i = 0; i <= width_steps; ++i) {
      points.push_back(surface(double(i) / width_steps, double(j) / rings));
    }
  }
  return BuildMesh(points, width_steps, rings, initial);
}

Mesh BuildPhaseMesh(int j) {
  const Mobius mobius;
  const auto surface = [&](double u, double v) {
    const auto J = mobius.Jacobean(u, v);
    const Eigen::Matrix2d defect = Eigen::Matrix2d::Identity() - PullbackMetric(J);
    const auto weights = ComputeWeights(defect, u, v);
    const double amplitude = std::sqrt(rho * weights[j]);
    return EvaluateCorrugation(mobius.Evaluate(u, v), J, EvaluatePhase(j, u, v),
                               amplitude, frequencies[j]);
  };
  // Resolve the rapid oscillations along the active coordinate.
  if (j == 3)
    return SampleMesh(surface, 64, 768);
  return SampleMesh(surface, 512, 256);
}

GLuint CompileShader(GLenum type, const char *source) {
  GLuint shader = glCreateShader(type);
  glShaderSource(shader, 1, &source, nullptr);
  glCompileShader(shader);
  GLint ok;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[2048] = {};
    glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
    throw std::runtime_error(log);
  }
  return shader;
}

void Run(SDL_Window *window) {
  const char *vertex = R"(#version 120
    uniform mat4 view;
    uniform vec2 scale;
    varying vec3 position;
    varying float metric;
    varying vec2 uv;
    void main() {
      metric = gl_MultiTexCoord0.x;
      uv = gl_MultiTexCoord0.yz;
      position = (view * gl_Vertex).xyz;
      gl_Position = vec4(position.xy * scale, -position.z, 1.0);
    })";
  const char *fragment = R"(#version 120
    uniform int mode;
    varying vec3 position;
    varying float metric;
    varying vec2 uv;
    void main() {
      vec3 normal = normalize(cross(dFdx(position), dFdy(position)));
      float light = abs(dot(normal, normalize(vec3(-0.4, 0.6, 1.0))));
      if (mode == 2) {
        vec2 grid = uv * vec2(10.0, 56.0);
        vec2 distance = abs(fract(grid + 0.5) - 0.5);
        vec2 aa = max(fwidth(grid) * 0.5, vec2(0.001));
        vec2 bands = 1.0 - smoothstep(vec2(0.045) - aa, vec2(0.045) + aa, distance);
        vec3 color = mix(vec3(0.97, 0.96, 0.93), vec3(0.77, 0.15, 0.12), bands.x);
        color = mix(color, vec3(0.06, 0.52, 0.26), bands.y);
        gl_FragColor = vec4(color * (0.82 + 0.18 * light), 1.0);
        return;
      }
      if (mode == 1) {
        float t = clamp(metric, 0.0, 1.0);
        vec3 blue = vec3(0.12, 0.22, 0.61);
        vec3 green = vec3(0.13, 0.68, 0.50);
        vec3 yellow = vec3(1.0, 0.90, 0.20);
        gl_FragColor = vec4(mix(mix(blue, green, min(2.0*t, 1.0)),
                                yellow, max(2.0*t - 1.0, 0.0)), 1.0);
        return;
      }
      gl_FragColor = vec4(vec3(0.22, 0.71, 0.82) * (0.32 + 0.68 * light), 1.0);
    })";
  GLuint program = glCreateProgram();
  for (GLuint shader : {CompileShader(GL_VERTEX_SHADER, vertex),
                        CompileShader(GL_FRAGMENT_SHADER, fragment)}) {
    glAttachShader(program, shader);
    glDeleteShader(shader);
  }
  glLinkProgram(program);
  GLint ok;
  glGetProgramiv(program, GL_LINK_STATUS, &ok);
  if (!ok) {
    char log[2048] = {};
    glGetProgramInfoLog(program, sizeof(log), nullptr, log);
    throw std::runtime_error(log);
  }
  glUseProgram(program);
  const GLint view_location = glGetUniformLocation(program, "view");
  const GLint scale_location = glGetUniformLocation(program, "scale");
  const GLint mode_location = glGetUniformLocation(program, "mode");
  const std::array<const char *, 3> titles = {
      "FlatMobius — Vue unie [C : couleur]",
      "FlatMobius — λ max : bleu 0 · vert 0,5 · jaune 1 [C : couleur]",
      "FlatMobius — Quadrillage : u vert · v rouge [C : couleur]"};
  int mode = 0;
  const Mobius mobius;
  const auto initial = [&](double u, double v) { return mobius.Evaluate(u, v); };
  const auto transverse = BuildCorrugation(initial,
      [&](double u, double v) { return mobius.Jacobean(u, v); },
      [](double u, double) { return CorrugationPhase{u - 0.5, Eigen::Vector2d::UnitX()}; },
      0.5, 16);

  size_t stage = 0;
  std::vector<std::string> labels = {"Initial"};
  for (size_t j = 0; j < frequencies.size(); ++j) {
    std::ostringstream label;
    label << "ψ" << j << " · ρ=" << rho << " · N=" << frequencies[j];
    labels.push_back(label.str());
  }
  const size_t transverse_index = labels.size();
  labels.push_back("Transverse (N=16)");
  std::vector<Mesh> meshes(labels.size());
  meshes[0] = SampleMesh(initial, 24, 192, true);
  bool automatic = false;
  size_t first_cumulative = 0;
  auto update_title = [&]() {
    std::string title = std::string(titles[mode]) +
        " — " + labels[stage] + " [0 : initial · 1–4 : phases · S : cumul · R : suivant · A : auto]";
    SDL_SetWindowTitle(window, title.c_str());
  };
  auto select_surface = [&](size_t index) {
    if (meshes[index].positions.empty()) {
      SDL_SetWindowTitle(window, ("FlatMobius — Calcul : " + labels[index]).c_str());
      if (index == transverse_index)
        meshes[index] = SampleMesh(transverse, 512, 192);
      else
        meshes[index] = BuildPhaseMesh(static_cast<int>(index) - 1);
    }
    stage = index;
    update_title();
  };
  update_title();
  glEnableClientState(GL_VERTEX_ARRAY);
  glEnableClientState(GL_TEXTURE_COORD_ARRAY);
  glEnable(GL_DEPTH_TEST);
  glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
  float tilt = -0.85f, spin = 0.4f, zoom = 5.5f;
  while (true) {
    int width, height;
    SDL_GL_GetDrawableSize(window, &width, &height);
    if (width > 0 && height > 0) {
      glViewport(0, 0, width, height);
      glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
      Eigen::Matrix4f view = Eigen::Matrix4f::Identity();
      view.topLeftCorner<3, 3>() =
          (Eigen::AngleAxisf(tilt, Eigen::Vector3f::UnitX()) *
           Eigen::AngleAxisf(spin, Eigen::Vector3f::UnitZ())).toRotationMatrix();
      glUniformMatrix4fv(view_location, 1, GL_FALSE, view.data());
      const float size = zoom * std::min(width, height);
      glUniform2f(scale_location, size / width, size / height);
      glUniform1i(mode_location, mode);
      const Mesh &mesh = meshes[stage];
      glVertexPointer(3, GL_FLOAT, sizeof(mesh.positions.front()), mesh.positions.data());
      glTexCoordPointer(3, GL_FLOAT, sizeof(mesh.metric_uv.front()), mesh.metric_uv.data());
      glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(mesh.indices.size()),
                     GL_UNSIGNED_INT, mesh.indices.data());
      SDL_GL_SwapWindow(window);
    }
    SDL_Event event;
    if (!SDL_WaitEvent(&event)) throw std::runtime_error(SDL_GetError());
    do {
      if (event.type == SDL_QUIT ||
          (event.type == SDL_KEYDOWN && event.key.keysym.sym == SDLK_ESCAPE)) {
        glDeleteProgram(program);
        return;
      }
      if (event.type == SDL_KEYDOWN && !event.key.repeat &&
          event.key.keysym.sym == SDLK_c) {
        mode = (mode + 1) % titles.size();
        update_title();
      }
      if (event.type == SDL_KEYDOWN && !event.key.repeat) {
        const auto key = event.key.keysym.scancode;
        if (key == SDL_SCANCODE_0 || key == SDL_SCANCODE_KP_0)
          select_surface(0);
        else if (key >= SDL_SCANCODE_1 && key <= SDL_SCANCODE_4)
          select_surface(1 + key - SDL_SCANCODE_1);
        else if (key >= SDL_SCANCODE_KP_1 && key <= SDL_SCANCODE_KP_4)
          select_surface(1 + key - SDL_SCANCODE_KP_1);
        else if (event.key.keysym.sym == SDLK_s) {
          if (first_cumulative == 0) {
            SDL_SetWindowTitle(window, "FlatMobius — Calcul des quatre corrugations…");
            const StageParameters parameters;
            const auto result = ApplyInitialStage(768, parameters);
            first_cumulative = meshes.size();
            for (size_t j = 1; j < result.surfaces.size(); ++j) {
              const auto &surface = result.surfaces[j];
              meshes.push_back(BuildMesh(surface.points, result.intervals, result.intervals));
              std::ostringstream label;
              label << "Cumul " << j << "/4 · ρ=" << parameters.rho
                    << " · N=" << parameters.frequencies[j - 1];
              labels.push_back(label.str());
              std::cout << label.str() << " · ||D|| = " << surface.defect_norm
                        << " · erreur cible = " << surface.target_error << std::endl;
            }
          }
          if (stage >= first_cumulative && stage < first_cumulative + 3)
            select_surface(stage + 1);
          else
            select_surface(first_cumulative);
        }
        else if (event.key.keysym.sym == SDLK_r)
          select_surface((stage + 1) % meshes.size());
      }
      if (event.type == SDL_KEYDOWN && !event.key.repeat &&
          event.key.keysym.sym == SDLK_a && !automatic) {
        SDL_SetWindowTitle(window, "FlatMobius — Calcul automatique…");
        auto stages = AutomaticCorrugations(256, 4, 0.1);
        const auto first_auto = meshes.size();
        for (size_t k = 1; k < stages.size(); ++k) {
          const auto &grid = stages[k];
          meshes.push_back(BuildMesh(grid.points, grid.intervals, grid.intervals));
          labels.push_back("Auto " + std::to_string(k) + " " + stages[k].label);
        }
        stage = meshes.size() > first_auto ? meshes.size() - 1 : 0;
        automatic = true;
        update_title();
      }
      if (event.type == SDL_MOUSEMOTION && (event.motion.state & SDL_BUTTON_LMASK)) {
        spin += 0.008f * event.motion.xrel;
        tilt += 0.008f * event.motion.yrel;
      }
      if (event.type == SDL_MOUSEWHEEL) {
        zoom = std::clamp(zoom * std::pow(1.12f, float(event.wheel.y)), 1.0f, 36.0f);
      }
    } while (SDL_PollEvent(&event));
  }
}
} // namespace

int main(int, char **) {
  if (SDL_Init(SDL_INIT_VIDEO) != 0) {
    std::cerr << SDL_GetError() << '\n';
    return 1;
  }
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);
  SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
  SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
  SDL_Window *window = SDL_CreateWindow("FlatMobius", SDL_WINDOWPOS_CENTERED,
      SDL_WINDOWPOS_CENTERED, 960, 720,
      SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
  SDL_GLContext context = window ? SDL_GL_CreateContext(window) : nullptr;
  int status = 0;
  try {
    if (!context) throw std::runtime_error(SDL_GetError());
    Run(window);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    status = 1;
  }
  if (context) SDL_GL_DeleteContext(context);
  if (window) SDL_DestroyWindow(window);
  SDL_Quit();
  return status;
}

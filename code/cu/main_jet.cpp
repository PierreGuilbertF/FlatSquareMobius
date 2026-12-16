#include "configuration.h"
#include "stage_jet.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Stage with exact pointwise derivatives: no grid, so the frequencies can grow
// geometrically. Defaults come from configuration.h; options override them:
//   --rho R  --frequencies N0 N1 N2 N3  --band L R  --s S
//   --margin DELTA  --order J0 J1 J2 J3 (phase applied by each wave)
//   --samples COUNT (R2 sequence)
//   --grid MU MV  --window U0 U1 V0 V1 (grid over a window, with --grid)
//   --curves M (lengths of curve families, M Monte Carlo strata per curve)
//   --json PATH (parameters and results)
namespace {

// Families of segments of the parameter square, as in the Hevea comparison
// of meridians, parallels and diagonals: across the band (v fixed), along
// it (u fixed) and diagonals of slope +1 and -1 (on the double cover).
struct Family {
  std::string name;
  std::vector<JetCurve> curves;
};

std::vector<Family> CurveFamilies() {
  std::vector<Family> families = {{"across (v fixed)", {}}, {"along (u fixed)", {}},
                                  {"diagonal, slope +1", {}}, {"diagonal, slope -1", {}}};
  for (int k = 0; k < 8; ++k) {
    families[0].curves.push_back({0.0, k / 8.0, 1.0, 0.0});
    families[2].curves.push_back({0.0, k / 8.0, 1.0, 1.0});
    families[3].curves.push_back({0.0, k / 8.0, 1.0, -1.0});
  }
  for (int k = 0; k <= 8; ++k)
    families[1].curves.push_back({k / 8.0, 0.0, 0.0, 1.0});
  return families;
}

std::string Number(double x) {
  std::ostringstream out;
  out << std::setprecision(10) << x;
  return out.str();
}

[[noreturn]] void Usage(const char *program) {
  std::cerr << "Usage: " << program
            << " [--rho R] [--frequencies N0 N1 N2 N3] [--band L R] [--s S] [--margin DELTA]"
               " [--order J0 J1 J2 J3] [--samples COUNT]"
               " [--grid MU MV] [--window U0 U1 V0 V1] [--curves M] [--json PATH]\n";
  std::exit(2);
}

} // namespace

int main(int argc, char **argv) {
  JetStageParameters parameters;
  parameters.rho = configuration::jet::rho;
  parameters.frequencies = configuration::jet::frequencies;
  parameters.order = configuration::jet::order;
  parameters.margin = configuration::jet::margin;
  parameters.phase_s = configuration::phase_s;
  parameters.mobius_width = configuration::mobius_width;
  parameters.mobius_radius = configuration::mobius_radius;
  parameters.device = configuration::cuda_device;
  JetSampling sampling = JetSampling::Sequence(configuration::jet::samples);

  bool grid = false, window = false;
  double u0 = 0, u1 = 1, v0 = 0, v1 = 1;
  int mu = 0, mv = 0;
  size_t curve_samples = 0;
  std::string json_path;
  for (int i = 1; i < argc; ++i) {
    auto value = [&](int k) -> double {
      if (i + k >= argc)
        Usage(argv[0]);
      return std::atof(argv[i + k]);
    };
    if (!std::strcmp(argv[i], "--rho")) {
      parameters.rho = value(1);
      i += 1;
    } else if (!std::strcmp(argv[i], "--band")) {
      parameters.mobius_width = value(1);
      parameters.mobius_radius = value(2);
      i += 2;
    } else if (!std::strcmp(argv[i], "--s")) {
      parameters.phase_s = value(1);
      i += 1;
    } else if (!std::strcmp(argv[i], "--margin")) {
      parameters.margin = value(1);
      i += 1;
    } else if (!std::strcmp(argv[i], "--order")) {
      for (int k = 0; k < 4; ++k)
        parameters.order[k] = int(value(k + 1));
      i += 4;
    } else if (!std::strcmp(argv[i], "--frequencies")) {
      for (int j = 0; j < 4; ++j)
        parameters.frequencies[j] = value(j + 1);
      i += 4;
    } else if (!std::strcmp(argv[i], "--samples")) {
      sampling = JetSampling::Sequence(size_t(value(1)));
      i += 1;
    } else if (!std::strcmp(argv[i], "--grid")) {
      grid = true;
      mu = int(value(1));
      mv = int(value(2));
      i += 2;
    } else if (!std::strcmp(argv[i], "--curves")) {
      curve_samples = size_t(value(1));
      i += 1;
    } else if (!std::strcmp(argv[i], "--json")) {
      if (i + 1 >= argc)
        Usage(argv[0]);
      json_path = argv[i + 1];
      i += 1;
    } else if (!std::strcmp(argv[i], "--window")) {
      window = true;
      u0 = value(1);
      u1 = value(2);
      v0 = value(3);
      v1 = value(4);
      i += 4;
    } else {
      Usage(argv[0]);
    }
  }
  if (window && !grid)
    Usage(argv[0]);
  if (grid)
    sampling = JetSampling::Window(mu, mv, u0, u1, v0, v1);

  try {
    const auto result = MeasureStageJet(parameters, sampling);
    std::cout << "Device " << parameters.device << ": " << result.device_name
              << "\nSamples: " << result.samples
              << (grid ? " (grid)" : " (R2 sequence)") << ", rho = " << parameters.rho
              << ", s = " << parameters.phase_s << ", L = " << parameters.mobius_width
              << ", R = " << parameters.mobius_radius << ", margin = " << parameters.margin
              << ", order = " << parameters.order[0] << parameters.order[1]
              << parameters.order[2] << parameters.order[3]
              << "\nStep\tN\t||D||_inf\tmean ||D||\tmin eig(D)\tmin eig(G)\ttarget error\tseam error"
                 "\tseam dJ\tworst (u, v)\n";
    for (size_t j = 0; j < result.surfaces.size(); ++j) {
      const auto &surface = result.surfaces[j];
      std::cout << j << '\t';
      if (j == 0)
        std::cout << "-";
      else
        std::cout << parameters.frequencies[j - 1];
      std::cout << std::setprecision(8) << '\t' << surface.defect_norm << '\t'
                << surface.mean_defect << '\t' << surface.minimum_defect << '\t' << surface.minimum_metric << '\t'
                << surface.target_error << '\t' << std::setprecision(2)
                << surface.seam_error << '\t' << surface.seam_derivative_error << "\t("
                << std::setprecision(6) << surface.worst_u << ", " << surface.worst_v
                << ")\n";
    }
    const double initial = result.surfaces[0].defect_norm;
    const double final_norm = result.surfaces[4].defect_norm;
    const double threshold = (1.0 - parameters.rho / 2.0) * initial;
    const double ideal = (1.0 - parameters.rho) * initial + parameters.rho * parameters.margin;
    std::cout << std::setprecision(8) << "Stage: ||D_4|| = " << final_norm
              << ", ideal (1 - rho) ||D_0|| + rho margin = " << ideal
              << "; ||D_4|| / ||D_0|| = " << final_norm / initial << ", required ||D_4|| < (1 - rho/2) ||D_0|| = " << threshold << ": "
              << (final_norm < threshold ? "yes" : "no") << '\n'
              << "Still short (min eig D_4 > 0, a next stage is possible): "
              << (result.surfaces[4].minimum_defect > 0.0 ? "yes" : "no") << '\n'
              << std::fixed << std::setprecision(1) << "Time: " << result.milliseconds
              << " ms\n" << std::defaultfloat;

    // Curve lengths: relative deviation (L - L*) / L* from the target length.
    std::vector<Family> families;
    std::vector<std::vector<JetCurveLength>> lengths;
    double curve_milliseconds = 0.0;
    if (curve_samples > 0) {
      families = CurveFamilies();
      const auto start = std::chrono::steady_clock::now();
      for (const Family &family : families)
        lengths.push_back(MeasureCurveLengths(parameters, family.curves, curve_samples));
      curve_milliseconds =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count();
      std::cout << "\nCurve lengths (" << curve_samples
                << " strata per curve): largest |L - L*| / L* in each family, per surface,"
                   " with the largest standard error\nFamily\tCurves";
      for (int s = 0; s < 5; ++s)
        std::cout << "\tsurface " << s;
      std::cout << '\n';
      for (size_t f = 0; f < families.size(); ++f) {
        std::cout << families[f].name << '\t' << families[f].curves.size();
        for (int s = 0; s < 5; ++s) {
          double worst = 0.0, error = 0.0;
          for (size_t c = 0; c < families[f].curves.size(); ++c) {
            const JetCurve &curve = families[f].curves[c];
            const double target = std::hypot(curve.du, curve.dv);
            worst = std::max(worst, std::abs(lengths[f][c].length[s] - target) / target);
            error = std::max(error, lengths[f][c].standard_error[s] / target);
          }
          std::cout << std::setprecision(5) << '\t' << 100.0 * worst << "% (+-"
                    << std::setprecision(1) << 100.0 * error << "%)";
        }
        std::cout << '\n';
      }
      std::cout << std::fixed << std::setprecision(1) << "Time: " << curve_milliseconds
                << " ms\n" << std::defaultfloat;
    }

    if (!json_path.empty()) {
      std::ofstream json(json_path);
      if (!json)
        throw std::runtime_error("Cannot write " + json_path);
      json << "{\n  \"device\": \"" << result.device_name << "\",\n"
           << "  \"parameters\": {\"rho\": " << Number(parameters.rho)
           << ", \"margin\": " << Number(parameters.margin) << ", \"frequencies\": ["
           << Number(parameters.frequencies[0]) << ", " << Number(parameters.frequencies[1])
           << ", " << Number(parameters.frequencies[2]) << ", "
           << Number(parameters.frequencies[3]) << "], \"order\": [" << parameters.order[0]
           << ", " << parameters.order[1] << ", " << parameters.order[2] << ", "
           << parameters.order[3] << "], \"s\": " << Number(parameters.phase_s)
           << ", \"band_width\": " << Number(parameters.mobius_width)
           << ", \"band_radius\": " << Number(parameters.mobius_radius) << "},\n"
           << "  \"sampling\": {\"kind\": \"" << (grid ? "grid" : "R2 sequence")
           << "\", \"samples\": " << result.samples
           << ", \"seam_pairs\": " << sampling.seam_samples + 1
           << ", \"milliseconds\": " << Number(result.milliseconds) << "},\n"
           << "  \"steps\": [\n";
      for (size_t j = 0; j < result.surfaces.size(); ++j) {
        const auto &x = result.surfaces[j];
        json << "    {\"step\": " << j << ", \"phase\": "
             << (j == 0 ? std::string("null") : std::to_string(parameters.order[j - 1]))
             << ", \"frequency\": "
             << (j == 0 ? std::string("null") : Number(parameters.frequencies[j - 1]))
             << ", \"defect_sup\": " << Number(x.defect_norm)
             << ", \"defect_mean\": " << Number(x.mean_defect)
             << ", \"min_eig_defect\": " << Number(x.minimum_defect)
             << ", \"min_eig_metric\": " << Number(x.minimum_metric)
             << ", \"target_error\": " << Number(x.target_error)
             << ", \"seam_position_error\": " << Number(x.seam_error)
             << ", \"seam_derivative_error\": " << Number(x.seam_derivative_error)
             << ", \"worst_uv\": [" << Number(x.worst_u) << ", " << Number(x.worst_v) << "]}"
             << (j + 1 < result.surfaces.size() ? "," : "") << '\n';
      }
      json << "  ],\n  \"stage\": {\"ideal_defect\": " << Number(ideal)
           << ", \"ratio\": " << Number(final_norm / initial)
           << ", \"still_short\": " << (result.surfaces[4].minimum_defect > 0.0 ? "true" : "false")
           << "}";
      if (!families.empty()) {
        json << ",\n  \"curves\": {\"strata_per_curve\": " << curve_samples
             << ", \"milliseconds\": " << Number(curve_milliseconds) << ", \"families\": [\n";
        for (size_t f = 0; f < families.size(); ++f) {
          json << "    {\"name\": \"" << families[f].name << "\", \"curves\": [\n";
          for (size_t c = 0; c < families[f].curves.size(); ++c) {
            const JetCurve &curve = families[f].curves[c];
            json << "      {\"start\": [" << Number(curve.u0) << ", " << Number(curve.v0)
                 << "], \"direction\": [" << Number(curve.du) << ", " << Number(curve.dv)
                 << "], \"target_length\": " << Number(std::hypot(curve.du, curve.dv))
                 << ", \"length\": [";
            for (int s = 0; s < 5; ++s)
              json << Number(lengths[f][c].length[s]) << (s < 4 ? ", " : "");
            json << "], \"standard_error\": [";
            for (int s = 0; s < 5; ++s)
              json << Number(lengths[f][c].standard_error[s]) << (s < 4 ? ", " : "");
            json << "]}" << (c + 1 < families[f].curves.size() ? "," : "") << '\n';
          }
          json << "    ]}" << (f + 1 < families.size() ? "," : "") << '\n';
        }
        json << "  ]}";
      }
      json << "\n}\n";
      std::cout << "Wrote " << json_path << '\n';
    }
  } catch (const std::exception &error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
  return 0;
}

#include "configuration.h"
#include "curve_families.h"
#include "stage_jet.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

// Runs the experiments of paper/experiments/experiments_study.md and writes them as
// JSON files: exp1_geometry, exp2_order, exp3_sweep and exp4_final.
//
//   flatmobius_experiments [--out DIR] [--device N] [--samples N] [--final-samples N]
//       [--verify-samples N] [--curves M] [--safety S] [--quick]
//
// A run is feasible when the smallest eigenvalue of its final defect is at least
// --safety, so the surface is strictly short at every sample.
namespace {

constexpr double kPi = 3.14159265358979323846;

// ----------------------------------------------------------------------------- JSON
class Json {
public:
  explicit Json(std::ostream &out) : out_(out) {}
  // `compact` writes the whole object or array on one line.
  void Begin(char open, bool compact = false) {
    Prefix();
    out_ << open;
    frames_.push_back({false, compact || (!frames_.empty() && frames_.back().compact)});
  }
  void End(char close) {
    const Frame frame = frames_.back();
    frames_.pop_back();
    if (frame.has_items && !frame.compact)
      out_ << '\n' << std::string(2 * frames_.size(), ' ');
    out_ << close;
  }
  void Key(const std::string &key) {
    Prefix();
    out_ << '"' << key << "\": ";
    pending_key_ = true;
  }
  void Num(double x) {
    Prefix();
    if (std::isfinite(x)) {
      std::ostringstream text;
      text << std::setprecision(10) << x;
      out_ << text.str();
    } else {
      out_ << "null";
    }
  }
  void Int(long long x) { Prefix(); out_ << x; }
  void Bool(bool x) { Prefix(); out_ << (x ? "true" : "false"); }
  void Null() { Prefix(); out_ << "null"; }
  void Str(const std::string &x) {
    Prefix();
    out_ << '"';
    for (char c : x) {
      if (c == '"' || c == '\\')
        out_ << '\\';
      out_ << c;
    }
    out_ << '"';
  }
  void Field(const std::string &key, double x) { Key(key); Num(x); }
  void Field(const std::string &key, int x) { Key(key); Int(x); }
  void Field(const std::string &key, long long x) { Key(key); Int(x); }
  void Field(const std::string &key, size_t x) { Key(key); Int(static_cast<long long>(x)); }
  void Field(const std::string &key, bool x) { Key(key); Bool(x); }
  void Field(const std::string &key, const std::string &x) { Key(key); Str(x); }
  void Field(const std::string &key, const char *x) { Key(key); Str(x); }
  void NumArray(const std::string &key, const double *values, size_t count) {
    Key(key);
    Begin('[', true);
    for (size_t i = 0; i < count; ++i)
      Num(values[i]);
    End(']');
  }
  void Finish() { out_ << '\n'; }

private:
  struct Frame {
    bool has_items;
    bool compact;
  };
  void Prefix() {
    if (pending_key_) {
      pending_key_ = false;
      return;
    }
    if (frames_.empty())
      return;
    Frame &frame = frames_.back();
    if (frame.has_items)
      out_ << ',';
    if (frame.compact) {
      if (frame.has_items)
        out_ << ' ';
    } else {
      out_ << '\n' << std::string(2 * frames_.size(), ' ');
    }
    frame.has_items = true;
  }
  std::ostream &out_;
  std::vector<Frame> frames_;
  bool pending_key_ = false;
};

// ------------------------------------------------------------------------ settings
struct Geometry {
  std::string name;
  double width;  // L
  double radius; // R
};

const std::vector<Geometry> kGeometries = {{"A: L = 0.1, R = 0.1", 0.1, 0.1},
                                           {"B: L = 0.12, R = 0.08", 0.12, 0.08}};
const std::array<std::array<int, 4>, 2> kOrders = {{{3, 0, 1, 2}, {0, 1, 2, 3}}};
constexpr double kPhaseSlope = 0.25;

std::string OrderLabel(const std::array<int, 4> &order) {
  std::string label;
  for (int j : order)
    label += char('0' + j);
  return label;
}

struct Options {
  std::string out = ".";
  int device = configuration::cuda_device;
  size_t samples = size_t(1) << 22;
  size_t final_samples = size_t(1) << 24;
  size_t verify_samples = size_t(1) << 26;
  size_t curve_strata = size_t(1) << 20;
  double safety = 0.003;
  bool quick = false;
  std::vector<double> deltas = {0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05};
  std::vector<double> first_frequencies = {200.5, 400.5, 800.5};
  std::vector<double> ratios = {100, 200, 300, 400, 500};
  // Setting of the exhaustive comparison of the 24 wave orders.
  double permutation_delta = 0.03, permutation_first_frequency = 400.5, permutation_ratio = 300;
};

// One measurement of the stage with one set of settings.
struct Record {
  std::string label;
  int geometry = 0;
  std::array<int, 4> order = kOrders[0];
  double delta = 0.03, first_frequency = 400.5, ratio = 300;
  double phase_s = kPhaseSlope;
  std::array<double, 4> frequencies{};
  size_t samples = 0;
  bool ok = false;
  std::string error;
  JetStageStats stats;
  double seconds = 0.0;

  double Sup() const { return stats.surfaces[4].defect_norm; }
  double Mean() const { return stats.surfaces[4].mean_defect; }
  double MinEig() const { return stats.surfaces[4].minimum_defect; }
  bool Feasible(double safety) const { return ok && MinEig() >= safety; }
  double MaxFrequency() const { return *std::max_element(frequencies.begin(), frequencies.end()); }
};

// Frequencies N1 r^k of the waves. The wave carrying psi_3 takes the half-integer
// floor(N1 r^k) + 1/2.
std::array<double, 4> Frequencies(double first, double ratio, const std::array<int, 4> &order) {
  std::array<double, 4> frequencies{};
  for (int k = 0; k < 4; ++k) {
    double value = first * std::pow(ratio, k);
    if (order[k] == 3)
      value = std::floor(value) + 0.5;
    frequencies[k] = value;
  }
  return frequencies;
}

JetStageParameters MakeParameters(const Record &record, const Options &options) {
  JetStageParameters parameters;
  parameters.rho = 1.0;
  parameters.margin = record.delta;
  parameters.frequencies = record.frequencies;
  parameters.order = record.order;
  parameters.phase_s = record.phase_s;
  parameters.mobius_width = kGeometries[record.geometry].width;
  parameters.mobius_radius = kGeometries[record.geometry].radius;
  parameters.device = options.device;
  return parameters;
}

Record MakeRecord(const std::string &label, int geometry, const std::array<int, 4> &order,
                  double delta, double first, double ratio) {
  Record record;
  record.label = label;
  record.geometry = geometry;
  record.order = order;
  record.delta = delta;
  record.first_frequency = first;
  record.ratio = ratio;
  record.frequencies = Frequencies(first, ratio, order);
  return record;
}

void Measure(Record &record, size_t samples, const Options &options) {
  record.samples = samples;
  const auto start = std::chrono::steady_clock::now();
  try {
    record.stats = MeasureStageJet(MakeParameters(record, options), JetSampling::Sequence(samples));
    record.ok = true;
  } catch (const std::exception &error) {
    record.ok = false;
    record.error = error.what();
  }
  record.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// ------------------------------------------------------------- geometry of the band
struct Analysis {
  double width, radius;
  bool embedded;            // R > L / 2
  double clearance;         // R - L / 2: distance of the core circle to the strip edge
  double outer_length;      // 2 pi (R + L / 2)
  double min_g11, max_g11;  // G_0 = diag(g11, L^2)
  double a_min, a_max, c;   // D_0 = diag(1 - g11, 1 - L^2)
  double min_eig, max_eig;  // of D_0
  bool strictly_short;
  double s_max;             // sqrt(2 min A / C): weights positive for s below
  double s_max_margin;      // same for D_0 - delta I
  double w3_min_margin;     // min of w_3 for s = 1/4, D_0 - delta I
  double weight_012_margin; // w_0 = w_1 = w_2 for D_0 - delta I
};

Analysis Analyze(const Geometry &g, double delta) {
  Analysis a{};
  a.width = g.width;
  a.radius = g.radius;
  a.embedded = g.radius > g.width / 2;
  a.clearance = g.radius - g.width / 2;
  a.outer_length = 2 * kPi * (g.radius + g.width / 2);
  const int n = 2000;
  a.min_g11 = std::numeric_limits<double>::infinity();
  a.max_g11 = -a.min_g11;
  for (int i = 0; i <= n; ++i) {
    const double u = double(i) / n;
    for (int j = 0; j <= n; ++j) {
      const double ell = g.width * (double(j) / n - 0.5);
      const double radius = g.radius + ell * std::cos(kPi * u);
      const double g11 = 4 * kPi * kPi * (radius * radius + ell * ell / 4);
      a.min_g11 = std::min(a.min_g11, g11);
      a.max_g11 = std::max(a.max_g11, g11);
    }
  }
  a.a_min = 1 - a.max_g11;
  a.a_max = 1 - a.min_g11;
  a.c = 1 - g.width * g.width;
  a.min_eig = std::min(a.a_min, a.c);
  a.max_eig = std::max(a.a_max, a.c);
  a.strictly_short = a.min_eig > 0;
  a.s_max = std::sqrt(2 * a.a_min / a.c);
  a.s_max_margin = std::sqrt(2 * (a.a_min - delta) / (a.c - delta));
  a.w3_min_margin = (a.a_min - delta) - kPhaseSlope * kPhaseSlope * (a.c - delta) / 2;
  a.weight_012_margin = (a.c - delta) / 3;
  return a;
}

// --------------------------------------------------------------------- JSON records
void WriteRecord(Json &json, const Record &r, const Options &options, bool steps = false) {
  json.Begin('{', true);
  json.Field("label", r.label);
  json.Field("geometry", kGeometries[r.geometry].name);
  json.Field("band_width", kGeometries[r.geometry].width);
  json.Field("band_radius", kGeometries[r.geometry].radius);
  json.Field("order", OrderLabel(r.order));
  json.Field("delta", r.delta);
  json.Field("first_frequency", r.first_frequency);
  json.Field("ratio", r.ratio);
  json.NumArray("frequencies", r.frequencies.data(), 4);
  json.Field("max_frequency", r.MaxFrequency());
  json.Field("samples", r.samples);
  json.Field("ok", r.ok);
  if (!r.ok) {
    json.Field("error", r.error);
  } else {
    json.Field("sup_defect", r.Sup());
    json.Field("mean_defect", r.Mean());
    json.Field("min_eig_defect", r.MinEig());
    json.Field("min_eig_metric", r.stats.surfaces[4].minimum_metric);
    json.Field("target_error", r.stats.surfaces[4].target_error);
    json.Field("seam_position_error", r.stats.surfaces[4].seam_error);
    json.Field("seam_derivative_error", r.stats.surfaces[4].seam_derivative_error);
    json.Field("feasible", r.Feasible(options.safety));
    if (steps) {
      json.Key("steps");
      json.Begin('[', true);
      for (const JetSurfaceStats &s : r.stats.surfaces) {
        json.Begin('{', true);
        json.Field("sup", s.defect_norm);
        json.Field("mean", s.mean_defect);
        json.Field("min_eig", s.minimum_defect);
        json.End('}');
      }
      json.End(']');
    }
  }
  json.Field("seconds", r.seconds);
  json.End('}');
}

void WriteMeta(Json &json, const Options &options, const std::string &device, const std::string &name,
               const std::string &question) {
  json.Key("meta");
  json.Begin('{');
  json.Field("experiment", name);
  json.Field("question", question);
  json.Field("device", device);
  json.Field("device_index", options.device);
  json.Field("samples", options.samples);
  json.Field("safety", options.safety);
  json.Field("feasible_definition",
             "ok and min eigenvalue of the final defect >= safety (strictly short at every sample)");
  json.Field("rho", 1.0);
  json.Field("phase_slope_s", kPhaseSlope);
  json.Field("sampling", "R2 low-discrepancy sequence");
  json.Field("norm", "operator norm of D = I - G");
  json.End('}');
}

void WriteAnalysis(Json &json, const Geometry &g, double delta) {
  const Analysis a = Analyze(g, delta);
  json.Begin('{');
  json.Field("geometry", g.name);
  json.Field("band_width_L", a.width);
  json.Field("band_radius_R", a.radius);
  json.Field("embedded_R_greater_than_L_over_2", a.embedded);
  json.Field("clearance_R_minus_L_over_2", a.clearance);
  json.Field("outer_length_2pi_R_plus_L_over_2", a.outer_length);
  json.Field("g11_min", a.min_g11);
  json.Field("g11_max", a.max_g11);
  json.Field("defect_A_min", a.a_min);
  json.Field("defect_A_max", a.a_max);
  json.Field("defect_C", a.c);
  json.Field("min_eig_D0", a.min_eig);
  json.Field("max_eig_D0", a.max_eig);
  json.Field("strictly_short", a.strictly_short);
  json.Field("margin_upper_bound_delta", a.min_eig);
  json.Field("s_max_for_positive_weights", a.s_max);
  json.Field("analysis_delta", delta);
  json.Field("s_max_with_margin", a.s_max_margin);
  json.Field("w3_min_with_margin", a.w3_min_margin);
  json.Field("w0_w1_w2_with_margin", a.weight_012_margin);
  json.End('}');
}

// ---------------------------------------------------------------- paired comparison
using Key = std::tuple<int, int, double, double, double>; // geometry, order, first, ratio, delta

struct PairStats {
  int points = 0, both_feasible = 0, only_a = 0, only_b = 0, neither = 0, b_lower_sup = 0;
  double mean_ratio = 0.0, min_ratio = std::numeric_limits<double>::infinity(), max_ratio = 0.0;
};

void WritePairStats(Json &json, const PairStats &p, const std::string &a_name, const std::string &b_name) {
  json.Begin('{', true);
  json.Field("a", a_name);
  json.Field("b", b_name);
  json.Field("grid_points", p.points);
  json.Field("feasible_both", p.both_feasible);
  json.Field("feasible_only_a", p.only_a);
  json.Field("feasible_only_b", p.only_b);
  json.Field("feasible_neither", p.neither);
  json.Field("b_has_lower_sup_among_both_feasible", p.b_lower_sup);
  json.Field("mean_sup_ratio_b_over_a", p.both_feasible ? p.mean_ratio : std::nan(""));
  json.Field("min_sup_ratio_b_over_a", p.both_feasible ? p.min_ratio : std::nan(""));
  json.Field("max_sup_ratio_b_over_a", p.both_feasible ? p.max_ratio : std::nan(""));
  json.End('}');
}

class Sweep {
public:
  Sweep(const std::vector<Record> &runs, const Options &options) : runs_(runs), options_(options) {
    for (size_t i = 0; i < runs.size(); ++i)
      index_[Key(runs[i].geometry, OrderIndex(runs[i].order), runs[i].first_frequency, runs[i].ratio,
                 runs[i].delta)] = i;
  }
  static int OrderIndex(const std::array<int, 4> &order) { return order == kOrders[0] ? 0 : 1; }
  const Record &At(int geometry, int order, double first, double ratio, double delta) const {
    return runs_[index_.at(Key(geometry, order, first, ratio, delta))];
  }
  // Compares `a` and `b`, two (geometry, order) combinations, over the whole grid.
  PairStats Compare(int geometry_a, int order_a, int geometry_b, int order_b) const {
    PairStats p;
    for (double first : options_.first_frequencies)
      for (double ratio : options_.ratios)
        for (double delta : options_.deltas) {
          const Record &a = At(geometry_a, order_a, first, ratio, delta);
          const Record &b = At(geometry_b, order_b, first, ratio, delta);
          ++p.points;
          const bool fa = a.Feasible(options_.safety), fb = b.Feasible(options_.safety);
          if (fa && fb) {
            ++p.both_feasible;
            const double q = b.Sup() / a.Sup();
            p.mean_ratio += q;
            p.min_ratio = std::min(p.min_ratio, q);
            p.max_ratio = std::max(p.max_ratio, q);
            if (b.Sup() < a.Sup())
              ++p.b_lower_sup;
          } else if (fa) {
            ++p.only_a;
          } else if (fb) {
            ++p.only_b;
          } else {
            ++p.neither;
          }
        }
    if (p.both_feasible)
      p.mean_ratio /= p.both_feasible;
    return p;
  }
  // Feasible run with the smallest sup; geometry / order = -1 means any.
  const Record *Best(int geometry, int order) const {
    const Record *best = nullptr;
    for (const Record &r : runs_) {
      if ((geometry >= 0 && r.geometry != geometry) || (order >= 0 && OrderIndex(r.order) != order) ||
          !r.Feasible(options_.safety))
        continue;
      if (!best || r.Sup() < best->Sup())
        best = &r;
    }
    return best;
  }
  // Smallest margin of the grid that keeps the surface short, for one schedule.
  const Record *SmallestFeasibleDelta(int geometry, int order, double first, double ratio) const {
    for (double delta : options_.deltas) // increasing
      if (At(geometry, order, first, ratio, delta).Feasible(options_.safety))
        return &At(geometry, order, first, ratio, delta);
    return nullptr;
  }
  bool OnBoundary(const Record &r) const {
    const auto &d = options_.deltas;
    const auto &f = options_.first_frequencies;
    const auto &q = options_.ratios;
    return r.delta == d.front() || r.delta == d.back() || r.first_frequency == f.front() ||
           r.first_frequency == f.back() || r.ratio == q.front() || r.ratio == q.back();
  }

private:
  const std::vector<Record> &runs_;
  const Options &options_;
  std::map<Key, size_t> index_;
};

// -------------------------------------------------------------------- experiments
std::string DeviceName(const Options &options, const std::vector<Record> &runs) {
  for (const Record &r : runs)
    if (r.ok)
      return r.stats.device_name;
  (void)options;
  return "unknown";
}

void Progress(size_t done, size_t total, const Record &r) {
  std::cerr << '[' << done << '/' << total << "] " << r.label << " " << kGeometries[r.geometry].name
            << " order " << OrderLabel(r.order) << " delta " << r.delta << " N1 " << r.first_frequency
            << " r " << r.ratio << ": ";
  if (r.ok)
    std::cerr << "sup " << std::setprecision(5) << r.Sup() << ", min eig " << r.MinEig() << " ("
              << std::fixed << std::setprecision(1) << r.seconds << " s)" << std::defaultfloat << '\n';
  else
    std::cerr << "ERROR " << r.error << '\n';
}

std::ofstream OpenJson(const std::string &directory, const std::string &name) {
  std::filesystem::create_directories(directory);
  std::ofstream file(std::filesystem::path(directory) / name);
  if (!file)
    throw std::runtime_error("Cannot write " + name);
  file << std::setprecision(10);
  return file;
}

struct FinalRun {
  std::string role;
  Record record;
  JetStageStats verification;
  bool verification_ok = false;
  std::string verification_error;
  std::vector<CurveFamily> families;
  std::vector<std::vector<JetCurveLength>> lengths;
  double curve_seconds = 0.0;
  std::array<double, 5> worst_deviation{}; // per surface, over the 33 curves
};

void MeasureFinal(FinalRun &run, const Options &options) {
  Measure(run.record, options.final_samples, options);
  if (!run.record.ok)
    return;
  const JetStageParameters parameters = MakeParameters(run.record, options);
  try {
    run.verification = MeasureStageJet(parameters, JetSampling::Sequence(options.verify_samples));
    run.verification_ok = true;
  } catch (const std::exception &error) {
    run.verification_error = error.what();
  }
  run.families = CurveFamilies();
  const auto start = std::chrono::steady_clock::now();
  for (const CurveFamily &family : run.families)
    run.lengths.push_back(MeasureCurveLengths(parameters, family.curves, options.curve_strata));
  run.curve_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  for (size_t f = 0; f < run.families.size(); ++f)
    for (size_t c = 0; c < run.families[f].curves.size(); ++c) {
      const JetCurve &curve = run.families[f].curves[c];
      const double target = std::hypot(curve.du, curve.dv);
      for (int s = 0; s < 5; ++s)
        run.worst_deviation[s] =
            std::max(run.worst_deviation[s], std::abs(run.lengths[f][c].length[s] - target) / target);
    }
}

void WriteFinalRun(Json &json, const FinalRun &run, const Options &options) {
  json.Begin('{');
  json.Field("role", run.role);
  json.Key("stage");
  WriteRecord(json, run.record, options, true);
  if (run.record.ok) {
    json.Key("verification");
    json.Begin('{', true);
    json.Field("samples", options.verify_samples);
    json.Field("ok", run.verification_ok);
    if (run.verification_ok) {
      const JetSurfaceStats &s = run.verification.surfaces[4];
      json.Field("sup_defect", s.defect_norm);
      json.Field("mean_defect", s.mean_defect);
      json.Field("min_eig_defect", s.minimum_defect);
      json.Field("strictly_short_at_every_sample", s.minimum_defect > 0.0);
    } else {
      json.Field("error", run.verification_error);
    }
    json.End('}');
    json.Key("curves");
    json.Begin('{');
    json.Field("strata_per_curve", options.curve_strata);
    json.Field("count", 33);
    json.Field("seconds", run.curve_seconds);
    json.Field("delta_prescribed_metric_limit", 1 - std::sqrt(1 - run.record.delta));
    json.NumArray("worst_relative_deviation_per_surface", run.worst_deviation.data(), 5);
    json.Key("families");
    json.Begin('[');
    for (size_t f = 0; f < run.families.size(); ++f) {
      json.Begin('{');
      json.Field("name", run.families[f].name);
      json.Key("curves");
      json.Begin('[');
      for (size_t c = 0; c < run.families[f].curves.size(); ++c) {
        const JetCurve &curve = run.families[f].curves[c];
        json.Begin('{', true);
        const double start[2] = {curve.u0, curve.v0}, direction[2] = {curve.du, curve.dv};
        json.NumArray("start", start, 2);
        json.NumArray("direction", direction, 2);
        json.Field("target_length", std::hypot(curve.du, curve.dv));
        json.NumArray("length", run.lengths[f][c].length.data(), 5);
        json.NumArray("standard_error", run.lengths[f][c].standard_error.data(), 5);
        json.End('}');
      }
      json.End(']');
      json.End('}');
    }
    json.End(']');
    json.End('}');
  }
  json.End('}');
}

Options ParseOptions(int argc, char **argv) {
  Options options;
  auto next = [&](int &i) -> const char * {
    if (i + 1 >= argc) {
      std::cerr << "Missing value for " << argv[i] << '\n';
      std::exit(2);
    }
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--out"))
      options.out = next(i);
    else if (!std::strcmp(argv[i], "--device"))
      options.device = std::atoi(next(i));
    else if (!std::strcmp(argv[i], "--samples"))
      options.samples = size_t(std::atof(next(i)));
    else if (!std::strcmp(argv[i], "--final-samples"))
      options.final_samples = size_t(std::atof(next(i)));
    else if (!std::strcmp(argv[i], "--verify-samples"))
      options.verify_samples = size_t(std::atof(next(i)));
    else if (!std::strcmp(argv[i], "--curves"))
      options.curve_strata = size_t(std::atof(next(i)));
    else if (!std::strcmp(argv[i], "--safety"))
      options.safety = std::atof(next(i));
    else if (!std::strcmp(argv[i], "--quick"))
      options.quick = true;
    else {
      std::cerr << "Usage: " << argv[0]
                << " [--out DIR] [--device N] [--samples N] [--final-samples N] [--verify-samples N]"
                   " [--curves M] [--safety S] [--quick]\n";
      std::exit(2);
    }
  }
  if (options.quick) {
    options.samples = size_t(1) << 18;
    options.final_samples = size_t(1) << 19;
    options.verify_samples = size_t(1) << 20;
    options.curve_strata = size_t(1) << 14;
    options.deltas = {0.02, 0.03, 0.04};
    options.first_frequencies = {400.5};
    options.ratios = {200, 300};
  }
  return options;
}

} // namespace

int main(int argc, char **argv) {
  const Options options = ParseOptions(argc, argv);
  try {
    // ---- 3. sweep: geometry x order x first frequency x ratio x margin
    const size_t total = kGeometries.size() * kOrders.size() * options.first_frequencies.size() *
                         options.ratios.size() * options.deltas.size();
    std::vector<Record> runs;
    runs.reserve(total);
    std::cerr << "== sweep: " << total << " runs\n";
    for (size_t g = 0; g < kGeometries.size(); ++g)
      for (const auto &order : kOrders)
        for (double first : options.first_frequencies)
          for (double ratio : options.ratios)
            for (double delta : options.deltas) {
              Record record = MakeRecord("sweep", int(g), order, delta, first, ratio);
              Measure(record, options.samples, options);
              runs.push_back(record);
              Progress(runs.size(), total, record);
            }
    const Sweep sweep(runs, options);
    const std::string device = DeviceName(options, runs);

    // ---- 2. all the orders of the waves, at one setting, for both geometries
    std::vector<Record> permutations;
    std::cerr << "== the 24 orders\n";
    {
      std::array<int, 4> order = {0, 1, 2, 3};
      do {
        for (size_t g = 0; g < kGeometries.size(); ++g) {
          Record record = MakeRecord("permutation", int(g), order, options.permutation_delta,
                                     options.permutation_first_frequency, options.permutation_ratio);
          Measure(record, options.samples, options);
          permutations.push_back(record);
          Progress(permutations.size(), 48, record);
        }
      } while (std::next_permutation(order.begin(), order.end()));
    }

    // ---- 1. reference stage of the paper (selected frequencies) on both geometries
    std::vector<Record> references;
    std::cerr << "== reference stage of the paper\n";
    for (size_t g = 0; g < kGeometries.size(); ++g) {
      Record record = MakeRecord("paper_selected_stage", int(g), kOrders[0], 0.03, 400.5, 300);
      record.frequencies = {400.5, 1.2e5, 3.6e7, 1.08e10};
      Measure(record, options.final_samples, options);
      references.push_back(record);
      Progress(references.size(), 2, record);
    }

    // ---- write exp3_sweep.json
    {
      std::ofstream file = OpenJson(options.out, "exp3_sweep.json");
      Json json(file);
      json.Begin('{');
      WriteMeta(json, options, device, "exp3_sweep",
                "How do the margin delta, the first frequency and the frequency ratio change the "
                "final defect and the strict shortness?");
      json.Key("grid");
      json.Begin('{', true);
      json.Key("delta");
      json.Begin('[', true);
      for (double d : options.deltas) json.Num(d);
      json.End(']');
      json.Key("first_frequency");
      json.Begin('[', true);
      for (double d : options.first_frequencies) json.Num(d);
      json.End(']');
      json.Key("ratio");
      json.Begin('[', true);
      for (double d : options.ratios) json.Num(d);
      json.End(']');
      json.Field("frequencies", "N1 r^k, k = 0..3, in order of application");
      json.Field("geometries", int(kGeometries.size()));
      json.Field("orders", "3012, 0123");
      json.End('}');
      json.Key("best_feasible_per_geometry_and_order");
      json.Begin('[');
      for (size_t g = 0; g < kGeometries.size(); ++g)
        for (int o = 0; o < 2; ++o)
          if (const Record *best = sweep.Best(int(g), o)) {
            WriteRecord(json, *best, options);
          }
      json.End(']');
      json.Key("smallest_feasible_delta");
      json.Begin('[');
      for (size_t g = 0; g < kGeometries.size(); ++g)
        for (int o = 0; o < 2; ++o)
          for (double first : options.first_frequencies)
            for (double ratio : options.ratios) {
              json.Begin('{', true);
              json.Field("geometry", kGeometries[g].name);
              json.Field("order", OrderLabel(kOrders[o]));
              json.Field("first_frequency", first);
              json.Field("ratio", ratio);
              if (const Record *r = sweep.SmallestFeasibleDelta(int(g), o, first, ratio)) {
                json.Field("delta", r->delta);
                json.Field("sup_defect", r->Sup());
                json.Field("min_eig_defect", r->MinEig());
              } else {
                json.Key("delta");
                json.Null();
              }
              json.End('}');
            }
      json.End(']');
      json.Key("runs");
      json.Begin('[');
      for (const Record &r : runs)
        WriteRecord(json, r, options);
      json.End(']');
      json.End('}');
      json.Finish();
    }

    // ---- write exp1_geometry.json
    {
      std::ofstream file = OpenJson(options.out, "exp1_geometry.json");
      Json json(file);
      json.Begin('{');
      WriteMeta(json, options, device, "exp1_geometry",
                "Why L = 0.12, R = 0.08 rather than L = R = 0.1?");
      json.Key("initial_band");
      json.Begin('[');
      for (const Geometry &g : kGeometries)
        WriteAnalysis(json, g, 0.03);
      json.End(']');
      json.Key("paper_stage_on_both_geometries");
      json.Begin('[');
      for (const Record &r : references)
        WriteRecord(json, r, options, true);
      json.End(']');
      json.Key("same_settings_comparison");
      json.Begin('[');
      for (int o = 0; o < 2; ++o) {
        json.Begin('{');
        json.Field("order", OrderLabel(kOrders[o]));
        json.Key("stats");
        WritePairStats(json, sweep.Compare(0, o, 1, o), kGeometries[0].name, kGeometries[1].name);
        json.End('}');
      }
      json.End(']');
      json.Key("best_feasible");
      json.Begin('[');
      for (size_t g = 0; g < kGeometries.size(); ++g)
        for (int o = 0; o < 2; ++o)
          if (const Record *best = sweep.Best(int(g), o))
            WriteRecord(json, *best, options);
      json.End(']');
      // Paper schedule against the margin.
      json.Key("delta_scan_first_frequency_400.5_ratio_300_order_3012");
      json.Begin('[');
      for (double delta : options.deltas) {
        if (options.first_frequencies.size() == 1 && options.first_frequencies[0] != 400.5)
          break;
        if (std::find(options.ratios.begin(), options.ratios.end(), 300.0) == options.ratios.end())
          break;
        json.Begin('{', true);
        json.Field("delta", delta);
        for (int g = 0; g < 2; ++g) {
          const Record &r = sweep.At(g, 0, 400.5, 300, delta);
          const std::string tag = g == 0 ? "A" : "B";
          json.Field("sup_" + tag, r.ok ? r.Sup() : std::nan(""));
          json.Field("min_eig_" + tag, r.ok ? r.MinEig() : std::nan(""));
          json.Field("feasible_" + tag, r.Feasible(options.safety));
        }
        json.End('}');
      }
      json.End(']');
      // Weights stay positive when s^2 < 2 (A_min - delta) / (C - delta).
      std::cerr << "== slack scan (phase slope s, margin delta)\n";
      json.Key("slack_scan_paper_schedule_order_3012");
      json.Begin('[');
      for (double s : {0.25, 0.35, 0.45, 0.55, 0.65})
        for (double delta : {0.03, 0.06, 0.09, 0.12, 0.15})
          for (size_t g = 0; g < kGeometries.size(); ++g) {
            Record r = MakeRecord("slack_scan", int(g), kOrders[0], delta, 400.5, 300);
            r.phase_s = s;
            Measure(r, options.samples, options);
            const Analysis a = Analyze(kGeometries[g], delta);
            std::cerr << "  s " << s << " delta " << delta << " " << kGeometries[g].name << ": "
                      << (r.ok ? "ok" : "rejected") << "\n";
            json.Begin('{', true);
            json.Field("phase_slope_s", s);
            json.Field("delta", delta);
            json.Field("geometry", kGeometries[g].name);
            json.Field("analytic_weights_positive", a.a_min - delta > 0 &&
                                                        s * s < 2 * (a.a_min - delta) / (a.c - delta));
            json.Field("analytic_s_max", std::sqrt(std::max(0.0, 2 * (a.a_min - delta) / (a.c - delta))));
            json.Field("accepted_by_program", r.ok);
            if (r.ok) {
              json.Field("sup_defect", r.Sup());
              json.Field("min_eig_defect", r.MinEig());
              json.Field("feasible", r.Feasible(options.safety));
            } else {
              json.Field("error", r.error);
            }
            json.End('}');
          }
      json.End(']');
      json.End('}');
      json.Finish();
    }

    // ---- write exp2_order.json
    {
      std::ofstream file = OpenJson(options.out, "exp2_order.json");
      Json json(file);
      json.Begin('{');
      WriteMeta(json, options, device, "exp2_order",
                "Why apply psi_3 first (order 3012) rather than last (order 0123)?");
      json.Key("all_orders_setting");
      json.Begin('{', true);
      json.Field("delta", options.permutation_delta);
      json.Field("first_frequency", options.permutation_first_frequency);
      json.Field("ratio", options.permutation_ratio);
      json.Field("note", "N1 r^k per wave; the wave carrying psi_3 uses the half-integer below");
      json.End('}');
      json.Key("all_orders");
      json.Begin('[');
      for (const Record &r : permutations)
        WriteRecord(json, r, options, true);
      json.End(']');
      json.Key("all_orders_ranking");
      json.Begin('[');
      for (size_t g = 0; g < kGeometries.size(); ++g) {
        std::vector<const Record *> ranked;
        for (const Record &r : permutations)
          if (r.geometry == int(g) && r.ok)
            ranked.push_back(&r);
        std::sort(ranked.begin(), ranked.end(), [](const Record *a, const Record *b) { return a->Sup() < b->Sup(); });
        json.Begin('{');
        json.Field("geometry", kGeometries[g].name);
        json.Key("by_increasing_sup_defect");
        json.Begin('[');
        int rank = 0;
        for (const Record *r : ranked) {
          json.Begin('{', true);
          json.Field("rank", ++rank);
          json.Field("order", OrderLabel(r->order));
          json.Field("sup_defect", r->Sup());
          json.Field("mean_defect", r->Mean());
          json.Field("min_eig_defect", r->MinEig());
          json.Field("feasible", r->Feasible(options.safety));
          json.End('}');
        }
        json.End(']');
        json.End('}');
      }
      json.End(']');
      json.Key("order_3012_against_0123_over_the_grid");
      json.Begin('[');
      for (size_t g = 0; g < kGeometries.size(); ++g) {
        json.Begin('{');
        json.Field("geometry", kGeometries[g].name);
        json.Key("stats");
        WritePairStats(json, sweep.Compare(int(g), 0, int(g), 1), "order 3012", "order 0123");
        json.End('}');
      }
      json.End(']');
      json.Key("best_feasible");
      json.Begin('[');
      for (size_t g = 0; g < kGeometries.size(); ++g)
        for (int o = 0; o < 2; ++o)
          if (const Record *best = sweep.Best(int(g), o))
            WriteRecord(json, *best, options);
      json.End(']');
      json.End('}');
      json.Finish();
    }

    // ---- 4. final run with the best settings, both orders
    std::cerr << "== final runs\n";
    std::vector<FinalRun> finals;
    auto add_final = [&](const std::string &role, const Record &source, const std::array<int, 4> &order) {
      for (const FinalRun &f : finals)
        if (f.record.geometry == source.geometry && f.record.order == order && f.record.delta == source.delta &&
            f.record.first_frequency == source.first_frequency && f.record.ratio == source.ratio)
          return;
      FinalRun run;
      run.role = role;
      run.record = MakeRecord("final", source.geometry, order, source.delta, source.first_frequency, source.ratio);
      finals.push_back(run);
    };
    const Record *best_3012 = sweep.Best(-1, 0);
    const Record *best_0123 = sweep.Best(-1, 1);
    if (best_3012) {
      add_final("best settings of order 3012, order 3012", *best_3012, kOrders[0]);
      add_final("best settings of order 3012, order 0123", *best_3012, kOrders[1]);
    }
    if (best_0123) {
      add_final("best settings of order 0123, order 0123", *best_0123, kOrders[1]);
      add_final("best settings of order 0123, order 3012", *best_0123, kOrders[0]);
    }
    for (size_t i = 0; i < finals.size(); ++i) {
      MeasureFinal(finals[i], options);
      Progress(i + 1, finals.size(), finals[i].record);
    }
    {
      std::ofstream file = OpenJson(options.out, "exp4_final.json");
      Json json(file);
      json.Begin('{');
      WriteMeta(json, options, device, "exp4_final",
                "Best settings found (geometry, margin, first frequency, ratio), for both wave orders");
      json.Field("final_samples", options.final_samples);
      json.Field("verification_samples", options.verify_samples);
      json.Field("selection_rule",
                 "smallest sup defect over the sweep among the feasible runs (min eig >= safety)");
      json.Key("best_over_the_sweep");
      json.Begin('[');
      for (int o = 0; o < 2; ++o) {
        const Record *best = sweep.Best(-1, o);
        if (!best)
          continue;
        json.Begin('{');
        json.Field("order", OrderLabel(kOrders[o]));
        json.Field("on_boundary_of_the_grid", sweep.OnBoundary(*best));
        json.Key("sweep_run");
        WriteRecord(json, *best, options);
        json.End('}');
      }
      json.End(']');
      json.Key("final_runs");
      json.Begin('[');
      for (const FinalRun &run : finals)
        WriteFinalRun(json, run, options);
      json.End(']');
      json.End('}');
      json.Finish();
    }
    std::cerr << "Wrote exp1_geometry.json, exp2_order.json, exp3_sweep.json, exp4_final.json in "
              << options.out << '\n';
  } catch (const std::exception &error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
  return 0;
}

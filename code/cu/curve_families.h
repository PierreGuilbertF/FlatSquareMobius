#pragma once

#include "stage_jet.h"

#include <string>
#include <vector>

// Curve families used to measure the length error: across the band (v fixed),
// along it (u fixed), and the diagonals of slope +1 and -1.
struct CurveFamily {
  std::string name;
  std::vector<JetCurve> curves;
};

inline std::vector<CurveFamily> CurveFamilies() {
  std::vector<CurveFamily> families = {{"across (v fixed)", {}}, {"along (u fixed)", {}},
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

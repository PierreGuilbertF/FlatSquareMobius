#pragma once

#include <Eigen/Core>

class Mobius {
public:
  // Default constructor
  Mobius() = default;

  // Band of the given width and core-circle radius (both positive).
  Mobius(double width, double radius) : width_(width), radius_(radius) {}

  // Evaluate the mobius bande at coordinate (u, v)
  Eigen::Vector3d Evaluate(double u, double v) const;

  // Evaluate the mobius jacobean matrix at coordinate (u, v)
  Eigen::Matrix<double, 3, 2> Jacobean(double u, double v) const;

private:
  // Mobius band width
  const double width_ = 0.1;
  // Mobius band radius
  const double radius_ = 0.1;
};

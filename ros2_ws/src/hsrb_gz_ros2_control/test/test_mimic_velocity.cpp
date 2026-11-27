#include <cmath>
#include <stdexcept>
#include "hsrb_gz_ros2_control/mimic_velocity.hpp"

int main() {
  using hsrb_gz_ros2_control::MimicVelocity;
  auto require = [](bool condition) {
    if (!condition) {throw std::runtime_error("Mimic tracking regression");}
  };
  // A settled motor still requires the fixed distal offset.
  require(MimicVelocity(.46, 0., -.46, -1., -.087, -1.24, .798, 1.) < 0.);
  require(std::abs(MimicVelocity(.46, 0., -.547, -1., -.087, -1.24, .798, 1.)) < 1.e-12);
  // Passive spring deflection must be counter-rotated, even at zero velocity.
  require(MimicVelocity(.135, 0., 0., -1., 0., -.698, 0., 1.) == -1.);
  double position = 0.;
  for (int i = 0; i < 200; ++i) {
    const double velocity = MimicVelocity(.135, 0., position, -1., 0., -.698, 0., 1.);
    require(std::abs(velocity) <= 1.);
    position += .005 * velocity;
  }
  require(std::abs(position + .135) < .0001);
  require(MimicVelocity(2., 0., -.698, -1., 0., -.698, 0., 1.) == 0.);
  return 0;
}

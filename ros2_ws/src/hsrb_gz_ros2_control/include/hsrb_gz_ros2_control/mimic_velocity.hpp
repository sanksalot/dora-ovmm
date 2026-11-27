#ifndef HSRB_GZ_ROS2_CONTROL_MIMIC_VELOCITY_HPP_
#define HSRB_GZ_ROS2_CONTROL_MIMIC_VELOCITY_HPP_

#include <algorithm>

namespace hsrb_gz_ros2_control {
// Track measured source motion, including passive spring deflection. The
// desired position is constrained by the mimic joint's own URDF limits.
inline double MimicVelocity(double source_position, double source_velocity,
    double position, double multiplier, double offset, double lower,
    double upper, double max_velocity) {
  const double target = std::clamp(multiplier * source_position + offset, lower, upper);
  return std::clamp(20.0 * (target - position) + multiplier * source_velocity,
      -max_velocity, max_velocity);
}
}  // namespace hsrb_gz_ros2_control
#endif  // HSRB_GZ_ROS2_CONTROL_MIMIC_VELOCITY_HPP_

/*
 * m10p_ackermann_drive.cpp
 *
 * ROS 1 Gazebo model plugin replacing the ROS 2 gazebo_ros_ackermann_drive
 * plugin (which does not exist for Noetic). Same control structure as the
 * Foxy plugin: PID on the two front steering axes, velocity PID on the rear
 * wheels, Ackermann geometry correction, plus a ground-truth odometry
 * publisher (vehicle model frame, X forward) instead of wheel-speed integration.
 *
 * Subscribes /cmd_vel: geometry_msgs/Twist with linear.x = speed (m/s) and
 * angular.z = front wheel steering angle (rad).
 * Publishes /odom (nav_msgs/Odometry) and the odom -> base_link TF, plus
 * /distance (std_msgs/Float32, travelled meters) when publish_distance=1.
 */

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>

#include <gazebo/common/Events.hh>
#include <gazebo/common/PID.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>

#include <geometry_msgs/Twist.h>
#include <nav_msgs/Odometry.h>
#include <std_msgs/Float32.h>
#include <tf/transform_broadcaster.h>

namespace gazebo {

class M10PAckermannDrive : public ModelPlugin
{
public:
  void Load(physics::ModelPtr model, sdf::ElementPtr sdf) override
  {
    model_ = model;
    world_ = model->GetWorld();

    // A driven vehicle must never auto-disable: the first SetForce after
    // the bodies went to sleep re-enables them, and waking a sleeping ODE
    // body re-initializes it at the world origin, wiping the spawn pose
    // (observed with /use_sim_time, whose startup timing makes the first
    // force land inside the sleep window).
    model_->SetAutoDisable(false);

    // The Foxy gazebo_ros_ackermann_drive plugin sets the friction cone
    // model; keep the same physics behaviour for the ported control loop.
    world_->Physics()->SetParam("friction_model", std::string("cone_model"));

    update_rate_ = GetDouble(sdf, "update_rate", 100.0);
    if (update_rate_ <= 1.0) update_rate_ = 100.0;
    command_timeout_ = GetDouble(sdf, "command_timeout", 1.0);
    max_speed_ = GetDouble(sdf, "max_speed", 20.0);
    max_steer_ = GetDouble(sdf, "max_steer", 0.6458);
    rear_differential_ = sdf->HasElement("rear_differential") &&
                        sdf->Get<bool>("rear_differential");
    steering_wheel_ratio_ = GetDouble(sdf, "steering_wheel_ratio", 12.16);
    if (steering_wheel_ratio_ <= 1e-6) steering_wheel_ratio_ = 1.0;
    publish_distance_ = !sdf->HasElement("publish_distance") ||
                        sdf->Get<int>("publish_distance") != 0;
    if (sdf->HasElement("odometry_frame"))
      odom_frame_ = sdf->Get<std::string>("odometry_frame");
    if (sdf->HasElement("robot_base_frame"))
      base_frame_ = sdf->Get<std::string>("robot_base_frame");

    front_left_ = GetJoint(model_, sdf, "front_left_joint", "front_left_combined_joint");
    front_right_ = GetJoint(model_, sdf, "front_right_joint", "front_right_combined_joint");
    rear_left_ = GetJoint(model_, sdf, "rear_left_joint", "rear_left_wheel_joint");
    rear_right_ = GetJoint(model_, sdf, "rear_right_joint", "rear_right_wheel_joint");
    steering_wheel_ = sdf->HasElement("steering_wheel_joint")
        ? GetJoint(model_, sdf, "steering_wheel_joint", "steering_joint")
        : model_->GetJoint("steering_joint");
    if (!front_left_ || !front_right_ || !rear_left_ || !rear_right_)
    {
      gzerr << "m10p_ackermann_drive: one or more drive joints missing, plugin disabled\n";
      return;
    }
    chassis_ = model_->GetLink("chassis");
    if (!chassis_)
    {
      gzerr << "m10p_ackermann_drive: chassis link not found, plugin disabled\n";
      return;
    }

    // base_link uses the axle-aligned model frame. Remove any fixed chassis
    // offset before publishing odometry for either vehicle geometry.
    chassis_to_base_ = chassis_->RelativePose().Inverse();

    // Steering knuckles and rear wheel links have their origins at the axle centres.
    const auto fl = front_left_->GetChild()->WorldPose().Pos();
    const auto fr = front_right_->GetChild()->WorldPose().Pos();
    const auto rl = rear_left_->GetChild()->WorldPose().Pos();
    const auto rr = rear_right_->GetChild()->WorldPose().Pos();
    const auto body_rotation = model_->WorldPose().Rot();
    wheel_base_ = std::abs(body_rotation.RotateVectorReverse((fl + fr - rl - rr) / 2.0).X());
    track_ = std::abs(body_rotation.RotateVectorReverse(fl - fr).Y());
    rear_track_ = std::abs(body_rotation.RotateVectorReverse(rl - rr).Y());
    const auto collisions = rear_left_->GetChild()->GetCollisions();
    if (!collisions.empty())
    {
      const auto shape = collisions.front()->GetShape();
      if (auto cylinder = boost::dynamic_pointer_cast<physics::CylinderShape>(shape))
        wheel_radius_ = cylinder->GetRadius();
      else if (auto sphere = boost::dynamic_pointer_cast<physics::SphereShape>(shape))
        wheel_radius_ = sphere->GetRadius();
    }
    if (!(wheel_base_ > 0.0 && track_ > 0.0 && wheel_radius_ > 0.0))
    {
      gzerr << "m10p_ackermann_drive: invalid axle spacing or rear tire geometry\n";
      return;
    }

    InitPid(left_steering_pid_, sdf, "left_steering_pid_gain", "left_steering_i_range",
            1500.0, 0.0, 1.0);
    InitPid(right_steering_pid_, sdf, "right_steering_pid_gain", "right_steering_i_range",
            1500.0, 0.0, 1.0);

    // Shared with the gazebo_ros api plugin; absolute topic names only.
    ros::NodeHandle nh;
    cmd_sub_ = nh.subscribe("/cmd_vel", 1, &M10PAckermannDrive::OnCmdVel, this);
    odom_pub_ = nh.advertise<nav_msgs::Odometry>("/odom", 1);
    if (publish_distance_)
      dist_pub_ = nh.advertise<std_msgs::Float32>("/distance", 1);

    update_conn_ = event::Events::ConnectWorldUpdateBegin(
        std::bind(&M10PAckermannDrive::OnUpdate, this));
    last_sim_time_ = world_->SimTime();
    gzmsg << "m10p_ackermann_drive: ready; wheel_base=" << wheel_base_
          << " track=" << track_ << " wheel_radius=" << wheel_radius_ << "\n";
  }

private:
  static double GetDouble(sdf::ElementPtr sdf, const char * key, double fallback)
  {
    return sdf->HasElement(key) ? sdf->Get<double>(key) : fallback;
  }

  static physics::JointPtr GetJoint(
      physics::ModelPtr model, sdf::ElementPtr sdf,
      const char * key, const char * fallback)
  {
    std::string name = sdf->HasElement(key) ? sdf->Get<std::string>(key) : fallback;
    physics::JointPtr joint = model->GetJoint(name);
    if (!joint)
      gzerr << "m10p_ackermann_drive: joint '" << name << "' not found\n";
    return joint;
  }

  static void InitPid(common::PID & pid, sdf::ElementPtr sdf,
                      const char * gain_key, const char * range_key,
                      double p0, double i0, double d0)
  {
    double p = p0, i = i0, d = d0, imin = 0.0, imax = 0.0;
    if (sdf->HasElement(gain_key))
    {
      std::istringstream stream(sdf->Get<std::string>(gain_key));
      stream >> p >> i >> d;
    }
    if (sdf->HasElement(range_key))
    {
      std::istringstream stream(sdf->Get<std::string>(range_key));
      stream >> imin >> imax;
    }
    pid.Init(p, i, d, imax, imin,
             -std::numeric_limits<double>::max(),
             std::numeric_limits<double>::max());
  }

  void OnCmdVel(const geometry_msgs::Twist::ConstPtr & msg)
  {
    cmd_ = *msg;
    last_cmd_time_ = world_->SimTime();
  }

  void OnUpdate()
  {
    const common::Time now = world_->SimTime();
    const double dt = (now - last_sim_time_).Double();
    last_sim_time_ = now;
    if (!std::isfinite(dt) || dt <= 0.0 || dt > 1.0)
      return;  // paused, first oversized step or clock anomaly

    // Skip any cycle whose joint states are not finite: during world
    // loading the physics engine can step before the model is fully
    // initialized, and feeding NaN through the PID into SetForce corrupts
    // the model.
    const double steer_left = front_left_->Position(0);
    const double steer_right = front_right_->Position(0);
    const double omega_left = rear_left_->GetVelocity(0);
    const double omega_right = rear_right_->GetVelocity(0);
    if (!std::isfinite(steer_left) || !std::isfinite(steer_right) ||
        !std::isfinite(omega_left) || !std::isfinite(omega_right))
      return;

    // A one-second watchdog remains safe for a stopped teleop process while
    // also allowing the stock teleop_twist_keyboard (repeat_rate=0) to move
    // the simulated vehicle visibly after each keyboard event.
    double speed = 0.0;
    double steer = 0.0;
    const double command_age = (now - last_cmd_time_).Double();
    if (command_timeout_ <= 0.0 || command_age <= command_timeout_)
    {
      speed = Clamp(cmd_.linear.x, -max_speed_, max_speed_);
      steer = Clamp(cmd_.angular.z, -max_steer_, max_steer_);
      if (speed < 0.0) steer = -steer;  // reverse steering when reversing
    }

    // Steering: PID on the front universal joints' first axis (steering).
    const double tan_steer = tan(steer);
    const double target_left =
        atan2(tan_steer, 1.0 - track_ / 2.0 / wheel_base_ * tan_steer);
    const double target_right =
        atan2(tan_steer, 1.0 + track_ / 2.0 / wheel_base_ * tan_steer);
    // Negative sign: on these universal joints a positive torque moves the
    // wheel towards smaller Position(0); with a plain PID the wheels run
    // away and jam at the steering limit (observed: full left lock during
    // a straight drive).
    front_left_->SetForce(0, -left_steering_pid_.Update(
        target_left - steer_left, dt));
    front_right_->SetForce(0, -right_steering_pid_.Update(
        target_right - steer_right, dt));

    const double target_omega = speed / wheel_radius_;
    // The rear-axle centre travels at the requested speed. Scale each
    // wheel speed by its instantaneous turn radius as on an open differential.
    double wheel_speed_difference = 0.0;
    if (rear_differential_)
    {
      const double tl = std::tan(steer_left);
      const double tr = std::tan(steer_right);
      const double curvature = 0.5 * (tl / (wheel_base_ + track_ * tl / 2.0)
                                    + tr / (wheel_base_ - track_ * tr / 2.0));
      wheel_speed_difference = target_omega * curvature * rear_track_ / 2.0;
    }
    // Drive: ODE velocity motor mode. Joint::SetForce implicitly re-enables
    // the joint links, and waking a slept ODE body corrupts the model pose
    // (the vehicle teleports to the world origin). The velocity motor has
    // no such side effect; the explicit fmax overrides the 12 N m clamp
    // that the joint's <friction> element would otherwise apply.
    rear_left_->SetParam("fmax", 0, 1000.0);
    rear_left_->SetParam("vel", 0, target_omega - wheel_speed_difference);
    rear_right_->SetParam("fmax", 0, 1000.0);
    rear_right_->SetParam("vel", 0, target_omega + wheel_speed_difference);

    // Cosmetic steering wheel follows the average road-wheel angle.
    if (steering_wheel_)
      steering_wheel_->SetPosition(0, (steer_left + steer_right) / 2.0 /
                                      steering_wheel_ratio_);

    // Ground-truth vehicle pose in the Gazebo world (= odom), with the
    // mesh-link offset removed. Use this same frame for pose, twist and TF.
    const auto chassis_pose = chassis_->WorldPose();
    const auto pose = chassis_pose * chassis_to_base_;
    if (!pose.Pos().IsFinite() || !pose.Rot().IsFinite())
      return;
    distance_ += chassis_->WorldLinearVel().Length() * dt;
    odom_accum_ += dt;
    if (odom_accum_ < 1.0 / update_rate_)
      return;
    odom_accum_ = 0.0;

    const auto angular_world = chassis_->WorldAngularVel();
    const auto linear_world = chassis_->WorldLinearVel() +
        angular_world.Cross(pose.Pos() - chassis_pose.Pos());
    const auto vel_base = pose.Rot().RotateVectorReverse(linear_world);
    const auto ang_base = pose.Rot().RotateVectorReverse(angular_world);

    nav_msgs::Odometry odom;
    odom.header.stamp = ros::Time(now.sec, now.nsec);
    odom.header.frame_id = odom_frame_;
    odom.child_frame_id = base_frame_;
    odom.pose.pose.position.x = pose.Pos().X();
    odom.pose.pose.position.y = pose.Pos().Y();
    odom.pose.pose.position.z = pose.Pos().Z();
    odom.pose.pose.orientation.x = pose.Rot().X();
    odom.pose.pose.orientation.y = pose.Rot().Y();
    odom.pose.pose.orientation.z = pose.Rot().Z();
    odom.pose.pose.orientation.w = pose.Rot().W();
    odom.twist.twist.linear.x = vel_base.X();
    odom.twist.twist.linear.y = vel_base.Y();
    odom.twist.twist.linear.z = vel_base.Z();
    odom.twist.twist.angular.x = ang_base.X();
    odom.twist.twist.angular.y = ang_base.Y();
    odom.twist.twist.angular.z = ang_base.Z();
    odom_pub_.publish(odom);

    tf::Transform transform(
        tf::Quaternion(pose.Rot().X(), pose.Rot().Y(), pose.Rot().Z(), pose.Rot().W()),
        tf::Vector3(pose.Pos().X(), pose.Pos().Y(), pose.Pos().Z()));
    tf_broadcaster_.sendTransform(tf::StampedTransform(
        transform, ros::Time(now.sec, now.nsec), odom_frame_, base_frame_));

    if (publish_distance_)
    {
      std_msgs::Float32 distance_msg;
      distance_msg.data = distance_;
      dist_pub_.publish(distance_msg);
    }
  }

  static double Clamp(double value, double lower, double upper)
  {
    return std::max(lower, std::min(upper, value));
  }

  physics::ModelPtr model_;
  physics::WorldPtr world_;
  physics::LinkPtr chassis_;
  ignition::math::Pose3d chassis_to_base_;
  physics::JointPtr front_left_, front_right_, rear_left_, rear_right_;
  physics::JointPtr steering_wheel_;
  common::PID left_steering_pid_, right_steering_pid_;
  event::ConnectionPtr update_conn_;
  ros::Subscriber cmd_sub_;
  ros::Publisher odom_pub_, dist_pub_;
  tf::TransformBroadcaster tf_broadcaster_;
  geometry_msgs::Twist cmd_;
  common::Time last_cmd_time_, last_sim_time_;
  double update_rate_ = 100.0;
  double command_timeout_ = 1.0;
  double max_speed_ = 20.0;
  double max_steer_ = 0.6458;
  double steering_wheel_ratio_ = 12.16;
  double wheel_base_ = 0.0;
  double track_ = 0.0;
  bool rear_differential_ = false;
  double rear_track_ = 0.0;
  double wheel_radius_ = 0.0;
  double distance_ = 0.0;
  double odom_accum_ = 0.0;
  bool publish_distance_ = true;
  std::string odom_frame_ = "odom";
  std::string base_frame_ = "base_link";
};

GZ_REGISTER_MODEL_PLUGIN(M10PAckermannDrive)

}  // namespace gazebo

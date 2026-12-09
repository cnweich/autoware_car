#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>

#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/PhysicsEngine.hh>
#include <gazebo/physics/PhysicsIface.hh>
#include <gazebo/physics/World.hh>
#include <gazebo/rendering/Camera.hh>
#include <gazebo/sensors/CameraSensor.hh>
#include <image_transport/image_transport.h>
#include <ros/ros.h>
#include <sensor_msgs/distortion_models.h>
#include <sensor_msgs/fill_image.h>
#include <sensor_msgs/image_encodings.h>
#include <std_msgs/Bool.h>
#include <std_srvs/SetBool.h>

namespace m10p_gazebo_sim
{
class WindshieldCamera : public gazebo::SensorPlugin
{
public:
  void Load(gazebo::sensors::SensorPtr sensor, sdf::ElementPtr options) override
  {
    sensor_ = std::dynamic_pointer_cast<gazebo::sensors::CameraSensor>(sensor);
    if (!ros::isInitialized() || !sensor_ || !sensor_->Camera() ||
        sensor_->Camera()->ImageFormat() != "R8G8B8")
    {
      gzerr << "Windshield camera requires gazebo_ros and an RGB camera sensor.\n";
      return;
    }

    node_.reset(new ros::NodeHandle(options->Get<std::string>("rosNamespace")));
    image_transport::ImageTransport transport(*node_);
    images_ = transport.advertiseCamera("image_raw", 1);
    state_ = node_->advertise<std_msgs::Bool>("enabled", 1, true);

    const auto camera = sensor_->Camera();
    info_.header.frame_id = options->Get<std::string>("frameName");
    info_.width = camera->ImageWidth();
    info_.height = camera->ImageHeight();
    info_.distortion_model = sensor_msgs::distortion_models::PLUMB_BOB;
    info_.D.assign(5, 0.0);
    const auto projection = camera->ProjectionMatrix();
    const double fx = 0.5 * info_.width * projection(0, 0);
    const double fy = 0.5 * info_.height * projection(1, 1);
    const double cx = 0.5 * info_.width * (1.0 - projection(0, 2));
    const double cy = 0.5 * info_.height * (1.0 + projection(1, 2));
    info_.K = {fx, 0, cx, 0, fy, cy, 0, 0, 1};
    info_.R = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    info_.P = {fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0};

    // The switch lives on the sensor so RViz, recorders and headless runs agree.
    updated_ = sensor_->ConnectUpdated([this]() { publishFrame(); });
    if (options->HasElement("paceWithPhysics") && options->Get<bool>("paceWithPhysics") &&
        sensor_->UpdateRate() > 0)
    {
      frame_period_ = 1.0 / sensor_->UpdateRate();
      const auto world = gazebo::physics::get_world(sensor_->WorldName());
      frame_deadline_ = frame_period_ + 2 * world->Physics()->GetMaxStepSize();
      physics_update_ = gazebo::event::Events::ConnectWorldUpdateBegin(
          [this](const gazebo::common::UpdateInfo &info) { waitForCamera(info.simTime); });
    }
    applyEnabled(node_->param("enabled_at_start", false));
    switch_ = node_->advertiseService("set_enabled", &WindshieldCamera::setEnabled, this);
  }

private:
  void applyEnabled(bool value)
  {
    std::lock_guard<std::mutex> guard(mutex_);
    enabled_ = value;
    wait_budget_ = 0;
    last_frame_ = gazebo::common::Time::Zero;
    waited_for_ = gazebo::common::Time::Zero;
    frame_ready_.notify_all();
    sensor_->SetActive(value);
    std_msgs::Bool msg;
    msg.data = value;
    state_.publish(msg);
  }

  bool setEnabled(std_srvs::SetBool::Request &request, std_srvs::SetBool::Response &response)
  {
    applyEnabled(request.data);
    response.success = true;
    response.message = request.data ? "Front camera on" : "Front camera off";
    return true;
  }

  void waitForCamera(const gazebo::common::Time &now)
  {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!enabled_ || last_frame_ == gazebo::common::Time::Zero)
      return;
    if (now < last_frame_)  // World reset or log rewind.
    {
      wait_budget_ = 0;
      last_frame_ = gazebo::common::Time::Zero;
      waited_for_ = gazebo::common::Time::Zero;
      return;
    }
    if (wait_budget_ <= 0 || last_frame_ == waited_for_ ||
        (now - last_frame_).Double() < frame_deadline_)
      return;

    // Give the renderer a chance to finish the overdue frame. A single bounded
    // wait per frame lets resets, shutdown and simulation-time transport proceed.
    waited_for_ = last_frame_;
    frame_ready_.wait_for(lock, std::chrono::duration<double>(wait_budget_),
                          [this]() { return !enabled_ || last_frame_ != waited_for_; });
  }

  void publishFrame()
  {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!enabled_)
      return;
    const auto stamp = sensor_->LastMeasurementTime();
    if (frame_period_ > 0)
    {
      if (last_frame_ != gazebo::common::Time::Zero && stamp > last_frame_)
      {
        // Accumulate measured lateness, using only as much wall time as this
        // renderer needs. A fast renderer consumes no additional physics time.
        const double lateness = (stamp - last_frame_).Double() - frame_period_;
        wait_budget_ = std::max(0.0, std::min(frame_period_, wait_budget_ + 0.5 * lateness));
      }
      last_frame_ = stamp;
      frame_ready_.notify_all();
    }
    if (images_.getNumSubscribers() == 0)
      return;
    sensor_msgs::Image image;
    image.header = info_.header;
    sensor_msgs::fillImage(image, sensor_msgs::image_encodings::RGB8,
                           info_.height, info_.width, info_.width * 3, sensor_->ImageData());
    images_.publish(image, info_, ros::Time(stamp.sec, stamp.nsec));
  }

  std::mutex mutex_;
  std::condition_variable frame_ready_;
  gazebo::common::Time last_frame_, waited_for_;
  double frame_period_ = 0, frame_deadline_ = 0, wait_budget_ = 0;
  bool enabled_ = false;
  gazebo::sensors::CameraSensorPtr sensor_;
  std::unique_ptr<ros::NodeHandle> node_;
  image_transport::CameraPublisher images_;
  ros::Publisher state_;
  sensor_msgs::CameraInfo info_;
  gazebo::event::ConnectionPtr updated_;
  gazebo::event::ConnectionPtr physics_update_;
  ros::ServiceServer switch_;
};
GZ_REGISTER_SENSOR_PLUGIN(WindshieldCamera)
}  // namespace m10p_gazebo_sim

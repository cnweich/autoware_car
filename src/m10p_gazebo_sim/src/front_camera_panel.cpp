#include <QCheckBox>
#include <QImage>
#include <QPixmap>
#include <QSignalBlocker>
#include <QVBoxLayout>

#include <pluginlib/class_list_macros.h>
#include <ros/ros.h>
#include <rviz/panel.h>
#include <rviz/scaled_image_widget.h>
#include <rviz/visualization_manager.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>
#include <std_msgs/Bool.h>
#include <std_srvs/SetBool.h>

namespace m10p_gazebo_sim
{
class FrontCameraPanel : public rviz::Panel
{
public:
  FrontCameraPanel()
  {
    toggle_ = new QCheckBox("Enable camera", this);
    toggle_->setEnabled(false);
    view_ = new rviz::ScaledImageWidget(0.5f, this);
    view_->setMinimumSize(224, 180);
    view_->hide();

    auto *layout = new QVBoxLayout(this);
    layout->setSizeConstraint(QLayout::SetMinAndMaxSize);
    layout->setContentsMargins(4, 2, 4, 2);
    layout->addWidget(toggle_);
    layout->addWidget(view_);
    connect(toggle_, &QCheckBox::toggled, this, [this](bool requested)
    {
      std_srvs::SetBool command;
      command.request.data = requested;
      if (!switch_.call(command) || !command.response.success)
      {
        const QSignalBlocker block(toggle_);
        toggle_->setChecked(enabled_);
        ROS_WARN("Failed to switch the windshield camera");
      }
    });
  }

  void onInitialize() override
  {
    // State changes and decoded frames both update Qt widgets on RViz's GUI thread.
    node_.setCallbackQueue(vis_manager_->getUpdateQueue());
    switch_ = node_.serviceClient<std_srvs::SetBool>("set_enabled");
    state_ = node_.subscribe("enabled", 1, &FrontCameraPanel::cameraState, this);
  }

private:
  void cameraState(const std_msgs::Bool::ConstPtr &msg)
  {
    enabled_ = msg->data;
    toggle_->setEnabled(true);
    const QSignalBlocker block(toggle_);
    toggle_->setChecked(enabled_);
    if (enabled_ && !images_)
      images_ = node_.subscribe("image_raw", 1, &FrontCameraPanel::showImage, this);
    if (!enabled_)
    {
      images_.shutdown();
      view_->setImage(QPixmap());
    }
    view_->setVisible(enabled_);
  }

  void showImage(const sensor_msgs::Image::ConstPtr &msg)
  {
    if (!enabled_ || msg->encoding != sensor_msgs::image_encodings::RGB8)
      return;
    const QImage image(msg->data.data(), msg->width, msg->height, msg->step, QImage::Format_RGB888);
    view_->setImage(QPixmap::fromImage(image));
  }

  QCheckBox *toggle_;
  rviz::ScaledImageWidget *view_;
  bool enabled_ = false;
  ros::NodeHandle node_{"/sensing/camera/front"};
  ros::ServiceClient switch_;
  ros::Subscriber state_;
  ros::Subscriber images_;
};
}  // namespace m10p_gazebo_sim

PLUGINLIB_EXPORT_CLASS(m10p_gazebo_sim::FrontCameraPanel, rviz::Panel)

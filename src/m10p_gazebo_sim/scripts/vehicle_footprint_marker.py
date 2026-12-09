#!/usr/bin/env python3
"""Publish the vehicle footprint as a live RViz rectangle."""

import os

import rospkg
import rospy
import yaml
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker


class VehicleFootprintMarker(object):
    """Publish an opaque, frame-locked rectangle using the vehicle mesh bounds."""

    def __init__(self):
        root = rospkg.RosPack().get_path("m10p_gazebo_sim")
        with open(os.path.join(root, "models", "m10p_porsche_907_lh", "navigation_geometry.yaml")) as stream:
            geometry = yaml.safe_load(stream)
        planner_config = rospy.get_param("~planner_config", "")
        if planner_config:
            with open(planner_config) as stream:
                geometry.update(yaml.safe_load(stream) or {})

        def extent(key):
            configured = rospy.get_param("~vehicle_" + key, geometry["vehicle_" + key])
            return rospy.get_param("~" + key, configured)

        self.front_extent = extent("front_extent")
        self.rear_extent = extent("rear_extent")
        self.half_width = extent("half_width")
        self.height = rospy.get_param("~height", 0.08)

        self.publisher = rospy.Publisher(
            "/vehicle/footprint_marker", Marker, queue_size=1, latch=True
        )
        self.timer = rospy.Timer(rospy.Duration(0.1), self.publish_marker)

    def publish_marker(self, event):
        marker = Marker()
        marker.header.stamp = rospy.Time.now()
        marker.header.frame_id = "base_link"
        marker.ns = "vehicle_real_size"
        marker.id = 0
        marker.type = Marker.TRIANGLE_LIST
        marker.action = Marker.ADD
        marker.frame_locked = True
        marker.pose.orientation.w = 1.0
        marker.pose.position.z = self.height
        marker.scale.x = marker.scale.y = marker.scale.z = 1.0
        marker.color = ColorRGBA(r=0.0, g=0.75, b=1.0, a=1.0)

        front_left = Point(x=self.front_extent, y=self.half_width)
        front_right = Point(x=self.front_extent, y=-self.half_width)
        rear_left = Point(x=-self.rear_extent, y=self.half_width)
        rear_right = Point(x=-self.rear_extent, y=-self.half_width)
        marker.points = [
            front_left, rear_left, rear_right,
            front_left, rear_right, front_right,
        ]
        # A vertex color selects RViz's unlit material for the entire rectangle.
        marker.colors = [marker.color] * len(marker.points)
        self.publisher.publish(marker)


def main():
    rospy.init_node("vehicle_footprint_marker")
    VehicleFootprintMarker()
    try:
        rospy.spin()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

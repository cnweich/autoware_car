#!/usr/bin/env python3
"""Display the road paint meshes from the active Gazebo world in RViz."""

from xml.etree import ElementTree

import rospy
import yaml
from geometry_msgs.msg import Quaternion
from std_msgs.msg import ColorRGBA
from tf.transformations import quaternion_from_euler
from visualization_msgs.msg import Marker


def road_frame(map_file, planner_config):
    # The world-built map registers paint in map. An unregistered SLAM map
    # uses the configured Gazebo reference frame, normally odom.
    for filename in (map_file, planner_config):
        if filename:
            with open(filename, encoding="utf-8") as stream:
                metadata = yaml.safe_load(stream) or {}
            if "road_reference_frame" in metadata:
                return metadata["road_reference_frame"]
    return "odom"


def paint_marker(world, frame, layer, model, color):
    include = world.find(f"world/include[uri='model://{model}']")
    marker = Marker()
    marker.header.frame_id = frame
    marker.ns = "city_" + layer
    marker.id = 0
    if include is None:
        marker.action = Marker.DELETE
    else:
        x, y, z, roll, pitch, yaw = map(
            float, include.findtext("pose", "0 0 0 0 0 0").split()
        )
        marker.type = Marker.MESH_RESOURCE
        marker.action = Marker.ADD
        marker.frame_locked = True
        marker.mesh_resource = (
            f"package://m10p_gazebo_sim/models/{model}/meshes/{layer}.dae"
        )
        marker.pose.position.x = x
        marker.pose.position.y = y
        # Draw the paint just above the RViz road-constraint overlay.
        marker.pose.position.z = z + 0.05
        marker.pose.orientation = Quaternion(*quaternion_from_euler(roll, pitch, yaw))
        marker.scale.x = marker.scale.y = marker.scale.z = 1.0
        marker.color = color
    return marker


def main():
    rospy.init_node("crosswalk_marker")
    world = ElementTree.parse(rospy.get_param("~world_file"))
    frame = road_frame(
        rospy.get_param("~map_file", ""), rospy.get_param("~planner_config", "")
    )
    layers = []
    white = ColorRGBA(1.0, 1.0, 1.0, 1.0)
    yellow = ColorRGBA(1.0, 0.78, 0.06, 1.0)
    for layer, model, color in (
        ("crosswalks", "m10p_city_crosswalks", white),
        ("lane_dividers", "m10p_city_lane_dividers", yellow),
        ("same_direction_dividers", "m10p_city_lane_dividers", white),
    ):
        publisher = rospy.Publisher("/road/" + layer, Marker, queue_size=1, latch=True)
        layers.append((publisher, paint_marker(world, frame, layer, model, color)))

    def publish(event=None):
        for publisher, marker in layers:
            publisher.publish(marker)

    publish()
    # RViz clears static markers when the Gazebo clock is reset.
    rospy.Timer(rospy.Duration(5), publish, reset=True)
    rospy.spin()


if __name__ == "__main__":
    main()

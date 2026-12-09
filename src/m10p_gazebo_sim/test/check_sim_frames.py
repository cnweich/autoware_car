#!/usr/bin/env python3
"""Live ROS1/Gazebo frame regression check; --drive moves the test vehicle.

Run with mapping.launch gui:=false rviz:=false in an isolated test simulation.
The default checks are read-only. The optional drive test publishes /cmd_vel.
"""

import argparse
import json
import math
import time

import numpy as np
import rospy
import tf
from gazebo_msgs.srv import GetLinkState, GetModelState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, OccupancyGrid
from sensor_msgs.msg import LaserScan
from tf.transformations import quaternion_matrix, translation_matrix


MODEL = "m10p_porsche_907_lh"


def pose_matrix(pose):
    q = pose.orientation
    m = quaternion_matrix([q.x, q.y, q.z, q.w])
    m[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return m


def error(actual, expected):
    delta = np.linalg.inv(expected).dot(actual)
    angle = math.acos(np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1, 1))
    return {"position_m": float(np.linalg.norm(delta[:3, 3])), "angle_rad": angle}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", action="store_true")
    args = parser.parse_args()
    rospy.init_node("check_sim_frames", anonymous=True, disable_signals=True)
    listener = tf.TransformListener()
    rospy.wait_for_service("/gzserver/get_model_state", timeout=30)
    model_state = rospy.ServiceProxy("/gzserver/get_model_state", GetModelState)
    link_state = rospy.ServiceProxy("/gzserver/get_link_state", GetLinkState)

    def model_pose():
        response = model_state(MODEL, "world")
        assert response.success, response.status_message
        return pose_matrix(response.pose)

    def link_pose(name):
        response = link_state(MODEL + "::" + name, "world")
        assert response.success, response.status_message
        return pose_matrix(response.link_state.pose)

    def tf_pose(parent, child):
        listener.waitForTransform(parent, child, rospy.Time(0), rospy.Duration(15))
        xyz, q = listener.lookupTransform(parent, child, rospy.Time(0))
        return translation_matrix(xyz).dot(quaternion_matrix(q))

    time.sleep(2)
    world_base = model_pose()
    odom = rospy.wait_for_message("/odom", Odometry, timeout=15)
    results = {"odom_vs_gazebo": error(pose_matrix(odom.pose.pose), world_base)}
    results["base_tf_vs_gazebo"] = error(tf_pose("odom", "base_link"), world_base)
    results["laser_tf_vs_gazebo"] = error(tf_pose("odom", "laser_link"), link_pose("laser_link"))
    results["camera_tf_vs_gazebo"] = error(tf_pose("odom", "front_camera_link"), link_pose("front_camera_link"))
    front = (link_pose("front_left_wheel")[:3, 3] + link_pose("front_right_wheel")[:3, 3]) / 2
    rear = (link_pose("rear_left_wheel")[:3, 3] + link_pose("rear_right_wheel")[:3, 3]) / 2
    direction = front - rear
    results["base_x_dot_axle_forward"] = float(np.dot(world_base[:3, 0], direction) / np.linalg.norm(direction))
    raw = rospy.wait_for_message("/sensing/lidar/front/scan", LaserScan, timeout=15)
    filtered = rospy.wait_for_message("/sensing/lidar/front/scan_filtered", LaserScan, timeout=15)
    results["scan"] = {"frame": raw.header.frame_id, "points": len(raw.ranges), "raw_inf": sum(math.isinf(r) for r in raw.ranges), "filtered_inf": sum(math.isinf(r) for r in filtered.ranges)}
    grid = rospy.wait_for_message("/map", OccupancyGrid, timeout=20)
    results["map_frame"] = grid.header.frame_id
    results["map_to_odom"] = error(tf_pose("map", "odom"), np.eye(4))
    print(json.dumps(results, indent=2), flush=True)
    for key in ("odom_vs_gazebo", "base_tf_vs_gazebo", "laser_tf_vs_gazebo", "camera_tf_vs_gazebo"):
        assert results[key]["position_m"] < 0.02, (key, results[key])
        assert results[key]["angle_rad"] < 0.01, (key, results[key])
    assert results["base_x_dot_axle_forward"] > 0.999
    assert raw.header.frame_id == "laser_link"
    assert len(raw.ranges) == len(filtered.ranges) == 1637
    assert results["scan"]["filtered_inf"] == 0
    assert grid.header.frame_id == "map"
    assert results["map_to_odom"]["angle_rad"] < 0.02

    if args.drive:
        pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        deadline = time.monotonic() + 10
        while pub.get_num_connections() == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pub.get_num_connections() > 0
        start = model_pose()
        command = Twist()
        command.linear.x = 0.6
        try:
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                pub.publish(command)
                time.sleep(0.05)
        finally:
            for _ in range(10):
                pub.publish(Twist())
                time.sleep(0.05)
        time.sleep(1)
        end = model_pose()
        delta_base = start[:3, :3].T.dot(end[:3, 3] - start[:3, 3])
        print("drive displacement in initial base_link:", delta_base.tolist(), flush=True)
        assert delta_base[0] > 0.5
        assert abs(delta_base[1]) < 0.08, "straight drive must follow base_link +X"
        stopped = rospy.wait_for_message("/odom", Odometry, timeout=10)
        assert abs(stopped.twist.twist.linear.x) < 0.05
        after = error(pose_matrix(stopped.pose.pose), model_pose())
        assert after["angle_rad"] < 0.01
    print("FRAME_CHECK_PASS", flush=True)


if __name__ == "__main__":
    main()

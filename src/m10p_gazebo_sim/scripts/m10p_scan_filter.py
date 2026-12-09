#!/usr/bin/env python3

"""Convert positive-infinite M10P rays into explicit free-space rays.

Gazebo publishes ``+inf`` when the laser sees no obstacle before range_max.
GMapping skips those samples instead of clearing free space, which creates
large radial unknown wedges. This node leaves real measurements and NaNs
unchanged and only converts positive infinity to a configurable range.
"""

import math

import rospy
from sensor_msgs.msg import LaserScan


class PositiveInfinityFilter(object):
    def __init__(self):
        input_topic = rospy.get_param(
            "~input_topic", "/sensing/lidar/front/scan"
        )
        output_topic = rospy.get_param(
            "~output_topic", "/sensing/lidar/front/scan_filtered"
        )
        self._replacement_range = float(
            rospy.get_param("~replacement_range", 29.99)
        )
        self._publisher = rospy.Publisher(
            output_topic, LaserScan, queue_size=1
        )
        self._subscriber = rospy.Subscriber(
            input_topic, LaserScan, self._on_scan, queue_size=1
        )
        rospy.loginfo(
            "M10P +inf filter: %s -> %s, free ray %.3f m",
            input_topic,
            output_topic,
            self._replacement_range,
        )

    def _on_scan(self, scan):
        replacement = min(
            self._replacement_range,
            max(0.0, float(scan.range_max) - 1.0e-6),
        )
        output = LaserScan()
        output.header = scan.header
        output.angle_min = scan.angle_min
        output.angle_max = scan.angle_max
        output.angle_increment = scan.angle_increment
        output.time_increment = scan.time_increment
        output.scan_time = scan.scan_time
        output.range_min = scan.range_min
        output.range_max = scan.range_max
        output.ranges = [
            replacement if math.isinf(value) and value > 0.0 else value
            for value in scan.ranges
        ]
        output.intensities = list(scan.intensities)
        self._publisher.publish(output)


if __name__ == "__main__":
    rospy.init_node("m10p_scan_filter")
    PositiveInfinityFilter()
    rospy.spin()

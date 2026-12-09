#!/usr/bin/env python3

"""Periodically save the gmapping OccupancyGrid as PGM + YAML.

The map on disk is refreshed every ``--period`` seconds and once more from
the last cached message when roslaunch shuts the node down (SIGINT), so
closing the Gazebo GUI still leaves a fresh map behind. The PGM/YAML format
follows map_server's map_saver so the files load directly with map_server.
"""

import argparse
import math
import os
import threading

import rospy
from nav_msgs.msg import OccupancyGrid

# Pixel conventions copied from map_server's map_saver.
FREE_PIXEL = 254
UNKNOWN_PIXEL = 205
OCCUPIED_PIXEL = 0
FREE_THRESHOLD = 25      # occupancy <= 25 means free
OCCUPIED_THRESHOLD = 65  # occupancy >= 65 means occupied


class AutoMapSaver(object):
    def __init__(self, map_prefix, period):
        self._map_prefix = map_prefix
        self._grid = None
        self._lock = threading.Lock()
        rospy.Subscriber("/map", OccupancyGrid, self._on_map, queue_size=1)
        self._timer = rospy.Timer(rospy.Duration(period), self._periodic_save)
        rospy.on_shutdown(self._final_save)

    def _on_map(self, grid):
        with self._lock:
            self._grid = grid

    def _periodic_save(self, event):
        if self._save():
            rospy.loginfo("periodic map save done")

    def _final_save(self):
        # Runs on roslaunch shutdown (SIGINT); the cached grid is still
        # available even if gmapping has already died.
        try:
            if self._save():
                rospy.loginfo("final map save on shutdown done")
        except Exception as exc:  # noqa: BLE001 - best effort during shutdown
            rospy.logwarn("final map save failed: %s" % exc)

    def _save(self):
        with self._lock:
            grid = self._grid
        if grid is None:
            return False

        width = grid.info.width
        height = grid.info.height
        if width <= 0 or height <= 0 or len(grid.data) != width * height:
            rospy.logwarn("ignoring invalid OccupancyGrid: %d x %d, cells=%d"
                          % (width, height, len(grid.data)))
            return False

        # map_saver row order: image row y is grid row (height - y - 1),
        # so the PGM's first line is the top of the map.
        pgm = bytearray(
            "P5\n# CREATOR: m10p_gazebo_sim/auto_map_saver\n%d %d\n255\n"
            % (width, height), "ascii"
        )
        for y in range(height):
            row = bytearray(width)
            base = (height - y - 1) * width
            for x in range(width):
                occupancy = grid.data[base + x]
                if occupancy >= OCCUPIED_THRESHOLD:
                    row[x] = OCCUPIED_PIXEL
                elif 0 <= occupancy <= FREE_THRESHOLD:
                    row[x] = FREE_PIXEL
                else:
                    row[x] = UNKNOWN_PIXEL
            pgm += row

        origin = grid.info.origin.orientation
        yaw = 2.0 * math.atan2(origin.z, origin.w)
        yaml_text = (
            "image: %s.pgm\n"
            "resolution: %f\n"
            "origin: [%f, %f, %f]\n"
            "negate: 0\n"
            "occupied_thresh: 0.65\n"
            "free_thresh: 0.196\n"
        ) % (
            self._map_prefix,
            grid.info.resolution,
            grid.info.origin.position.x,
            grid.info.origin.position.y,
            yaw,
        )

        directory = os.path.dirname(self._map_prefix)
        if directory:
            os.makedirs(directory, exist_ok=True)
        # Atomic tmp + rename so a kill mid-write never corrupts the
        # previous good map on disk.
        pgm_tmp = self._map_prefix + ".pgm.tmp"
        yaml_tmp = self._map_prefix + ".yaml.tmp"
        with open(pgm_tmp, "wb") as handle:
            handle.write(pgm)
        with open(yaml_tmp, "w") as handle:
            handle.write(yaml_text)
        os.replace(pgm_tmp, self._map_prefix + ".pgm")
        os.replace(yaml_tmp, self._map_prefix + ".yaml")
        rospy.loginfo("map saved to %s.pgm (%d bytes) and %s.yaml"
                      % (self._map_prefix, len(pgm), self._map_prefix))
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--map-prefix",
        required=True,
        help="absolute path prefix of the map files to write (no extension)",
    )
    parser.add_argument(
        "--period",
        type=float,
        default=15.0,
        help="seconds between periodic saves (default: 15.0)",
    )
    # roslaunch appends __name:=... and __log:=... to argv; rospy.myargv()
    # strips those remapping args before argparse sees them.
    args = parser.parse_args(rospy.myargv()[1:])

    rospy.init_node("auto_map_saver")
    AutoMapSaver(args.map_prefix, args.period)
    try:
        rospy.spin()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

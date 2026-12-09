#!/usr/bin/env python3
"""Publish the visible Gazebo road surface and its curb edges as static RViz markers."""

from itertools import chain

import rospy
import yaml
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from m10p_gazebo_sim.road_surface import read_surface
from visualization_msgs.msg import Marker, MarkerArray


def polygons(geometry):
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from polygons(part)


def triangles(rings):
    """Slice between consecutive vertex x values. Paired crossings bound disjoint trapezoids."""
    edges = []
    xs = set()
    for ring in rings:
        vertices = list(ring.coords)
        xs.update(x for x, _ in vertices)
        for start, end in zip(vertices, vertices[1:]):
            if start[0] != end[0]:
                edges.append(sorted((start, end)))
    xs = sorted(xs)
    for left, right in zip(xs, xs[1:]):
        spans = []
        for (x0, y0), (x1, y1) in edges:
            if x0 <= left and right <= x1:
                slope = (y1 - y0) / (x1 - x0)
                yl = y0 if left == x0 else y0 + (left - x0) * slope
                yr = y1 if right == x1 else y0 + (right - x0) * slope
                spans.append((yl, yr))
        spans.sort(key=sum)  # Vertical order at the middle of the slab.
        for (bottom_l, bottom_r), (top_l, top_r) in zip(spans[::2], spans[1::2]):
            if top_r > bottom_r:
                yield (left, bottom_l), (right, bottom_r), (right, top_r)
            if top_l > bottom_l:
                yield (left, bottom_l), (right, top_r), (left, top_l)


def make_markers(geometry, frame):
    fill = Marker(ns="drivable_road_surface", type=Marker.TRIANGLE_LIST)
    edge = Marker(ns="actual_road_boundaries", type=Marker.LINE_LIST)
    for marker in (fill, edge):
        marker.header.frame_id = frame
        marker.frame_locked = True
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = 1.0
        marker.action = Marker.DELETE if geometry.is_empty else Marker.ADD

    fill.color = ColorRGBA(0.32, 0.83, 0.44, 1.0)
    edge.scale.x = 0.14
    edge.color = ColorRGBA(0.28, 0.62, 0.36, 0.80)
    for polygon in polygons(geometry):
        rings = [polygon.exterior, *polygon.interiors]
        for x, y in chain.from_iterable(triangles(rings)):
            fill.points.append(Point(x, y, 0.025))
        for ring in rings:
            coords = list(ring.coords)
            for start, end in zip(coords, coords[1:]):
                edge.points.extend((Point(*start, 0.045), Point(*end, 0.045)))

    # Per-vertex alpha enables RViz's unlit, transparent triangle material.
    fill.colors = [ColorRGBA(fill.color.r, fill.color.g, fill.color.b, 0.27)] * len(fill.points)
    return MarkerArray(markers=[fill, edge])


def settings(filename):
    if not filename:
        return {}
    with open(filename, encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def main():
    rospy.init_node("road_surface_marker")
    config = settings(rospy.get_param("~planner_config", ""))
    metadata = settings(rospy.get_param("~map_file", ""))
    frame = metadata.get("road_reference_frame", config.get("road_reference_frame", "odom"))
    world_file = config.get("road_world_file") or rospy.get_param("~world_file")
    surface = read_surface(world_file, config.get("road_name_prefix", "road_"))
    message = make_markers(surface, frame)
    publisher = rospy.Publisher("/road_constraints", MarkerArray, queue_size=1, latch=True)
    publisher.publish(message)
    # RViz clears its markers when simulation time is reset, even on a latched topic.
    rospy.Timer(rospy.Duration(5), lambda _: publisher.publish(message), reset=True)
    rospy.loginfo("RViz road surface ready in %s (%.1f m²)", frame, surface.area)
    rospy.spin()


if __name__ == "__main__":
    main()

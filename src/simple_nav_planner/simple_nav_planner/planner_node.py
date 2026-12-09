"""ROS 1 node combining global A* and local RDA control."""

import math
import os
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rospkg
import rospy
import yaml
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .algorithms import (
    GridMap,
    Pose2D,
    RouteProgress,
    arrival_speed_limit,
    detour_body_headings,
    normalize_angle,
    curvature_speed_limit,
    scan_to_points,
    scan_detour_path,
    transform_points_2d,
)
from m10p_gazebo_sim.road_surface import read_surface
from .lane_reference import LaneReference
from .kinematic_path import KinematicPlanner
from .curb_clearance import CurbClearance, surface_mask
from shapely.affinity import affine_transform
from .official_rda import OfficialRDACommand, OfficialRDAController
from .road_network import RoadNetwork


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny, cosy)


def goal_pose_reached(pose, goal, goal_yaw, position_tolerance, yaw_tolerance):
    return (math.hypot(pose.x - goal[0], pose.y - goal[1]) <= position_tolerance
            and (goal_yaw is None or abs(normalize_angle(goal_yaw - pose.yaw)) <= yaw_tolerance))


class _Logger(object):
    """Tiny rospy adapter keeping the `get_logger()` interface from the
    ROS 2 version (the regression tests call it through a harness)."""

    def info(self, message):
        rospy.loginfo(message)

    def warning(self, message):
        rospy.logwarn(message)

    def warn(self, message):
        rospy.logwarn(message)

    def error(self, message):
        rospy.logerr(message)


class SimpleNavPlanner(object):
    # Parameter defaults; values from the YAML file loaded into the node's
    # private namespace override them.
    lane_reference = None
    _waiting_for_obstacle = False
    _PARAM_DEFAULTS = {
        "global_frame": "map",
        "base_frame": "base_link",
        "map_topic": "/map",
        "odom_topic": "/odom",
        "goal_topic": "/goal_pose",
        "scan_topic": "/sensing/lidar/front/scan",
        "cmd_vel_topic": "/cmd_vel",
        "control_rate": 20.0,
        "max_speed": 5.0,
        "max_steer": 0.6458,
        "robot_radius": 0.912,
        "rda_receding": 12,
        "rda_sample_time": 0.15,
        "rda_iter_num": 2,
        "rda_process_num": 1,
        "rda_accelerated": True,
        "rda_max_obstacles": 4,
        "rda_scan_eps": 0.2,
        "rda_scan_min_samples": 6,
        "rda_scan_min_extent": 0.10,
        "rda_scan_max_range": 18.0,
        "rda_path_resolution": 0.25,
        "rda_max_linear_accel": 1.0,
        "rda_max_steer_rate": 0.5,
        "rda_iter_threshold": 0.2,
        "rda_slack_gain": 8.0,
        "rda_max_sd": 0.3,
        "rda_min_sd": 0.05,
        "rda_ws": 1.0,
        "rda_wu": 0.5,
        "rda_ro1": 200.0,
        "rda_ro2": 1.0,
        "rda_obstacle_smoothing": 0.35,
        "goal_tolerance": 0.30,
        "goal_yaw_tolerance": math.radians(5.0),
        "goal_slowdown_distance": 3.0,
        "goal_min_speed": 0.15,
        "goal_progress_timeout": 12.0,
        "goal_pass_distance": 1.5,
        "virtual_map_resolution": 0.5,
        "virtual_map_margin": 12.0,
        "road_constraints_enabled": True,
        "road_world_file": "",
        "road_name_prefix": "road_",
        "road_reference_frame": "odom",
        "road_edge_margin": 0.3,
        "curb_overlap_speed": 0.8,
        "path_min_turn_radius": 3.4,
        "path_corner_resolution": 0.25,
        "corner_speed": 4.3,
        "corner_lookahead_distance": 8.0,
        "corner_curvature_threshold": 0.10,
        "road_blocked_replan_cycles": 3,
        "road_blocked_replan_cooldown": 2.0,
    }

    def __init__(self) -> None:
        self._logger = _Logger()
        model_root = rospkg.RosPack().get_path("m10p_gazebo_sim")
        profile = os.path.join(model_root, "models", "m10p_porsche_907_lh", "navigation_geometry.yaml")
        with open(profile) as stream:
            self._defaults = dict(self._PARAM_DEFAULTS, **yaml.safe_load(stream))

        self.global_frame = str(self._param("global_frame"))
        self.base_frame = str(self._param("base_frame"))
        self.goal_tolerance = float(self._param("goal_tolerance"))
        self.goal_yaw_tolerance = float(self._param("goal_yaw_tolerance"))
        self.goal_slowdown_distance = float(
            self._param("goal_slowdown_distance")
        )
        self.goal_min_speed = float(self._param("goal_min_speed"))
        self.goal_progress_timeout = float(
            self._param("goal_progress_timeout")
        )
        self.goal_pass_distance = float(self._param("goal_pass_distance"))
        self.virtual_resolution = float(self._param("virtual_map_resolution"))
        self.virtual_margin = float(self._param("virtual_map_margin"))
        self.road_constraints_enabled = bool(
            self._param("road_constraints_enabled")
        )
        self.road_reference_frame = str(
            self._param("road_reference_frame")
        )
        self.road_edge_margin = float(self._param("road_edge_margin"))
        self.curb_overlap_speed = float(self._param("curb_overlap_speed"))
        if not math.isfinite(self.curb_overlap_speed) or self.curb_overlap_speed <= 0:
            raise ValueError("curb_overlap_speed must be finite and positive")
        self.vehicle_length = float(self._param("vehicle_length"))
        self.vehicle_width = float(self._param("vehicle_width"))
        self.vehicle_front_extent = float(
            self._param("vehicle_front_extent")
        )
        self.vehicle_rear_extent = float(
            self._param("vehicle_rear_extent")
        )
        self.vehicle_half_width = float(
            self._param("vehicle_half_width")
        )
        # Honour a larger legacy obstacle radius as extra body clearance.
        self.planning_margin = max(self.road_edge_margin,
                                   float(self._param("robot_radius")) - self.vehicle_half_width)
        self.path_min_turn_radius = float(
            self._param("path_min_turn_radius")
        )
        self.path_corner_resolution = float(
            self._param("path_corner_resolution")
        )
        self.wheelbase = float(self._param("wheelbase"))
        self.max_linear_accel = float(self._param("rda_max_linear_accel"))
        self.corner_speed = float(self._param("corner_speed"))
        self.corner_lookahead_distance = float(
            self._param("corner_lookahead_distance")
        )
        self.corner_curvature_threshold = float(
            self._param("corner_curvature_threshold")
        )
        self.road_blocked_replan_cycles = max(
            1, int(self._param("road_blocked_replan_cycles"))
        )
        self.road_blocked_replan_cooldown = max(
            0.1, float(self._param("road_blocked_replan_cooldown"))
        )

        self.global_planner = rospy.get_param("~global_planner", "right_lane")
        if self.global_planner not in ("right_lane", "hybrid_astar"):
            raise ValueError("global_planner must be right_lane or hybrid_astar")
        max_steer = float(self._param("max_steer"))
        if self.global_planner == "right_lane" and self.road_constraints_enabled:
            max_steer = float(rospy.get_param("~lane_max_steer", max_steer))
        if not (0. < max_steer < math.pi / 2 and self.wheelbase > 0.):
            raise ValueError("Ackermann planning requires positive wheelbase and max_steer in (0, pi/2)")
        self.path_min_turn_radius = max(self.path_min_turn_radius, self.wheelbase / math.tan(max_steer))
        self.get_logger().info(
            "initializing official RDA MPC/ADMM model (first start may take a few seconds)"
        )
        self.rda = OfficialRDAController(
            max_speed=float(self._param("max_speed")),
            max_steer=max_steer,
            wheelbase=self.wheelbase,
            rear_axle_offset=float(self._param("rear_axle_offset")),
            front_extent=self.vehicle_front_extent,
            rear_extent=self.vehicle_rear_extent,
            half_width=self.vehicle_half_width,
            max_linear_accel=self.max_linear_accel,
            max_steer_rate=float(self._param("rda_max_steer_rate")),
            receding=int(self._param("rda_receding")),
            sample_time=float(self._param("rda_sample_time")),
            iter_num=int(self._param("rda_iter_num")),
            process_num=int(self._param("rda_process_num")),
            accelerated=bool(self._param("rda_accelerated")),
            max_obstacles=int(self._param("rda_max_obstacles")),
            scan_eps=float(self._param("rda_scan_eps")),
            scan_min_samples=int(self._param("rda_scan_min_samples")),
            scan_min_extent=float(self._param("rda_scan_min_extent")),
            scan_max_range=float(self._param("rda_scan_max_range")),
            path_resolution=float(self._param("rda_path_resolution")),
            iter_threshold=float(self._param("rda_iter_threshold")),
            slack_gain=float(self._param("rda_slack_gain")),
            max_sd=float(self._param("rda_max_sd")),
            min_sd=float(self._param("rda_min_sd")),
            ws=float(self._param("rda_ws")),
            wu=float(self._param("rda_wu")),
            ro1=float(self._param("rda_ro1")),
            ro2=float(self._param("rda_ro2")),
            obstacle_smoothing=float(
                self._param("rda_obstacle_smoothing")
            ),
        )

        map_file = rospy.get_param("~map_file", "")
        if self.road_constraints_enabled and map_file:
            with open(map_file, encoding="utf-8") as stream:
                metadata = yaml.safe_load(stream)
            self.road_reference_frame = metadata.get("road_reference_frame", self.road_reference_frame)

        self.one_way_sections = ()
        self.one_way_roads = rospy.get_param("~one_way_roads", {})
        self._odom_world_pose = None
        self._curb_frame = None
        self.shoulders = None
        self.lane_reference = None
        self._lane_origin = np.zeros(2)
        self._lane_yaw = 0.
        self.road_network_source: Optional[RoadNetwork] = None
        self.active_road_raw_mask = None
        self._paved_search_mask = None
        self.constrained_grid: Optional[GridMap] = None
        self._road_footprint_offsets = self._make_road_footprint_offsets()
        if self.road_constraints_enabled:
            world_file = str(self._param("road_world_file"))
            if not world_file:
                world_file = os.path.join(
                    rospkg.RosPack().get_path("m10p_gazebo_sim"),
                    "worlds", "m10p_nav_city.world",
                )
            prefix = str(self._param("road_name_prefix"))
            self.road_network_source = RoadNetwork.from_sdf(world_file, prefix)
            vehicle_sdf = rospy.get_param("~shoulder_vehicle_model", "")
            surface = read_surface(world_file, prefix)
            if vehicle_sdf:
                self.shoulders = CurbClearance(world_file, vehicle_sdf, surface,
                                              self.vehicle_front_extent, self.vehicle_rear_extent,
                                              self.vehicle_half_width)
            if self.global_planner == "right_lane":
                self.lane_reference = LaneReference(
                    self.road_network_source, surface,
                    self.vehicle_front_extent + self.planning_margin,
                    self.vehicle_rear_extent + self.planning_margin,
                    self.vehicle_half_width + self.planning_margin,
                    self.rda.rear_axle_offset, self.wheelbase, max_steer, self.path_corner_resolution,
                    self.one_way_roads, rospy.get_param("~one_way_lane_counts", {}), self.shoulders)
                self.rda.enable_lane_control(self.vehicle_front_extent, self.vehicle_rear_extent,
                                             self.vehicle_half_width)
                self.rda.passage_visible = self._passage_visible
                self.rda.local_passage.road_sweep = self._lane_sweep_drivable
                if self.shoulders is not None:
                    self.rda.local_passage.curb_speed_limit = self._curb_speed_limit

        self.grid: Optional[GridMap] = None
        self.pose: Optional[Pose2D] = None
        self.forward_speed = 0.0
        self.goal: Optional[Tuple[float, float]] = None
        self._goal_yaw = None
        self._path_headings = []
        self._slow_parking_entry = False
        self.path: List[Tuple[float, float]] = []
        self.scan_points: List[Tuple[float, float]] = []
        self.scan_ready = False
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer)
        self._tf_warning_reported = False
        self._scan_tf_warning_reported = False
        self._invalid_map_warning_reported = False

        map_topic = str(self._param("map_topic"))
        odom_topic = str(self._param("odom_topic"))
        goal_topic = str(self._param("goal_topic"))
        scan_topic = str(self._param("scan_topic"))
        cmd_topic = str(self._param("cmd_vel_topic"))

        self.path_pub = rospy.Publisher("plan", Path, queue_size=1)
        self.cmd_pub = rospy.Publisher(cmd_topic, Twist, queue_size=10)
        self._rda_paths_visible = False
        self.rda_path_pub = rospy.Publisher("/rda_opt_path", Path, queue_size=1)
        self.rda_ref_pub = rospy.Publisher("/rda_ref_states", Path, queue_size=1)
        self.rda_obstacle_pub = rospy.Publisher(
            "/rda_obs_markers", MarkerArray, queue_size=1
        )
        control_rate = max(1.0, float(self._param("control_rate")))
        self._control_period = 1.0 / control_rate
        rospy.on_shutdown(self._publish_stop)
        self._command_active = False
        self._stop_hold_until = 0.0
        self._closest_goal_distance = math.inf
        self._last_cmd_linear = 0.0
        self._last_cmd_tick = None
        self._route_progress = None
        self._last_detour_check = -math.inf
        self._progress_reference = 0.0
        self._last_progress_time = None
        self._plan_pending = False
        self._last_status_log = 0.0
        self._last_rda_error_log = 0.0
        self._road_blocked_cycles = 0
        self._last_road_replan_time = 0.0
        self._navigation_lock = threading.RLock()
        self.map_sub = rospy.Subscriber(
            map_topic, OccupancyGrid, self._on_map, queue_size=1
        )
        self.odom_sub = rospy.Subscriber(
            odom_topic, Odometry, self._on_odom, queue_size=20
        )
        self.goal_sub = rospy.Subscriber(
            goal_topic, PoseStamped, self._on_goal, queue_size=10
        )
        self.scan_sub = rospy.Subscriber(
            scan_topic, LaserScan, self._on_scan, queue_size=10
        )
        self.control_timer = rospy.Timer(
            rospy.Duration(self._control_period), self._on_control_timer, reset=True
        )
        self.get_logger().info(
            "Noetic simple navigation ready: global %s + official RDA MPC/ADMM; "
            "goal topic=%s" % (self.global_planner, goal_topic)
        )
        if self.road_network_source is not None:
            widths = sorted({segment.width for segment in self.road_network_source.segments})
            self.get_logger().info(
                "road constraints ready: %d SDF road segments, actual widths=%s m, "
                "vehicle=%.2f x %.2f m, curb check=%s"
                % (len(self.road_network_source.segments), widths,
                   self.vehicle_length, self.vehicle_width,
                   "Gazebo chassis mesh" if self.shoulders else
                   "padded footprint (%.2f m)" % self.road_edge_margin)
            )

    def _param(self, name):
        return rospy.get_param("~" + name, self._defaults[name])

    def get_logger(self) -> _Logger:
        return self._logger

    def _on_map(self, message: OccupancyGrid) -> None:
        width = int(message.info.width)
        height = int(message.info.height)
        resolution = float(message.info.resolution)
        expected_cells = width * height
        if (width <= 0 or height <= 0 or resolution <= 0.0
                or len(message.data) != expected_cells):
            if not self._invalid_map_warning_reported:
                self.get_logger().warning(
                    "ignoring startup OccupancyGrid placeholder: %d x %d, "
                    "resolution=%.3f, cells=%d"
                    % (width, height, resolution, len(message.data))
                )
                self._invalid_map_warning_reported = True
            return
        self._invalid_map_warning_reported = False
        orientation = message.info.origin.orientation
        yaw = abs(quaternion_to_yaw(orientation.x, orientation.y, orientation.z, orientation.w))
        if yaw > 1.0e-3:
            self.get_logger().warning("rotated OccupancyGrid origins are not supported")
            return
        first_map = self.grid is None
        self.grid = GridMap(
            width=width,
            height=height,
            resolution=resolution,
            origin_x=message.info.origin.position.x,
            origin_y=message.info.origin.position.y,
            data=message.data,
        )
        if self.goal is None:
            self.constrained_grid = None
        if first_map and self.goal is not None:
            self._plan_pending = True

    def _on_odom(self, message: Odometry) -> None:
        self.forward_speed = message.twist.twist.linear.x
        if message.header.frame_id == "odom":
            position = message.pose.pose.position
            q = message.pose.pose.orientation
            self._odom_world_pose = (position.x, position.y, quaternion_to_yaw(q.x, q.y, q.z, q.w))
        if self.global_frame == message.header.frame_id or self.global_frame == "odom":
            position = message.pose.pose.position
            orientation = message.pose.pose.orientation
            self.pose = Pose2D(
                position.x,
                position.y,
                quaternion_to_yaw(
                    orientation.x, orientation.y, orientation.z, orientation.w
                ),
            )
        else:
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.global_frame, self.base_frame, rospy.Time(0)
                )
            except TransformException as error:
                # Do not keep driving using the last (now stale) map pose.
                self.pose = None
                if self.goal is not None:
                    self._publish_stop()
                if not self._tf_warning_reported:
                    self.get_logger().warning(
                        "waiting for TF %s -> %s: %s"
                        % (self.global_frame, self.base_frame, error)
                    )
                    self._tf_warning_reported = True
                return
            translation = transform.transform.translation
            rotation = transform.transform.rotation
            self.pose = Pose2D(
                translation.x,
                translation.y,
                quaternion_to_yaw(rotation.x, rotation.y, rotation.z, rotation.w),
            )
            self._tf_warning_reported = False

    def _make_road_footprint_offsets(self) -> List[Tuple[float, float]]:
        """Sample the perimeter of the vehicle plus the requested edge margin."""
        minimum_x = -self.vehicle_rear_extent - self.road_edge_margin
        maximum_x = self.vehicle_front_extent + self.road_edge_margin
        half_width = self.vehicle_half_width + self.road_edge_margin
        spacing = 0.25
        offsets = []
        x_count = max(
            2, int(math.ceil((maximum_x - minimum_x) / spacing)) + 1
        )
        y_count = max(2, int(math.ceil(2.0 * half_width / spacing)) + 1)
        for index in range(x_count):
            x = minimum_x + (maximum_x - minimum_x) * index / (x_count - 1)
            offsets.extend(((x, -half_width), (x, half_width)))
        for index in range(y_count):
            y = -half_width + 2.0 * half_width * index / (y_count - 1)
            offsets.extend(((minimum_x, y), (maximum_x, y)))
        return offsets

    def _road_network_in_map(self) -> RoadNetwork:
        if self.road_network_source is None:
            raise RuntimeError("road network was not loaded")
        if self.global_frame == self.road_reference_frame:
            return self.road_network_source
        try:
            transform = self.tf_buffer.lookup_transform(
                self.global_frame, self.road_reference_frame, rospy.Time(0)
            )
        except TransformException as error:
            raise RuntimeError(
                "road alignment TF %s <- %s is unavailable: %s"
                % (self.global_frame, self.road_reference_frame, error)
            )
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        return self.road_network_source.transformed(
            translation.x,
            translation.y,
            quaternion_to_yaw(rotation.x, rotation.y, rotation.z, rotation.w),
        )

    def _prepare_road_grid(self) -> GridMap:
        if self.grid is None:
            raise RuntimeError("occupancy grid is not ready")
        if not self.road_constraints_enabled:
            self.constrained_grid = self.grid
            return self.grid
        network = self._road_network_in_map()
        self.one_way_sections = network.one_way_sections(self.one_way_roads)
        if self.shoulders is not None or self.lane_reference is not None:
            a, b = self.road_network_source.segments[0], network.segments[0]
            def angle(segment):
                return math.atan2(segment.end[1]-segment.start[1], segment.end[0]-segment.start[0])
            self._lane_yaw = angle(b) - angle(a)
            c, s = math.cos(self._lane_yaw), math.sin(self._lane_yaw)
            self._lane_rotation = np.array([[c, -s], [s, c]])
            self._lane_origin = np.asarray(b.start) - self._lane_rotation @ a.start
        if self.shoulders is not None:
            transform = (c, -s, s, c, *self._lane_origin)
            envelope = affine_transform(self.shoulders.envelope, transform)
            origin = np.array([self.grid.origin_x, self.grid.origin_y]) + .5*self.grid.resolution
            shape = (self.grid.height, self.grid.width)
            raw_mask = surface_mask(envelope, origin, self.grid.resolution, shape).astype(bool)
            # Coarse goal gate only. Orientation and underbody get checked by
            # the directed planner or Hybrid A* against the exact SDF outlines.
            centre_mask = raw_mask
            if self.global_planner == "hybrid_astar":
                self._paved_search_mask = network.raw_mask(self.grid)
        else:
            clearance = self.vehicle_width / 2.0 + self.road_edge_margin
            raw_mask = network.raw_mask(self.grid)
            centre_mask = network.center_mask(self.grid, clearance)
        free = (~self.grid.obstacle_mask()).astype(np.uint8)
        self._static_clearance = cv2.distanceTransform(
            free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        ) * self.grid.resolution
        self.active_road_raw_mask = raw_mask
        self.constrained_grid = GridMap(
            width=self.grid.width,
            height=self.grid.height,
            resolution=self.grid.resolution,
            origin_x=self.grid.origin_x,
            origin_y=self.grid.origin_y,
            data=self.grid.data,
            occupied_threshold=self.grid.occupied_threshold,
            allow_unknown=self.grid.allow_unknown,
            drivable_data=centre_mask.reshape(-1),
        )
        return self.constrained_grid

    def _shoulder_sweep_drivable(self, xy, direction):
        return self.shoulders.fits((xy-self._lane_origin) @ self._lane_rotation,
                                  direction @ self._lane_rotation)

    def _update_curb_frame(self):
        # The Gazebo drive publishes world-relative odometry. Carry the
        # local prediction from its estimated start onto the physical car.
        if self._odom_world_pose is None:
            self._curb_frame = None
            return
        x, y, yaw = self._odom_world_pose
        angle = yaw - self.pose.yaw
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        offset = np.array([x, y]) - rotation @ [self.pose.x, self.pose.y]
        self._curb_frame = (offset, rotation)

    def _curb_world_poses(self, xy, direction):
        if self._curb_frame is None:
            return (xy-self._lane_origin) @ self._lane_rotation, direction @ self._lane_rotation
        offset, rotation = self._curb_frame
        return xy @ rotation.T + offset, direction @ rotation.T

    def _curb_speed_limit(self, poses):
        direction = np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))
        xy, direction = self._curb_world_poses(poses[:, :2], direction)
        if self.shoulders.paved_region.fits(xy, direction):
            return self.rda.max_speed
        return min(self.rda.max_speed, self.curb_overlap_speed)

    def _lane_sweep_drivable(self, poses):
        poses = np.asarray(poses)
        xy = (poses[:,:2]-self._lane_origin) @ self._lane_rotation
        if not self.lane_reference.free(xy, poses[:, 2]-self._lane_yaw):
            return False
        if self.shoulders is not None and self._curb_frame is not None:
            direction = np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))
            return self.shoulders.fits(*self._curb_world_poses(poses[:, :2], direction))
        return True

    def _road_pose_is_drivable(self, x: float, y: float, yaw: float) -> bool:
        if getattr(self, "lane_reference", None) is not None:
            return self._lane_sweep_drivable(np.array([[x, y, yaw]]))
        grid = self.constrained_grid
        raw = self.active_road_raw_mask
        if not self.road_constraints_enabled:
            return True
        if grid is None or raw is None:
            return False
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        if not RoadNetwork.headings_allowed(getattr(self, "one_way_sections", ()),
                                            np.array([x, y]), np.array([cosine, sine])):
            return False
        if getattr(self, "shoulders", None) is not None:
            return self.shoulders.fits(*self._curb_world_poses(np.array([[x, y]]),
                                                               np.array([[cosine, sine]])))
        for ox, oy in self._road_footprint_offsets:
            point = (x + cosine * ox - sine * oy, y + sine * ox + cosine * oy)
            cell = grid.world_to_cell(point)
            if not grid.in_bounds(cell) or not bool(raw[cell[1], cell[0]]):
                return False
        return True

    def _road_obstacle_is_relevant(self, vertices) -> bool:
        """Keep scan clusters that overlap the actual drivable road surface."""
        raw = self.active_road_raw_mask
        grid = self.constrained_grid
        if not self.road_constraints_enabled or raw is None or grid is None:
            return True
        count = int(vertices.shape[1])
        samples = [
            (
                float(sum(vertices[0, :]) / count),
                float(sum(vertices[1, :]) / count),
            )
        ]
        for index in range(count):
            following = (index + 1) % count
            x = float(vertices[0, index])
            y = float(vertices[1, index])
            samples.append((x, y))
            samples.append((
                0.5 * (x + float(vertices[0, following])),
                0.5 * (y + float(vertices[1, following])),
            ))
        for point in samples:
            cell = grid.world_to_cell(point)
            if grid.in_bounds(cell) and bool(raw[cell[1], cell[0]]):
                return True
        return False

    def _on_goal(self, message: PoseStamped) -> None:
        # rospy runs goal callbacks and timer callbacks on different threads.
        # A stopped replan must finish before a replacement goal takes ownership.
        with self._navigation_lock:
            self._accept_goal(message)

    def _accept_goal(self, message: PoseStamped) -> None:
        if message.header.frame_id and message.header.frame_id != self.global_frame:
            self.get_logger().error(
                "goal frame '%s' does not match '%s'; goal rejected"
                % (message.header.frame_id, self.global_frame)
            )
            return
        requested_goal = (message.pose.position.x, message.pose.position.y)
        q = message.pose.orientation
        components = (q.x, q.y, q.z, q.w)
        if not all(math.isfinite(v) for v in (*requested_goal, *components)):
            self.get_logger().error("goal rejected: non-finite position or quaternion")
            return
        norm = math.sqrt(sum(v * v for v in components))
        goal_yaw = quaternion_to_yaw(*(v / norm for v in components)) if norm > 1.e-9 else None
        self._publish_stop()
        self.rda.reset()
        self.goal = requested_goal
        self._waiting_for_obstacle = False
        self._goal_yaw = goal_yaw
        self.path = []
        self._path_headings = []
        planning_grid = None
        try:
            if self.road_constraints_enabled or self.grid is not None:
                planning_grid = self._prepare_road_grid()
        except RuntimeError as error:
            self._finish_goal("goal rejected: %s" % error, reached=False)
            self._publish_path()
            return
        if planning_grid is not None:
            cell = planning_grid.world_to_cell(requested_goal)
            if not planning_grid.in_bounds(cell) or not planning_grid.road_drivable(cell):
                self._finish_goal("goal rejected: (%.2f, %.2f) is outside the vehicle-safe road area"
                                  % requested_goal, reached=False)
                self._publish_path()
                return
        self._plan_pending = True
        self._stop_hold_until = 0.0
        self._closest_goal_distance = math.inf
        self._last_progress_time = None
        if self.pose is not None and goal_pose_reached(
                self.pose, self.goal, goal_yaw, self.goal_tolerance, self.goal_yaw_tolerance):
            self._finish_goal("goal reached")
            self._publish_path()
            return
        if self.pose is not None and abs(self.forward_speed) < 0.08:
            self._plan(planning_grid)
        else:
            self._publish_path()

    def _on_scan(self, message: LaserScan) -> None:
        points = scan_to_points(
            message.ranges,
            message.angle_min,
            message.angle_increment,
            message.range_min,
            message.range_max,
        )
        scan_frame = message.header.frame_id
        self._latest_scan = message
        self.rda.scan_stamp = message.header.stamp.to_sec()
        if not scan_frame or scan_frame == self.base_frame:
            self._scan_mount = (0., 0., 0.)
            self.scan_points = points
            self.scan_ready = True
            return
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame, scan_frame, rospy.Time(0)
            )
        except TransformException as error:
            self.scan_ready = False
            if not self._scan_tf_warning_reported:
                self.get_logger().warning(
                    "waiting for laser TF %s -> %s: %s"
                    % (self.base_frame, scan_frame, error)
                )
                self._scan_tf_warning_reported = True
            return
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        self._scan_mount = (translation.x, translation.y,
                            quaternion_to_yaw(rotation.x, rotation.y, rotation.z, rotation.w))
        self.scan_points = transform_points_2d(
            points,
            translation.x,
            translation.y,
            quaternion_to_yaw(rotation.x, rotation.y, rotation.z, rotation.w),
        )
        self.scan_ready = True
        self._scan_tf_warning_reported = False

    def _passage_visible(self, point):
        scan = self._latest_scan
        dx, dy, yaw = self._scan_mount
        c, s = math.cos(self.pose.yaw), math.sin(self.pose.yaw)
        delta = point - [self.pose.x+c*dx-s*dy, self.pose.y+s*dx+c*dy]
        distance = np.linalg.norm(delta)
        bearing = normalize_angle(math.atan2(delta[1], delta[0]) - self.pose.yaw - yaw)
        i = round((bearing-scan.angle_min)/scan.angle_increment)
        if i < 0 or i >= len(scan.ranges):
            return False
        rays = np.asarray(scan.ranges[max(0,i-2):i+3])
        return distance <= scan.range_max and bool(np.all(rays >= distance-.20))

    def _search_path(self, grid, start):
        if getattr(self, "lane_reference", None) is not None:
            local = self._lane_rotation.T @ (np.array([start.x, start.y]) - self._lane_origin)
            goal = self._lane_rotation.T @ (np.asarray(self.goal) - self._lane_origin)
            yaw = self._goal_yaw - self._lane_yaw if self._goal_yaw is not None else None
            path = self.lane_reference.plan(Pose2D(*local, start.yaw-self._lane_yaw), goal, yaw)
            return [Pose2D(*(self._lane_rotation @ [q.x, q.y] + self._lane_origin),
                           normalize_angle(q.yaw+self._lane_yaw)) for q in path]
        dimensions = (self.vehicle_front_extent + self.planning_margin,
                      self.vehicle_rear_extent + self.planning_margin,
                      self.vehicle_half_width + self.planning_margin, self.rda.rear_axle_offset,
                      self.path_min_turn_radius, self.path_corner_resolution)
        one_way = getattr(self, "one_way_sections", ())
        if getattr(self, "shoulders", None) is None:
            road = self.active_road_raw_mask if self.road_constraints_enabled else None
            return KinematicPlanner(grid, road, *dimensions, one_way_sections=one_way).plan(
                start, self.goal, self._goal_yaw)

        # Prefer the existing fast pavement-only search for ordinary routes.
        # A candidate enters the controller only after the same CAD sweep.
        paved = KinematicPlanner(grid, self._paved_search_mask, *dimensions, one_way_sections=one_way)
        path = paved.plan(start, self.goal, self._goal_yaw)
        if path:
            xy = np.array([(p.x, p.y) for p in path])
            yaw = np.array([p.yaw for p in path])
            if self._shoulder_sweep_drivable(xy, np.column_stack((np.cos(yaw), np.sin(yaw)))):
                return path
        planner = KinematicPlanner(grid, None, *dimensions, one_way_sections=one_way,
                                   terrain_check=self._shoulder_sweep_drivable,
                                   terrain_mask=self.active_road_raw_mask)
        return planner.plan(start, self.goal, self._goal_yaw)

    def _plan(self, planning_grid: Optional[GridMap] = None) -> None:
        if self.pose is None or self.goal is None:
            return
        self._plan_pending = False
        self._publish_stop()
        try:
            if self.road_constraints_enabled:
                # A stopped replan must use the current map and road alignment.
                grid = planning_grid if planning_grid is not None else self._prepare_road_grid()
            else:
                grid = self.grid or self._virtual_grid(self.pose, self.goal)
        except RuntimeError as error:
            self._finish_goal("road-constrained planning unavailable: %s" % error, reached=False)
            self._publish_path()
            return
        self._last_detour_check = -math.inf
        start = self.pose
        planner_name = "Right-lane" if getattr(self, "lane_reference", None) is not None else "Hybrid A*"
        states = self._search_path(grid, start)
        if len(states) < 2:
            self._finish_goal(planner_name + " found no path to the requested goal pose; vehicle stopped",
                              reached=False)
            self._publish_path()
            return
        self.path = [(state.x, state.y) for state in states]
        self._path_headings = [state.yaw for state in states]
        try:
            self.rda.update_path(self.path, start.yaw, self._path_headings)
        except (RuntimeError, ValueError) as error:
            self._finish_goal("official RDA rejected %s path: %s" % (planner_name, error), reached=False)
            self._publish_path()
            return
        self._route_progress = RouteProgress(self.path)
        self._closest_goal_distance = math.inf
        # A curved parking entry may need full steering right up to the goal.
        # Give the steering actuator time to settle before the last axle length.
        tail = self._route_progress.stations.searchsorted(
            max(0., self._route_progress.stations[-1] - 2 * self.wheelbase))
        tail_yaw = np.unwrap(self._path_headings[tail:])
        self._slow_parking_entry = self._goal_yaw is not None and np.ptp(tail_yaw) > self.goal_yaw_tolerance
        if getattr(self, "shoulders", None) is not None:
            # Only a stop next to a curb needs this docking envelope. Through
            # traffic keeps its road speed alongside the very same curb.
            goal_xy = (np.asarray(self.path[-1]) - self._lane_origin) @ self._lane_rotation
            self._slow_parking_entry |= self.shoulders.curbside_stop(
                goal_xy, self._path_headings[-1] - self._lane_yaw)
        if getattr(self, "lane_reference", None) is not None:
            yaw = np.unwrap(self._path_headings)
            rear = np.asarray(self.path)-self.rda.rear_axle_offset*np.column_stack((np.cos(yaw),np.sin(yaw)))
            ds = np.maximum(1.e-6,np.linalg.norm(np.diff(rear,axis=0),axis=1))
            steer = np.arctan2(2*self.wheelbase*np.sin(np.diff(yaw)/2),ds)
            slope = abs(np.diff(steer))/np.maximum(.05,(ds[1:]+ds[:-1])/2)
            limits = np.full(len(yaw),self.rda.max_speed)
            limits[1:-1] = np.minimum(limits[1:-1], self.rda._mpc.car_tuple.max_acce[1]/np.maximum(.001,slope))
            if self.shoulders is not None:
                local_xy = (np.asarray(self.path) - self._lane_origin) @ self._lane_rotation
                local_u = np.column_stack((np.cos(yaw-self._lane_yaw), np.sin(yaw-self._lane_yaw)))
                # Screen contiguous sections rather than rasterizing every pose.
                for k in range(0, len(ds), 8):
                    end = min(k + 9, len(yaw))
                    if not self.shoulders.paved_region.fits(local_xy[k:end], local_u[k:end]):
                        limits[k:end] = np.minimum(limits[k:end], self.curb_overlap_speed)
            self._lane_speed_limits = self._smooth_lane_speed_profile(limits, steer, ds)
        self._progress_reference = 0.0
        # A replacement path has a new arc-length origin. Keep the stall clock
        # running so repeatedly replanning in place still leads to a stop.
        self._publish_path()
        self._road_blocked_cycles = 0
        self._command_active = False
        source = "OccupancyGrid" if self.grid is not None else "virtual open grid"
        if getattr(self, "lane_reference", None) is not None:
            source = "Gazebo road surface"
        self.get_logger().info((planner_name + " path ready (%d poses, %s)") % (len(self.path), source))

    def _smooth_lane_speed_profile(self, limits, steer, ds):
        """Make the lane speed limit glide through bends and towards the goal.

        Steering-rate limits spike at the entry and exit of every bend, which
        produced a brake-surge-brake pattern. Hold each bend at its slowest
        entry/exit value, end at the goal speed, then bound deceleration and
        acceleration over the travelled distance.
        """
        limits = np.array(limits, dtype=float)
        ds = np.maximum(1.e-6, np.asarray(ds, dtype=float))
        limits[-1] = min(limits[-1], self.goal_min_speed)
        raw = limits.copy()
        turning = np.zeros(len(limits), dtype=bool)
        bend = np.abs(np.asarray(steer)) > 0.12
        turning[:-1] |= bend
        turning[1:] |= bend
        pad = max(1, int(round(1. / max(.05, float(np.median(ds))))))
        i = 0
        while i < len(turning):
            if not turning[i]:
                i += 1
                continue
            j = i
            while j < len(turning) and turning[j]:
                j += 1
            lo, hi = max(0, i - pad), min(len(limits), j + pad)
            limits[i:j] = np.minimum(limits[i:j], float(np.min(raw[lo:hi])) + .4)
            i = j
        for i in range(len(ds) - 1, -1, -1):
            limits[i] = min(limits[i], math.sqrt(limits[i + 1]**2 + 2. * self.max_linear_accel * ds[i]))
        for i in range(len(ds)):
            limits[i + 1] = min(limits[i + 1], math.sqrt(limits[i]**2 + 2. * .8 * self.max_linear_accel * ds[i]))
        return limits

    def _smooth_linear_command(self, target, tick, emergency=False, brake_scale=1.5):
        """Slew-rate limit the published forward speed (hard stop only if emergency)."""
        if emergency:
            self._last_cmd_linear = 0.0
            self._last_cmd_tick = tick
            return 0.0
        prev = getattr(self, "_last_cmd_linear", None)
        prev_tick = getattr(self, "_last_cmd_tick", None)
        measured = max(0.0, float(getattr(self, "forward_speed", 0.0)))
        if prev is None or prev_tick is None or tick < prev_tick:
            prev = measured
            dt = float(getattr(self, "_control_period", 0.05))
        else:
            dt = min(0.25, max(0.01, tick - prev_tick))
            if prev > measured + 0.5:
                prev = measured + 0.5
        max_accel = max(0.1, float(getattr(self, "max_linear_accel", 1.0)))
        target = max(0.0, float(target))
        smoothed = min(prev + max_accel * dt, max(prev - brake_scale * max_accel * dt, target))
        self._last_cmd_linear = smoothed
        self._last_cmd_tick = tick
        return smoothed

    def _virtual_grid(self, pose: Pose2D, goal: Tuple[float, float]) -> GridMap:
        minimum_x = min(pose.x, goal[0]) - self.virtual_margin
        minimum_y = min(pose.y, goal[1]) - self.virtual_margin
        maximum_x = max(pose.x, goal[0]) + self.virtual_margin
        maximum_y = max(pose.y, goal[1]) + self.virtual_margin
        width = max(3, int(math.ceil((maximum_x - minimum_x) / self.virtual_resolution)))
        height = max(3, int(math.ceil((maximum_y - minimum_y) / self.virtual_resolution)))
        return GridMap(
            width=width,
            height=height,
            resolution=self.virtual_resolution,
            origin_x=minimum_x,
            origin_y=minimum_y,
            data=[0] * (width * height),
        )

    def _publish_path(self) -> None:
        states = (Pose2D(x, y, yaw) for (x, y), yaw in zip(self.path, self._path_headings))
        self.path_pub.publish(self._states_to_path(states))

    def _on_control_timer(self, _event) -> None:
        with self._navigation_lock:
            # A queued TimerEvent may predate a long, synchronous goal search.
            # Start tracking elapsed simulation time after acquiring the lock.
            self._control(rospy.Time.now().to_sec())

    def _control(self, tick=None) -> None:
        if self.goal is None:
            if time.monotonic() < self._stop_hold_until:
                self._publish_stop()
            return
        if self.pose is not None and self._plan_pending:
            self._publish_stop()
            if abs(self.forward_speed) < 0.08:
                self._plan()
            return
        if self.pose is None or not self.path:
            self._publish_stop()
            return
        distance = math.hypot(self.goal[0] - self.pose.x, self.goal[1] - self.pose.y)
        now = time.monotonic()
        if goal_pose_reached(self.pose, self.goal, self._goal_yaw,
                             self.goal_tolerance, self.goal_yaw_tolerance):
            self._finish_goal("goal reached")
            return
        station = self._route_progress.update(self.pose.x, self.pose.y)
        remaining = self._route_progress.remaining
        if remaining <= self.goal_pass_distance:
            self._closest_goal_distance = min(self._closest_goal_distance, distance)
        if (remaining <= self.goal_pass_distance
                and self._closest_goal_distance <= self.goal_pass_distance
                and distance >= self._closest_goal_distance + 0.3):
            self._finish_goal(
                "goal passed: closest %.2f m, now %.2f m; stopping"
                % (self._closest_goal_distance, distance), reached=False
            )
            return
        if tick is None:
            tick = now
        if (self._last_progress_time is None or tick < self._last_progress_time
                or station >= self._progress_reference + 0.2):
            self._progress_reference = station
            self._last_progress_time = tick
        if getattr(self, "_waiting_for_obstacle", False):
            self._last_progress_time = tick
        if tick - self._last_progress_time >= self.goal_progress_timeout:
            self._finish_goal(
                "no goal progress for %.1f s at %.2f m; stopping"
                % (self.goal_progress_timeout, distance), reached=False
            )
            return
        if not self.scan_ready:
            self._publish_stop()
            return
        speed_limit = arrival_speed_limit(
            max(distance, remaining),
            self.goal_tolerance,
            self.rda.max_speed,
            self.goal_slowdown_distance,
            self.goal_min_speed,
        )
        speed_limit = min(
            max(self.goal_min_speed, speed_limit),
            curvature_speed_limit(
                self.pose,
                self.path,
                self.rda.max_speed,
                self.corner_speed,
                self.corner_lookahead_distance,
                self.corner_curvature_threshold,
                wheelbase=self.wheelbase,
                design_radius=self.path_min_turn_radius,
                braking_accel=self.max_linear_accel,
                route=self._route_progress,
            ),
        )
        if getattr(self, "lane_reference", None) is not None:
            speed_limit = min(speed_limit, max(.18, np.interp(
                station, self._route_progress.stations, self._lane_speed_limits)))
        if self._slow_parking_entry:
            dock_speed = self.wheelbase / self.rda.horizon_time * .5
            braking_room = max(0., remaining - 2 * self.wheelbase)
            speed_limit = min(max(speed_limit, .6 * dock_speed),
                              math.sqrt(dock_speed**2 + 2 * self.max_linear_accel * braking_room))
        if getattr(self, "shoulders", None) is not None:
            self._update_curb_frame()
            body_pose = np.array([[self.pose.x, self.pose.y, self.pose.yaw]])
            speed_limit = min(speed_limit, self._curb_speed_limit(body_pose))
        self.rda.control_stamp = tick
        compute_start = time.monotonic()
        try:
            command = self.rda.command(
                self.pose,
                self.path,
                self.scan_points,
                speed_limit=speed_limit,
                measured_speed=self.forward_speed,
                body_headings=self._path_headings,
                pose_is_drivable=(
                    self._road_pose_is_drivable
                    if self.road_constraints_enabled else None
                ),
                obstacle_is_relevant=(
                    self._road_obstacle_is_relevant
                    if self.road_constraints_enabled else None
                ),
            )
        except Exception as error:
            self._publish_stop()
            if now - self._last_rda_error_log >= 2.0:
                self.get_logger().error("official RDA solve failed; stopping: %s" % error)
                self._last_rda_error_log = now
            return
        compute_time = time.monotonic() - compute_start
        self._publish_rda_diagnostics(command)
        lane_mode = getattr(self, "lane_reference", None) is not None
        if (not lane_mode and self.road_constraints_enabled
                and command.obstacle_polygons and not command.road_blocked and not command.arrived
                and (tick < self._last_detour_check or tick - self._last_detour_check >= 0.25)):
            self._last_detour_check = tick
            detour = scan_detour_path(
                self._route_progress, self.pose, command.obstacle_polygons, self.constrained_grid,
                self.active_road_raw_mask, self._static_clearance, self.vehicle_front_extent,
                self.vehicle_rear_extent, self.vehicle_half_width, self.road_edge_margin,
                self.path_min_turn_radius, self.rda.rear_axle_offset, self.rda.scan_max_range,
            )
            headings = None
            if detour:
                headings = detour_body_headings(detour, self.path, self._path_headings,
                                               self.pose.yaw, self.rda.rear_axle_offset)
            if headings is not None and not RoadNetwork.headings_allowed(
                    self.one_way_sections, np.asarray(detour),
                    np.column_stack((np.cos(headings), np.sin(headings)))).all():
                headings = None
            if headings is not None and getattr(self, "shoulders", None) is not None:
                directions = np.column_stack((np.cos(headings), np.sin(headings)))
                if not self._shoulder_sweep_drivable(np.asarray(detour), directions):
                    headings = None
            if headings is not None:
                self.rda.update_path(detour, self.pose.yaw, headings)
                self._path_headings = headings
                self.path = detour
                self._route_progress = RouteProgress(detour)
                self._progress_reference = 0.0
                self._publish_path()
                self.get_logger().info("following a verified local detour around a scan obstacle")
        # The upstream 'arrive' flag only measures a waypoint index. The
        # physical position check above owns goal completion.
        if lane_mode:
            waiting = getattr(command, "obstacle_blocked", False) or command.road_blocked
            if waiting and not self._waiting_for_obstacle:
                self.get_logger().info("RDA waiting for a clear passage; keeping lane reference")
            self._waiting_for_obstacle = waiting
            if waiting:
                local = getattr(self.rda, "local_passage", None)
                clearance = float(getattr(local, "last_gap", math.inf))
                emergency = bool(command.road_blocked or clearance < 0.45
                                 or self.forward_speed < 0.15)
                hold = Twist()
                hold.linear.x = self._smooth_linear_command(0.0, tick, emergency=emergency,
                                                            brake_scale=1.8)
                hold.angular.z = command.steering
                self.cmd_pub.publish(hold)
                return
            if command.arrived:
                self._publish_stop()
                return
        if command.road_blocked or command.arrived:
            self._road_blocked_cycles += 1
            self._publish_stop()
            if (
                self._road_blocked_cycles >= self.road_blocked_replan_cycles
                and now - self._last_road_replan_time
                >= self.road_blocked_replan_cooldown
            ):
                self._last_road_replan_time = now
                reason = ("RDA road prediction blocked" if command.road_blocked
                          else "RDA reference ended outside goal tolerance")
                self.get_logger().warning(
                    "%s for %d cycles; stopped and replanning from the current pose"
                    % (reason, self._road_blocked_cycles)
                )
                self._plan_pending = True
            return
        self._road_blocked_cycles = 0
        message = Twist()
        local = getattr(self.rda, "local_passage", None)
        clearance = float(getattr(local, "last_gap", math.inf))
        message.linear.x = self._smooth_linear_command(
            command.linear, tick, brake_scale=3.0 if clearance < 0.45 else 1.5)
        # Match rda_ros: execute the first optimized Ackermann command without
        # a second filter. The solver already constrains steering increments;
        # post-filtering creates model mismatch and phase-lag oscillation.
        message.angular.z = command.steering
        self.cmd_pub.publish(message)
        if now - self._last_status_log >= 2.0:
            self.get_logger().info(
                "tracking: pose=(%.2f, %.2f) goal=(%.2f, %.2f) distance=%.2f "
                "speed=%.2f steer=%.2f obstacles=%d RDA=%.3f s total=%.3f s%s"
                % (self.pose.x, self.pose.y, self.goal[0], self.goal[1],
                   distance, message.linear.x, command.steering,
                   command.obstacle_count, command.solver_time, compute_time,
                   " road-blocked" if command.road_blocked else "")
            )
            self._last_status_log = now
        if not self._command_active:
            self.get_logger().info(
                "RDA control active: linear=%.2f m/s steering=%.2f rad, goal=%.2f m"
                % (message.linear.x, command.steering, distance)
            )
            self._command_active = True

    def _states_to_path(self, states) -> Path:
        message = Path()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = self.global_frame
        for state in states:
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x = state.x
            pose.pose.position.y = state.y
            pose.pose.orientation.z = math.sin(state.yaw / 2.0)
            pose.pose.orientation.w = math.cos(state.yaw / 2.0)
            message.poses.append(pose)
        return message

    def _publish_rda_diagnostics(self, command: OfficialRDACommand) -> None:
        self.rda_path_pub.publish(self._states_to_path(command.predicted_states))
        self.rda_ref_pub.publish(self._states_to_path(command.reference_states))
        self._rda_paths_visible = bool(command.predicted_states or command.reference_states)
        markers = MarkerArray()
        stamp = rospy.Time.now()
        for index, polygon in enumerate(command.obstacle_polygons):
            marker = Marker()
            marker.header.frame_id = self.global_frame
            marker.header.stamp = stamp
            marker.ns = "official_rda_obstacles"
            marker.id = index
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.08
            marker.color.r = 0.1
            marker.color.g = 0.45
            marker.color.b = 1.0
            marker.color.a = 1.0
            marker.lifetime = rospy.Duration(1.0)
            closed = tuple(polygon) + (polygon[0],) if polygon else ()
            marker.points = [Point(x=x, y=y, z=0.10) for x, y in closed]
            markers.markers.append(marker)
        self.rda_obstacle_pub.publish(markers)

    def _finish_goal(self, status: str, reached: bool = True) -> None:
        self._publish_stop()
        self.rda.reset()
        self.path = []
        self.goal = None
        self._goal_yaw = None
        self._path_headings = []
        self._plan_pending = False
        self._road_blocked_cycles = 0
        self._stop_hold_until = time.monotonic() + 1.0
        if reached:
            self.get_logger().info(status)
        else:
            self.get_logger().warning(status)

    def _publish_stop(self) -> None:
        self.cmd_pub.publish(Twist())
        self._command_active = False
        self._last_cmd_linear = 0.0
        self._last_cmd_tick = None
        if self._rda_paths_visible:
            empty = self._states_to_path(())
            self.rda_path_pub.publish(empty)
            self.rda_ref_pub.publish(empty)
            self._rda_paths_visible = False


def main() -> None:
    rospy.init_node("simple_nav_planner")
    SimpleNavPlanner()
    try:
        rospy.spin()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

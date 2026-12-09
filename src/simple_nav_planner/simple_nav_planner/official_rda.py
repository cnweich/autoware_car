"""ROS-independent adapter for hanruihua/RDA-planner.

Both global planners supply body-centre poses converted to the rear axle here.
The official MPC and accelerated ADMM solver use lidar clusters in the map frame.

RDA-planner: https://github.com/hanruihua/RDA-planner (MIT)
rda_ros:     https://github.com/hanruihua/rda_ros (GPL-2.0)
"""

from collections import namedtuple
from dataclasses import dataclass
import math
import time
import warnings
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .algorithms import Point, Pose2D, bicycle_body_headings


RobotTuple = namedtuple(
    "robot_tuple", "G h cone_type wheelbase max_speed max_acce dynamics"
)
ObstacleTuple = namedtuple(
    "rda_obs_tuple", "center radius vertex cone_type velocity"
)


@dataclass(frozen=True)
class OfficialRDACommand:
    linear: float
    steering: float
    solver_time: float
    obstacle_count: int
    predicted_states: Tuple[Pose2D, ...]
    reference_states: Tuple[Pose2D, ...]
    obstacle_polygons: Tuple[Tuple[Point, ...], ...]
    road_blocked: bool = False
    arrived: bool = False
    obstacle_blocked: bool = False


def _polygon_halfspaces(vertices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Port of rda_ros.generate_Gh for a counter-clockwise 2xN polygon."""
    count = vertices.shape[1]
    G = np.zeros((count, 2))
    h = np.zeros((count, 1))
    for index in range(count):
        current = vertices[:, index]
        following = vertices[:, (index + 1) % count]
        difference = following - current
        a = difference[1]
        b = -difference[0]
        G[index] = (a, b)
        h[index, 0] = a * current[0] + b * current[1]
    return G, h


def reference_path(path: Sequence[Point], resolution: float) -> List[np.ndarray]:
    """Densify a reference polyline and add the heading required by RDA MPC."""
    if len(path) < 2:
        return []
    resolution = max(0.05, float(resolution))
    points: List[Point] = [path[0]]
    for start, end in zip(path, path[1:]):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        distance = math.hypot(dx, dy)
        steps = max(1, int(math.ceil(distance / resolution)))
        for step in range(1, steps + 1):
            ratio = step / float(steps)
            points.append((start[0] + ratio * dx, start[1] + ratio * dy))

    result: List[np.ndarray] = []
    previous_yaw = 0.0
    for index, point in enumerate(points):
        if index + 1 < len(points):
            following = points[index + 1]
            previous_yaw = math.atan2(following[1] - point[1], following[0] - point[0])
        result.append(np.array([[point[0]], [point[1]], [previous_yaw]], dtype=float))
    return result


class OfficialRDAController:
    """Thin adapter around the official MPC and accelerated ADMM RDA solver."""

    def __init__(
        self,
        max_speed: float,
        max_steer: float,
        wheelbase: float,
        front_extent: float,
        rear_extent: float,
        half_width: float,
        max_linear_accel: float = 1.0,
        max_steer_rate: float = 0.5,
        receding: int = 10,
        sample_time: float = 0.1,
        iter_num: int = 2,
        process_num: int = 1,
        accelerated: bool = True,
        max_obstacles: int = 4,
        scan_eps: float = 0.2,
        scan_min_samples: int = 6,
        scan_min_extent: float = 0.10,
        scan_max_range: float = 15.0,
        path_resolution: float = 0.25,
        iter_threshold: float = 0.2,
        slack_gain: float = 8.0,
        max_sd: float = 0.3,
        min_sd: float = 0.05,
        ws: float = 1.0,
        wu: float = 0.5,
        ro1: float = 200.0,
        ro2: float = 1.0,
        obstacle_smoothing: float = 0.35,
        rear_axle_offset: float = 0.0,
    ) -> None:
        try:
            from sklearn.cluster import DBSCAN
            from .ackermann_mpc import ProjectedAckermannMPC
        except ImportError as error:
            raise RuntimeError(
                "official RDA dependencies are unavailable; run scripts/install_rda.sh"
            ) from error

        self._dbscan = DBSCAN
        self.max_speed = max(0.05, float(max_speed))
        self.max_steer = max(0.05, float(max_steer))
        self.max_obstacles = max(0, int(max_obstacles))
        # Upstream RDA_solver documents zero obstacles, but its current
        # zero-sized parameter branch leaves an internal loop index undefined.
        # Keep one dormant solver slot while allowing scan obstacle use to be
        # disabled with rda_max_obstacles: 0.
        solver_obstacle_slots = max(1, self.max_obstacles)
        self.scan_eps = max(0.02, float(scan_eps))
        self.scan_min_samples = max(2, int(scan_min_samples))
        self.scan_min_extent = max(0.02, float(scan_min_extent))
        self.scan_max_range = max(1.0, float(scan_max_range))
        self.path_resolution = max(0.05, float(path_resolution))
        self.obstacle_smoothing = min(1.0, max(0.0, float(obstacle_smoothing)))
        self._tracked_obstacle_boxes: List[np.ndarray] = []
        self._path_signature = None
        self._reference_path: List[np.ndarray] = []

        self.rear_axle_offset = float(rear_axle_offset)
        vertices = np.array(
            [
                [-float(rear_extent), float(front_extent), float(front_extent), -float(rear_extent)],
                [-float(half_width), -float(half_width), float(half_width), float(half_width)],
            ]
        )
        vertices[0, :] += self.rear_axle_offset
        G, h = _polygon_halfspaces(vertices)
        receding = max(2, int(receding))
        sample_time = max(0.05, float(sample_time))
        max_linear_accel = max(0.01, float(max_linear_accel))
        # The solver spaces reference poses at a constant speed. Over horizon T,
        # acceleration a adds at most a*T/2 to the reachable average speed.
        self.horizon_time = receding * sample_time
        self._reference_speed_increment = 0.5 * max_linear_accel * self.horizon_time
        robot = RobotTuple(
            G,
            h,
            "Rpositive",
            float(wheelbase),
            [self.max_speed, self.max_steer],
            [max_linear_accel, max(0.01, float(max_steer_rate))],
            "acker",
        )
        self._mpc = ProjectedAckermannMPC(
            robot,
            [],
            receding=receding,
            sample_time=sample_time,
            iter_num=max(1, int(iter_num)),
            enable_reverse=False,
            rda_obstacle=False,
            obstacle_order=True,
            max_edge_num=4,
            max_obs_num=solver_obstacle_slots,
            process_num=max(1, int(process_num)),
            accelerated=bool(accelerated),
            time_print=False,
            goal_index_threshold=1,
            iter_threshold=float(iter_threshold),
            slack_gain=float(slack_gain),
            max_sd=float(max_sd),
            min_sd=float(min_sd),
            ws=float(ws),
            wu=float(wu),
            ro1=float(ro1),
            ro2=float(ro2),
        )

    def enable_lane_control(self, front, rear, width):
        from .local_lane import LocalPassage
        # ROS checks the actual terminal position and heading. Keep solving
        # at the last sample until those tolerances are met.
        self._mpc.goal_index_threshold = 0
        self.local_passage = LocalPassage(self._mpc, self.rear_axle_offset, front, rear, width)

    def update_path(self, path: Sequence[Point], initial_yaw: Optional[float] = None,
                    body_headings: Optional[Sequence[float]] = None) -> None:
        points = tuple((float(x), float(y)) for x, y in path)
        headings = tuple(body_headings) if body_headings is not None else None
        signature = (points, headings)
        if signature == self._path_signature:
            return
        if len(points) < 2:
            raise ValueError("RDA requires at least two global-path points")
        if headings is None:
            converted = reference_path(points, self.path_resolution)
            centres = np.array([value[:2, 0] for value in converted])
            yaw0 = float(converted[0][2, 0]) if initial_yaw is None else initial_yaw
            headings = (bicycle_body_headings(centres, yaw0, self.rear_axle_offset)
                        if self.rear_axle_offset else [ref[2, 0] for ref in converted])
        else:
            centres = np.asarray(points)
            if len(headings) != len(points):
                raise ValueError("one body heading is required per path sample")
        converted = [np.array([[x - self.rear_axle_offset * math.cos(yaw)],
                               [y - self.rear_axle_offset * math.sin(yaw)], [yaw]])
                     for (x, y), yaw in zip(centres, headings)]
        self._reference_path = converted
        self._path_signature = signature
        self._mpc.update_ref_path(converted)
        self._mpc.parking_preview = body_headings is not None

    def reset(self) -> None:
        self._mpc.reset()
        if getattr(self, "local_passage", None):
            self.local_passage.reset()
        self._path_signature = None
        self._reference_path = []
        self._tracked_obstacle_boxes = []

    @staticmethod
    def _axis_aligned_box(box: np.ndarray, min_extent: float = 0.0) -> np.ndarray:
        """Return a consistently ordered CCW box for temporal association."""
        minimum = np.min(box, axis=1)
        maximum = np.max(box, axis=1)
        padding = 0.5 * np.maximum(min_extent - (maximum - minimum), 0.0)
        minimum = minimum - padding
        maximum = maximum + padding
        return np.array([
            [minimum[0], maximum[0], maximum[0], minimum[0]],
            [minimum[1], minimum[1], maximum[1], maximum[1]],
        ], dtype=float)

    def _stabilize_obstacle_boxes(
        self, boxes: Sequence[np.ndarray]
    ) -> List[np.ndarray]:
        """Associate and low-pass scan clusters in the fixed global frame."""
        current = [self._axis_aligned_box(box) for box in boxes]
        if not current or not self._tracked_obstacle_boxes:
            self._tracked_obstacle_boxes = current
            return current
        alpha = self.obstacle_smoothing
        previous_centres = [
            np.mean(box, axis=1) for box in self._tracked_obstacle_boxes
        ]
        used = set()
        stabilized: List[np.ndarray] = []
        for box in current:
            centre = np.mean(box, axis=1)
            matches = [
                (float(np.linalg.norm(centre - previous_centres[index])), index)
                for index in range(len(previous_centres)) if index not in used
            ]
            distance, match = min(matches) if matches else (math.inf, -1)
            if match >= 0 and distance <= 2.0:
                used.add(match)
                box = (
                    alpha * box
                    + (1.0 - alpha) * self._tracked_obstacle_boxes[match]
                )
            stabilized.append(box)
        self._tracked_obstacle_boxes = stabilized
        return stabilized

    def _scan_obstacles(
        self,
        pose: Pose2D,
        scan_points: Sequence[Point],
        obstacle_is_relevant: Optional[Callable[[np.ndarray], bool]] = None,
    ) -> Tuple[List[ObstacleTuple], Tuple[Tuple[Point, ...], ...]]:
        self._all_scan_boxes = []
        if self.max_obstacles == 0 or len(scan_points) < self.scan_min_samples:
            self._tracked_obstacle_boxes = []
            return [], ()
        points = np.asarray(scan_points, dtype=float).reshape((-1, 2))
        finite = np.isfinite(points).all(axis=1)
        ranges = np.linalg.norm(points, axis=1)
        points = points[finite & (ranges <= self.scan_max_range)]
        if len(points) < self.scan_min_samples:
            self._tracked_obstacle_boxes = []
            return [], ()
        labels = self._dbscan(
            eps=self.scan_eps, min_samples=self.scan_min_samples
        ).fit_predict(points)
        cosine = math.cos(pose.yaw)
        sine = math.sin(pose.yaw)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        translation = np.array([[pose.x], [pose.y]])
        candidates = []
        for label in np.unique(labels):
            if label < 0:
                continue
            cluster = points[labels == label]
            if len(cluster) < 3:
                continue
            # Bound measured returns once, in the frame used by RDA and tracking.
            # Bounding an already rotated rectangle can extend into the next lane.
            global_box = self._axis_aligned_box(
                rotation @ cluster.T + translation, self.scan_min_extent
            )
            if (
                obstacle_is_relevant is not None
                and not obstacle_is_relevant(global_box)
            ):
                continue
            minimum_range = float(np.min(np.linalg.norm(cluster, axis=1)))
            candidates.append((minimum_range, global_box))
        candidates.sort(key=lambda item: item[0])
        self._all_scan_boxes = [b.T.copy() for _,b in candidates]
        selected = candidates[: self.max_obstacles]
        stable_boxes = self._stabilize_obstacle_boxes(
            [box for _, box in selected]
        )
        velocity = np.zeros((2, 1))
        obstacles = [
            ObstacleTuple(None, None, box, "Rpositive", velocity)
            for box in stable_boxes
        ]
        polygons = tuple(
            tuple((float(box[0, index]), float(box[1, index])) for index in range(box.shape[1]))
            for box in stable_boxes
        )
        return obstacles, polygons

    def _states(self, values: Sequence[np.ndarray]) -> Tuple[Pose2D, ...]:
        # All ROS diagnostics and road footprint checks refer to base_link.
        states = []
        for value in values:
            x, y, yaw = map(float, value[:, 0])
            states.append(Pose2D(x + self.rear_axle_offset * math.cos(yaw),
                                 y + self.rear_axle_offset * math.sin(yaw), yaw))
        return tuple(states)

    def command(
        self,
        pose: Pose2D,
        path: Sequence[Point],
        scan_points: Sequence[Point],
        speed_limit: Optional[float] = None,
        pose_is_drivable: Optional[Callable[[float, float, float], bool]] = None,
        obstacle_is_relevant: Optional[Callable[[np.ndarray], bool]] = None,
        measured_speed: Optional[float] = None,
        body_headings: Optional[Sequence[float]] = None,
    ) -> OfficialRDACommand:
        if len(path) < 2:
            return OfficialRDACommand(0.0, 0.0, 0.0, 0, (), (), ())
        self.update_path(path, pose.yaw, body_headings)
        reference_speed = self.max_speed if speed_limit is None else min(
            self.max_speed, max(0.0, float(speed_limit))
        )
        if measured_speed is not None:
            forward_speed = max(0.0, measured_speed) if math.isfinite(measured_speed) else 0.0
            reference_speed = min(reference_speed, forward_speed + self._reference_speed_increment)
        if reference_speed <= 0.0:
            return OfficialRDACommand(0.0, 0.0, 0.0, 0, (), (), ())

        obstacles, polygons = self._scan_obstacles(
            pose, scan_points, obstacle_is_relevant=obstacle_is_relevant
        )
        state = np.array([[pose.x - self.rear_axle_offset * math.cos(pose.yaw)],
                          [pose.y - self.rear_axle_offset * math.sin(pose.yaw)],
                          [pose.yaw]], dtype=float)
        started = time.monotonic()
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"\s*You specified your problem should be solved by ECOS.*",
                category=FutureWarning,
            )
            local = getattr(self, "local_passage", None)
            waiting = False
            if local:
                velocity, info, waiting = local.solve(
                    state, reference_speed, obstacles, self._all_scan_boxes, pose_is_drivable,
                    getattr(self, "passage_visible", None), measured_speed or 0.,
                    getattr(self, "scan_stamp", started), getattr(self, "control_stamp", started))
            else:
                velocity, info = self._mpc.control(state, reference_speed, obstacles)
        elapsed = time.monotonic() - started
        predicted = self._states(info.get("opt_state_list", ()))
        references = self._states(info.get("ref_traj_list", ()))
        road_blocked = bool(
            pose_is_drivable is not None
            and any(not pose_is_drivable(item.x, item.y, item.yaw) for item in predicted)
        )
        arrived = bool(info.get("arrive", False))
        linear = float(velocity[0, 0])
        steering = float(velocity[1, 0])
        if (arrived or road_blocked or not math.isfinite(linear)
                or not math.isfinite(steering)):
            linear = 0.0
            steering = 0.0
        linear = min(reference_speed, max(0.0, linear))
        steering = min(self.max_steer, max(-self.max_steer, steering))
        return OfficialRDACommand(
            linear,
            steering,
            elapsed,
            len(obstacles),
            predicted,
            references,
            polygons,
            road_blocked=road_blocked,
            arrived=arrived, obstacle_blocked=waiting,
        )

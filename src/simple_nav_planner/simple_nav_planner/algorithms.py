"""ROS-independent global-planning and geometry helpers."""

from dataclasses import dataclass, replace
import heapq
import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


Cell = Tuple[int, int]
Point = Tuple[float, float]


def normalize_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def arrival_speed_limit(
    distance: float,
    goal_tolerance: float,
    max_speed: float,
    slowdown_distance: float = 3.0,
    min_speed: float = 0.15,
) -> float:
    """Reduce commanded speed near a goal instead of driving through it."""
    remaining = distance - max(0.0, goal_tolerance)
    if remaining <= 0.0:
        return 0.0
    limit = max_speed * remaining / max(0.01, slowdown_distance)
    return min(max_speed, max(min_speed, limit))


def curvature_limited_path(
    path: Sequence[Point],
    minimum_radius: float,
    resolution: float = 0.25,
    pose_is_drivable: Optional[Callable[[float, float, float], bool]] = None,
) -> List[Point]:
    """Fit tangent circular arcs, returning an empty path when a bend cannot fit."""
    if len(path) < 3 or minimum_radius <= 0.0:
        return [(float(x), float(y)) for x, y in path]
    resolution = max(0.05, float(resolution))
    result: List[Point] = [(float(path[0][0]), float(path[0][1]))]

    def append_unique(point: Point) -> None:
        if math.hypot(point[0] - result[-1][0], point[1] - result[-1][1]) > 1.0e-6:
            result.append((float(point[0]), float(point[1])))

    for index in range(1, len(path) - 1):
        ax, ay = path[index - 1]
        bx, by = path[index]
        cx, cy = path[index + 1]
        in_x, in_y = bx - ax, by - ay
        out_x, out_y = cx - bx, cy - by
        in_length = math.hypot(in_x, in_y)
        out_length = math.hypot(out_x, out_y)
        if in_length < 1.0e-6 or out_length < 1.0e-6:
            append_unique((bx, by))
            continue
        in_x, in_y = in_x / in_length, in_y / in_length
        out_x, out_y = out_x / out_length, out_y / out_length
        dot = min(1.0, max(-1.0, in_x * out_x + in_y * out_y))
        angle = math.acos(dot)
        cross = in_x * out_y - in_y * out_x
        if angle > math.pi - 1.e-6:
            return []
        if angle < 1.e-6:
            append_unique((bx, by))
            continue

        tangent_for_radius = minimum_radius * math.tan(angle / 2.0)
        # The previous fillet has already consumed part of the incoming
        # segment. Use its actual endpoint instead of reserving half of
        # every segment, which leaves avoidable sharp vertices at junctions.
        remaining_in = math.hypot(bx - result[-1][0], by - result[-1][1])
        if tangent_for_radius > min(remaining_in, out_length):
            return []
        tangent = tangent_for_radius
        sign = 1.0 if cross > 0.0 else -1.0
        tangent_in = (bx - in_x * tangent, by - in_y * tangent)
        tangent_out = (bx + out_x * tangent, by + out_y * tangent)
        left_normal = (-in_y, in_x)
        centre = (
            tangent_in[0] + sign * minimum_radius * left_normal[0],
            tangent_in[1] + sign * minimum_radius * left_normal[1],
        )
        start_angle = math.atan2(
            tangent_in[1] - centre[1], tangent_in[0] - centre[0]
        )
        end_angle = math.atan2(
            tangent_out[1] - centre[1], tangent_out[0] - centre[0]
        )
        if sign > 0.0:
            sweep = (end_angle - start_angle) % (2.0 * math.pi)
        else:
            sweep = -((start_angle - end_angle) % (2.0 * math.pi))
        steps = max(2, int(math.ceil(abs(sweep) * minimum_radius / resolution)))
        candidate: List[Tuple[float, float, float]] = [
            (tangent_in[0], tangent_in[1], math.atan2(in_y, in_x))
        ]
        for step in range(1, steps + 1):
            ratio = step / float(steps)
            theta = start_angle + sweep * ratio
            yaw = theta + sign * math.pi / 2.0
            candidate.append((
                centre[0] + minimum_radius * math.cos(theta),
                centre[1] + minimum_radius * math.sin(theta),
                normalize_angle(yaw),
            ))
        if pose_is_drivable is not None and any(
            not pose_is_drivable(x, y, yaw) for x, y, yaw in candidate
        ):
            return []
        for x, y, _ in candidate:
            append_unique((x, y))

    append_unique((float(path[-1][0]), float(path[-1][1])))
    dense: List[Point] = [result[0]]
    for start, end in zip(result, result[1:]):
        dx, dy = end[0] - start[0], end[1] - start[1]
        distance = math.hypot(dx, dy)
        steps = max(1, int(math.ceil(distance / resolution)))
        for step in range(1, steps + 1):
            ratio = step / float(steps)
            dense.append((
                start[0] + ratio * dx,
                start[1] + ratio * dy,
            ))
    return dense


def curvature_speed_limit(
    pose: "Pose2D",
    path: Sequence[Point],
    maximum_speed: float,
    corner_speed: float,
    lookahead_distance: float,
    curvature_threshold: float,
    wheelbase: float = 0.0,
    design_radius: float = 0.0,
    braking_accel: float = 0.0,
    route: Optional["RouteProgress"] = None,
) -> float:
    """Bound lateral acceleration on each bend and brake only over the distance needed.

    corner_speed is the target at design_radius. With a zero design radius
    and zero braking acceleration the original constant bend cap is retained.
    """
    if route is None:
        if len(path) < 2:
            return maximum_speed
        route = RouteProgress(path)
        route.update(pose.x, pose.y)
    if not len(route.lengths):
        return maximum_speed

    threshold = max(1.e-8, curvature_threshold)
    speed = max(0.0, corner_speed)
    lateral_accel = speed ** 2 / design_radius if design_radius > 0 else 0.0
    braking_accel = max(0.0, braking_accel)

    def speed_squared(curvature):
        if design_radius > 0.0:
            return lateral_accel / curvature
        return speed ** 2

    limit_sq = maximum_speed ** 2
    # Use the same route station as the progress monitor. Adjacent streets or
    # a later crossing of the same position must not set this turn's speed.
    station = route.station
    segment = route.segment_indices(station)
    if wheelbase > 0.0:
        error = abs(normalize_angle(route.headings[segment] - pose.yaw))
        demand = 2.0 * math.sin(min(error, math.pi / 2.0)) / wheelbase
        if demand >= threshold:
            limit_sq = min(limit_sq, speed_squared(demand))

    bends = route.stations[1:-1]
    first = bends.searchsorted(station, side="left")
    stop = bends.searchsorted(station + max(0.1, lookahead_distance), side="right")
    curvature = route.curvatures[first:stop]
    active = curvature >= threshold
    if active.any():
        distance = bends[first:stop][active] - station
        approach_sq = speed_squared(curvature[active]) + 2.0 * braking_accel * distance
        limit_sq = min(limit_sq, float(np.min(approach_sq)))
    return math.sqrt(limit_sq)


def bicycle_body_headings(points, initial_yaw, rear_axle_offset):
    """Body heading along a base_link path for a no-slip bicycle with an offset rear axle."""
    headings = [initial_yaw]
    yaw = initial_yaw
    for dx, dy in np.diff(np.asarray(points), axis=0):
        length = math.hypot(dx, dy)
        if length > 1.e-9:
            tangent = math.atan2(dy, dx)
            # On each straight chord d(yaw)/ds = sin(tangent-yaw)/offset.
            half = (tangent - yaw) / 2.0
            yaw = tangent
            if rear_axle_offset > 0.0:
                decay = math.exp(-length / rear_axle_offset)
                yaw = normalize_angle(tangent - 2.0 * math.atan2(decay * math.sin(half),
                                                                  math.cos(half)))
        headings.append(yaw)
    return np.asarray(headings)


def detour_body_headings(detour, original, headings, initial_yaw, axle_offset):
    """Keep the certified body orientations where a local passing path rejoins the route."""
    suffix = 0
    for local, planned in zip(reversed(detour), reversed(original)):
        if math.dist(local, planned) > 1.e-6:
            break
        suffix += 1
    if not suffix:
        return None
    join = len(detour) - suffix
    prefix = bicycle_body_headings(detour[:join + 1], initial_yaw, axle_offset)
    if abs(normalize_angle(prefix[-1] - headings[-suffix])) > math.radians(1):
        return None
    return list(prefix[:-1]) + list(headings[-suffix:])


def swept_clearance(points, directions, corners, clearance, origin, resolution):
    """Smallest map clearance underneath a filled rectangular body along a sampled path."""
    normal = np.column_stack((-directions[:, 1], directions[:, 0]))
    body = (points[:, None, :] + directions[:, None, :] * corners[None, :, :1]
            + normal[:, None, :] * corners[None, :, 1:])
    pixels = np.floor((body - origin) / resolution).astype(np.int32)
    x0, y0 = pixels.min(axis=(0, 1))
    x1, y1 = pixels.max(axis=(0, 1)) + 1
    if x0 < 0 or y0 < 0 or x1 > clearance.shape[1] or y1 > clearance.shape[0]:
        return 0.0
    local = pixels - np.array([x0, y0], dtype=np.int32)
    swept = np.zeros((y1-y0, x1-x0), dtype=np.uint8)
    cv2.fillConvexPoly(swept, local[0], 1)
    for first, second in zip(local, local[1:]):
        cv2.fillConvexPoly(swept, cv2.convexHull(np.vstack((first, second))), 1)
    return float(clearance[y0:y1, x0:x1][swept != 0].min())


def short_goal_approach(
    grid: "GridMap", road_mask: np.ndarray, pose: "Pose2D", goal: "Pose2D",
    tolerance: float, radius: float, front: float, rear: float, half_width: float,
    spacing: float, rear_axle_offset: float = 0.0,
) -> List[Point]:
    """Find a forward, bounded-curvature approach inside the requested goal disk.

    Check the swept *filled* padded body on a local crop of the road and occupancy
    grids. This is used for short approaches where pointing the car straight at
    the requested position puts a corner over the curb.
    """
    start = np.array((pose.x, pose.y))
    target = np.array((goal.x, goal.y))
    chord = float(np.linalg.norm(target - start))
    if radius <= 0.0 or not tolerance < chord <= 2.0 * radius:
        return []
    forward = np.array((math.cos(pose.yaw), math.sin(pose.yaw)))
    if np.dot(target - start, forward) <= 0.0:
        return []

    reach = math.hypot(max(front, rear), half_width) + tolerance + chord
    col, row = grid.world_to_cell((pose.x, pose.y))
    pad = int(math.ceil(reach / grid.resolution)) + 2
    x0, x1 = max(0, col - pad), min(grid.width, col + pad + 1)
    y0, y1 = max(0, row - pad), min(grid.height, row + pad + 1)
    free = road_mask[y0:y1, x0:x1] & ~grid.obstacle_mask()[y0:y1, x0:x1]
    clearance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2,
                                      cv2.DIST_MASK_PRECISE) * grid.resolution
    origin = np.array((grid.origin_x + x0 * grid.resolution,
                       grid.origin_y + y0 * grid.resolution))
    corners = np.array([[front, half_width], [front, -half_width],
                        [-rear, -half_width], [-rear, half_width]])
    steps = max(12, int(math.ceil(chord / max(0.05, min(grid.resolution, spacing)))))
    t = np.linspace(0., 1., steps + 1)[:, None]
    s = 1. - t
    side = np.array((-math.sin(goal.yaw), math.cos(goal.yaw)))
    # On an Ackermann vehicle the rear axle travels along the body heading.
    # Convert each candidate back to base_link before checking the swept body.
    axle_start = start - rear_axle_offset * forward
    best_score = math.inf
    best = []
    for fraction in (0.0, 0.65, -0.65, 0.85, -0.85):
        offset = fraction * tolerance
        end = target + offset * side
        for angle in (0, -8, 8, -16, 16):
            yaw = goal.yaw + math.radians(angle)
            end_direction = np.array((math.cos(yaw), math.sin(yaw)))
            axle_end = end - rear_axle_offset * end_direction
            axle_chord = float(np.linalg.norm(axle_end - axle_start))
            for l1, l2 in ((1/3, 1/3), (1/3, .5), (.4, .5), (.4, .6), (.5, 1/3)):
                p1 = axle_start + l1 * axle_chord * forward
                p2 = axle_end - l2 * axle_chord * end_direction
                velocity = 3 * (s*s*(p1-axle_start) + 2*s*t*(p2-p1) + t*t*(axle_end-p2))
                acceleration = 6 * (s*(p2-2*p1+axle_start) + t*(axle_end-2*p2+p1))
                speed = np.linalg.norm(velocity, axis=1)
                if speed.min() < 1.e-6:
                    continue
                curvature = np.abs(np.cross(velocity, acceleration)) / speed**3
                if curvature.max() > 1.0 / radius:
                    continue
                axles = s**3*axle_start + 3*s*s*t*p1 + 3*s*t*t*p2 + t**3*axle_end
                direction = velocity / speed[:, None]
                points = axles + rear_axle_offset * direction
                edge_gap = swept_clearance(points, direction, corners, clearance, origin,
                                           grid.resolution)
                if edge_gap <= 0.0:
                    continue
                # Leave tracking clearance, then favour the exact target and a gentle curve.
                score = (3.0 * max(0., tolerance - edge_gap) + abs(offset)
                         + 0.5 * radius * float(curvature.max()) + abs(math.radians(angle)) * .15)
                if score < best_score:
                    best_score = score
                    best = [tuple(p) for p in points]
    return best


def _scan_detour_clearance(points, pose, axle_offset, radius, corners, grid, road_mask,
                           static_clearance, boxes):
    """Measure the padded swept body against the road, mapped objects and live returns."""
    yaw = bicycle_body_headings(points, pose.yaw, axle_offset)
    directions = np.column_stack((np.cos(yaw), np.sin(yaw)))
    axles = points - axle_offset * directions
    ds = np.linalg.norm(np.diff(axles, axis=0), axis=1)
    if np.any(np.abs(np.diff(np.unwrap(yaw))) > ds / radius + 1.e-8):
        return 0.0
    map_origin = np.array([grid.origin_x, grid.origin_y])
    padding = np.linalg.norm(corners, axis=1).max() + 2 * grid.resolution
    lo = np.floor((points.min(axis=0) - padding - map_origin) / grid.resolution).astype(int)
    hi = np.ceil((points.max(axis=0) + padding - map_origin) / grid.resolution).astype(int) + 1
    lower, upper = np.maximum(0, lo), np.minimum([grid.width, grid.height], hi)
    if np.any(upper <= lower):
        return 0.0
    crop = np.s_[lower[1]:upper[1], lower[0]:upper[0]]
    local_origin = map_origin + lower * grid.resolution
    free = (road_mask[crop] & (static_clearance[crop] > 0)).astype(np.uint8)
    for polygon in boxes:
        pixels = np.floor((polygon - local_origin) / grid.resolution).astype(np.int32)
        cv2.fillConvexPoly(free, pixels, 0)
    gaps = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * grid.resolution
    return swept_clearance(points, directions, corners, gaps, local_origin, grid.resolution)


def scan_detour_path(route, pose, polygons, grid, road_mask, static_clearance,
                     front, rear, half_width, margin, radius, axle_offset, scan_range):
    """Give RDA a passing side when a new scan obstacle straddles a straight reference."""
    if not len(route.lengths) or radius <= 0.0:
        return []
    station = route.station
    i = route.segment_indices(station)
    forward = route.directions[i]
    normal = np.array([-forward[1], forward[0]])
    start = route.starts[i] + (station - route.stations[i]) * forward
    measured = np.array([pose.x, pose.y])
    if (abs(normalize_angle(pose.yaw - route.headings[i])) > math.radians(12)
            or np.linalg.norm(measured - start) > half_width / 2):
        return []

    boxes = [np.asarray(p, dtype=float) for p in polygons]
    limits = []
    for polygon in boxes:
        along, across = (polygon - start) @ forward, (polygon - start) @ normal
        if not (front < along.min() <= scan_range and across.min() <= 0.0 <= across.max()):
            continue
        # A* already accounts for obstacles in the saved map. In particular,
        # a parked vehicle on the far side of a junction is not a new blockage.
        cells = [grid.world_to_cell(p) for p in polygon]
        if any(not grid.in_bounds(cell) or static_clearance[cell[1], cell[0]] <= margin
               for cell in cells):
            continue
        # Returns at the range cutoff can make the middle of a wall look
        # like a narrow box. Wait until both candidate lanes are in range.
        if math.hypot(along.max(), radius + half_width + margin) > scan_range:
            continue
        limits.append((along.min(), along.max(), across.min(), across.max()))
    if not limits:
        return []
    near, far, low, high = min(limits)
    entry = near
    # The lidar can initially see just the front face. Hold the lateral
    # offset past that return before bringing the rear of the car back across.
    hold = far + rear + margin + max(front, rear)
    end = min(route.remaining, hold + entry)
    if min(entry, end - hold) < radius:
        return []
    distances = np.linspace(0.0, end, int(math.ceil(end / max(.1, grid.resolution))) + 1)
    stations = station + distances
    segments = route.segment_indices(stations)
    offsets = (stations - route.stations[segments])[:, None]
    base = route.starts[segments] + offsets * route.directions[segments]
    if np.max(np.abs((base - start) @ normal)) > margin:
        return []  # A junction or an existing lane change already supplies a turning reference.

    def transition(fraction):
        t = np.clip(fraction, 0.0, 1.0)
        return t**3 * (10.0 - 15.0 * t + 6.0 * t**2)

    leave = transition((distances - hold) / (end - hold))
    corners = np.array([[front + margin, half_width + margin],
                        [front + margin, -half_width - margin],
                        [-rear - margin, -half_width - margin],
                        [-rear - margin, half_width + margin]])
    # Try the roomier pass first, then one grid cell closer on narrow roads.
    preferred = half_width + margin + 2 * grid.resolution
    shifts = (low - preferred, high + preferred,
              low - preferred + grid.resolution, high + preferred - grid.resolution)
    best, best_score = None, None
    for settle_early in (True, False):
        for shift in shifts:
            lead = entry
            if settle_early:
                # A quintic lateral shift has max |d²y/dx²| below 6*|shift|/lead².
                # Aim for twice the minimum turning radius and straighten before
                # reaching the obstacle. The measured sweep must still fit.
                lead = min(near - front - margin, math.sqrt(12 * abs(shift) * radius))
                if lead < radius:
                    continue
            enter = transition(distances / lead)
            points = (base + (1.0 - enter[:, None]) * (measured - start)
                      + (shift * (enter - leave))[:, None] * normal)
            gap = _scan_detour_clearance(points, pose, axle_offset, radius, corners, grid,
                                         road_mask, static_clearance, boxes)
            # Below map resolution, differences in scan extent are noise. When
            # clearance and displacement tie, keep a consistent left passing side.
            score = (round(min(gap, margin) / grid.resolution),
                     -round(abs(shift) / grid.resolution), shift > 0.0)
            if gap > 0.0 and (best_score is None or score > best_score):
                best, best_score = points, score
        if best is not None:
            break
    if best is None:
        return []
    ends = route.starts + route.directions * route.lengths[:, None]
    tail = ends[route.stations[1:] > stations[-1] + 1.e-6]
    return [tuple(point) for point in np.vstack((best, tail))]


class RouteProgress:
    """Project measured positions onto the current route and report arc length in metres."""

    def __init__(self, path: Sequence[Point]):
        points = np.asarray(path, dtype=float).reshape(-1, 2)
        if not len(points):
            raise ValueError("route needs at least one point")
        deltas = np.diff(points, axis=0)
        lengths = np.linalg.norm(deltas, axis=1)
        keep = lengths > 1.0e-9
        self.starts = points[:-1][keep]
        self.lengths = lengths[keep]
        self.directions = deltas[keep] / self.lengths[:, None]
        self.stations = np.r_[0.0, np.cumsum(self.lengths)]
        self.headings = np.arctan2(self.directions[:, 1], self.directions[:, 0])
        angles = np.diff(self.headings)
        turns = np.abs(np.arctan2(np.sin(angles), np.cos(angles)))
        self.curvatures = 2.0 * turns / (self.lengths[1:] + self.lengths[:-1])
        self.station = 0.0
        self.last_position = points[0]

    def segment_indices(self, stations):
        """Indices of the route segments containing the requested arc lengths."""
        return np.clip(self.stations.searchsorted(stations, side="right") - 1,
                       0, max(0, len(self.lengths) - 1))

    def update(self, x: float, y: float) -> float:
        point = np.array([x, y])
        step = float(np.linalg.norm(point - self.last_position))
        self.last_position = point
        if step < 1.0e-9 or not len(self.lengths):
            return self.station

        # An approaching parallel lane or a later crossing must not earn progress.
        # Allow for the arc between samples and the city map's 0.1 m resolution.
        reach = 2.0 * step + 0.2
        low = max(0.0, self.station - reach)
        high = min(self.stations[-1], self.station + reach)
        first = max(0, self.stations.searchsorted(low, side="left") - 1)
        stop = min(len(self.lengths), self.stations.searchsorted(high, side="right"))
        origin = self.stations[first:stop]
        directions = self.directions[first:stop]
        delta = point - self.starts[first:stop]
        along = np.sum(delta * directions, axis=1)
        along = np.clip(along, np.maximum(0, low - origin),
                        np.minimum(self.lengths[first:stop], high - origin))
        offsets = delta - along[:, None] * directions
        closest = int(np.argmin(np.sum(offsets * offsets, axis=1)))
        self.station = float(origin[closest] + along[closest])
        return self.station

    @property
    def remaining(self) -> float:
        return float(self.stations[-1] - self.station)


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class GridMap:
    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    data: Sequence[int]
    occupied_threshold: int = 65
    allow_unknown: bool = True
    drivable_data: Optional[Sequence[bool]] = None
    preferred_drivable_data: Optional[Sequence[bool]] = None

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("grid dimensions must be positive")
        if self.resolution <= 0.0:
            raise ValueError("grid resolution must be positive")
        if len(self.data) != self.width * self.height:
            raise ValueError("grid data size does not match dimensions")
        for mask in (self.drivable_data, self.preferred_drivable_data):
            if mask is not None and len(mask) != self.width * self.height:
                raise ValueError("drivable data size does not match dimensions")

    def obstacle_mask(self) -> np.ndarray:
        values = (np.frombuffer(self.data, dtype=np.int8) if isinstance(self.data, bytes)
                  else np.asarray(self.data)).reshape(self.height, self.width)
        return np.where(values < 0, not self.allow_unknown, values >= self.occupied_threshold)

    def in_bounds(self, cell: Cell) -> bool:
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def index(self, cell: Cell) -> int:
        return cell[1] * self.width + cell[0]

    def world_to_cell(self, point: Point) -> Cell:
        return (
            int(math.floor((point[0] - self.origin_x) / self.resolution)),
            int(math.floor((point[1] - self.origin_y) / self.resolution)),
        )

    def cell_to_world(self, cell: Cell) -> Point:
        return (
            self.origin_x + (cell[0] + 0.5) * self.resolution,
            self.origin_y + (cell[1] + 0.5) * self.resolution,
        )

    def obstacle_occupied(self, cell: Cell) -> bool:
        if not self.in_bounds(cell):
            return True
        value = self.data[self.index(cell)]
        if value < 0:
            return not self.allow_unknown
        return value >= self.occupied_threshold

    def road_drivable(self, cell: Cell) -> bool:
        return (
            self.in_bounds(cell)
            and (self.drivable_data is None or bool(self.drivable_data[self.index(cell)]))
        )

    def occupied(self, cell: Cell) -> bool:
        return self.obstacle_occupied(cell) or not self.road_drivable(cell)


class AStarPlanner:
    """Eight-connected A* with obstacle inflation and corner-cut prevention."""

    _MOVES = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )

    def __init__(
        self, robot_radius: float = 0.8, preferred_radius: float = 0.0,
        road_transition_distance: float = 0.0,
    ) -> None:
        self.robot_radius = max(0.0, robot_radius)
        self.preferred_radius = max(self.robot_radius, preferred_radius)
        self.road_transition_distance = max(0.0, road_transition_distance)

    def plan_from_pose(
        self, grid: GridMap, pose: Pose2D, goal: Point, minimum_turn_radius: float,
    ) -> List[Point]:
        """Prefer a road route the forward-driving vehicle can enter from its heading."""
        start = (pose.x, pose.y)
        path = self.plan(grid, start, goal)
        if (len(path) < 2 or grid.drivable_data is None
                or minimum_turn_radius <= grid.resolution):
            return path

        cosine, sine = math.cos(pose.yaw), math.sin(pose.yaw)

        def starts_forward(points):
            dx = points[1][0] - pose.x
            dy = points[1][1] - pose.y
            # Over a chord of one turning radius, a circular arc departs by at most 30 degrees.
            return dx * cosine + dy * sine >= math.cos(math.pi / 6) * math.hypot(dx, dy)

        if starts_forward(path):
            return path

        # Only restrict the first turning radius around the vehicle. A forward arc
        # initially lies outside both minimum-radius circles tangent to its heading.
        col, row = grid.world_to_cell(start)
        cells = int(math.ceil(2.5 * minimum_turn_radius / grid.resolution)) + 1
        x0, x1 = max(0, col - cells), min(grid.width, col + cells + 1)
        y0, y1 = max(0, row - cells), min(grid.height, row + cells + 1)
        rows, cols = np.ogrid[y0:y1, x0:x1]
        dx = grid.origin_x + (cols + 0.5) * grid.resolution - pose.x
        dy = grid.origin_y + (rows + 0.5) * grid.resolution - pose.y
        forward = dx * cosine + dy * sine
        lateral = np.abs(dy * cosine - dx * sine)
        squared_distance = dx * dx + dy * dy
        # Allow adjacent raster cells touched by the vehicle centre's continuous path.
        cell_slack = math.sqrt(2.0) * grid.resolution
        reachable = ((forward >= -cell_slack)
                     & (lateral <= squared_distance / (2.0 * minimum_turn_radius) + cell_slack))
        roads = np.array(grid.drivable_data, dtype=bool, copy=True).reshape(grid.height, grid.width)
        local_roads = roads[y0:y1, x0:x1]
        local_roads &= (squared_distance >= minimum_turn_radius**2) | reachable
        # A point planner could turn back just outside that circle in the same
        # narrow street. Require a forward departure past the next junction.
        # The cross section immediately behind the start spans a turning circle.
        # Keep nearby goals behind it reachable from the far side of the block.
        goal_forward = (goal[0] - pose.x) * cosine + (goal[1] - pose.y) * sine
        back = min(minimum_turn_radius, max(2.0 * cell_slack, -goal_forward * 0.5))
        departure_gate = ((forward < -cell_slack) & (forward >= -back)
                          & (lateral <= 2.0 * minimum_turn_radius))
        local_roads &= ~departure_gate
        alternative = self.plan(replace(grid, drivable_data=roads.ravel()), start, goal)
        if len(alternative) >= 2 and starts_forward(alternative):
            return alternative
        return path

    def plan(self, grid: GridMap, start: Point, goal: Point) -> List[Point]:
        start_cell = grid.world_to_cell(start)
        goal_cell = grid.world_to_cell(goal)
        if not grid.in_bounds(start_cell) or not grid.in_bounds(goal_cell):
            raise ValueError("start or goal is outside the occupancy grid")

        if self.preferred_radius > self.robot_radius or grid.preferred_drivable_data is not None:
            roomy = self._inflated_obstacles(grid, self.preferred_radius)
            if start_cell not in roomy and goal_cell not in roomy:
                candidates = [grid] if self.preferred_radius > self.robot_radius else []
                if grid.preferred_drivable_data is not None:
                    mask = np.array(grid.preferred_drivable_data, dtype=np.uint8).reshape(
                        grid.height, grid.width
                    )
                    # Allow a local approach to off-centre endpoints while retaining
                    # the preferred turning clearance at the other intersections.
                    radius = int(math.ceil(self.road_transition_distance / grid.resolution))
                    for x, y in (start_cell, goal_cell):
                        if radius and not mask[y, x]:
                            cv2.circle(mask, (x, y), radius, 1, thickness=-1)
                    mask = mask.ravel()
                    if grid.drivable_data is not None:
                        mask = mask & np.asarray(grid.drivable_data, dtype=bool)
                    preferred = replace(grid, drivable_data=mask, preferred_drivable_data=None)
                    if preferred.road_drivable(start_cell) and preferred.road_drivable(goal_cell):
                        candidates.insert(0, preferred)
                for candidate in candidates:
                    path = self._search(candidate, start, goal, start_cell, goal_cell, roomy)
                    if path:
                        return path

        blocked = self._inflated_obstacles(grid)
        return self._search(grid, start, goal, start_cell, goal_cell, blocked)

    def _search(self, grid: GridMap, start: Point, goal: Point,
                start_cell: Cell, goal_cell: Cell, blocked: set) -> List[Point]:
        start_cell = self._nearest_free(grid, blocked, start_cell)
        goal_cell = self._nearest_free(grid, blocked, goal_cell)
        if start_cell is None or goal_cell is None:
            return []

        frontier: List[Tuple[float, float, Cell]] = [(0.0, 0.0, start_cell)]
        came_from: Dict[Cell, Cell] = {}
        cost: Dict[Cell, float] = {start_cell: 0.0}

        while frontier:
            _, current_cost, current = heapq.heappop(frontier)
            if current_cost > cost.get(current, math.inf):
                continue
            if current == goal_cell:
                cells = self._reconstruct(came_from, current)
                cells = self._line_of_sight_prune(cells, blocked, grid)
                points = [grid.cell_to_world(cell) for cell in cells]
                if points:
                    points[0] = start
                    points[-1] = goal
                return points

            for dx, dy, move_cost in self._MOVES:
                neighbor = (current[0] + dx, current[1] + dy)
                if (not grid.in_bounds(neighbor) or neighbor in blocked or
                        not grid.road_drivable(neighbor)):
                    continue
                if dx != 0 and dy != 0:
                    side_a = (current[0] + dx, current[1])
                    side_b = (current[0], current[1] + dy)
                    if (side_a in blocked or side_b in blocked or
                            not grid.road_drivable(side_a) or
                            not grid.road_drivable(side_b)):
                        continue
                new_cost = current_cost + move_cost
                if new_cost >= cost.get(neighbor, math.inf):
                    continue
                cost[neighbor] = new_cost
                came_from[neighbor] = current
                heuristic = math.hypot(
                    goal_cell[0] - neighbor[0], goal_cell[1] - neighbor[1]
                )
                heapq.heappush(frontier, (new_cost + heuristic, new_cost, neighbor))
        return []

    def _inflated_obstacles(self, grid: GridMap, radius: Optional[float] = None) -> set:
        occupied = grid.obstacle_mask()
        if not occupied.any():
            return set()

        # The original discrete disk has radius ceil(robot_radius / resolution).
        radius = self.robot_radius if radius is None else radius
        cells = int(math.ceil(radius / grid.resolution))
        if cells:
            free = (~occupied).astype(np.uint8)
            distance = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            occupied = distance <= cells
        rows, cols = np.nonzero(occupied)
        return set(zip(cols.tolist(), rows.tolist()))

    @staticmethod
    def _nearest_free(
        grid: GridMap, blocked: set, requested: Cell, max_radius: int = 12
    ) -> Optional[Cell]:
        if requested not in blocked and grid.road_drivable(requested):
            return requested
        for radius in range(1, max_radius + 1):
            candidates = []
            for dx in range(-radius, radius + 1):
                candidates.append((requested[0] + dx, requested[1] - radius))
                candidates.append((requested[0] + dx, requested[1] + radius))
            for dy in range(-radius + 1, radius):
                candidates.append((requested[0] - radius, requested[1] + dy))
                candidates.append((requested[0] + radius, requested[1] + dy))
            for candidate in candidates:
                if (grid.in_bounds(candidate) and candidate not in blocked and
                        grid.road_drivable(candidate)):
                    return candidate
        return None

    @staticmethod
    def _reconstruct(came_from: Dict[Cell, Cell], current: Cell) -> List[Cell]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def _line_of_sight_prune(
        self, path: List[Cell], blocked: set, grid: GridMap
    ) -> List[Cell]:
        forward = self._prune_visible(path, blocked, grid)
        if len(forward) < 3:
            return forward

        # Greedy pruning from one end can keep a bend just before a parked
        # vehicle. The other direction can spread the same turn over open road.
        backward = self._prune_visible(path[::-1], blocked, grid)[::-1]

        def length(points):
            return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))

        best = min((forward, backward), key=length)
        # Move each bend into the open space between obstacles. A waypoint
        # close to a parked car can otherwise demand a last-second lane change.
        pulled = self._pull_corners(best, blocked, grid)
        pulled = self._pull_corners(pulled[::-1], blocked, grid)[::-1]
        return min((best, pulled), key=length)

    def _pull_corners(self, path: List[Cell], blocked: set, grid: GridMap) -> List[Cell]:
        result = list(path)
        for index in range(len(result) - 2, 0, -1):
            start, bend, end = result[index - 1:index + 2]
            if self._line_clear(start, end, blocked, grid):
                del result[index]
                continue

            # Slide the bend along its incoming segment. Retain the original
            # checked bend if no shorter collision-free pair of segments exists.
            dx, dy = bend[0] - start[0], bend[1] - start[1]
            steps = max(abs(dx), abs(dy))
            low, high = 0, steps
            while high - low > 1:
                step = (low + high) // 2
                candidate = (start[0] + (step * dx + steps // 2) // steps,
                             start[1] + (step * dy + steps // 2) // steps)
                if (self._line_clear(start, candidate, blocked, grid)
                        and self._line_clear(candidate, end, blocked, grid)):
                    result[index] = candidate
                    high = step
                else:
                    low = step
        return result

    def _prune_visible(self, path: List[Cell], blocked: set, grid: GridMap) -> List[Cell]:
        result = [path[0]]
        anchor = 0
        while anchor < len(path) - 1:
            furthest = anchor + 1
            for candidate in range(anchor + 2, len(path)):
                if self._line_clear(path[anchor], path[candidate], blocked, grid):
                    furthest = candidate
                else:
                    break
            result.append(path[furthest])
            anchor = furthest
        return result

    @staticmethod
    def _line_clear(start: Cell, goal: Cell, blocked: set, grid: GridMap) -> bool:
        """Check every cell touched by the segment between two cell centres."""
        x, y = start
        dx, dy = abs(goal[0] - x), abs(goal[1] - y)
        sx = 1 if goal[0] > x else -1
        sy = 1 if goal[1] > y else -1

        def free(cx, cy):
            return (cx, cy) not in blocked and grid.road_drivable((cx, cy))

        # Scaled distances to the next vertical and horizontal grid boundary.
        # At an exact corner both adjacent cells must allow the diagonal move.
        next_x, next_y = dy, dx
        while free(x, y):
            if (x, y) == goal:
                return True
            if next_x == next_y:
                if not free(x + sx, y) or not free(x, y + sy):
                    return False
                x += sx
                y += sy
                next_x += 2 * dy
                next_y += 2 * dx
            elif next_x < next_y:
                x += sx
                next_x += 2 * dy
            else:
                y += sy
                next_y += 2 * dx
        return False


def scan_to_points(
    ranges: Iterable[float],
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
) -> List[Point]:
    """Convert finite planar laser ranges to Cartesian obstacle points."""
    points = []
    for index, distance in enumerate(ranges):
        if not math.isfinite(distance) or distance < range_min or distance > range_max:
            continue
        angle = angle_min + index * angle_increment
        points.append((distance * math.cos(angle), distance * math.sin(angle)))
    return points


def transform_points_2d(
    points: Iterable[Point], translation_x: float, translation_y: float, yaw: float
) -> List[Point]:
    """Transform planar points into another frame."""
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    return [
        (
            translation_x + cosine * x - sine * y,
            translation_y + sine * x + cosine * y,
        )
        for x, y in points
    ]

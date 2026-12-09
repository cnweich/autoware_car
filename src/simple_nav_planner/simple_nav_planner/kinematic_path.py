"""Forward Ackermann Hybrid A* in rear-axle coordinates, with analytic goal connections."""
import heapq
import math

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .road_network import RoadNetwork
from .algorithms import Pose2D, swept_clearance


def _arc_angle(a):
    wrapped = a % (2 * math.pi)
    return 0.0 if wrapped > 2 * math.pi - 1.e-9 else wrapped


def dubins_connections(start, goal, radius):
    """All forward straight/tangent-circle and three-circle connections, shortest first."""
    x, y, yaw = start
    gx, gy, gyaw = goal
    paths = []
    for first in (-1, 1):
        x1, y1 = x - first * radius * math.sin(yaw), y + first * radius * math.cos(yaw)
        for last in (-1, 1):
            x2 = gx - last * radius * math.sin(gyaw)
            y2 = gy + last * radius * math.cos(gyaw)
            dx, dy = x2 - x1, y2 - y1
            distance = math.hypot(dx, dy)
            delta = (last - first) * radius
            if distance < 1.e-8:
                if last == first:
                    paths.append([(first / radius, radius * _arc_angle(first * (gyaw - yaw)))])
                continue
            if distance + 1.e-9 < abs(delta):
                continue
            tangent = math.atan2(dy, dx) - math.asin(max(-1., min(1., delta / distance)))
            paths.append([(first / radius, radius * _arc_angle(first * (tangent - yaw))),
                          (0., math.sqrt(max(0., distance * distance - delta * delta))),
                          (last / radius, radius * _arc_angle(last * (gyaw - tangent)))])
            if first != last or distance > 4 * radius:
                continue
            height = math.sqrt(max(0., 4 * radius * radius - .25 * distance * distance))
            for side in (-1, 1):
                mx = (x1 + x2) * .5 - side * height * dy / distance
                my = (y1 + y2) * .5 + side * height * dx / distance
                t1 = math.atan2(my - y1, mx - x1) + first * math.pi / 2
                t2 = math.atan2(my - y2, mx - x2) + last * math.pi / 2
                paths.append([(first / radius, radius * _arc_angle(first * (t1 - yaw))),
                              (-first / radius, radius * _arc_angle(-first * (t2 - t1))),
                              (last / radius, radius * _arc_angle(last * (gyaw - t2)))])
    return sorted(paths, key=lambda p: sum(length for _, length in p))


def _advance(start, curvature, stations):
    x, y, yaw = start
    angles = yaw + curvature * stations
    if abs(curvature) < 1.e-12:
        return np.stack((x + stations * math.cos(yaw), y + stations * math.sin(yaw), angles), axis=-1)
    return np.stack((x + (np.sin(angles) - math.sin(yaw)) / curvature,
                     y + (math.cos(yaw) - np.cos(angles)) / curvature, angles), axis=-1)


def _sample(start, segments, spacing):
    parts = [np.asarray(start, dtype=float).reshape(1, 3)]
    for curvature, length in segments:
        if length > 1.e-8:
            n = max(1, int(math.ceil(length / spacing)))
            parts.append(_advance(parts[-1][-1], curvature, np.linspace(length / n, length, n)))
    return np.vstack(parts)


def _directions(poses):
    return np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))


class KinematicPlanner:
    """Search exact bicycle motions. The map stores the occupied cells and the road union."""

    def __init__(self, grid, roads, front, rear, half_width, axle_offset, radius, spacing=.25,
                 one_way_sections=(), terrain_check=None, terrain_mask=None):
        self.terrain_check = terrain_check
        self.one_way_sections = one_way_sections
        self.origin = np.array((grid.origin_x, grid.origin_y))
        self.resolution = grid.resolution
        self.axle_offset = axle_offset
        self.radius = radius
        self.spacing = max(.04, min(spacing, radius / 10.))
        self.corners = np.array([[front, half_width], [front, -half_width],
                                 [-rear, -half_width], [-rear, half_width]])
        self.free = (~grid.obstacle_mask()).astype('uint8')
        if roads is not None:
            self.free &= roads
        # Distance to occupied cells or a curb, including the outside of the map.
        self.clearance = cv2.distanceTransform(np.pad(self.free, 1), cv2.DIST_L2,
                                               cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] * grid.resolution
        factor = max(1, int(.21 / self.resolution))
        self.cell = factor * self.resolution
        h, w = self.free.shape
        padded = np.pad(self.free, ((0, -h % factor), (0, -w % factor)))
        coarse = padded.reshape(padded.shape[0] // factor, factor, -1, factor).min(axis=(1, 3))
        if terrain_mask is not None:
            # Guide the heading search with the body envelope as well as the
            # axle. Expand the coarse mask to avoid rounding out valid grazes.
            # The final path still goes through the exact chassis sweep.
            coarse_terrain = terrain_mask[::factor, ::factor].astype(np.uint8)
            pad = int(math.ceil(half_width / self.cell))
            coarse &= cv2.dilate(coarse_terrain, np.ones((2*pad+1, 2*pad+1), np.uint8))
        bins = 72
        self.angle_scale = bins / (2 * math.pi)
        self.layers = np.empty((bins, *coarse.shape), dtype=np.uint8)
        axle_corners = self.corners + [axle_offset, 0]
        bound = int(math.ceil(np.linalg.norm(axle_corners, axis=1).max() / self.cell)) + 1
        for k in range(bins):
            yaw = k / self.angle_scale
            c, s = math.cos(yaw), math.sin(yaw)
            vertices = axle_corners @ np.array([[c, s], [-s, c]])
            kernel = np.zeros((2 * bound + 1, 2 * bound + 1), dtype=np.uint8)
            cv2.fillConvexPoly(kernel, np.rint(vertices / self.cell + bound).astype('int32'), 1)
            allowed = cv2.erode(coarse, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            self.layers[k] = np.minimum(255, cv2.distanceTransform(allowed, cv2.DIST_L2, 3)
                                        * self.cell * 32).astype('uint8')
        if terrain_mask is not None:
            # Limit search centres to the road/shoulder, separately from the
            # full padded body used for parked vehicles and other obstacles.
            self.layers *= coarse_terrain[None, :, :]
        self.step = max(1.2 * self.cell, .40 * radius)
        self.xy_bin = max(self.cell, .38 * self.step)
        self.steering = np.array([0., -.5, .5, -1., 1.])
        stations = np.linspace(0., self.step, int(math.ceil(self.step / self.spacing)) + 1)[1:]
        self.primitives = np.stack([_advance((0, 0, 0), a / radius, stations) for a in self.steering])
        stride = max(1, int(round(max(self.cell, .8) / self.resolution)))
        self.guidance_cell = stride * self.resolution
        self.guidance_free = self.clearance[stride//2::stride, stride//2::stride] > half_width * .75
        if terrain_mask is not None:
            self.guidance_free &= terrain_mask[stride//2::stride, stride//2::stride]

    def _gap(self, poses):
        indices = np.floor((poses[..., :2] - self.origin) / self.cell).astype(np.int32)
        cols, rows = indices[..., 0], indices[..., 1]
        bins, h, w = self.layers.shape
        inside = (cols >= 0) & (rows >= 0) & (cols < w) & (rows < h)
        yaw = np.rint(poses[..., 2] * self.angle_scale).astype(np.int32) % bins
        if self.one_way_sections:
            forward = np.stack((np.cos(poses[..., 2]), np.sin(poses[..., 2])), axis=-1)
            centres = poses[..., :2] + self.axle_offset * forward
            inside &= RoadNetwork.headings_allowed(self.one_way_sections, centres, forward)
        return self.layers[yaw, rows.clip(0, h-1), cols.clip(0, w-1)] * inside

    def _swept_gap(self, poses):
        directions = _directions(poses)
        centres = poses[:, :2] + self.axle_offset * directions
        if self.one_way_sections and not RoadNetwork.headings_allowed(
                self.one_way_sections, centres, directions).all():
            return 0.
        if self.terrain_check is not None and not self.terrain_check(centres, directions):
            return 0.
        return swept_clearance(centres, directions, self.corners, self.clearance,
                               self.origin, self.resolution)

    def _guide(self, targets, directed=True):
        """Lower-resolution forward-only road distances, computed backwards from goal poses."""
        headings = 16
        h, w = self.guidance_free.shape
        rows, cols = np.nonzero(self.guidance_free)
        cell = self.guidance_cell
        xy = np.column_stack((cols + .5, rows + .5)) * cell + self.origin
        n = h * w
        sources, destinations, weights = [], [], []
        if not directed:
            headings = 1
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1),
                           (1, 1), (-1, 1), (1, -1), (-1, -1)):
                nc, nr = cols + dx, rows + dy
                valid = (nc >= 0) & (nr >= 0) & (nc < w) & (nr < h)
                valid &= self.guidance_free[nr.clip(0, h - 1), nc.clip(0, w - 1)]
                sources.append(rows[valid] * w + cols[valid])
                destinations.append(nr[valid] * w + nc[valid])
                weights.append(np.full(valid.sum(), cell * math.hypot(dx, dy)))
        else:
            for k in range(headings):
                yaw = k * 2 * math.pi / headings
                for turn in (-1, 0, 1):
                    # A coarse heading change still requires forward progress and room to turn.
                    length = self.radius * 2 * math.pi / headings if turn else cell
                    primitive = _advance((0., 0., yaw), turn / self.radius,
                                         np.array([length / 2, length]))
                    dx, dy = np.rint(primitive[-1, :2] / cell).astype(int)
                    nc, nr = cols + dx, rows + dy
                    valid = (nc >= 0) & (nr >= 0) & (nc < w) & (nr < h)
                    for x, y, angle in primitive:
                        poses = np.column_stack((xy + [x, y], np.full(len(rows), angle)))
                        valid &= self._gap(poses) > 0
                    valid &= self.guidance_free[nr.clip(0, h - 1), nc.clip(0, w - 1)]
                    end_heading = (k + turn) % headings
                    sources.append(k * n + rows[valid] * w + cols[valid])
                    destinations.append(end_heading * n + nr[valid] * w + nc[valid])
                    weights.append(np.full(valid.sum(), cell * math.hypot(dx, dy)))
        # Reverse the edges for a single multi-source Dijkstra at compiled speed.
        sinks = []
        for entrance, _ in targets:
            col, row = np.floor((entrance[:2] - self.origin) / cell).astype(int)
            k = round(entrance[2] * headings / (2 * math.pi)) % headings
            if 0 <= col < w and 0 <= row < h:
                sinks.append(k * n + row * w + col)
        if not sinks:
            return np.full((headings, h, w), np.inf)
        graph = coo_matrix((np.concatenate(weights), (np.concatenate(destinations),
                            np.concatenate(sources))), shape=(headings * n, headings * n)).tocsr()
        return dijkstra(graph, indices=sinks, min_only=True).reshape(headings, h, w)

    def _heuristic(self, x, y, yaw, goal, guide):
        distance = math.hypot(goal[0] - x, goal[1] - y)
        gx = math.floor((x - self.origin[0]) / self.guidance_cell)
        gy = math.floor((y - self.origin[1]) / self.guidance_cell)
        if 0 <= gy < guide.shape[1] and 0 <= gx < guide.shape[2]:
            k = round(yaw * len(guide) / (2 * math.pi)) % len(guide)
            cost = guide[k, gy, gx]
            if math.isfinite(cost):
                return max(distance, cost)
            # At a narrow boundary, the continuous search may fit between guide
            # cells. Prefer a nearby reachable pose while still exploring this one.
            patch = guide[k, max(0, gy-1):gy+2, max(0, gx-1):gx+2]
            cost = patch.min()
            if math.isfinite(cost):
                return max(distance, cost)
        return distance + 2 * math.pi * self.radius

    def _key(self, pose):
        return (round(pose[0] / self.xy_bin), round(pose[1] / self.xy_bin),
                round(pose[2] * self.angle_scale) % len(self.layers))

    def _successors(self, pose):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        rotated = self.primitives.copy()
        rotated[..., 0] = pose[0] + c * self.primitives[..., 0] - s * self.primitives[..., 1]
        rotated[..., 1] = pose[1] + s * self.primitives[..., 0] + c * self.primitives[..., 1]
        rotated[..., 2] += pose[2]
        return rotated

    def _connect(self, pose, target, max_length, radii, minimum_gap=0.):
        for radius in radii:
            for segments in dubins_connections(pose, target, radius):
                if sum(length for _, length in segments) > max_length + 1.e-6:
                    break
                samples = _sample(pose, segments, self.spacing)
                # A zero coarse cell may still be usable at full resolution. Only
                # discard samples whose rear axle itself is in an occupied cell.
                xy = np.floor((samples[:, :2] - self.origin) / self.resolution).astype(int)
                if (np.any(xy < 0) or np.any(xy[:, 0] >= self.free.shape[1])
                        or np.any(xy[:, 1] >= self.free.shape[0])
                        or not self.free[xy[:, 1], xy[:, 0]].all()):
                    continue
                if self._swept_gap(samples) > minimum_gap:
                    return samples
        return None

    def _shorten(self, path):
        """Remove steering reversals and use wider arcs if the swept vehicle still fits."""
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
        anchors = np.unique(np.r_[np.searchsorted(lengths, np.arange(0., lengths[-1], 3.0)), len(path)-1])
        parts = [path[:1]]
        a = 0
        while a < len(anchors)-1:
            i = anchors[a]
            # Limit each optimization to one local street section.
            last = min(len(anchors)-1, np.searchsorted(lengths[anchors], lengths[i] + 30.))
            for b in range(last, a+1, -1):
                j = anchors[b]
                old_gap = self._swept_gap(path[i:j+1])
                replacement = self._connect(path[i], path[j], lengths[j] - lengths[i] + .15,
                                            (1.7 * self.radius, self.radius), min(.45, old_gap * .8))
                if replacement is not None:
                    parts.append(replacement[1:])
                    a = b
                    break
            else:
                a += 1
                parts.append(path[i+1:anchors[a]+1])
        return np.vstack(parts)

    def plan(self, start, goal_xy, goal_yaw):
        """Return (base_link x, y, body yaw) samples, or an empty path for an infeasible pose."""
        offset, radius = self.axle_offset, self.radius
        initial = np.array((start.x - offset * math.cos(start.yaw),
                            start.y - offset * math.sin(start.yaw), start.yaw))
        if self._swept_gap(initial[None, :]) <= 0:
            return []
        goal_xy = np.asarray(goal_xy, dtype=float)
        free_heading = goal_yaw is None
        headings = ([math.atan2(goal_xy[1] - start.y, goal_xy[0] - start.x), start.yaw]
                    + [i * math.pi / 4 for i in range(8)]) if free_heading else [goal_yaw]
        targets = []
        for yaw in headings:
            direction = np.array([math.cos(yaw), math.sin(yaw)])
            end = np.r_[goal_xy - offset * direction, yaw]
            if self._swept_gap(end[None, :]) <= 0:
                continue
            for lead in (1.5 * radius, .6 * radius, .2 * radius, .12 * radius, 0.):
                entrance = end.copy()
                entrance[:2] -= lead * direction
                final = _sample(entrance, [(0., lead)], self.spacing)
                if self._swept_gap(final) > 0:
                    targets.append((entrance, final))
                    if free_heading:
                        break
        if not targets:
            return []
        path = self._search(initial, goal_xy, targets, self._guide(targets), 50000)
        separation = np.linalg.norm(initial[:2] - goal_xy)
        length = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum() if len(path) else math.inf
        # On a coarse heading grid a real junction can look too narrow for a turn.
        # Try the positional distance field before accepting a large block detour.
        if not len(path) or (separation > 4 * radius and length > 2.25 * separation + 4 * radius):
            alternate = self._search(initial, goal_xy, targets, self._guide(targets, directed=False), 3500)
            if len(alternate) and np.linalg.norm(np.diff(alternate[:, :2], axis=0), axis=1).sum() < length:
                path = alternate
        if not len(path):
            return []
        directions = _directions(path)
        centres = path[:, :2] + offset * directions
        return [Pose2D(float(x), float(y), math.atan2(sin_yaw, cos_yaw))
                for (x, y), (cos_yaw, sin_yaw) in zip(centres, directions)]

    def _search(self, initial, goal_xy, targets, guide, max_expansions):
        radius = self.radius
        first_key = self._key(initial)
        # Immutable parent records keep every reconstructed primitive attached to its true start.
        records = [(initial, -1, 0)]
        queue = [(0., 0, 0., first_key)]
        costs = {first_key: 0.}
        visited = 0
        # Bound work for disconnected or kinematically unreachable poses on a large map.
        while queue and visited < max_expansions:
            _, index, cost, key = heapq.heappop(queue)
            if cost != costs.get(key):
                continue
            pose, _, steering = records[index]
            distance = np.linalg.norm(pose[:2] - goal_xy)
            visited += 1
            if index == 0 or (distance < 6 * radius and visited % 4 == 0):
                for entrance, final in targets:
                    chord = math.hypot(*(pose[:2] - entrance[:2]))
                    limit = chord + (2 * math.pi if index == 0 and distance < 2 * radius else 1.25) * radius
                    tail = self._connect(pose, entrance, limit, (radius,))
                    if tail is None:
                        continue
                    legs = []
                    cursor = index
                    while records[cursor][1] >= 0:
                        _, parent, steer = records[cursor]
                        legs.append(self._successors(records[parent][0])[steer])
                        cursor = parent
                    body = np.vstack([initial[None, :]] + legs[::-1] + [tail[1:]])
                    if self._swept_gap(body) <= 0:
                        continue
                    if len(body) > 2:
                        body = self._shorten(body)
                    body = np.vstack([body, final[1:]])
                    if len(body) < 2:
                        continue
                    return body
            options = self._successors(pose)
            gaps = self._gap(options).min(axis=1)
            for steer, (end, gap) in enumerate(zip(options[:, -1], gaps)):
                if gap == 0:
                    continue
                x, y, yaw = end
                new_key = self._key(end)
                effort = abs(self.steering[steer])
                change = abs(self.steering[steer] - self.steering[steering])
                new_cost = cost + self.step * (1 + .16 * effort + .80 * max(0., 1. - gap / 32.)) + .75 * change
                if new_cost + 1.e-7 >= costs.get(new_key, math.inf):
                    continue
                costs[new_key] = new_cost
                child = len(records)
                records.append((end, index, steer))
                estimate = self._heuristic(x, y, yaw, goal_xy, guide)
                heapq.heappush(queue, (new_cost + 1.55 * estimate, child, new_cost, new_key))
        return np.empty((0, 3))

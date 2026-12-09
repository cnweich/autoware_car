"""Directed curb-to-curb lane references for the Gazebo road network.

All primitives are built in the world-road frame. The route search has no
occupancy or laser input: its only exclusions are road geometry and kinematics.
"""
from dataclasses import dataclass
import heapq
import itertools
import math

import numpy as np
from shapely.geometry import LineString
from .curb_clearance import SweptRegion

from .algorithms import Pose2D, bicycle_body_headings, normalize_angle
from .kinematic_path import dubins_connections, _sample
from .road_network import RoadNetwork


@dataclass
class Lane:
    start: tuple
    end: tuple
    origin: np.ndarray
    unit: np.ndarray
    length: float
    half_width: float
    name: str

    @property
    def yaw(self):
        return math.atan2(self.unit[1], self.unit[0])

    def xy(self, station):
        return self.origin + station * self.unit


@dataclass
class Turn:
    lane: int
    entry: float
    exit: float
    points: np.ndarray
    length: float


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def straight(a, b, spacing):
    n = max(1, int(math.ceil(np.linalg.norm(b - a) / spacing)))
    return np.linspace(a, b, n + 1)


class LaneReference:
    def __init__(self, network, surface, front, rear, side, axle, wheelbase,
                 max_steer, spacing=.20, one_way=None, lane_counts=None, shoulders=None):
        self.one_way_sections = network.one_way_sections(one_way or {})
        self.surface = surface
        self.axle = axle
        self.radius = wheelbase / math.tan(max_steer)
        # The 907 has less than a cell of spare swept clearance at the
        # northwest corner. Coarse chords distort the reconstructed body yaw.
        self.spacing = min(.10, max(.05, spacing))
        self.corners = np.array([[front, side], [front, -side], [-rear, -side], [-rear, side]])
        self.shoulders = shoulders
        if shoulders is None:
            self.road_region = SweptRegion(surface, self.corners)

        self.lanes = []
        self.turns = {}
        junctions = sorted(set(network.junctions()))
        for road in network.segments:
            start, end = np.array(road.start), np.array(road.end)
            length = np.linalg.norm(end - start)
            u = (end - start) / length
            right = np.array([u[1], -u[0]])
            nodes = sorted((np.dot(p - start, u), p) for p in junctions
                           if abs(cross(p - start, u)) < 1.e-5
                           and -road.width <= np.dot(p - start, u) <= length + road.width)
            if len(nodes) < 2:
                continue
            # Use the median of non-junction curb sections. A parking recess
            # must not put an extra bend into a straight lane.
            sections = []
            for station in np.arange(.5, length, 1.):
                if min(abs(station - pos) for pos, _ in nodes) < road.width:
                    continue
                centre = start + station * u
                segment = LineString([centre - road.width/2 * right, centre + road.width/2 * right])
                cut = surface.intersection(segment)
                for part in getattr(cut, "geoms", [cut]):
                    if part.geom_type != "LineString" or part.is_empty:
                        continue
                    limits = (np.asarray(part.coords) - centre) @ right
                    if limits.min() <= 0 <= limits.max():
                        sections.append([limits.min(), limits.max()])
            if not sections:
                continue
            lo, hi = np.median(sections, axis=0)
            mid, width = (lo + hi) / 2, hi - lo
            rule = (one_way or {}).get(road.name, 0)
            if rule:
                count = (lane_counts or {}).get(road.name, 1)
                if rule not in (-1, 1) or not isinstance(count, int) or count < 1:
                    raise ValueError(f"Invalid one-way lane configuration for {road.name}")
                # Enumerate from the driver's right edge inward.
                offsets = [(rule, mid + rule * width * (.5 - (k+.5)/count)) for k in range(count)]
            else:
                offsets = [(sign, mid + sign * width / 4) for sign in (1, -1)]
            for sign, shift in offsets:
                ordered = nodes if sign == 1 else nodes[::-1]
                for (s, a), (t, b) in zip(ordered, ordered[1:]):
                    self.lanes.append(Lane(a, b, np.array(a) + shift * right, sign*u,
                                           abs(t-s), width/2, road.name))
        for i, lane in enumerate(self.lanes):
            self.turns[i] = [turn for j, dest in enumerate(self.lanes) if lane.end == dest.start
                             for turn in [self._turn(lane, dest, j)] if turn is not None]

        # A lane change stays within the same one-way block. Its entry and
        # exit are away from the junction mouths and tangent to both lanes.
        self.lane_changes = {}
        for i, lane in enumerate(self.lanes):
            moves = []
            for j, other in enumerate(self.lanes):
                if (i == j or lane.name != other.name or lane.start != other.start
                        or lane.end != other.end):
                    continue
                separation = np.linalg.norm(other.origin - lane.origin)
                lane_width = 2 * lane.half_width / (lane_counts or {}).get(lane.name, 1)
                if separation > lane_width + .01:
                    continue
                length = max(4 * separation, 4 * self.radius)
                entry = (lane.length - length) / 2
                if entry <= lane.half_width + 1:
                    continue
                exit_station = entry + length
                path = self._join(np.r_[lane.xy(entry), lane.yaw],
                                  np.r_[other.xy(exit_station), other.yaw])
                if path is not None:
                    moves.append(Turn(j, entry, exit_station, path[:, :2], self._length(path)))
            self.lane_changes[i] = moves

        # Opposing one-way carriageways meet around the end of a median.
        # Their centre lines admit a single tangent semicircle, even where a
        # pair of separately trimmed 90-degree turns would overlap.
        for i, inlet in enumerate(self.lanes):
            if inlet.name not in (one_way or {}) or any(
                    k.name == inlet.name and k.start == inlet.end for k in self.lanes):
                continue
            for j, outlet in enumerate(self.lanes):
                if (outlet.name not in one_way or inlet.unit @ outlet.unit > -.999
                        or not any(k.start == inlet.end and k.end == outlet.start
                                   for k in self.lanes)):
                    continue
                turn = self._median_cap(inlet, outlet, j)
                if turn is not None:
                    self.turns[i].append(turn)

    def _median_cap(self, a, b, j):
        delta = b.origin-a.xy(a.length)
        radius = np.linalg.norm(delta)/2
        if radius < self.radius or abs(delta @ a.unit) > .02:
            return None
        into = delta/(2*radius)
        angles = np.linspace(0., math.pi, math.ceil(math.pi*radius/self.spacing)+1)
        for trim in np.arange(radius, 0., -.2):
            start = a.xy(a.length-trim)
            xy = (start + radius*np.sin(angles)[:,None]*a.unit
                  + radius*(1.-np.cos(angles))[:,None]*into)
            after = straight(xy[-1],xy[-1]+4*b.unit,self.spacing)
            sample = np.vstack((xy,after[1:]))
            yaw = bicycle_body_headings(sample,a.yaw,self.axle)
            if self.free(sample,yaw) and self.steering_fits(sample,yaw):
                return Turn(j,a.length-trim,trim,xy,math.pi*radius)
        return None

    def steering_fits(self, xy, yaw):
        rear = xy-self.axle*np.column_stack((np.cos(yaw),np.sin(yaw)))
        return np.all(2*abs(np.sin(np.diff(yaw)/2))*self.radius <=
                      np.linalg.norm(np.diff(rear,axis=0),axis=1)+1.e-6)

    def free(self, xy, yaw):
        direction = np.column_stack((np.cos(yaw), np.sin(yaw)))
        if not RoadNetwork.headings_allowed(self.one_way_sections, xy, direction).all():
            return False

        if self.shoulders is not None:
            return self.shoulders.fits(xy, direction)
        return self.road_region.fits(xy, direction)

    def _turn(self, a, b, j):
        sine = cross(a.unit, b.unit)
        if abs(sine) < 1.e-7:
            if np.dot(a.unit, b.unit) < 0 or np.linalg.norm(a.xy(a.length) - b.origin) > .01:
                return None
            return Turn(j, a.length, 0., b.origin[None, :], 0.)
        angle = normalize_angle(b.yaw - a.yaw)
        pi = a.origin + a.unit * cross(b.origin - a.origin, b.unit) / sine
        # Leave a straight section between adjacent junctions on short streets.
        target = 3.25 if sine < 0 else 7.
        maximum = min(16., a.length, b.length)
        radii = sorted(np.arange(math.ceil(self.radius*20)/20, maximum+.01, .05),
                       key=lambda r: abs(r-target))
        for radius in radii:
            trim = radius * math.tan(abs(angle)/2)
            first, last = pi - trim*a.unit, pi + trim*b.unit
            entry = float((first-a.origin) @ a.unit)
            exit_station = float((last-b.origin) @ b.unit)
            if entry < 0 or exit_station > b.length:
                continue
            centre = first + math.copysign(radius, angle)*np.array([-a.unit[1], a.unit[0]])
            n = max(2, int(math.ceil(abs(angle)*radius / self.spacing)))
            angles = a.yaw + np.linspace(0, angle, n+1)
            arc = centre + math.copysign(radius, angle)*np.column_stack((np.sin(angles), -np.cos(angles)))
            arc[0], arc[-1] = first, last
            # At the circle exit the rear axle is still settling onto the straight.
            after = straight(last, last + min(4., max(0., b.length-exit_station))*b.unit, self.spacing)
            xy = np.vstack((arc, after[1:]))
            yaw = bicycle_body_headings(xy, a.yaw, self.axle)
            if not self.steering_fits(xy,yaw):
                continue
            if self.free(xy, yaw):
                return Turn(j, entry, exit_station, arc, radius*abs(angle))
        return None

    def _join(self, start, goal):
        """Pose-exact access/parking manoeuvre, expressed at the rear axle."""
        if np.linalg.norm(start[:2] - goal[:2]) < 1.e-6 and abs(normalize_angle(start[2]-goal[2])) < 1.e-6:
            return start[None, :]
        ends = np.stack((start, goal))
        ends[:, :2] -= self.axle*np.column_stack((np.cos(ends[:, 2]), np.sin(ends[:, 2])))
        chord = np.linalg.norm(ends[0, :2]-ends[1, :2])
        # Join nearly parallel poses with zero endpoint curvature. This avoids
        # a full-lock Dubins S-turn for centimetres of localization offset.
        if chord > .10:
            u = np.column_stack((np.cos(ends[:,2]), np.sin(ends[:,2])))
            if min(u @ (ends[1,:2]-ends[0,:2])) > .7*chord:
                ts = np.linspace(0., 1., max(6, int(math.ceil(chord/self.spacing))+1))[:, None]
                delta = ends[1,:2]-ends[0,:2]
                v0, v1 = chord*u
                a = 10*delta-6*v0-4*v1
                b = -15*delta+8*v0+7*v1
                c = 6*delta-3*v0-3*v1
                rear = ends[0,:2]+v0*ts+a*ts**3+b*ts**4+c*ts**5
                vel = v0+3*a*ts**2+4*b*ts**3+5*c*ts**4
                acc = 6*a*ts+12*b*ts**2+20*c*ts**3
                kappa = np.cross(vel,acc)/np.maximum(1.e-10,np.linalg.norm(vel,axis=1)**3)
                if np.max(abs(kappa))*self.radius <= 1.:
                    yaw = np.arctan2(vel[:,1],vel[:,0])
                    xy = rear+self.axle*np.column_stack((np.cos(yaw),np.sin(yaw)))
                    if self.free(xy,yaw):
                        return np.column_stack((xy,yaw))
        for pieces in dubins_connections(ends[0], ends[1], self.radius):
            if sum(length for _, length in pieces) > chord + 2.4*self.radius:
                break
            path = _sample(ends[0], pieces, self.spacing)
            path[:, :2] += self.axle*np.column_stack((np.cos(path[:, 2]), np.sin(path[:, 2])))
            if self.free(path[:, :2], path[:, 2]):
                return path
        return self._join_fillet(start, goal)

    def _join_fillet(self, start, goal):
        """Straight - tangent arc - straight connection between two crossing headings.

        The Dubins fallback turns at the minimum radius straight away. At a
        junction the arc has to start late and may be wider to clear the curbs.
        """
        u0 = np.array([math.cos(start[2]), math.sin(start[2])])
        u1 = np.array([math.cos(goal[2]), math.sin(goal[2])])
        p0 = start[:2] - self.axle * u0
        p1 = goal[:2] - self.axle * u1
        angle = normalize_angle(goal[2] - start[2])
        det = u0[0] * u1[1] - u0[1] * u1[0]
        if not .05 < abs(angle) < math.pi - .05 or abs(det) < 1.e-6:
            return None
        dp = p1 - p0
        t0 = (dp[0] * u1[1] - dp[1] * u1[0]) / det
        t1 = (u0[0] * dp[1] - u0[1] * dp[0]) / det
        if t0 < -1.e-6 or t1 < -1.e-6:
            return None
        t0, t1 = max(0., t0), max(0., t1)
        max_r = min(t0, t1) / math.tan(abs(angle) / 2.)
        if max_r < self.radius - 1.e-6:
            return None
        vertex = p0 + t0 * u0
        n0 = np.array([-u0[1], u0[0]]) * math.copysign(1., angle)
        seen = set()
        for r in [max_r] + list(np.arange(min(max_r, 8.), self.radius - 1.e-6, -.5)) + [self.radius]:
            r = min(max_r, max(self.radius, r))
            if round(r, 3) in seen:
                continue
            seen.add(round(r, 3))
            trim = r * math.tan(abs(angle) / 2.)
            a_pt, b_pt = vertex - trim * u0, vertex + trim * u1
            centre = a_pt + r * n0
            parts = []
            if t0 - trim > 1.e-4:
                line = straight(p0, a_pt, self.spacing)
                parts.append(np.column_stack((line, np.full(len(line), start[2]))))
            n = max(2, int(math.ceil(abs(angle) * r / self.spacing)))
            a0 = math.atan2(a_pt[1] - centre[1], a_pt[0] - centre[0])
            thetas = a0 + np.linspace(0., angle, n + 1)
            arc = centre + r * np.column_stack((np.cos(thetas), np.sin(thetas)))
            yaws = np.array([normalize_angle(start[2] + d) for d in np.linspace(0., angle, n + 1)])
            parts.append(np.column_stack((arc, yaws)))
            if t1 - trim > 1.e-4:
                line = straight(b_pt, p1, self.spacing)
                parts.append(np.column_stack((line, np.full(len(line), goal[2]))))
            rear = np.vstack(parts)
            rear = rear[np.r_[True, np.linalg.norm(np.diff(rear[:, :2], axis=0), axis=1) > 1.e-7]]
            xy = rear[:, :2] + self.axle * np.column_stack((np.cos(rear[:, 2]), np.sin(rear[:, 2])))
            if self.free(xy, rear[:, 2]) and self.steering_fits(xy, rear[:, 2]):
                return np.column_stack((xy, rear[:, 2]))
        return None

    def _access(self, xy, yaw, entering, adjacent=False):
        result = {}
        candidate_yaws = []
        if yaw is None and adjacent:
            # A position-only goal beside a junction may be approached along
            # any carriageway that contains it, not only the nearest lane.
            for lane in self.lanes:
                delta = xy - lane.origin
                along, lateral = float(delta @ lane.unit), abs(cross(delta, lane.unit))
                if (lateral <= 2 * lane.half_width
                        and -lane.half_width <= along <= lane.length + lane.half_width
                        and not any(abs(normalize_angle(lane.yaw - a)) < 1.e-3 for a in candidate_yaws)):
                    candidate_yaws.append(lane.yaw)
        for i, lane in enumerate(self.lanes):
            delta = xy - lane.origin
            along, lateral = float(delta @ lane.unit), abs(cross(delta, lane.unit))
            reach = 16. if adjacent else lane.half_width
            if (lateral > (reach if adjacent else 2*lane.half_width) or along < -reach
                    or along > lane.length + reach):
                continue
            angles = [yaw] if yaw is not None else (candidate_yaws or [lane.yaw])
            for angle in angles:
                if abs(normalize_angle(angle - lane.yaw)) > math.radians(115 if adjacent else 85):
                    continue
                terminal = np.r_[xy, angle]
                if lateral < 1.e-7 and abs(normalize_angle(angle-lane.yaw)) < 1.e-7:
                    leads = (0.,) if entering else (0., 2., 4., 7.)
                else:
                    leads = (3., 5., 7., 9., 12., 15., 18., 2., 0.)
                for lead in leads:
                    s = along + lead if entering else along - lead
                    if not -.001 <= s <= lane.length+.001:
                        continue
                    anchor = np.r_[lane.xy(s), lane.yaw]
                    path = self._join(terminal, anchor) if entering else self._join(anchor, terminal)
                    if path is not None:
                        result.setdefault(i, []).append((s, path))
        if not result and not adjacent:
            return self._access(xy, yaw, entering, True)
        return result

    @staticmethod
    def _length(path):
        return np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()

    def plan(self, start, goal, goal_yaw):
        path = self._lane_plan(start, goal, goal_yaw)
        # After stopping mid-pass, the entry and parking manoeuvres may
        # overlap. Join them directly only on the same forward block when a
        # normal pair of lane anchors is unavailable or requires a block loop.
        first = np.array([start.x, start.y, start.yaw])
        xy = np.vstack((first[:2], goal))
        chord = np.linalg.norm(xy[1] - xy[0])
        if chord < .1 or chord > 18.:
            return path
        if path and sum(math.hypot(b.x-a.x, b.y-a.y) for a, b in zip(path, path[1:])) <= chord + 2*self.radius:
            return path
        for lane in self.lanes:
            offsets = xy - lane.origin
            stations = offsets @ lane.unit
            if not 0 <= stations[0] < stations[1] <= lane.length:
                continue
            if np.max(abs(offsets @ np.array([-lane.unit[1], lane.unit[0]]))) > lane.half_width:
                continue
            yaw = lane.yaw if goal_yaw is None else goal_yaw
            if min(math.cos(start.yaw-lane.yaw), math.cos(yaw-lane.yaw)) < .7:
                continue
            link = self._join(first, np.r_[goal, yaw])
            if (link is not None and np.all(np.diff(link[:, :2] @ lane.unit) > 0)
                    and self._length(link) <= chord + 2*self.radius):
                return [Pose2D(*row) for row in link]
        return path

    def _lane_plan(self, start, goal, goal_yaw):
        start_xy, goal_xy = np.array([start.x, start.y]), np.asarray(goal)
        path = self._search_graph(self._access(start_xy, start.yaw, True),
                                  self._access(goal_xy, goal_yaw, False))
        if not path:
            # Anchors found beside a lane end can all lie beyond its last turn
            # (or before the first exit). Retry with neighbouring lanes too.
            path = self._search_graph(self._access(start_xy, start.yaw, True, True),
                                      self._access(goal_xy, goal_yaw, False, True))
        return path

    def _search_graph(self, starts, ends):
        queue, best = [], {}
        counter = itertools.count()
        for i, accesses in starts.items():
            for station, path in accesses:
                heapq.heappush(queue, (round(self._length(path),8), 0, next(counter), i, station, [path]))
        while queue:
            cost, turns, _, i, station, parts = heapq.heappop(queue)
            if i is None:
                path = np.vstack(parts)
                keep = np.r_[True, np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)>1.e-7]
                path = path[keep]
                if len(path)>1:
                    return [Pose2D(*row) for row in path]
                continue
            key = (i, round(station, 5), round(normalize_angle(parts[-1][-1,2]), 2))
            if (cost, turns) >= best.get(key, (math.inf, 0)):
                continue
            best[key] = cost, turns
            lane = self.lanes[i]
            def leg(to, arc):
                line = straight(lane.xy(station), lane.xy(to), self.spacing)
                points = np.vstack((line[1:], arc[1:]))
                previous = parts[-1][-1]
                joined = np.vstack((previous[:2], points))
                headings = bicycle_body_headings(joined, previous[2], self.axle)
                if not self.free(joined, headings) or not self.steering_fits(joined, headings):
                    return None
                return np.column_stack((joined, headings))
            for s, dock in ends.get(i, ()):
                if s < station - 1.e-6:
                    continue
                prefix = leg(s, np.empty((0, 2)))
                if prefix is None:
                    continue
                tail = (dock if abs(normalize_angle(prefix[-1,2]-dock[0,2]))<1.e-8
                        else self._join(prefix[-1], dock[-1]))
                if tail is not None:
                    heapq.heappush(queue, (round(cost+s-station+self._length(tail),8), turns, next(counter),
                                          None, 0., parts+[prefix, tail]))
            for turn in self.turns[i] + self.lane_changes[i]:
                if turn.entry < station-1.e-6:
                    continue
                section = leg(turn.entry, turn.points)
                if section is not None:
                    heapq.heappush(queue, (round(cost+turn.entry-station+turn.length,8), turns+int(turn.length>0),
                                          next(counter), turn.lane, turn.exit, parts+[section]))
        return []


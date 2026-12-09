"""Road geometry loaded from the Gazebo SDF world.

Only SDF ``road`` elements whose name starts with the configured vehicle-road
prefix are accepted. Their width is read verbatim from the simulation world;
there is no separate, potentially inconsistent navigation-road width.
"""

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from .algorithms import GridMap, Point


@dataclass(frozen=True)
class RoadSegment:
    name: str
    start: Point
    end: Point
    width: float


class RoadNetwork:
    def __init__(self, segments: Sequence[RoadSegment]) -> None:
        if not segments:
            raise ValueError("road network contains no vehicle roads")
        self.segments = list(segments)

    @classmethod
    def from_sdf(cls, path: str, name_prefix: str = "road_") -> "RoadNetwork":
        world = ET.parse(path).getroot().find("world")
        if world is None:
            raise ValueError("SDF file contains no world element")
        segments: List[RoadSegment] = []
        for road in world.findall("road"):
            name = road.get("name", "")
            if not name.startswith(name_prefix):
                continue
            width = float(road.findtext("width", "0"))
            points = []
            for element in road.findall("point"):
                values = [float(value) for value in (element.text or "").split()]
                if len(values) >= 2:
                    points.append((values[0], values[1]))
            for index in range(len(points) - 1):
                segments.append(RoadSegment(name, points[index], points[index + 1], width))
        return cls(segments)

    @staticmethod
    def _junction(a, b):
        """Intersection of the axes, including a T ending at a road shoulder."""
        ax, ay = a.start
        bx, by = b.start
        dx, dy = a.end[0] - ax, a.end[1] - ay
        ex, ey = b.end[0] - bx, b.end[1] - by
        cross = dx * ey - dy * ex
        if abs(cross) < 1.e-8:
            return None
        t = ((bx - ax) * ey - (by - ay) * ex) / cross
        u = ((bx - ax) * dy - (by - ay) * dx) / cross
        slack_a = b.width * math.hypot(ex, ey) / (2 * abs(cross)) + 1.e-9
        slack_b = a.width * math.hypot(dx, dy) / (2 * abs(cross)) + 1.e-9
        if -slack_a <= t <= 1 + slack_a and -slack_b <= u <= 1 + slack_b:
            return ax + t * dx, ay + t * dy
        return None

    def junctions(self) -> Iterable[Point]:
        for i, a in enumerate(self.segments):
            for b in self.segments[i + 1:]:
                xy = self._junction(a, b)
                if xy is not None:
                    yield xy

    def one_way_sections(self, rules):
        """Directed road rectangles, with junction mouths left open for turning."""
        sections = []
        for road in self.segments:
            sign = rules.get(road.name)
            if not sign:
                continue
            start = np.asarray(road.start)
            delta = np.subtract(road.end, start)
            length = np.linalg.norm(delta)
            if length == 0:
                continue
            along = delta / length
            mouths = []
            for other in self.segments:
                junction = self._junction(road, other)
                if junction is not None:
                    crossing = np.subtract(other.end, other.start)
                    sine = abs(np.cross(along, crossing)) / np.linalg.norm(crossing)
                    half = other.width / (2 * sine)
                    station = (junction - start) @ along
                    mouths.append((station - half, station + half))
            begin = 0.
            for left, right in sorted(mouths) + [(length, length)]:
                end = min(length, left)
                if end > begin:
                    centre = start + (begin + end) / 2 * along
                    sections.append((centre, sign * along, (end - begin)/2, road.width/2))
                begin = max(begin, right)
        return sections

    @staticmethod
    def headings_allowed(sections, xy, forward):
        """One Boolean per car centre. A transverse heading is valid in a junction."""
        allowed = np.ones(xy.shape[:-1], dtype=bool)
        for centre, direction, half_length, half_width in sections:
            backwards = forward @ direction < -1.e-6
            if np.any(backwards):
                relative = xy - centre
                inside = ((np.abs(relative @ direction) < half_length)
                          & (np.abs(relative[..., 0] * direction[1]
                                    - relative[..., 1] * direction[0]) <= half_width))
                allowed &= ~(inside & backwards)
        return allowed

    def transformed(self, tx: float, ty: float, yaw: float) -> "RoadNetwork":
        cosine = math.cos(yaw)
        sine = math.sin(yaw)

        def apply(point: Point) -> Point:
            return (
                tx + cosine * point[0] - sine * point[1],
                ty + sine * point[0] + cosine * point[1],
            )

        return RoadNetwork([
            RoadSegment(segment.name, apply(segment.start), apply(segment.end), segment.width)
            for segment in self.segments
        ])

    @staticmethod
    def _inside_segment(segment: RoadSegment, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ax, ay = segment.start
        bx, by = segment.end
        dx = bx - ax
        dy = by - ay
        length = math.hypot(dx, dy)
        if length <= 1.0e-9:
            return np.zeros(np.broadcast(x, y).shape, dtype=bool)
        ux = dx / length
        uy = dy / length
        rel_x = x - ax
        rel_y = y - ay
        along = rel_x * ux + rel_y * uy
        lateral = np.abs(-rel_x * uy + rel_y * ux)
        return (along >= 0.0) & (along <= length) & (lateral <= segment.width / 2.0)

    def contains(self, point: Point) -> bool:
        x, y = point
        for segment in self.segments:
            if bool(self._inside_segment(segment, np.asarray(x), np.asarray(y))):
                return True
        return False

    def raw_mask(self, grid: GridMap) -> np.ndarray:
        """Rasterize the exact union of SDF road surfaces in map coordinates."""
        result = np.zeros((grid.height, grid.width), dtype=bool)
        for segment in self.segments:
            radius = segment.width / 2.0
            min_x = min(segment.start[0], segment.end[0]) - radius
            max_x = max(segment.start[0], segment.end[0]) + radius
            min_y = min(segment.start[1], segment.end[1]) - radius
            max_y = max(segment.start[1], segment.end[1]) + radius
            ix0 = max(0, int(math.floor((min_x - grid.origin_x) / grid.resolution)))
            ix1 = min(grid.width, int(math.ceil((max_x - grid.origin_x) / grid.resolution)) + 1)
            iy0 = max(0, int(math.floor((min_y - grid.origin_y) / grid.resolution)))
            iy1 = min(grid.height, int(math.ceil((max_y - grid.origin_y) / grid.resolution)) + 1)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            xs = grid.origin_x + (np.arange(ix0, ix1) + 0.5) * grid.resolution
            ys = grid.origin_y + (np.arange(iy0, iy1) + 0.5) * grid.resolution
            result[iy0:iy1, ix0:ix1] |= self._inside_segment(
                segment, xs[None, :], ys[:, None]
            )
        return result

    def center_mask(self, grid: GridMap, clearance: float) -> np.ndarray:
        """Return cells where the vehicle centre has the requested road clearance.

        Each SDF road strip is narrowed by the vehicle half-width plus edge
        margin before rasterization.  The narrowed strips are then unioned,
        which keeps intersections connected without performing an expensive
        full-map morphology pass on Cartographer's multi-million-cell grid.

        The local controller still checks the complete oriented rectangular
        vehicle footprint against the exact (unshrunk) road union.  This mask
        is therefore the fast, conservative global-planning constraint rather
        than the final body-clearance test.
        """
        clearance = max(0.0, clearance)
        narrowed = []
        for segment in self.segments:
            if segment.width <= 2.0 * clearance:
                continue
            dx = segment.end[0] - segment.start[0]
            dy = segment.end[1] - segment.start[1]
            length = math.hypot(dx, dy)
            if length <= 1.0e-9:
                continue
            # A lateral strip can meet the end-cap of another road at a T
            # junction. Extending only the centre-mask strip longitudinally
            # preserves that connection; the exact raw mask remains the final
            # authority for the oriented vehicle footprint.
            ex = clearance * dx / length
            ey = clearance * dy / length
            narrowed.append(RoadSegment(
                segment.name,
                (segment.start[0] - ex, segment.start[1] - ey),
                (segment.end[0] + ex, segment.end[1] + ey),
                segment.width - 2.0 * clearance,
            ))
        if not narrowed:
            return np.zeros((grid.height, grid.width), dtype=bool)
        return RoadNetwork(narrowed).raw_mask(grid)

    def vehicle_pose_is_drivable(
        self,
        x: float,
        y: float,
        yaw: float,
        length: float,
        width: float,
        safety_margin: float,
        sample_spacing: float = 0.35,
    ) -> bool:
        """Check the complete rectangular footprint against the road union."""
        half_length = max(0.0, length) / 2.0
        half_width = max(0.0, width) / 2.0
        samples: List[Point] = []
        x_steps = max(2, int(math.ceil(length / sample_spacing)) + 1)
        y_steps = max(2, int(math.ceil(width / sample_spacing)) + 1)
        for ox in np.linspace(-half_length, half_length, x_steps):
            samples.extend(((float(ox), -half_width), (float(ox), half_width)))
        for oy in np.linspace(-half_width, half_width, y_steps):
            samples.extend(((-half_length, float(oy)), (half_length, float(oy))))

        margin = max(0.0, safety_margin)
        margin_offsets = [(0.0, 0.0)]
        if margin > 0.0:
            diagonal = margin / math.sqrt(2.0)
            margin_offsets += [
                (margin, 0.0), (-margin, 0.0), (0.0, margin), (0.0, -margin),
                (diagonal, diagonal), (diagonal, -diagonal),
                (-diagonal, diagonal), (-diagonal, -diagonal),
            ]
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        for ox, oy in samples:
            px = x + cosine * ox - sine * oy
            py = y + sine * ox + cosine * oy
            for mx, my in margin_offsets:
                if not self.contains((px + mx, py + my)):
                    return False
        return True

    def boundary_lines(self) -> Iterable[Tuple[Point, Point]]:
        for segment in self.segments:
            ax, ay = segment.start
            bx, by = segment.end
            dx = bx - ax
            dy = by - ay
            length = math.hypot(dx, dy)
            nx = -dy / length * segment.width / 2.0
            ny = dx / length * segment.width / 2.0
            corners = (
                (ax + nx, ay + ny), (bx + nx, by + ny),
                (bx - nx, by - ny), (ax - nx, ay - ny),
            )
            for index in range(4):
                yield corners[index], corners[(index + 1) % 4]

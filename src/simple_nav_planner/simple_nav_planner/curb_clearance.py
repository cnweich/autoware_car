"""Clearance of the Gazebo chassis above surveyed curb collision prisms."""
from pathlib import Path
import struct
from xml.etree import ElementTree

import cv2
import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

from m10p_gazebo_sim.road_surface import curb_polygons, pose_matrix
from .algorithms import swept_clearance


def surface_mask(surface, origin, resolution, shape):
    mask = np.zeros(shape, np.uint8)
    for region in getattr(surface, "geoms", [surface]):
        if region.geom_type != "Polygon" or region.is_empty:
            continue
        for ring, fill in [(region.exterior, 1)] + [(r, 0) for r in region.interiors]:
            pixels = np.rint((np.asarray(ring.coords) - origin) / resolution).astype(np.int32)
            cv2.fillPoly(mask, [pixels], fill)
    return mask


class SweptRegion:
    """Check a filled convex footprint continuously between sampled body poses."""
    def __init__(self, surface, corners):
        self.cover = prep(surface)
        self.corners = corners
        self.resolution = .04
        self.origin = np.floor(np.array(surface.bounds[:2])) - 2.
        w, h = np.ceil((surface.bounds[2:] - self.origin + 2) / self.resolution).astype(int)
        mask = surface_mask(surface, self.origin, self.resolution, (h, w))
        self.clearance = cv2.erode(mask, np.ones((3, 3), np.uint8))
        self.outer_mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))

    def fits(self, xy, direction):
        def fits(mask):
            return swept_clearance(xy, direction, self.corners, mask,
                                   self.origin, self.resolution) > 0
        if fits(self.clearance):
            return True
        if not fits(self.outer_mask):
            return False
        normal = np.column_stack((-direction[:, 1], direction[:, 0]))
        bodies = (xy[:, None, :] + direction[:, None, :]*self.corners[None, :, :1]
                  + normal[:, None, :]*self.corners[None, :, 1:])
        # Resolve near-boundary raster cells against the source curb polygons.
        # Group nearly straight samples first to avoid many GEOS calls.
        for k in range(0, len(xy), 8):
            block = bodies[k:k+9]
            if self.cover.covers(MultiPoint(block.reshape(-1, 2)).convex_hull):
                continue
            for j in range(max(1, len(block)-1)):
                if not self.cover.covers(MultiPoint(block[j:j+2].reshape(-1, 2)).convex_hull):
                    return False
        return True


def chassis_geometry(model_file):
    """Read the 907 chassis contact mesh and wheel support positions in metres."""
    model_file = Path(model_file)
    model = ElementTree.parse(model_file).find("model")
    chassis = model.find("link[@name='chassis']")
    collision = chassis.find("collision[@name='body_collision']")
    mesh = collision.find("geometry/mesh")
    prefix = "model://" + model_file.parent.name + "/"
    uri = mesh.findtext("uri")
    if not uri.startswith(prefix):
        raise ValueError("The chassis collision mesh must belong to the configured vehicle model")
    data = (model_file.parent / uri[len(prefix):]).read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    if not count or len(data) != 84 + 50*count:
        raise ValueError("Expected a binary STL chassis collision mesh: " + uri)
    triangles = np.ndarray((count, 3, 3), "<f4", data, 96, (50, 12, 4)).astype(float)
    matrix = pose_matrix(chassis) @ pose_matrix(collision)
    scale = np.fromstring(mesh.findtext("scale", "1 1 1"), sep=" ")
    triangles = (triangles * scale) @ matrix[:3, :3].T + matrix[:3, 3]
    wheels = []
    ground = []
    for link in model.findall("link"):
        tire = link.find("collision[@name='tire']")
        if tire is not None:
            centre = (pose_matrix(link) @ pose_matrix(tire))[:3, 3]
            radius = float(tire.findtext("geometry/cylinder/radius"))
            wheels.append(centre[:2])
            ground.append(centre[2] - radius)
    if len(wheels) != 4:
        raise ValueError("Expected four tire collision cylinders for curb clearance")
    triangles[:, :, 2] -= max(ground)
    return triangles, np.array(wheels)


def low_body_outline(triangles, wheels, height, reserve):
    # Outside the axles a change of support can lower an overhang. Bound this
    # using the step height, wheelbase and the narrower of the two tracks.
    xyz = triangles.reshape(-1, 3)
    x0, x1 = wheels[:, 0].min(), wheels[:, 0].max()
    track = 2 * min(abs(wheels[:, 1]))
    pitch = height / (x1 - x0)
    roll = height / track
    overhang = np.maximum(0., np.maximum(x0-xyz[:, 0], xyz[:, 0]-x1))
    overhang_side = np.maximum(0., abs(xyz[:, 1]) - track/2)
    z = (xyz[:, 2] / np.sqrt(1 + pitch*pitch + roll*roll)
         - pitch*overhang - roll*overhang_side).reshape(-1, 3)
    plane = height + reserve
    points = [triangles[z <= plane, :2]]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        crosses = (z[:, a] <= plane) != (z[:, b] <= plane)
        t = (plane - z[crosses, a]) / (z[crosses, b] - z[crosses, a])
        points.append(triangles[crosses, a, :2] + t[:, None] *
                      (triangles[crosses, b, :2] - triangles[crosses, a, :2]))
    if not len(points[0]):
        return None
    # Only the tire tread may graze a high curb; the support centres stay on
    # asphalt. Account for lateral projection of tilted low bodywork.
    points.append(wheels)
    hull = MultiPoint(np.vstack(points)).convex_hull.buffer(
        .01 + plane*(pitch + roll), join_style=2)
    return np.asarray(hull.exterior.coords)[:-1]


class CurbClearance:
    def __init__(self, world_file, model_file, asphalt, front, rear, half_width):
        triangles, wheels = chassis_geometry(model_file)
        world = ElementTree.parse(world_file).find("world")
        by_height = {}
        # Register only the near, physically modelled strip beside the road.
        # A grass plot, missing collision or open space outside the map grants no access.
        band = asphalt.buffer(half_width)
        for polygon, height in curb_polygons(world, "collision"):
            strip = polygon.intersection(band)
            if strip.area > 0 and polygon.distance(asphalt) < 1.e-5:
                by_height.setdefault(round(height, 5), []).append(strip)
        curbs = {h: unary_union(shapes) for h, shapes in by_height.items()}
        self.envelope = unary_union([asphalt, *curbs.values()])
        body = np.array([[front, half_width], [front, -half_width],
                         [-rear, -half_width], [-rear, half_width]])
        self.regions = [SweptRegion(self.envelope, body)]
        # Use the physical footprint for speed selection. An entirely paved
        # sweep may cruise even beside a curb. The separate CAD check below
        # decides whether an encroaching sweep is physically traversable.
        self.paved_region = SweptRegion(asphalt, body)
        for height, curb in curbs.items():
            outline = low_body_outline(triangles, wheels, max(0., height), reserve=.02)
            if outline is not None:
                self.regions.append(SweptRegion(self.envelope.difference(curb), outline))

    def curbside_stop(self, xy, yaw):
        """Whether the final parking footprint has less than 25 cm to a curb."""
        c, s = np.cos(yaw), np.sin(yaw)
        corners = self.paved_region.corners @ np.array([[c, s], [-s, c]]) + xy
        return not self.paved_region.cover.covers(Polygon(corners).buffer(.25))

    def fits(self, xy, direction):
        return all(region.fits(xy, direction) for region in self.regions)

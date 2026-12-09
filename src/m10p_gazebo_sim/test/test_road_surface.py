"""Regression tests for the RViz road layer on the Gazebo city map."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

PACKAGE = Path(__file__).resolve().parents[1]
spec = spec_from_file_location("road_surface_marker", PACKAGE / "scripts" / "road_surface_marker.py")
road_marker = module_from_spec(spec)
spec.loader.exec_module(road_marker)


class CityRoadSurfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = road_marker.read_surface(PACKAGE / "worlds" / "m10p_nav_city.world", "road_")
        cls.fill, cls.edges = road_marker.make_markers(cls.surface, "map").markers

    def test_curb_to_curb_width_and_islands(self):
        centre = self.surface.intersection(LineString([(15, -10), (15, 10)]))
        self.assertAlmostEqual(centre.bounds[1], -3.7)
        self.assertAlmostEqual(centre.bounds[3], 3.7)
        self.assertTrue(self.surface.contains(Point(-15, 0)))
        self.assertTrue(self.surface.contains(Point(110, 22.5)))
        self.assertTrue(self.surface.contains(Point(120, 22.5)))
        self.assertFalse(self.surface.covers(Point(115, 22.5)))
        self.assertEqual(self.surface.geom_type, "Polygon")
        self.assertEqual(len(self.surface.interiors), 8)

    def test_mesh_covers_the_surface_once_and_lines_only_follow_its_edges(self):
        xy = [(p.x, p.y) for p in self.fill.points]
        faces = [Polygon(xy[i:i + 3]) for i in range(0, len(xy), 3)]
        mesh = unary_union(faces)
        self.assertAlmostEqual(self.surface.symmetric_difference(mesh).area, 0, places=7)
        self.assertAlmostEqual(sum(face.area for face in faces), mesh.area, places=7)
        xy = [(p.x, p.y) for p in self.edges.points]
        lines = unary_union([LineString(xy[i:i + 2]) for i in range(0, len(xy), 2)])
        self.assertAlmostEqual(lines.symmetric_difference(self.surface.boundary).length, 0, places=7)
        self.assertGreater(lines.distance(Point(-15, 0)), 4)


if __name__ == "__main__":
    unittest.main()

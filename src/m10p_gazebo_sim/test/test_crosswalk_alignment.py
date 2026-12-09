"""Crosswalks remain registered to their road surface through AMCL updates."""

from pathlib import Path
import runpy
import tempfile
import unittest
from xml.etree import ElementTree

import numpy as np
from shapely.geometry import LineString, Point

PACKAGE = Path(__file__).resolve().parents[1]
WORLD = PACKAGE / "worlds" / "m10p_nav_city.world"
MESH = PACKAGE / "models" / "m10p_city_crosswalks" / "meshes" / "crosswalks.dae"
road_frame = runpy.run_path(str(PACKAGE / "scripts" / "crosswalk_marker.py"))["road_frame"]
read_surface = runpy.run_path(str(PACKAGE / "scripts" / "road_surface_marker.py"))["read_surface"]


class CrosswalkAlignmentTest(unittest.TestCase):
    def test_map_registration_takes_precedence_over_planner_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "planner.yaml"
            config.write_text("road_reference_frame: odom\n")
            metadata = Path(tmp) / "map.yaml"
            metadata.write_text("road_reference_frame: map\n")
            self.assertEqual(road_frame(metadata, config), "map")
            metadata.write_text("image: slam.pgm\n")
            config.write_text("road_reference_frame: local_world\n")
            self.assertEqual(road_frame(metadata, config), "local_world")
            self.assertEqual(road_frame(metadata, ""), "odom")
            self.assertEqual(road_frame("", ""), "odom")

    def test_each_crossing_is_square_and_centred_between_the_curbs(self):
        surface = read_surface(WORLD, "road_")
        roads = [
            LineString([tuple(map(float, p.text.split()[:2])) for p in road.findall("point")])
            for road in ElementTree.parse(WORLD).findall("world/road")
            if road.get("name", "").startswith("road_")
        ]
        scene = ElementTree.parse(MESH)
        ns = {"": "http://www.collada.org/2005/11/COLLADASchema"}
        crossings = scene.findall("library_visual_scenes/visual_scene/node", ns)
        self.assertEqual(len(crossings), 14)
        for crossing in crossings:
            with self.subTest(crossing=crossing.get("id")):
                centre = np.fromstring(crossing.findtext("translate", namespaces=ns), sep=" ")[:2]
                road = min(roads, key=lambda line: line.distance(Point(centre)))
                self.assertAlmostEqual(road.distance(Point(centre)), 0)
                direction = np.subtract(road.coords[-1], road.coords[0])
                direction /= np.linalg.norm(direction)
                yaw = np.deg2rad(float(crossing.findtext("rotate", namespaces=ns).split()[-1]))
                forward = np.array([np.cos(yaw), np.sin(yaw)])
                across = np.array([-forward[1], forward[0]])
                self.assertAlmostEqual(abs(forward @ direction), 1)

                ref = crossing.find("instance_geometry", ns).get("url")[1:]
                mesh = scene.find(f"library_geometries/geometry[@id='{ref}']/mesh", ns)
                source = mesh.find("vertices/input[@semantic='POSITION']", ns).get("source")[1:]
                coords = mesh.findtext(f"source[@id='{source}']/float_array", namespaces=ns)
                stripes = np.fromstring(coords, sep=" ").reshape(-1, 4, 3)
                np.testing.assert_allclose(np.ptp(stripes[:, :, 0], axis=1), 3.0)
                np.testing.assert_allclose(np.ptp(stripes[:, :, 1], axis=1), 0.4)
                stripe_centres = np.sort(stripes[:, :, 1].mean(axis=1))
                np.testing.assert_allclose(np.diff(stripe_centres), 1.0)

                section = surface.intersection(LineString([centre - 5 * across, centre + 5 * across]))
                left, right = sorted((np.asarray(point) - centre) @ across for point in
                                     [section.coords[0], section.coords[-1]])
                self.assertAlmostEqual(stripes[:, :, 1].min() - left, 0.5)
                self.assertAlmostEqual(right - stripes[:, :, 1].max(), 0.5)


if __name__ == "__main__":
    unittest.main()

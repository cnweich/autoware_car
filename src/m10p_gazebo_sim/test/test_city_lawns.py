"""Gazebo lawn triangles must leave every drivable road and intersection clear."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

PACKAGE = Path(__file__).resolve().parents[1]
WORLD = PACKAGE / "worlds" / "m10p_nav_city.world"
NS = {"": "http://www.collada.org/2005/11/COLLADASchema"}


def test_city_lawn_mesh_follows_the_asphalt_edges():
    world = ET.parse(WORLD).find("world")
    uri = "model://m10p_city_lawns"
    assert [entry.findtext("uri") for entry in world.findall("include")].count(uri) == 1
    ground = world.find("model[@name='ground_plane']/link")
    assert ground.find("collision/geometry/plane") is not None
    assert ground.find("visual") is None

    model_dir = PACKAGE / "models" / uri.split("://")[1]
    model = ET.parse(model_dir / ET.parse(model_dir / "model.config").findtext("sdf"))
    visual = model.find("model/link/visual")
    assert visual.findtext("material/script/name") == "Gazebo/Grass"
    assert model.find(".//collision") is None
    assert np.allclose(np.fromstring(visual.findtext("pose"), sep=" "), [0, 0, 0.003, 0, 0, 0])
    mesh_uri = visual.findtext("geometry/mesh/uri")
    assert mesh_uri.startswith(uri + "/")
    mesh = ET.parse(model_dir / mesh_uri[len(uri) + 1:]).find(".//mesh", NS)
    coord_id = mesh.find("vertices/input[@semantic='POSITION']", NS).get("source")[1:]
    coords = np.fromstring(mesh.findtext(f"source[@id='{coord_id}']/float_array", namespaces=NS),
                           sep=" ").reshape(-1, 3)
    assert np.allclose(coords[:, 2], 0)
    faces = mesh.find("triangles", NS)
    inputs = faces.findall("input", NS)
    stride = max(int(field.get("offset")) for field in inputs) + 1
    vertex_column = int(faces.find("input[@semantic='VERTEX']", NS).get("offset"))
    indices = np.fromstring(faces.findtext("p", namespaces=NS), dtype=int, sep=" ").reshape(-1, stride)
    triangles = [Polygon(coords[ids, :2]) for ids in indices[:, vertex_column].reshape(-1, 3)]
    assert all(face.exterior.is_ccw and face.area > 0 for face in triangles)
    grass = unary_union(triangles)

    road_strips = []
    for road in world.findall("road"):
        path = LineString([tuple(map(float, p.text.split()[:2])) for p in road.findall("point")])
        road_strips.append(path.buffer(float(road.findtext("width")) / 2, cap_style=2))
    roads = unary_union(road_strips)
    expected = box(-48, -50, 125, 50).difference(roads.buffer(0.05, join_style=2))
    assert grass.distance(roads) >= 0.05 - 1e-8
    assert grass.symmetric_difference(expected).area < 1e-8
    assert abs(sum(face.area for face in triangles) - grass.area) < 1e-8

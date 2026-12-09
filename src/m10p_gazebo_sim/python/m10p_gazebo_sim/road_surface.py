"""Curb-to-curb geometry in the Gazebo world frame."""
from xml.etree import ElementTree
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
from tf.transformations import euler_matrix


def pose_matrix(element):
    x, y, z, roll, pitch, yaw = map(float, element.findtext("pose", "0 0 0 0 0 0").split())
    matrix = euler_matrix(roll, pitch, yaw)
    matrix[:3, 3] = (x, y, z)
    return matrix


def xy_points(element):
    return [tuple(map(float, point.text.split()[:2])) for point in element.findall("point")]


def read_surface(world_file, road_prefix):
    world = ElementTree.parse(world_file).getroot().find("world")
    pavement = []
    for road in world.findall("road"):
        if road.get("name", "").startswith(road_prefix):
            radius = float(road.findtext("width")) / 2
            pavement.append(LineString(xy_points(road)).buffer(radius, cap_style=2, join_style=2))

    sidewalks = [polygon for polygon, _ in curb_polygons(world, "visual")]
    return unary_union(pavement).difference(unary_union(sidewalks))


def curb_polygons(world, kind):
    """Yield each surveyed curb polygon and its highest top in world coordinates."""
    for model in world.findall("model"):
        if not model.get("name", "").startswith("sidewalk_"):
            continue
        for link in model.findall("link"):
            parent = pose_matrix(model) @ pose_matrix(link)
            for item in link.findall(kind):
                matrix = parent @ pose_matrix(item)
                for polyline in item.findall("geometry/polyline"):
                    points = xy_points(polyline)
                    height = float(polyline.findtext("height"))
                    top = [matrix @ (x, y, height, 1.) for x, y in points]
                    base = [matrix @ (x, y, 0., 1.) for x, y in points]
                    polygon = Polygon([p[:2] for p in base])
                    # A tilted collision prism can reach beyond its base.
                    if any(abs(matrix[k, 2]) > 1.e-8 for k in (0, 1)):
                        polygon = polygon.union(Polygon([p[:2] for p in top])).convex_hull
                    yield polygon, max(p[2] for p in top + base)

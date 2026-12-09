"""The Gazebo lens and ROS optical frame must describe the same windshield view."""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from tf.transformations import euler_matrix

PACKAGE = Path(__file__).resolve().parents[1]

MODEL = "m10p_porsche_907_lh"
ASSETS = PACKAGE / "models" / MODEL
URDF = PACKAGE / "urdf/porsche_907_lh.urdf"


def active_car():
    city = ET.parse(PACKAGE / "worlds/m10p_nav_city.world")
    assert city.find("world/include[uri='model://" + MODEL + "']/name").text == MODEL
    return ET.parse(ASSETS / "model.sdf").find("model")


@lru_cache(maxsize=None)
def triangles(name):
    """Read the actual CAD triangles with COLLADA's per-semantic index stride."""
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    meshes = ET.parse(ASSETS / "meshes" / (name + ".dae")).findall(".//c:mesh", ns)
    parts = []
    for mesh in meshes:
        vertices = mesh.find("c:vertices/c:input[@semantic='POSITION']", ns)
        source = mesh.find("c:source[@id='%s']/c:float_array" % vertices.get("source")[1:], ns)
        positions = np.fromstring(source.text, sep=" ").reshape(-1, 3)
        for surface in mesh.findall("c:triangles", ns):
            inputs = surface.findall("c:input", ns)
            stride = 1 + max(int(i.get("offset")) for i in inputs)
            vertex_offset = int(surface.find("c:input[@semantic='VERTEX']", ns).get("offset"))
            indices = np.fromstring(surface.findtext("c:p", namespaces=ns), dtype=int, sep=" ")
            parts.append(positions[indices.reshape(-1, stride)[:, vertex_offset]].reshape(-1, 3, 3))
    return np.concatenate(parts)


def test_windshield_camera_optical_frame_matches_simulated_lens():
    car = active_car()
    mount = car.find("joint[@name='windshield_camera_mount']")
    assert mount.get("type") == "fixed" and mount.findtext("parent") == "chassis"
    camera = car.find(f"link[@name='{mount.findtext('child')}']")
    sensor = camera.find("sensor[@name='windshield_rgb']")
    assert sensor.get("type") == "camera"
    assert np.allclose(np.fromstring(sensor.findtext("pose", "0 0 0 0 0 0"), sep=" "), 0)

    robot = ET.parse(URDF)
    mount_tf = robot.find("joint[@name='windshield_camera_mount']")
    assert mount_tf.find("parent").get("link") == "base_link"
    assert mount_tf.find("child").get("link") == camera.get("name")
    origin = mount_tf.find("origin")
    model_pose = np.fromstring(camera.findtext("pose"), sep=" ")
    assert np.allclose(model_pose, np.fromstring(origin.get("xyz") + " " + origin.get("rpy"), sep=" "))

    optical_frame = sensor.findtext("plugin/frameName")
    optical = robot.find(f"joint/child[@link='{optical_frame}']/..")
    assert optical.find("parent").get("link") == camera.get("name")
    assert np.allclose(np.fromstring(optical.find("origin").get("xyz"), sep=" "), 0)
    rotation = euler_matrix(*map(float, optical.find("origin").get("rpy").split()))[:3, :3]
    # Optical right, down and forward expressed in the Gazebo lens frame.
    assert np.allclose(rotation, [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], atol=1e-7)


def test_dashcam_shows_the_road_over_the_actual_907_bonnet():
    car = active_car()
    link = car.find("link[@name='front_camera_link']")
    pose = np.fromstring(link.findtext("pose"), sep=" ")
    camera = link.find("sensor[@name='windshield_rgb']/camera")
    width, height = (int(camera.findtext("image/" + k)) for k in ("width", "height"))
    hfov = float(camera.findtext("horizontal_fov"))
    focal = width / (2 * np.tan(hfov / 2))
    rotation = euler_matrix(*pose[3:])[:3, :3]
    assert np.isclose(pose[2], 0.860)
    assert (width, height) == (640, 360)
    assert np.isclose(np.degrees(hfov), 52)
    assert np.isclose(float(link.findtext("sensor/update_rate")), 15)
    horizon = np.array([1, 0, 0]) @ rotation
    assert 0.53 < 0.5 - focal / height * horizon[2] / horizon[0] < 0.58

    def first_centre_row(name):
        tri = triangles(name)
        a, b = tri.reshape(-1, 3), np.roll(tri, -1, axis=1).reshape(-1, 3)
        crosses = (a[:, 1] < 0) != (b[:, 1] < 0)
        a, b = a[crosses], b[crosses]
        points = a - (b - a) * (a[:, 1] / (b[:, 1] - a[:, 1]))[:, None]
        lens = (points - pose[:3]) @ rotation
        visible = lens[lens[:, 0] > float(camera.findtext("clip/near"))]
        rows = 0.5 - focal / height * visible[:, 2] / visible[:, 0]
        return rows[(rows >= 0) & (rows <= 1)].min()

    assert 0.88 < first_centre_row("body") < 0.97
    assert first_centre_row("cabin") > 0.94


def test_roof_mount_clears_the_cad_and_retains_the_planar_scan():
    car = active_car()
    laser = car.find("link[@name='laser_link']")
    laser_pose = np.fromstring(laser.findtext("pose"), sep=" ")
    assert np.allclose(laser_pose, [-0.2, 0, 1.041, 0, 0, 0])
    height = float(laser.findtext("visual/geometry/cylinder/length"))
    base = laser_pose[2] - height / 2
    roof = triangles("body")[:, :, 2].max()
    assert 0 <= base - roof < 0.003
    pad = car.find("link[@name='chassis']/visual[@name='roof_mount_pad']")
    pad_z = np.fromstring(pad.findtext("pose"), sep=" ")[2]
    assert np.isclose(pad_z + float(pad.findtext("geometry/cylinder/length")) / 2, base)
    original = ET.parse(PACKAGE / "models/m10p_low_roof_prius/model.sdf")
    old = original.find(".//sensor[@name='m10p_lidar']")
    new = laser.find("sensor[@name='m10p_lidar']")
    for key in ("update_rate", "ray/scan/horizontal/samples", "ray/scan/horizontal/min_angle",
                "ray/scan/horizontal/max_angle", "ray/range/min", "ray/range/max",
                "ray/noise/stddev", "plugin/frameName", "plugin/topicName"):
        assert new.findtext(key) == old.findtext(key)


def test_navigation_encloses_cad_and_uses_gazebo_axle_centres():
    car = active_car()
    profile = yaml.safe_load((ASSETS / "navigation_geometry.yaml").read_text())
    robot = ET.parse(URDF)
    points = [triangles(name).reshape(-1, 3) for name in ("body", "cabin", "windows", "headlamp_glass")]
    centres = {}
    for axle in ("front", "rear"):
        for side in ("left", "right"):
            wheel = axle + "_" + side + "_wheel"
            link = car.find("link[@name='%s']" % wheel)
            centre = np.fromstring(link.findtext("pose"), sep=" ")[:3]
            centres[axle, side] = centre
            vertices = triangles(wheel).reshape(-1, 3)
            points.append(vertices + centre)
            tyre = link.find("collision/geometry/cylinder")
            radius, width = (float(tyre.findtext(k)) for k in ("radius", "length"))
            rviz_tyre = robot.find("link[@name='%s']/collision/geometry/cylinder" % wheel)
            assert np.allclose([radius, width], [float(rviz_tyre.get(k)) for k in ("radius", "length")])
            assert abs(radius - centre[2]) < 0.001
            assert abs(vertices[:, 2].min() + radius) < 0.002
            anchor = wheel.replace("wheel", "steer_joint") if axle == "front" else wheel + "_joint"
            assert np.allclose(centre, np.fromstring(robot.find("joint[@name='%s']/origin" % anchor).get("xyz"), sep=" "))

    vertices = np.concatenate(points)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    assert np.allclose([high[0], -low[0], high[1], -low[1]],
                       [profile[k] for k in ("vehicle_front_extent", "vehicle_rear_extent",
                                             "vehicle_half_width", "vehicle_half_width")], atol=0.0006)
    assert np.allclose(high[:2] - low[:2], [profile["vehicle_length"], profile["vehicle_width"]], atol=0.0006)
    assert np.isclose(centres["front", "left"][0] - centres["rear", "left"][0], profile["wheelbase"])
    assert np.isclose(-centres["rear", "left"][0], profile["rear_axle_offset"])

    # Binary STL records are a normal, three vertices and two attribute bytes.
    packed = np.dtype([("normal", "<f4", (3,)), ("xyz", "<f4", (3, 3)), ("attr", "<u2")])
    hull = np.frombuffer((ASSETS / "meshes/body_collision.stl").read_bytes(), dtype=packed, offset=84)["xyz"]
    assert np.allclose(hull.min(axis=(0, 1))[:2], [-profile["vehicle_rear_extent"], -profile["vehicle_half_width"]], atol=2e-6)
    assert np.allclose(hull.max(axis=(0, 1))[:2], [profile["vehicle_front_extent"], profile["vehicle_half_width"]], atol=2e-6)
    body = triangles("body").reshape(-1, 3)
    assert np.allclose(hull.min(axis=(0, 1))[:2], body.min(axis=0)[:2], atol=0.002)
    assert np.allclose(hull.max(axis=(0, 1)), body.max(axis=0), atol=0.002)



def test_exterior_side_of_907_bonnet_survives_back_face_culling():
    # These three vertical rays hit sheet-metal panels that have inward normals
    # in the source CAD. Gazebo needs an upward-facing triangle at the top hit.
    tri = triangles("body")
    a = tri[:, 0]
    b, c = tri[:, 1] - a, tri[:, 2] - a
    nz = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    valid = np.abs(nz) > 1e-12
    a, b, c, nz = a[valid], b[valid], c[valid], nz[valid]
    for x, y in ((1.35, 0.38), (1.5, 0.47), (1.6, -0.45)):
        u = ((x - a[:, 0]) * c[:, 1] - (y - a[:, 1]) * c[:, 0]) / nz
        v = (b[:, 0] * (y - a[:, 1]) - b[:, 1] * (x - a[:, 0])) / nz
        hit = (u >= 0) & (v >= 0) & (u + v <= 1)
        heights = (a[:, 2] + u * b[:, 2] + v * c[:, 2])[hit]
        assert np.any(nz[hit][heights >= heights.max() - 1e-6] > 0)



def test_auxiliary_traffic_light_camera_preserves_legacy_optical_view():
    name = "depth_camera_link"
    xpath = "link[@name='%s']" % name
    new = active_car().find(xpath)
    legacy = ET.parse(PACKAGE / "models/m10p_low_roof_prius/model.sdf").find("model/" + xpath)
    pose = np.fromstring(new.findtext("pose"), sep=" ")
    assert np.allclose(pose, np.fromstring(legacy.findtext("pose"), sep=" "))
    origin = ET.parse(URDF).find("joint[@name='depth_camera_link_mount']/origin")
    assert np.allclose(pose, np.fromstring(origin.get("xyz") + " " + origin.get("rpy"), sep=" "))
    for key in ("update_rate", "camera/horizontal_fov", "camera/image/width",
                "camera/image/height", "plugin/frameName", "plugin/cameraName"):
        assert new.findtext("sensor/" + key) == legacy.findtext("sensor/" + key)

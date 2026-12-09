import math
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
import yaml
from shapely.geometry import Polygon

from m10p_gazebo_sim.road_surface import read_surface
from simple_nav_planner.algorithms import GridMap, Pose2D, bicycle_body_headings
from simple_nav_planner.curb_clearance import CurbClearance, chassis_geometry
from simple_nav_planner.kinematic_path import KinematicPlanner
from simple_nav_planner.lane_reference import LaneReference
from simple_nav_planner.planner_node import SimpleNavPlanner
from simple_nav_planner.road_network import RoadNetwork

SRC = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def city():
    sim = SRC / "m10p_gazebo_sim"
    world = str(sim / "worlds/m10p_nav_city.world")
    geom = yaml.safe_load((sim / "models/m10p_porsche_907_lh/navigation_geometry.yaml").read_text())
    config = yaml.safe_load((SRC / "simple_nav_planner/config/simple_nav.yaml").read_text())
    margin = config["road_edge_margin"]
    surface = read_surface(world, "road_")
    shoulders = CurbClearance(world, sim/"models/m10p_porsche_907_lh/model.sdf", surface,
                              geom["vehicle_front_extent"], geom["vehicle_rear_extent"],
                              geom["vehicle_half_width"])
    return LaneReference(RoadNetwork.from_sdf(world),surface,
                         geom["vehicle_front_extent"]+margin,geom["vehicle_rear_extent"]+margin,
                         geom["vehicle_half_width"]+margin,geom["rear_axle_offset"],geom["wheelbase"],
                         config["lane_max_steer"],config["path_corner_resolution"],config["one_way_roads"],
                         config["one_way_lane_counts"], shoulders)


def test_speed_at_north_curb_depends_on_overlap_not_proximity(city):
    cfg = yaml.safe_load((SRC/"simple_nav_planner/config/simple_nav.yaml").read_text())
    planner = SimpleNavPlanner.__new__(SimpleNavPlanner)
    planner.shoulders, planner._curb_frame = city.shoulders, None
    planner._lane_origin, planner._lane_rotation = np.zeros(2), np.eye(2)
    planner.rda = SimpleNamespace(max_speed=cfg["max_speed"])
    planner.curb_overlap_speed = cfg["curb_overlap_speed"]
    # The north curb starts at y=47.7513 m. A parallel sweep at y=46.70
    # leaves 14 cm of asphalt outside the vehicle's flank.
    paved = np.array([[98., 46.70, math.pi], [92., 46.70, math.pi]])
    assert planner._curb_speed_limit(paved) == 5.
    assert city.shoulders.curbside_stop(paved[-1, :2], math.pi)
    assert not city.shoulders.curbside_stop(np.array([92., 46.10]), math.pi)
    overlap = paved.copy()
    overlap[:, 1] += .18
    assert planner._curb_speed_limit(overlap) == cfg["curb_overlap_speed"]
    # Also protect the physical pose when AMCL places it further from the curb.
    planner._curb_frame = (np.array([0., .18]), np.eye(2))
    assert planner._curb_speed_limit(paved) == cfg["curb_overlap_speed"]


def test_907_can_graze_but_cannot_scrape_or_cross_the_median(city):
    body, wheels = chassis_geometry(SRC/"m10p_gazebo_sim/models/m10p_porsche_907_lh/model.sdf")
    assert body[:, :, 2].min() == pytest.approx(.0505, abs=.0003)
    assert np.ptp(wheels[:, 0]) == pytest.approx(2.3)
    west = np.array([math.pi])
    # Verified in Gazebo: turned right-front tire touches the original 15 cm curb.
    assert city.free(np.array([[92., 46.789]]), west)
    # Another 20 cm would put low bodywork into the same curb.
    assert not city.free(np.array([[92., 46.989]]), west)
    assert not city.free(np.array([[115., 22.]]), np.array([math.pi/2]))
    # A sweep cannot cross the raised island between individually clear endpoints.
    assert not city.free(np.array([[111., 22.], [119., 22.]]), np.array([0., 0.]))


@pytest.mark.parametrize("x,y,yaw", [(86.896, 46.695, -3.138), (90.469, 46.149, -3.056)])
def test_northeast_access_preserves_the_clicked_parking_pose(city, x, y, yaw):
    path = city.plan(Pose2D(-45.18, .3, 0.), (x, y), yaw)
    assert path
    np.testing.assert_allclose((path[-1].x, path[-1].y, path[-1].yaw), (x, y, yaw))
    assert city.free(np.array([(q.x, q.y) for q in path]), np.array([q.yaw for q in path]))


@pytest.mark.parametrize("goal", [(11.271, -.078, .227), (15.732, .725, .218)])
def test_replacement_goal_from_a_midpass_pose_stays_on_the_block(city, goal):
    path = city.plan(Pose2D(4., .5, .43), goal[:2], goal[2])
    xy = np.array([(q.x, q.y) for q in path])
    assert np.all(np.diff(xy[:, 0]) > 0)
    assert np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() < goal[0] - 4 + 2
    assert city.free(xy, np.array([q.yaw for q in path]))
    np.testing.assert_allclose((path[-1].x, path[-1].y, path[-1].yaw), goal)


def test_hybrid_parking_can_use_a_clear_shoulder_but_rejects_a_chassis_scrape(city):
    planner = SimpleNavPlanner.__new__(SimpleNavPlanner)
    planner.vehicle_front_extent, planner.vehicle_rear_extent = 2.16, 2.58
    planner.vehicle_half_width, planner.planning_margin = .912, .30
    planner.rda = SimpleNamespace(rear_axle_offset=1.15)
    planner.path_min_turn_radius, planner.path_corner_resolution = 3.4, .20
    planner._lane_origin, planner._lane_rotation = np.zeros(2), np.eye(2)
    planner.shoulders = city.shoulders
    grid = GridMap(240, 120, .1, 84., 40., np.zeros(240*120, np.int8))
    ys = grid.origin_y + (np.arange(grid.height) + .5)*grid.resolution
    planner._paved_search_mask = np.repeat((ys < 47.7513)[:, None], grid.width, axis=1)
    planner.active_road_raw_mask = np.ones((grid.height, grid.width), bool)
    start = Pose2D(98., 46.789, math.pi)
    planner.goal, planner._goal_yaw = (92., 46.789), math.pi
    path = planner._search_path(grid, start)
    assert path
    np.testing.assert_allclose((path[-1].x, path[-1].y), planner.goal)
    planner.goal = (92., 46.989)
    assert not planner._search_path(grid, start)


def test_lane_centres_and_directed_carriageways(city):
    assert len(city.lanes) == 44
    for lane in city.lanes:
        if lane.name == "road_x_2":
            assert lane.origin[1] == pytest.approx(-1.85*lane.unit[0])
        if lane.name in ("road_y_4","road_y_5"):
            assert lane.unit[1] == (-1 if lane.name=="road_y_4" else 1)
            assert abs(lane.origin[0] - (110 if lane.name=="road_y_4" else 120)) == pytest.approx(1.85)
        assert np.allclose(lane.xy(lane.length)-lane.origin, lane.length*lane.unit)


@pytest.mark.parametrize("road, centre, sign", [("road_y_4", 110., -1), ("road_y_5", 120., 1)])
def test_same_direction_lanes_and_paint(city, road, centre, sign):
    lanes = [lane for lane in city.lanes if lane.name == road]
    assert {round(lane.origin[0], 2) for lane in lanes} == {centre-1.85, centre+1.85}
    for lane in lanes:
        assert lane.unit[1] == sign
        for along in (.25, .75):
            xy = lane.xy(along * lane.length)[None, :]
            assert city.free(xy, np.array([lane.yaw]))
            assert not city.free(xy, np.array([lane.yaw + math.pi]))

    for i, lane in enumerate(city.lanes):
        if lane.name != road:
            continue
        changes = city.lane_changes[i]
        assert len(changes) == 1
        move = changes[0]
        destination = city.lanes[move.lane]
        assert destination.name == road and destination.start == lane.start
        assert move.entry > 5 and move.exit < lane.length-5
        np.testing.assert_allclose(move.points[0], lane.xy(move.entry))
        np.testing.assert_allclose(move.points[-1], destination.xy(move.exit))
        assert (sign * np.diff(move.points[:, 1]) > 0).all()

    ns = {"": "http://www.collada.org/2005/11/COLLADASchema"}
    model = SRC / "m10p_gazebo_sim/models/m10p_city_lane_dividers"
    sdf = ElementTree.parse(model/"model.sdf")
    visual = sdf.find(".//visual[@name='same_direction_dividers']")
    assert visual.findtext("material/script/name") == "M10PCity/WhiteRoadPaint"
    assert sdf.find(".//collision") is None
    mesh = ElementTree.parse(model / "meshes/same_direction_dividers.dae")
    xyz = mesh.findtext(".//source[@id='positions']/float_array", namespaces=ns)
    quads = np.fromstring(xyz, sep=" ").reshape(-1, 4, 3)[:, :, :2]
    stripes = quads[np.isclose(quads[:, :, 0].mean(axis=1), centre)]
    assert len(stripes) == 12 and len(quads) == 24
    np.testing.assert_allclose(np.ptp(stripes[:, :, 0], axis=1), .15)
    np.testing.assert_allclose(np.ptp(stripes[:, :, 1], axis=1), 2.)
    for block in (-45., 0.):
        starts = np.sort(stripes[:, :, 1].min(axis=1))
        starts = starts[(starts > block) & (starts < block + 45)]
        assert len(starts) == 6 and starts[0] > block+5 and starts[-1]+2 < block+40
        np.testing.assert_allclose(np.diff(starts), 6.)
    assert all(city.surface.covers(Polygon(q)) for q in stripes)


def test_hybrid_and_rda_reject_wrong_way_inside_carriageway(city):
    grid = GridMap(180, 340, .25, 95., -42.5, np.zeros(180*340, dtype=np.int8))
    hybrid = KinematicPlanner(grid, None, 2.46, 2.88, 1.21, 1.15, 3.4,
                              one_way_sections=city.one_way_sections)
    for x, sign in [(108.15, -1), (111.85, -1), (118.15, 1), (121.85, 1)]:
        start = Pose2D(x, -12.*sign, sign*math.pi/2)
        assert hybrid.plan(start, (x, 12.*sign), sign*math.pi/2)
        assert not hybrid.plan(start, (x, 12.*sign), -sign*math.pi/2)
        p = np.array([[x, 20.]])
        assert not city.free(p, np.array([-sign*math.pi/2]))


def test_rviz_prediction_above_references_and_road_paint():
    config = yaml.safe_load((SRC/"m10p_gazebo_sim/rviz/mapping.rviz").read_text())
    displays = config["Visualization Manager"]["Displays"]
    paths = {d["Topic"]: d for d in displays if d.get("Class") == "rviz/Path"}
    global_path, local_reference, prediction = (paths[name] for name in ("/plan", "/rda_ref_states", "/rda_opt_path"))
    assert 0.07 < global_path["Offset"]["Z"] < local_reference["Offset"]["Z"] < prediction["Offset"]["Z"]
    assert global_path["Color"] == local_reference["Color"] == "32; 60; 200"
    assert prediction["Color"] == "255; 0; 0"
    assert prediction["Line Width"] > max(local_reference["Line Width"], global_path["Line Width"])
    assert all(d["Line Style"] == "Billboards" and d["Alpha"] == 1 and d["Enabled"] for d in paths.values())
    assert prediction["Buffer Length"] == prediction["Queue Size"] == 1
    assert any(d.get("Marker Topic") == "/road/same_direction_dividers" and d["Enabled"] for d in displays)


def test_painted_dividers_match_opposing_lane_centres(city):
    models = SRC / "m10p_gazebo_sim/models"
    ns = {"": "http://www.collada.org/2005/11/COLLADASchema"}
    scene = ElementTree.parse(models / "m10p_city_lane_dividers/meshes/lane_dividers.dae")
    xyz = scene.findtext(".//source[@id='positions']/float_array", namespaces=ns)
    quads = np.fromstring(xyz, sep=" ").reshape(-1, 4, 3)[:, :, :2]
    assigned = np.zeros(len(quads), dtype=int)
    by_nodes = {(lane.start, lane.end): lane for lane in city.lanes}

    for lane in city.lanes:
        reverse = by_nodes.get((lane.end, lane.start))
        if reverse is None or lane.start >= lane.end:
            continue
        origin = (lane.origin + reverse.xy(reverse.length)) / 2
        left = np.array([-lane.unit[1], lane.unit[0]])
        along = (quads - origin) @ lane.unit
        across = (quads - origin) @ left
        match = ((along.min(axis=1) > 0) & (along.max(axis=1) < lane.length)
                 & (np.abs(across.mean(axis=1)) < 1.e-5))
        assigned += match
        if lane.length < 15:  # Short connectors at the physical median.
            assert not match.any()
            continue
        assert match.any(), (lane.name, lane.start, lane.end)
        np.testing.assert_allclose(np.ptp(along[match], axis=1), 4.)
        np.testing.assert_allclose(np.ptp(across[match], axis=1), .15)
        np.testing.assert_allclose(np.diff(np.sort(along[match].min(axis=1))), 10.)
    np.testing.assert_array_equal(assigned, np.ones(len(quads)))
    assert all(city.surface.covers(Polygon(quad)) for quad in quads)

    zebras = ElementTree.parse(models / "m10p_city_crosswalks/meshes/crosswalks.dae")
    for node in zebras.findall(".//visual_scene/node", ns):
        centre = np.fromstring(node.findtext("translate", namespaces=ns), sep=" ")[:2]
        yaw = math.radians(float(node.findtext("rotate", namespaces=ns).split()[-1]))
        rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        geometry = node.find("instance_geometry", ns).get("url")[1:]
        mesh = zebras.find(f".//geometry[@id='{geometry}']/mesh", ns)
        pos = mesh.find("vertices/input[@semantic='POSITION']", ns).get("source")[1:]
        xyz = mesh.findtext(f"source[@id='{pos}']/float_array", namespaces=ns)
        stripes = np.fromstring(xyz, sep=" ").reshape(-1, 3)[:, :2]
        crossing = Polygon((stripes @ rotation.T) + centre).convex_hull
        assert all(crossing.distance(Polygon(quad)) >= 1. - 1.e-6 for quad in quads)


def test_every_admitted_arc_is_tangent_and_clears_the_curbs(city):
    count = 0
    for i,turns in city.turns.items():
        a = city.lanes[i]
        for turn in turns:
            b = city.lanes[turn.lane]
            assert np.allclose(turn.points[0],a.xy(turn.entry))
            assert np.allclose(turn.points[-1],b.xy(turn.exit))
            if not turn.length:
                continue
            count += 1
            pts = turn.points
            # Recover circle centre by intersecting perpendicular bisectors.
            d = np.diff(pts,axis=0)
            c = np.linalg.lstsq(2*d, np.diff(np.sum(pts**2,axis=1)),rcond=None)[0]
            radii = np.linalg.norm(pts-c,axis=1)
            assert np.ptp(radii) < 1.e-8
            assert abs((pts[0]-c) @ a.unit) < 1.e-8
            assert abs((pts[-1]-c) @ b.unit) < 1.e-8
            yaw = bicycle_body_headings(pts,a.yaw,city.axle)
            assert city.free(pts,yaw) and city.steering_fits(pts,yaw)
    assert count >= 45


def test_obstacles_do_not_change_geometry_or_goal_heading(city):
    node = SimpleNamespace(lane_reference=city,_lane_origin=np.array([0.,0.]),_lane_yaw=0.,
                           _lane_rotation=np.eye(2),goal=(45.714,20.355),_goal_yaw=1.547)
    def search(occupied):
        grid = GridMap(100,100,1.,-50.,-50.,np.full(10000,occupied,np.int8))
        return SimpleNavPlanner._search_path(node,grid,Pose2D(-45.2,.3,0.))
    empty, full = search(0), search(100)
    assert empty == full and len(empty)>2
    assert np.allclose([empty[-1].x,empty[-1].y,empty[-1].yaw],[*node.goal,node._goal_yaw])
    xy = np.array([(q.x,q.y) for q in empty])
    yaw = np.array([q.yaw for q in empty])
    assert city.free(xy,yaw) and city.steering_fits(xy,yaw)


def test_reversed_goal_loops_and_median_cap_is_connected(city):
    q = city.plan(Pose2D(25.642,44.698,math.pi),(25.642,44.698),0.)
    assert len(q)>50 and abs(q[-1].yaw)<1.e-6
    q = city.plan(Pose2D(120.,30.,math.pi/2),(110.,25.),-math.pi/2)
    assert q and max(s.y for s in q)>42. and min(s.x for s in q)>109.9


def test_localizing_millimetres_off_a_lane(city):
    path = city.plan(Pose2D(.0001,-46.8504,.0001),(35.,-46.85),0.)
    assert path and path[-1].x == pytest.approx(35.)



def test_northwest_right_turn_accepts_measured_pose_noise(city):
    q = city.plan(Pose2D(-43.087,29.0001,1.570818),(-29.,42.912825),0.)
    assert q and np.allclose((q[-1].x,q[-1].y,q[-1].yaw),(-29.,42.912825,0.))
    assert sum(math.dist((a.x,a.y),(b.x,b.y)) for a,b in zip(q,q[1:])) < 32.


def _valid(city, q):
    return city.free(np.array([(a.x, a.y) for a in q]), np.array([a.yaw for a in q])) and \
        city.steering_fits(np.array([(a.x, a.y) for a in q]), np.array([a.yaw for a in q]))


@pytest.mark.parametrize("goal", [
    (109.032, 13.799, -1.571), (108.524, 12.528, -1.507), (107.761, 13.926, -1.558),
    (93.017, 42.397, .025), (-43.619, -21.281, 1.571), (-12.860, -45.558, -1.571),
    (15.865, -46.829, 0.)])
def test_vehicle_at_the_end_of_a_block_can_still_reach_every_goal(city, goal):
    # Parked beside the south junction of road_y_2: every anchor on its own
    # lane lies beyond the last turn, so the neighbouring lanes are needed.
    q = city.plan(Pose2D(-12.987, -32.975, -1.543), goal[:2], goal[2])
    assert q
    np.testing.assert_allclose((q[-1].x, q[-1].y, q[-1].yaw), goal, atol=1.e-6)
    assert _valid(city, q)


@pytest.mark.parametrize("start,goal,yaw", [
    ((-45., -38.7, -math.pi/2), (15., -1.85), 0.),
    ((-35.3, 44., math.pi), (15., -1.85), 0.),
    ((120., 37.3, math.pi/2), (15., -1.85), 0.),
    ((-31.3, 43., math.pi), (15., -1.85), 0.),
    ((15., -1.85, 0.), (-31.3, -43.), 0.),
    ((15., -1.85, 0.), (110., 37.3), None),
    ((15., -1.85, 0.), (108., 41.3), None),
    ((15., -1.85, 0.), (120., -38.7), None)])
def test_outer_corner_poses_connect_to_the_road_network(city, start, goal, yaw):
    q = city.plan(Pose2D(*start), goal, yaw)
    assert q and _valid(city, q)
    assert math.dist((q[-1].x, q[-1].y), goal) < 1.e-6

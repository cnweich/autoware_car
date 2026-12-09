"""Pose-constrained paths use the car's forward axle and a swept rectangular body."""
import math
import numpy as np

from simple_nav_planner.algorithms import GridMap, Pose2D, detour_body_headings
from simple_nav_planner.kinematic_path import KinematicPlanner, dubins_connections, _sample


def test_all_analytic_connections_tangent_at_both_ends():
    rng = np.random.default_rng(41)
    for _ in range(30):
        start, goal = rng.uniform(-6., 6., (2, 3))
        for segments in dubins_connections(start, goal, 3.4):
            end = _sample(start, segments, .25)[-1]
            assert np.linalg.norm(end[:2] - goal[:2]) < 1.e-7
            assert abs(math.remainder(end[2] - goal[2], 2*math.pi)) < 1.e-7


def test_opposite_heading_at_same_position_needs_forward_travel_and_room():
    grid = GridMap(200, 200, .2, -20., -20., np.zeros(40000, dtype=np.int8))
    start = Pose2D(0., 0., 0.)
    planner = KinematicPlanner(grid, None, 2.46, 2.88, 1.21, 1.15, 3.4)
    path = planner.plan(start, (0., 0.), math.pi)
    assert math.hypot(path[-1].x, path[-1].y) < 1.e-6
    assert math.isclose(abs(path[-1].yaw), math.pi)
    assert sum(math.hypot(b.x-a.x, b.y-a.y) for a, b in zip(path, path[1:])) > math.pi*3.4
    assert not planner.plan(start, (19., 0.), 0.)  # Requested nose extends past map edge.


def test_local_detour_preserves_planned_goal_yaw_or_rejects_the_splice():
    original = [(0., 0.), (1., 0.), (2., 0.), (3., 0.)]
    detour = [(-1., .1), (0., 0.), (1., 0.), (2., 0.), (3., 0.)]
    assert detour_body_headings(detour, original, [0., 0., .1, .2], 0., 0.) is None
    detour[0] = (-1., 0.)
    assert detour_body_headings(detour, original, [0., 0., .1, .2], 0., 1.15)[-1] == .2


def test_forward_only_car_cannot_change_heading_in_a_single_narrow_dead_end():
    cells = np.zeros((100, 100), dtype=np.int8)
    grid = GridMap(100, 100, .2, -10., -10., cells.ravel())
    road = np.zeros_like(cells, dtype=bool)
    road[40:60, 8:92] = True
    p = KinematicPlanner(grid, road, 2.46, 2.88, 1.21, 1.15, 3.4)
    assert not p.plan(Pose2D(0., 0., 0.), (0., 0.), math.pi)


def test_logged_city_goals_from_a_street_and_a_junction():
    from pathlib import Path
    import cv2
    import yaml
    from simple_nav_planner.road_network import RoadNetwork

    package = Path(__file__).resolve().parents[1]
    sim = package.parent / "m10p_gazebo_sim"
    meta = yaml.safe_load((package / "maps/m10p_city_full.yaml").read_text())
    gray = cv2.imread(str(package / "maps" / meta["image"]), cv2.IMREAD_GRAYSCALE)[::-1]
    occupied = 1. - gray / 255.
    cells = np.where(occupied > meta["occupied_thresh"], 100,
                     np.where(occupied < meta["free_thresh"], 0, -1))
    grid = GridMap(gray.shape[1], gray.shape[0], meta["resolution"], *meta["origin"][:2], cells.ravel())
    roads = RoadNetwork.from_sdf(str(sim / "worlds/m10p_nav_city.world")).raw_mask(grid)
    geometry = yaml.safe_load((sim / "models/m10p_porsche_907_lh/navigation_geometry.yaml").read_text())
    config = yaml.safe_load((package / "config/simple_nav.yaml").read_text())
    front, rear, side = (geometry[key] + config["road_edge_margin"]
                         for key in ("vehicle_front_extent", "vehicle_rear_extent", "vehicle_half_width"))
    offset = geometry["rear_axle_offset"]
    radius = max(config["path_min_turn_radius"], geometry["wheelbase"] / math.tan(config["max_steer"]))
    planner = KinematicPlanner(grid, roads, front, rear, side, offset, radius)
    for start, goal, max_length in [
        (Pose2D(-7.88, 42.57, -3.), (45.714, 20.355, 1.547), 150.),
        (Pose2D(42.29, .29, 0.), (25.642, 44.698, math.pi), 80.),
    ]:
        path = planner.plan(start, goal[:2], goal[2])
        assert path and math.dist((path[-1].x, path[-1].y), goal[:2]) < 1.e-6
        assert abs(math.remainder(path[-1].yaw - goal[2], 2*math.pi)) < 1.e-6
        axle = np.array([(p.x - offset * math.cos(p.yaw), p.y - offset * math.sin(p.yaw), p.yaw)
                         for p in path])
        chords = np.linalg.norm(np.diff(axle[:, :2], axis=0), axis=1)
        assert chords.sum() < max_length
        assert np.all(2*np.abs(np.sin(np.diff(axle[:, 2])/2)) <= chords/radius + 1.e-7)
        assert planner._swept_gap(axle) > 0.

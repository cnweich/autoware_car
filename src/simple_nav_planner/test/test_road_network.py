from simple_nav_planner.algorithms import AStarPlanner, GridMap
from simple_nav_planner.road_network import RoadNetwork, RoadSegment


def test_sdf_parser_uses_actual_widths_and_excludes_non_vehicle_path(tmp_path):
    world = tmp_path / "roads.world"
    world.write_text("""<sdf version='1.6'><world name='default'>
      <road name='road_vertical'><width>7.4</width>
        <point>0 -10 0</point><point>0 10 0</point></road>
      <road name='road_horizontal'><width>8.4</width>
        <point>0 0 0</point><point>10 0 0</point></road>
      <road name='sandy_path'><width>17.9</width>
        <point>-10 0 0</point><point>-5 0 0</point></road>
    </world></sdf>""", encoding="utf-8")
    network = RoadNetwork.from_sdf(str(world), "road_")
    assert [segment.width for segment in network.segments] == [7.4, 8.4]
    assert all(segment.name != "sandy_path" for segment in network.segments)


def test_union_is_eroded_after_roads_are_joined_at_intersection():
    network = RoadNetwork([
        RoadSegment("road_v", (0.0, -5.0), (0.0, 5.0), 4.0),
        RoadSegment("road_h", (2.0, 0.0), (6.0, 0.0), 4.0),
    ])
    grid = GridMap(140, 120, 0.1, -6.0, -6.0, [0] * (140 * 120))
    mask = network.center_mask(grid, 0.9)
    constrained = GridMap(
        grid.width, grid.height, grid.resolution, grid.origin_x, grid.origin_y,
        grid.data, drivable_data=mask.reshape(-1),
    )
    path = AStarPlanner(robot_radius=0.0).plan(constrained, (5.0, 0.0), (0.0, 4.0))
    assert path
    assert all(constrained.road_drivable(constrained.world_to_cell(point)) for point in path)


def test_rectangular_vehicle_and_margin_fit_real_road_width():
    network = RoadNetwork([RoadSegment("road", (-10.0, 0.0), (10.0, 0.0), 7.4)])
    assert network.vehicle_pose_is_drivable(0.0, 0.0, 0.0, 4.5, 1.8, 0.3)
    assert not network.vehicle_pose_is_drivable(0.0, 3.0, 0.0, 4.5, 1.8, 0.3)


def test_junctions_include_a_shoulder_t_and_ignore_parallel_or_distant_roads():
    roads = RoadNetwork([
        RoadSegment("vertical", (0., -10.), (0., 10.), 7.4),
        RoadSegment("shoulder", (3.7, 2.), (10., 2.), 8.4),
        RoadSegment("parallel", (25., -10.), (25., 10.), 7.4),
        RoadSegment("separate", (7., -20.), (16., -20.), 7.4),
    ])
    assert list(roads.junctions()) == [(0., 2.)]


def test_turn_clearance_uses_swept_body_without_closing_the_straight_street():
    import math
    import numpy as np
    from simple_nav_planner.algorithms import Pose2D
    from simple_nav_planner.kinematic_path import KinematicPlanner

    network = RoadNetwork([RoadSegment("east", (-14., 0.), (14., 0.), 8.4),
                           RoadSegment("north", (0., -14.), (0., 14.), 7.4)])
    cells = np.zeros((280, 280), dtype=np.int8)
    grid = GridMap(280, 280, .1, -14., -14., cells.ravel())
    ox, oy = grid.world_to_cell((-1., 1.))
    cells[oy, ox] = 100
    raw = network.raw_mask(grid)
    planner = KinematicPlanner(grid, raw, 2.46, 2.88, 1.21, 1.15, 3.4)
    for start, goal in [(Pose2D(-10., 0., 0.), (0., 10., math.pi/2)),
                        (Pose2D(-10., -2., 0.), (10., -2., 0.))]:
        path = planner.plan(start, goal[:2], goal[2])
        assert len(path) > 2
        assert math.dist((path[-1].x, path[-1].y), goal[:2]) < 1.e-6
        assert math.isclose(path[-1].yaw, goal[2], abs_tol=1.e-6)
        rear = np.array([[p.x - 1.15*math.cos(p.yaw), p.y - 1.15*math.sin(p.yaw), p.yaw]
                         for p in path])
        chord = np.linalg.norm(np.diff(rear[:, :2], axis=0), axis=1)
        turn = np.diff(rear[:, 2])
        assert np.all(2*np.abs(np.sin(turn/2)) <= chord/3.4 + 1.e-7)
        assert planner._swept_gap(rear) > 0.

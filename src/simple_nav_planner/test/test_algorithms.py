import math

from simple_nav_planner.algorithms import (
    AStarPlanner,
    GridMap,
    Pose2D,
    RouteProgress,
    arrival_speed_limit,
    curvature_limited_path,
    curvature_speed_limit,
    scan_to_points,
    transform_points_2d,
)


def test_astar_routes_through_gap():
    width = height = 20
    data = [0] * (width * height)
    for y in range(height):
        if y != 10:
            data[y * width + 9] = 100
    grid = GridMap(width, height, 1.0, 0.0, 0.0, data)
    path = AStarPlanner(robot_radius=0.0).plan(grid, (2.5, 2.5), (17.5, 17.5))
    assert path
    assert any(abs(x - 9.5) < 1.0 and abs(y - 10.5) < 1.0 for x, y in path)
    assert path[0] == (2.5, 2.5)
    assert path[-1] == (17.5, 17.5)


def test_road_plan_can_depart_forward_towards_either_perimeter():
    size = 55
    roads = [x in (10, 40) or y in (7, 27, 47)
             for y in range(size) for x in range(size)]
    data = [0] * (size * size)
    grid = GridMap(size, size, 1.0, 0.0, 0.0, data, drivable_data=roads)
    planner = AStarPlanner(robot_radius=0.0)
    pose = Pose2D(10.5, 27.5, 0.0)

    for y in (7.5, 47.5):
        goal = (39.5, y)
        start = (pose.x, pose.y)
        shortest = planner.plan(grid, start, goal)
        assert shortest[1][0] == pose.x
        path = planner.plan_from_pose(grid, pose, goal, minimum_turn_radius=4.0)
        assert path[0] == start and path[-1] == goal
        assert path[1][0] > pose.x and path[1][1] == pose.y

    # With the forward branch obstructed, retain the existing traversable route.
    data[27 * size + 13] = 100
    goal = (39.5, 47.5)
    assert planner.plan_from_pose(grid, pose, goal, 4.0) == planner.plan(grid, start, goal)


def test_astar_reports_unreachable_goal():
    width = height = 12
    data = [0] * (width * height)
    for y in range(height):
        data[y * width + 6] = 100
    grid = GridMap(width, height, 1.0, 0.0, 0.0, data)
    assert AStarPlanner(robot_radius=0.0).plan(grid, (2.5, 5.5), (9.5, 5.5)) == []


def test_inflation_preserves_discrete_radius_and_unknown_cells():
    width, height = 8, 7
    data = [0] * (width * height)
    data[3 * width + 4] = 100
    data[0] = -1
    planner = AStarPlanner(robot_radius=0.8)
    for allow_unknown in (True, False):
        grid = GridMap(width, height, 0.5, 0.0, 0.0, data, allow_unknown=allow_unknown)
        obstacles = [(4, 3)] if allow_unknown else [(4, 3), (0, 0)]
        expected = {
            (x, y) for y in range(height) for x in range(width)
            if any((x - ox) ** 2 + (y - oy) ** 2 <= 4 for ox, oy in obstacles)
        }
        assert planner._inflated_obstacles(grid) == expected

    packed = GridMap(3, 1, 0.5, 0.0, 0.0, bytes([0, 100, 0]))
    assert AStarPlanner(0.0)._inflated_obstacles(packed) == {(1, 0)}


def test_arrival_speed_limit_slows_and_stops_at_goal():
    assert arrival_speed_limit(8.0, 0.5, 2.0) == 2.0
    assert 0.0 < arrival_speed_limit(1.0, 0.5, 2.0) < 0.6
    assert arrival_speed_limit(0.5, 0.5, 2.0) == 0.0


def test_scan_conversion_ignores_invalid_ranges():
    points = scan_to_points(
        [math.inf, 1.0, math.nan, 3.0], -0.5, 0.5, 0.1, 2.0
    )
    assert len(points) == 1
    assert points[0] == (1.0, 0.0)


def test_scan_points_are_transformed_into_base_frame():
    points = transform_points_2d([(1.0, 0.0)], 2.3, 0.5, math.pi / 2.0)
    assert math.isclose(points[0][0], 2.3, abs_tol=1.0e-9)
    assert math.isclose(points[0][1], 1.5, abs_tol=1.0e-9)


def test_curvature_limited_path_replaces_right_angle_with_radius():
    path = curvature_limited_path(
        [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)],
        minimum_radius=2.0,
        resolution=0.2,
    )
    assert path[0] == (0.0, 0.0)
    assert path[-1] == (5.0, 5.0)
    assert any(
        math.isclose(x, 3.0, abs_tol=1.0e-6)
        and math.isclose(y, 0.0, abs_tol=1.0e-6)
        for x, y in path
    )
    assert any(
        math.isclose(x, 5.0, abs_tol=1.0e-6)
        and math.isclose(y, 2.0, abs_tol=1.0e-6)
        for x, y in path
    )
    assert (5.0, 0.0) not in path


def test_curvature_limited_path_rejects_corner_if_body_would_leave_road():
    path = curvature_limited_path(
        [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)],
        minimum_radius=2.0,
        pose_is_drivable=lambda x, y, yaw: y <= 0.1,
    )
    assert path == []


def test_curvature_speed_limit_slows_before_corner():
    path = curvature_limited_path(
        [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)], 2.0, 0.2
    )
    assert curvature_speed_limit(
        Pose2D(0.0, 0.0, 0.0), path, 2.0, 0.8, 8.0, 0.1
    ) == 0.8
    assert curvature_speed_limit(
        Pose2D(0.0, 0.0, 0.0), [(0.0, 0.0), (10.0, 0.0)],
        2.0, 0.8, 8.0, 0.1
    ) == 2.0


def test_corner_speed_stays_low_until_the_vehicle_aligns_with_the_exit():
    for direction in (-1.0, 1.0):
        path = [(0.0, 0.0), (5.0, 0.0), (5.0, direction * 3.0),
                (5.0, direction * 8.0)]
        heading = direction * math.pi / 2.0
        for yaw, expected in ((heading * 0.65, 0.8), (heading, 5.0)):
            pose = Pose2D(5.0, direction * 3.0, yaw)
            assert curvature_speed_limit(
                pose, path, 5.0, 0.8, 8.0, 0.1, wheelbase=2.86
            ) == expected


def test_astar_prefers_clearance_but_can_use_a_narrow_passage():
    size = 21
    data = [0] * (size * size)
    start, goal = (2.5, 10.5), (18.5, 10.5)
    data[8 * size + 10] = 100
    grid = GridMap(size, size, 1.0, 0.0, 0.0, data)
    planner = AStarPlanner(robot_radius=1.0, preferred_radius=3.0)
    assert AStarPlanner(1.0).plan(grid, start, goal) == [start, goal]
    assert max(y for x, y in planner.plan(grid, start, goal)) > 10.5

    for y in range(size):
        data[y * size + 10] = 0 if 9 <= y <= 11 else 100
    assert planner.plan(grid, start, goal) == [start, goal]


def test_road_clearance_prefers_room_to_turn_and_keeps_narrow_routes():
    size = 15
    road = [True] * (size * size)
    preferred = [True] * (size * size)
    for y in range(6, 9):
        preferred[y * size + 7] = False
    start, goal = (2.5, 7.5), (12.5, 7.5)
    planner = AStarPlanner(0.0)
    grid = GridMap(size, size, 1.0, 0.0, 0.0, [0] * (size * size),
                   drivable_data=road, preferred_drivable_data=preferred)
    assert len(planner.plan(grid, start, goal)) > 2
    # A goal outside the preferred strip needs an entry near the goal only.
    preferred[grid.index(grid.world_to_cell(goal))] = False
    local_approach = AStarPlanner(0.0, road_transition_distance=2.0)
    path = local_approach.plan(grid, start, goal)
    assert len(path) > 2 and path[-1] == goal
    assert not preferred[grid.index(grid.world_to_cell(goal))]
    preferred[grid.index(grid.world_to_cell(goal))] = True
    for y in range(size):
        preferred[y * size + 7] = False
    assert planner.plan(grid, start, goal) == [start, goal]


def test_pruning_starts_a_lane_change_in_the_clear_gap():
    width, height = 80, 23
    data = [0] * (width * height)
    for x in range(12, 18):
        for y in range(12, 16):
            data[y * width + x] = 100
    for x in range(48, 54):
        for y in range(5, 10):
            data[y * width + x] = 100
    grid = GridMap(width, height, 1.0, 0.0, 0.0, data)
    planner = AStarPlanner(robot_radius=3.0)
    cells = [(x, 8) for x in range(2, 43)] + [
        (43, 9), (44, 10), (45, 11), (46, 12), (47, 13)
    ] + [(x, 13) for x in range(48, 75)]
    blocked = planner._inflated_obstacles(grid)
    path = planner._line_of_sight_prune(cells, blocked, grid)
    assert all(planner._line_clear(a, b, blocked, grid) for a, b in zip(path, path[1:]))
    a, b = next((a, b) for a, b in zip(path, path[1:]) if a[0] <= 34 < b[0])
    assert a[1] + (b[1] - a[1]) * (34 - a[0]) / (b[0] - a[0]) > 9


def test_line_clear_checks_touched_cells_in_both_directions():
    grid = GridMap(6, 5, 1.0, 0.0, 0.0, [0] * 30)
    planner = AStarPlanner(0.0)
    for start, end, blocked in (
        ((1, 1), (3, 2), (2, 1)),  # A line passing through two middle cells.
        ((1, 1), (2, 2), (1, 2)),  # A diagonal touching an occupied corner.
    ):
        assert planner._line_clear(start, end, set(), grid)
        assert not planner._line_clear(start, end, {blocked}, grid)
        assert not planner._line_clear(end, start, {blocked}, grid)


def test_pruning_uses_the_gap_between_opposite_obstacles():
    grid = GridMap(32, 16, 1.0, 0.0, 0.0, [0] * (32 * 16))
    blocked = {(x, y) for x in range(4, 9) for y in range(6, 16)}
    blocked.update((x, y) for x in range(21, 26) for y in range(9))
    late_turn = [(1, 5), (16, 5), (20, 9), (28, 9)]

    planner = AStarPlanner(0.0)
    route = planner._line_of_sight_prune(late_turn, blocked, grid)
    assert route[0] == late_turn[0] and route[-1] == late_turn[-1]
    assert all(planner._line_clear(a, b, blocked, grid) for a, b in zip(route, route[1:]))
    a, b = next((a, b) for a, b in zip(route, route[1:]) if a[0] <= 15 < b[0])
    y_midway = a[1] + (b[1] - a[1]) * (15 - a[0]) / (b[0] - a[0])
    assert y_midway >= 6.5


def test_narrow_street_reversal_goes_around_the_block():
    # Parallel narrow streets connected at both ends, with the goal behind the car.
    size = 100
    roads = [12 <= x <= 19 or 71 <= x <= 78 or 9 <= y <= 16 or 80 <= y <= 87
             for y in range(size) for x in range(size)]
    grid = GridMap(size, size, .5, 0., 0., [0] * size**2, drivable_data=roads)
    start = Pose2D(7.25, 17.25, -math.pi / 2)
    goal = (7.75, 33.25)
    path = AStarPlanner().plan_from_pose(grid, start, goal, 3.8)
    assert path[-1] == goal
    assert min(p[1] for p in path) < 9
    assert max(p[0] for p in path) > 34


def test_short_curb_approach_checks_swept_body_and_goal_disk():
    from simple_nav_planner.algorithms import short_goal_approach
    import numpy as np

    width, height = 150, 150
    data = np.zeros((height, width), dtype=np.int8)
    grid = GridMap(width, height, .1, -52., -37., data.ravel())
    columns = grid.origin_x + (np.arange(width) + .5) * grid.resolution
    mask = np.tile(abs(columns + 45.) < 3.7, (height, 1))
    pose, goal = Pose2D(-45.75, -27.94, -1.69), Pose2D(-46.957, -31.495, -1.518)
    def plan():
        return short_goal_approach(grid, mask, pose, goal, .30, 3.8, 2.569, 2.649, 1.306, .25)
    path = plan()
    assert path[0] == (pose.x, pose.y)
    assert math.hypot(path[-1][0] - goal.x, path[-1][1] - goal.y) < .30
    for a, b in zip(path, path[1:]):
        heading = math.atan2(b[1] - a[1], b[0] - a[0])
        outer_left = a[0] + min(2.569*math.cos(heading), -2.649*math.cos(heading)) - 1.306*abs(math.sin(heading))
        assert outer_left > -48.7
    # An obstacle in the swept interior must also reject the curve.
    data[grid.world_to_cell((0, -30.))[1], :] = 100
    assert not plan()


def test_continuous_bend_limit_depends_on_radius_and_braking_distance():

    def limit(path, x, y):
        route = RouteProgress(path)
        route.update(x, y)
        return curvature_speed_limit(
            Pose2D(x, y, 0), path, 5.0, 4.3, 8.0, 0.1,
            design_radius=3.8, braking_accel=1.0, route=route,
        )

    for direction in (-1, 1):
        arc = curvature_limited_path([(0., 0.), (15., 0.), (15., direction * 15.)], 3.8, .1)
        approach = limit(arc, 9.5, 0.)
        entry = limit(arc, 11.3, 0.)
        assert 4.3 < approach < 5.0
        assert 4.28 < entry < 4.33
        assert limit(arc, 2., 0.) == 5.0
        wide = curvature_limited_path([(0., 0.), (20., 0.), (20., direction * 20.)], 8., .1)
        assert limit(wide, 12.2, 0.) == 5.0


def test_adjacent_bends_use_the_remaining_length_of_the_shared_segment():
    raw = [(-45.2, .3), (-20.95, -.55), (-20.15, -.45), (-15.65, 1.15), (-15., 25.)]
    rounded = curvature_limited_path(raw, 3.8, .25)
    assert raw[-2] not in rounded
    assert max(RouteProgress(rounded).curvatures) < 1.01 / 3.8

def test_short_curb_approach_keeps_the_actual_ackermann_body_on_the_road():
    import numpy as np
    from simple_nav_planner.algorithms import bicycle_body_headings, short_goal_approach

    grid = GridMap(150, 150, .1, -52., -37., np.zeros(150 * 150, dtype=np.int8))
    x = grid.origin_x + (np.arange(grid.width) + .5) * grid.resolution
    road = np.tile(abs(x + 45.) < 3.7, (grid.height, 1))
    pose, goal = Pose2D(-45.736, -27.994, -1.655), Pose2D(-46.957, -31.495, -1.518)
    path = short_goal_approach(grid, road, pose, goal, .30, 3.8, 2.569, 2.649, 1.306, .25,
                               rear_axle_offset=1.45)
    assert path and math.dist(path[-1], (goal.x, goal.y)) < .30
    yaw = bicycle_body_headings(path, pose.yaw, 1.45)
    for longitudinal in (-2.649, 2.569):
        for lateral in (-1.306, 1.306):
            corners = np.asarray(path)[:, 0] + longitudinal * np.cos(yaw) - lateral * np.sin(yaw)
            assert np.all(abs(corners + 45.) < 3.7)

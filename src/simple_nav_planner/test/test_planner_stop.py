"""Regression checks for goal completion and stop command publishing."""

import math
import time

import numpy as np
from types import SimpleNamespace

from simple_nav_planner.algorithms import Pose2D, RouteProgress
from simple_nav_planner.planner_node import SimpleNavPlanner


class PlannerHarness:
    def __init__(self):
        self.pose = Pose2D(0.0, 0.0, 0.0)
        self.goal = (0.3, 0.0)
        self.path = [(0.0, 0.0), (0.3, 0.0)]
        self.goal_tolerance = 0.5
        self.scan_ready = False
        self.stop_count = 0
        self._stop_hold_until = 0.0
        self._closest_goal_distance = float("inf")
        self._progress_reference = 0.0
        self._route_progress = RouteProgress(self.path)
        self._plan_pending = False
        self._slow_parking_entry = False
        self._goal_yaw = None
        self.goal_yaw_tolerance = math.radians(5)
        self._path_headings = [0., 0.]
        self.forward_speed = 0.
        self.grid = None
        self.road_constraints_enabled = True
        self._last_progress_time = time.monotonic()
        self.goal_pass_distance = 1.5
        self.goal_progress_timeout = 12.0
        self.messages = []
        self.rda_reset_count = 0
        self.rda = SimpleNamespace(
            reset=lambda: setattr(
                self, "rda_reset_count", self.rda_reset_count + 1
            )
        )

    def _publish_stop(self):
        self.stop_count += 1

    def _publish_path(self):
        self.published = list(self.path)

    def get_logger(self):
        return self

    def info(self, message):
        self.messages.append(message)

    def warning(self, message):
        self.messages.append(message)

    def _finish_goal(self, status, reached=True):
        SimpleNavPlanner._finish_goal(self, status, reached)


def test_goal_reached_stops_even_when_scan_is_missing():
    planner = PlannerHarness()
    SimpleNavPlanner._control(planner)
    assert planner.stop_count == 1
    assert planner.goal is None
    assert planner.path == []
    assert planner.messages == ["goal reached"]
    assert planner._stop_hold_until > time.monotonic()
    assert planner.rda_reset_count == 1


def test_goal_completion_repeats_stop_briefly_then_releases_teleop():
    planner = PlannerHarness()
    planner.goal = None
    planner._stop_hold_until = time.monotonic() + 1.0
    SimpleNavPlanner._control(planner)
    SimpleNavPlanner._control(planner)
    assert planner.stop_count == 2
    planner._stop_hold_until = time.monotonic() - 1.0
    SimpleNavPlanner._control(planner)
    assert planner.stop_count == 2


def test_goal_passage_aborts_and_stops_instead_of_orbiting():
    planner = PlannerHarness()
    planner.pose = Pose2D(-0.8, 0.0, 0.0)
    planner._closest_goal_distance = 0.6
    SimpleNavPlanner._control(planner)
    assert planner.goal is None
    assert planner.stop_count == 1
    assert "goal passed" in planner.messages[0]


def test_stalled_goal_aborts_and_stops():
    planner = PlannerHarness()
    planner.pose = Pose2D(-4.7, 0.0, 0.0)
    planner.path = [(-4.7, 0.0), planner.goal]
    planner._route_progress = RouteProgress(planner.path)
    planner._last_progress_time = time.monotonic() - 13.0
    SimpleNavPlanner._control(planner)
    assert planner.goal is None
    assert planner.stop_count == 1
    assert "no goal progress" in planner.messages[0]


def test_map_updates_do_not_replan_while_vehicle_is_moving():
    planner = PlannerHarness()
    planner.grid = object()
    planner.planned = 0
    planner._plan = lambda: setattr(planner, "planned", planner.planned + 1)
    point = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    orientation = SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
    message = SimpleNamespace(
        info=SimpleNamespace(
            width=1, height=1, resolution=1.0,
            origin=SimpleNamespace(position=point, orientation=orientation),
        ),
        data=[0],
    )
    SimpleNavPlanner._on_map(planner, message)
    assert planner.planned == 0
    planner.grid = None
    SimpleNavPlanner._on_map(planner, message)
    assert planner.planned == 0
    assert planner._plan_pending


def test_startup_zero_sized_map_is_ignored():
    planner = PlannerHarness()
    planner.grid = None
    planner.planned = 0
    planner._invalid_map_warning_reported = False
    planner._plan = lambda: setattr(planner, "planned", planner.planned + 1)
    point = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    orientation = SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
    message = SimpleNamespace(
        info=SimpleNamespace(
            width=0, height=0, resolution=0.05,
            origin=SimpleNamespace(position=point, orientation=orientation),
        ),
        data=[],
    )
    SimpleNavPlanner._on_map(planner, message)
    assert planner.grid is None
    assert planner.planned == 0
    assert "ignoring startup OccupancyGrid placeholder" in planner.messages[0]


def test_road_footprint_uses_asymmetric_mesh_extents():
    planner = SimpleNamespace(
        vehicle_front_extent=2.269120,
        vehicle_rear_extent=2.349169,
        vehicle_half_width=1.006171,
        road_edge_margin=0.3,
    )
    offsets = SimpleNavPlanner._make_road_footprint_offsets(planner)
    assert abs(max(x for x, _ in offsets) - 2.569120) < 1.0e-9
    assert abs(min(x for x, _ in offsets) + 2.649169) < 1.0e-9
    assert abs(max(y for _, y in offsets) - 1.306171) < 1.0e-9


def test_stopped_replan_uses_fresh_road_grid():
    planner = PlannerHarness()
    planner.road_constraints_enabled = True
    planner.constrained_grid = object()
    fresh = object()
    planner._prepare_road_grid = lambda: fresh
    used = []
    planner._search_path = lambda grid, start: used.append(grid) or []
    requested = planner.goal
    accepted = object()
    SimpleNavPlanner._plan(planner, accepted)
    planner.goal = requested
    SimpleNavPlanner._plan(planner)
    assert used == [accepted, fresh]


def test_delayed_timer_starts_the_stall_clock_after_planning(monkeypatch):
    from threading import RLock
    from simple_nav_planner.planner_node import rospy

    p = PlannerHarness()
    p.goal = (10., 0.)
    p._navigation_lock = RLock()
    p._control = lambda tick: SimpleNavPlanner._control(p, tick)
    p._last_progress_time = None
    p.scan_ready = False
    times = iter([45., 45.05])
    monkeypatch.setattr(rospy.Time, "now", lambda: rospy.Time.from_sec(next(times)))
    event = SimpleNamespace(current_real=rospy.Time.from_sec(2.))
    SimpleNavPlanner._on_control_timer(p, event)
    SimpleNavPlanner._on_control_timer(p, event)
    assert p._last_progress_time == 45.
    assert p.goal == (10., 0.)


def test_detour_makes_progress_while_goal_distance_increases():
    p = PlannerHarness()
    p.goal = (-3.0, 0.0)
    p.path = [(0.0, 0.0), (9.0, 0.0), (9.0, 5.0), (-3.0, 5.0), p.goal]
    p._route_progress = RouteProgress(p.path)
    p._last_progress_time = 0.0
    p.scan_ready = False
    for tick in range(1, 22):
        p.pose = Pose2D(tick * 0.35, 0.0, 0.0)
        SimpleNavPlanner._control(p, tick)
    assert p.goal is not None
    assert p._progress_reference > 7.0


def test_resetting_the_route_at_a_standstill_does_not_buy_more_time():
    p = PlannerHarness()
    p.goal = (10.0, 0.0)
    p._last_progress_time = 1.0
    p.scan_ready = False
    for tick in (3.0, 6.0, 9.0, 14.0):
        p.path = [(0.0, 0.0), (tick * 0.1, 0.0), p.goal]
        p._route_progress = RouteProgress(p.path)
        p._progress_reference = 0.0
        SimpleNavPlanner._control(p, tick)
    assert p.goal is None
    assert "no goal progress" in p.messages[-1]


def test_progress_stays_on_the_current_leg_at_a_self_crossing():
    route = RouteProgress([(-2, 0), (2, 0), (2, 2), (0, 2), (0, -2)])
    for x in (-1.5, -1.0, -0.5, 0.0, 0.05):
        route.update(x, 0)
    assert 2.0 < route.station < 2.1
    assert route.update(0.05, 0) == route.station


def test_finishing_the_reference_index_outside_tolerance_does_not_claim_arrival():
    p = PlannerHarness()
    p.goal = (2.0, 0.0)
    p.path = [(0.0, 0.0), p.goal]
    p._route_progress = RouteProgress(p.path)
    p.goal_slowdown_distance, p.goal_min_speed = 3.0, .15
    p.corner_speed, p.corner_lookahead_distance = .8, 8.
    p.corner_curvature_threshold, p.wheelbase = .1, 2.86
    p.path_min_turn_radius, p.max_linear_accel = 3.8, 1.0
    p.scan_ready, p.scan_points, p.forward_speed = True, [], 0.
    p.road_constraints_enabled = False
    p._road_blocked_cycles, p.road_blocked_replan_cycles = 0, 3
    p._publish_rda_diagnostics = lambda cmd: None
    p.rda.max_speed = 5.
    p.rda.command = lambda *args, **kwargs: SimpleNamespace(arrived=True, road_blocked=False)
    SimpleNavPlanner._control(p)
    assert p.goal == (2., 0.)
    assert p.stop_count == 1
    assert "goal reached" not in p.messages


def test_new_goal_at_current_pose_finishes_before_requesting_a_one_point_path():
    p = PlannerHarness()
    p.global_frame = "map"
    p._prepare_road_grid = lambda: SimpleNamespace(
        world_to_cell=lambda point: (0, 0), in_bounds=lambda cell: True,
        road_drivable=lambda cell: True,
    )
    pose = SimpleNamespace(position=SimpleNamespace(x=0., y=0.),
                           orientation=SimpleNamespace(x=0., y=0., z=0., w=1.))
    SimpleNavPlanner._accept_goal(p, SimpleNamespace(header=SimpleNamespace(frame_id="map"), pose=pose))
    assert p.goal is None and p.messages == ["goal reached"]

def test_wrong_heading_at_same_xy_requests_a_drivable_manoeuvre():
    p = PlannerHarness()
    p.global_frame = "map"
    p.road_constraints_enabled = False
    p._plan = lambda grid: setattr(p, "requested_yaw", p._goal_yaw)
    goal = SimpleNamespace(position=SimpleNamespace(x=0., y=0.),
                           orientation=SimpleNamespace(x=0., y=0., z=1., w=0.))
    SimpleNavPlanner._accept_goal(p, SimpleNamespace(header=SimpleNamespace(frame_id="map"), pose=goal))
    assert p.goal == (0., 0.) and p.requested_yaw == math.pi
    assert "goal reached" not in p.messages


def test_same_xy_with_remaining_turn_does_not_stop_for_distance():
    p = PlannerHarness()
    p.goal, p._goal_yaw = (0., 0.), math.pi
    p.path = [(0., 0.), (10., 0.), (10., 5.), (0., 0.)]
    p._route_progress = RouteProgress(p.path)
    p.road_constraints_enabled = False
    p.corner_speed, p.corner_lookahead_distance = 4.3, 8.
    p.corner_curvature_threshold, p.wheelbase = .1, 2.3
    p.path_min_turn_radius, p.max_linear_accel = 3.4, 1.
    p.goal_min_speed, p.goal_slowdown_distance = .15, 3.
    p.scan_ready, p.scan_points = True, []
    p.rda.max_speed = 5.
    p._road_blocked_cycles, p.road_blocked_replan_cycles = 0, 3
    p._publish_rda_diagnostics = lambda cmd: None
    limits = []
    def command(*args, **kwargs):
        limits.append(kwargs["speed_limit"])
        return SimpleNamespace(arrived=False, road_blocked=True)
    p.rda.command = command
    SimpleNavPlanner._control(p)
    assert p.goal == (0., 0.) and limits[0] > 1.


def test_completion_uses_shortest_wrapped_heading_difference():
    p = PlannerHarness()
    p._goal_yaw = math.radians(179)
    p.pose = Pose2D(.3, 0., math.radians(-179))
    SimpleNavPlanner._control(p)
    assert p.messages == ["goal reached"]


def test_rviz_plan_publishes_body_heading_at_each_sample(monkeypatch):
    import rospy
    monkeypatch.setattr(rospy.Time, "now", staticmethod(lambda: rospy.Time(1)))
    p = PlannerHarness()
    p.global_frame = "map"
    p._states_to_path = lambda states: SimpleNavPlanner._states_to_path(p, states)
    published = []
    p.path_pub = SimpleNamespace(publish=published.append)
    p._path_headings = [.2, -2.4]
    SimpleNavPlanner._publish_path(p)
    poses = published[0].poses
    assert published[0].header.frame_id == "map" and len(poses) == 2
    for pose, yaw in zip(poses, p._path_headings):
        q = pose.pose.orientation
        assert math.isclose(2 * math.atan2(q.z, q.w), yaw)


def test_replacement_goal_brakes_before_planning_and_discards_old_path():
    p = PlannerHarness()
    p.global_frame = "map"
    p.road_constraints_enabled = False
    p.forward_speed = 4.8
    planned = []
    p._plan = lambda *args: planned.append(p.pose)
    msg = SimpleNamespace(header=SimpleNamespace(frame_id="map"),
                          pose=SimpleNamespace(position=SimpleNamespace(x=2., y=2.),
                                               orientation=SimpleNamespace(x=0., y=0., z=2., w=2.)))
    SimpleNavPlanner._accept_goal(p, msg)
    assert p.path == [] and p.published == [] and p._plan_pending
    assert math.isclose(p._goal_yaw, math.pi/2)
    SimpleNavPlanner._control(p)
    assert not planned
    p.forward_speed = 0.
    p.pose = Pose2D(.3, 0., .02)
    SimpleNavPlanner._control(p)
    assert planned == [p.pose]


# ---- smooth speed regression tests ----
def _smooth_planner(**kw):
    p = SimpleNamespace(max_linear_accel=1.0, forward_speed=4.0, _control_period=.05,
                        _last_cmd_linear=4.0, _last_cmd_tick=10.0, goal_min_speed=.15)
    p.__dict__.update(kw)
    return p


def test_published_speed_slews_instead_of_stepping():
    p = _smooth_planner()
    speeds = [4.0]
    for k in range(1, 40):
        speeds.append(SimpleNavPlanner._smooth_linear_command(p, .8, 10. + .05 * k))
    steps = np.diff(speeds) / .05
    assert steps.min() >= -1.5 - 1e-9 and speeds[-1] < 3.0
    up = [speeds[-1]]
    for k in range(40, 80):
        up.append(SimpleNavPlanner._smooth_linear_command(p, 4., 10. + .05 * k))
    assert np.diff(up).max() / .05 <= 1.0 + 1e-9


def test_emergency_stop_is_immediate():
    p = _smooth_planner()
    assert SimpleNavPlanner._smooth_linear_command(p, 3., 10.05, emergency=True) == 0.
    assert p._last_cmd_linear == 0.


def test_lane_speed_profile_has_no_surge_inside_a_bend_and_ends_at_goal_speed():
    ds = np.full(399, .1)
    steer = np.zeros(399)
    steer[100:300] = .32
    steer[95:100] = np.linspace(0, .32, 5)
    steer[300:305] = np.linspace(.32, 0, 5)
    limits = np.full(400, 5.)
    limits[96:104] = [.9, 1.5, 2., 2.2, 2.4, 2.6, 2.8, 3.]
    limits[296:304] = [3., 2.8, 2.5, 2.2, 1.8, 1.5, 1.2, 1.]
    limits[150:250] = 4.8   # raw surge in the middle of the bend
    p = _smooth_planner()
    out = SimpleNavPlanner._smooth_lane_speed_profile(p, limits, steer, ds)
    assert out[-1] <= .15 + 1e-9
    assert out[150:250].max() <= limits[96:104].min() + .4 + 1e-9
    assert np.all(out[1:]**2 - out[:-1]**2 <= 2 * .8 * 1. * .1 + 1e-9)
    assert np.all(out[:-1]**2 - out[1:]**2 <= 2 * 1. * .1 + 1e-9)


def test_waiting_for_obstacle_brakes_gradually_unless_too_close():
    def run(clearance, road_blocked=False, speed=3.5):
        p = PlannerHarness()
        p.global_frame = "map"
        p.pose, p.goal, p.path = Pose2D(0., 0., 0.), (20., 0.), [(0., 0.), (20., 0.)]
        p._route_progress = RouteProgress(p.path)
        p._path_headings = [0., 0.]
        p.goal_tolerance = .3
        p.road_constraints_enabled = False
        p.corner_speed, p.corner_lookahead_distance = 4.3, 8.
        p.corner_curvature_threshold, p.wheelbase = .1, 2.3
        p.path_min_turn_radius, p.max_linear_accel = 3.4, 1.
        p.goal_min_speed, p.goal_slowdown_distance = .15, 3.
        p.scan_ready, p.scan_points = True, []
        p.forward_speed = speed
        p.lane_reference = object()
        p._waiting_for_obstacle = False
        p._lane_speed_limits = np.full(2, 5.)
        p._control_period = .05
        p._last_cmd_linear, p._last_cmd_tick = speed, 9.95
        p._smooth_linear_command = lambda *a, **k: SimpleNavPlanner._smooth_linear_command(p, *a, **k)
        p._publish_rda_diagnostics = lambda cmd: None
        sent = []
        p.cmd_pub = SimpleNamespace(publish=sent.append)
        p.rda.max_speed = 5.
        p.rda.local_passage = SimpleNamespace(last_gap=clearance)
        p.rda.command = lambda *a, **k: SimpleNamespace(
            arrived=False, road_blocked=road_blocked, obstacle_blocked=True, steering=.1)
        SimpleNavPlanner._control(p, 10.)
        return sent[-1].linear.x
    gradual = run(2.0)
    assert 3.35 < gradual < 3.5
    assert run(.2) == 0.
    assert run(2.0, road_blocked=True) == 0.
    assert run(2.0, speed=.05) == 0.

import math

import numpy as np

from simple_nav_planner.algorithms import Pose2D
from simple_nav_planner.official_rda import OfficialRDAController, reference_path


class FakeMPC:
    def __init__(self, velocity, predicted, references, arrived=False):
        self.velocity = np.asarray(velocity, dtype=float).reshape((2, 1))
        self.predicted = predicted
        self.references = references
        self.arrived = arrived
        self.updated_path = None
        self.reset_count = 0

    def update_ref_path(self, path):
        self.updated_path = path

    def control(self, state, speed, obstacles):
        self.input_state = state
        self.reference_speed = speed
        return self.velocity, {
            "opt_state_list": self.predicted,
            "ref_traj_list": self.references,
            "arrive": self.arrived,
        }

    def reset(self):
        self.reset_count += 1


def state(x, y, yaw=0.0):
    return np.array([[x], [y], [yaw]], dtype=float)


def controller_without_dependencies(fake_mpc):
    controller = OfficialRDAController.__new__(OfficialRDAController)
    controller.max_speed = 2.0
    controller.max_steer = 0.65
    controller.max_obstacles = 0
    controller.scan_min_samples = 4
    controller.scan_max_range = 15.0
    controller.path_resolution = 0.25
    controller.rear_axle_offset = 0.0
    controller._path_signature = None
    controller._reference_path = []
    controller._mpc = fake_mpc
    return controller


def test_reference_path_is_dense_and_has_heading():
    path = reference_path([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)], 0.25)
    assert len(path) == 9
    assert math.isclose(path[0][2, 0], 0.0)
    assert math.isclose(path[-2][2, 0], math.pi / 2.0)


def test_official_command_uses_mpc_output_and_speed_bounds():
    predicted = [state(0.0, 0.0), state(0.2, 0.0)]
    fake = FakeMPC([3.5, 1.0], predicted, predicted)
    controller = controller_without_dependencies(fake)
    command = controller.command(
        Pose2D(0.0, 0.0, 0.0),
        [(0.0, 0.0), (2.0, 0.0)],
        [],
        speed_limit=1.4,
    )
    assert command.linear == 1.4
    assert command.steering == 0.65
    assert len(command.predicted_states) == 2
    assert fake.updated_path


def test_turn_exit_reference_respects_reachable_distance_with_immediate_slowdown():
    fake = FakeMPC([5.0, 0.0], [], [])
    controller = controller_without_dependencies(fake)
    controller.max_speed = 5.0
    controller._reference_speed_increment = 0.5  # 1 m/s² over a one-second horizon.
    pose = Pose2D(0.0, 0.0, 0.0)
    path = [(0.0, 0.0), (10.0, 0.0)]
    for measured, limit, expected in (
        (0.8, 5.0, 1.3), (4.8, 5.0, 5.0), (4.8, 0.8, 0.8), (0.0, 5.0, 0.5)
    ):
        command = controller.command(pose, path, [], speed_limit=limit, measured_speed=measured)
        assert math.isclose(fake.reference_speed, expected)
        assert math.isclose(command.linear, expected)


def test_official_command_stops_when_prediction_leaves_road():
    predicted = [state(0.0, 0.0), state(0.4, 1.2)]
    controller = controller_without_dependencies(
        FakeMPC([1.0, 0.1], predicted, predicted)
    )
    command = controller.command(
        Pose2D(0.0, 0.0, 0.0),
        [(0.0, 0.0), (2.0, 0.0)],
        [],
        pose_is_drivable=lambda x, y, yaw: abs(y) < 1.0,
    )
    assert command.road_blocked
    assert command.linear == 0.0
    assert command.steering == 0.0


def test_obstacle_boxes_are_temporally_smoothed_in_global_frame():
    controller = OfficialRDAController.__new__(OfficialRDAController)
    controller.obstacle_smoothing = 0.25
    controller._tracked_obstacle_boxes = []
    first = np.array([
        [0.0, 2.0, 2.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
    ])
    second = first + np.array([[1.0], [0.0]])
    initial = controller._stabilize_obstacle_boxes([first])
    filtered = controller._stabilize_obstacle_boxes([second])
    assert np.allclose(initial[0], first)
    assert math.isclose(float(np.mean(filtered[0][0, :])), 1.25)


def test_obstacle_filter_can_reject_off_road_cluster():
    predicted = [state(0.0, 0.0), state(0.2, 0.0)]
    controller = controller_without_dependencies(
        FakeMPC([1.0, 0.0], predicted, predicted)
    )
    # max_obstacles=0 takes the safe empty-obstacle path without dependencies.
    command = controller.command(
        Pose2D(0.0, 0.0, 0.0), [(0.0, 0.0), (2.0, 0.0)], [],
        obstacle_is_relevant=lambda box: False,
    )
    assert command.obstacle_count == 0


def test_oblique_vehicle_scan_is_bounded_by_measured_global_returns():
    class SingleCluster:
        def __init__(self, eps, min_samples):
            pass

        def fit_predict(self, points):
            return np.zeros(len(points), dtype=int)

    controller = controller_without_dependencies(None)
    controller.max_obstacles = 1
    controller.scan_min_extent = 0.10
    controller.scan_eps = 0.2
    controller._dbscan = SingleCluster
    controller._tracked_obstacle_boxes = []
    controller.obstacle_smoothing = 1.0
    pose = Pose2D(78.0, 1.0, 0.3)
    rotation = np.array([[math.cos(pose.yaw), -math.sin(pose.yaw)],
                         [math.sin(pose.yaw),  math.cos(pose.yaw)]])
    # A partial L-shaped return from the rear and side of a parked vehicle.
    points = np.array([[79., 79., 79., 80., 81.], [-3., -2.5, -2., -1.7, -1.5]])
    sensor = (rotation.T @ (points - np.array([[pose.x], [pose.y]]))).T
    obstacles, _ = controller._scan_obstacles(pose, sensor)
    assert len(obstacles) == 1
    assert np.allclose(obstacles[0].vertex.min(axis=1), [79., -3.])
    assert np.allclose(obstacles[0].vertex.max(axis=1), [81., -1.5])
    thin = controller._axis_aligned_box(np.array([[2., 3.], [1., 1.]]), 0.10)
    assert np.allclose(thin.min(axis=1), [2., 0.95])
    assert np.allclose(thin.max(axis=1), [3., 1.05])


def test_rear_axle_states_are_converted_back_to_base_for_road_checks():
    predicted = [state(1.0, 2.0, math.pi / 2)]
    mpc = FakeMPC([.5, .1], predicted, predicted)
    controller = controller_without_dependencies(mpc)
    controller.rear_axle_offset = 1.45
    checked = []
    command = controller.command(
        Pose2D(1.0, 3.45, math.pi / 2), [(1.0, 3.45), (1.0, 5.45)], [],
        pose_is_drivable=lambda x, y, yaw: checked.append((x, y)) or True,
    )
    assert np.allclose(mpc.input_state[:, 0], [1., 2., math.pi / 2])
    assert np.allclose(mpc.updated_path[0][:, 0], [1., 2., math.pi / 2])
    assert np.allclose(checked, [[1., 3.45]])
    assert np.isclose(command.reference_states[0].y, 3.45)


def test_slow_reference_starts_at_the_measured_rear_axle_projection():
    from simple_nav_planner.ackermann_mpc import ProjectedAckermannMPC

    mpc = ProjectedAckermannMPC.__new__(ProjectedAckermannMPC)
    mpc.enable_reverse = False
    mpc.receding, mpc.dt, mpc.L = 12, .15, 2.86
    mpc.cur_vel_array = np.zeros((2, mpc.receding))
    path = [state(x, 0) for x in (0., .25, .25, .5, .75, 1.)]
    mpc.update_ref_path(path)
    for position in (.12, .24, .61, .97, 1.):
        nominal, refs, index = mpc.pre_process(
            state(position, 0), mpc.ref_path, mpc.cur_index, .15
        )
        assert np.allclose(nominal[0], position)
        assert np.allclose([ref[0, 0] for ref in refs],
                           np.minimum(1., position + np.arange(13) * .15 * .15))
        assert (index == len(mpc.ref_path) - 1) == (position == 1.)


def test_interpolated_headings_follow_the_short_arc_across_pi():
    from simple_nav_planner.ackermann_mpc import ProjectedAckermannMPC

    mpc = ProjectedAckermannMPC.__new__(ProjectedAckermannMPC)
    mpc.enable_reverse = False
    mpc.receding, mpc.dt, mpc.L = 4, .15, 2.86
    mpc.cur_vel_array = np.zeros((2, mpc.receding))
    mpc.update_ref_path([state(0., 0., math.radians(179)), state(-1., 0., math.radians(-179))])
    _, refs, _ = mpc.pre_process(state(-.5, 0, math.pi), mpc.ref_path, 0, .5)
    assert np.allclose([ref[2, 0] for ref in refs], np.radians(np.linspace(180, 180.6, 5)))


def test_explicit_body_heading_survives_rda_updates_and_same_xy_replacement():
    fake = FakeMPC([1., 0.], [], [])
    ctrl = controller_without_dependencies(fake)
    ctrl.rear_axle_offset = 1.15
    points = [(0., 0.), (1., 0.)]
    for yaw in (.2, -.3):
        angles = [0., yaw]
        ctrl.update_path(points, 0., angles)
        ref = fake.updated_path
        ctrl.command(Pose2D(0., 0., .1), points, [], body_headings=angles)
        assert fake.updated_path is ref
        assert np.allclose(ref[-1][:, 0], [1.-1.15*math.cos(yaw), -1.15*math.sin(yaw), yaw])


def test_tight_parking_previews_steering_at_low_speed_and_clamps_to_goal_heading():
    from simple_nav_planner.ackermann_mpc import ProjectedAckermannMPC
    mpc = ProjectedAckermannMPC.__new__(ProjectedAckermannMPC)
    mpc.enable_reverse = False
    mpc.receding, mpc.dt, mpc.L = 4, .15, 2.3
    mpc.cur_vel_array = np.zeros((2, 4))
    refs = [state(0., 0., 0.), state(1., 0., 0.), state(1.5, 0., .1), state(2., .05, .2)]
    mpc.update_ref_path(refs)
    current = state(1.4, 0., .05)
    _, regular, _ = mpc.pre_process(current, refs, 0, .2)
    mpc.parking_preview = True
    _, parking, _ = mpc.pre_process(current, refs, 0, .2)
    assert parking[0][2, 0] > regular[0][2, 0]
    assert all(np.allclose(a[:2], b[:2]) for a, b in zip(regular, parking))
    assert np.isclose(parking[-1][2, 0], .2)


def _lane_controller():
    rda = OfficialRDAController(5., .79, 2.3, 2.16, 2.58, .912, rear_axle_offset=1.15,
                                receding=12, sample_time=.15, max_obstacles=4)
    rda.enable_lane_control(2.16, 2.58, .912)
    xs = np.arange(0., 60.1, .25)
    rda.update_path([(x, 0.) for x in xs], 0., np.zeros(len(xs)))
    return rda


def _solver_slots(rda):
    solver = rda._mpc.rda
    for n in range(solver.max_obs_num):
        yield [solver.para_obsA_lam_list[n].value, solver.para_obsb_lam_list[n].value,
               solver.para_lam_list[n].value, solver.para_mu_list[n].value,
               solver.para_z_list[n].value, solver.para_xi_list[n].value,
               solver.para_zeta_list[n].value]


def test_vanished_obstacle_leaves_no_ghost_wall_in_any_solver_slot():
    rda = _lane_controller()
    pose = Pose2D(2., 0., 0.)
    ys, xs = np.meshgrid(np.arange(1.8, 2.3, .05), np.arange(8., 8.5, .05))
    cluster = np.column_stack((xs.ravel() - pose.x, ys.ravel() - pose.y))
    with_obstacle = rda.command(pose, [(x, 0.) for x in np.arange(0., 60.1, .25)],
                                cluster, speed_limit=3., measured_speed=2.)
    assert with_obstacle.obstacle_count == 1
    assert any(np.any(value) for slot in _solver_slots(rda) for value in slot)
    without = rda.command(pose, [(x, 0.) for x in np.arange(0., 60.1, .25)], [],
                          speed_limit=3., measured_speed=2.)
    assert without.obstacle_count == 0
    assert all(not np.any(value) for slot in _solver_slots(rda) for value in slot)
    assert without.linear > .5


def test_reset_and_empty_scan_clear_obstacle_state():
    rda = _lane_controller()
    rda._tracked_obstacle_boxes = [np.zeros((2, 4))]
    obstacles, polygons = rda._scan_obstacles(Pose2D(0., 0., 0.), [])
    assert obstacles == [] and polygons == () and rda._tracked_obstacle_boxes == []
    solver = rda._mpc.rda
    solver.para_obsA_lam_list[1].value[:] = 1.
    solver.para_lam_list[2].value[:] = 1.
    solver.para_obstacle_list[0]["A"][3].value[:] = 1.
    rda.reset()
    assert all(not np.any(value) for slot in _solver_slots(rda) for value in slot)
    assert not np.any(solver.para_obstacle_list[0]["A"][3].value)

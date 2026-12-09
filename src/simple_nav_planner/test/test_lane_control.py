import math

import numpy as np
import pytest

from simple_nav_planner.official_rda import OfficialRDAController


def rectangle(x0,y0,x1,y1):
    return np.array([(x0,y0),(x1,y0),(x1,y1),(x0,y1)])


def road(x,y,yaw):
    lateral = abs(math.sin(yaw))*2.88+abs(math.cos(yaw))*1.212
    return abs(y)+lateral < 3.70


@pytest.fixture()
def controller():
    rda = OfficialRDAController(5.,.79,2.3,2.16,2.58,.912,rear_axle_offset=1.15,
                                receding=12,sample_time=.15)
    rda.enable_lane_control(2.16,2.58,.912)
    xs = np.arange(0.,40.1,.25)
    rda.update_path([(x,-1.85) for x in xs],0.,np.zeros(len(xs)))
    return rda


def test_centered_vehicle_must_have_visible_passing_and_return_space(controller):
    local = controller.local_passage
    parked = [rectangle(14.,-2.45,17.,-1.25)]
    modes = local.passage(0.,parked,4.,road,lambda p:True,0.)
    assert [m[0] for m in modes] == [1]
    assert modes[0][1](np.array([39.]))[0] == pytest.approx(0.)
    assert local.passage(0.,parked,4.,road,lambda p:False,.1) == [None]
    wall = [rectangle(14.,-3.67,15.,3.67)]
    assert local.passage(0.,wall,4.,road,lambda p:True,.2) == [None]


def test_full_block_retains_goal_then_rda_drives_the_same_reference(controller):
    local = controller.local_passage
    state = np.array([[-1.15],[-1.85],[0.]])
    assert controller._mpc.goal_index_threshold == 0
    original = controller._mpc.reference_samples.copy()
    wall = [rectangle(12.,-3.67,13.,3.67)]
    for tick in (0.,5.,15.5):
        cmd,_,blocked = local.solve(state,1.,[],wall,road,None,0.,tick,tick)
        assert blocked and cmd[0,0] == 0.
    cmd,info,blocked = local.solve(state,1.,[],[],road,None,0.,16.,16.)
    assert not blocked and cmd[0,0] > 0.
    assert info["opt_state_list"]
    assert np.array_equal(original,controller._mpc.reference_samples)


def test_predicted_oncoming_traffic_temporarily_closes_the_borrowed_lane(controller):
    local = controller.local_passage
    parked = rectangle(14.,-2.45,16.,-1.25)
    oncoming = rectangle(21.,.2,25.,1.9)
    local.passage(0.,[parked,oncoming],3.,road,lambda p:True,0.)
    assert local.passage(0.,[parked,oncoming+[-1.7,0.]],3.,road,lambda p:True,.4) == [None]
    assert local.oncoming_conflict


def test_collision_check_uses_rotating_front_and_rear_corners(controller):
    local = controller.local_passage
    parked = [rectangle(2.,.8,2.5,1.4)]
    gaps = local.gaps([[0.,0.,0.],[0.,0.,-.5]],parked)
    assert gaps[0] <= 0. and gaps[1]>0.



def test_wall_beyond_a_replacement_goal_does_not_block_parking(controller):
    xs = np.arange(0.,6.1,.25)
    controller.reset()
    controller.update_path([(x,-1.85) for x in xs],0.,np.zeros(len(xs)))
    wall = [rectangle(15.,-3.67,16.,3.67)]
    assert controller.local_passage.passage(0.,wall,1.,road,None,0.) == []


def test_clear_straight_approach_aligns_before_forward_parking(controller):
    local = controller.local_passage
    # A vehicle approaching along the right lane with 0.55 m lateral error.
    state = np.array([[30.], [-1.30], [0.]])
    roadside = [rectangle(36., .3, 38., 1.2)]
    cmd, _, blocked = local.solve(state, 2., [], roadside, road, None, 1., 0., 0.)
    assert not blocked and cmd[0, 0] > 0.
    assert local.guide_gain.value == 1.
    np.testing.assert_allclose(local.guide_target.value[1], -1.85)


def test_pass_approach_speed_is_capped_gradually_and_gap_is_tracked(controller):
    local = controller.local_passage
    seen = []
    original = controller._mpc.control
    controller._mpc.control = lambda state, speed, obstacles, **k: (seen.append(speed), original(state, speed, obstacles, **k))[1]
    state = np.array([[-1.15], [-1.85], [0.]])
    parked = [rectangle(14., -2.45, 17., -1.25)]
    local.solve(state, 5., [], parked, road, None, 0., 0., 0.)
    assert np.isfinite(local.last_gap) and local.last_gap > 5.
    assert local.threat_near is not None
    assert 2.8 < seen[0] < 5.
    local.solve(np.array([[9.], [-1.85], [0.]]), 5., [], parked, road, None, 3., .1, .1)
    assert local.last_gap < 6.

"""Scan-only obstructions on a straight reference, in metres in the map frame."""

import numpy as np
import pytest

from simple_nav_planner.algorithms import GridMap, Pose2D, RouteProgress, scan_detour_path


def solve(road_limits, boxes, known_obstacle=False, path=((0., 0.), (40., 0.))):
    grid = GridMap(550, 130, .1, -6., -6.5, np.zeros(550 * 130, dtype=np.int8))
    y = grid.origin_y + (np.arange(grid.height) + .5) * grid.resolution
    mask = np.broadcast_to(((y >= road_limits[0]) & (y <= road_limits[1]))[:, None],
                           (grid.height, grid.width))
    static = np.full(mask.shape, 5., dtype=np.float32)
    if known_obstacle:
        for x, y in boxes[0]:
            col, row = grid.world_to_cell((x, y))
            static[row, col] = 0.
    return scan_detour_path(
        RouteProgress(path), Pose2D(0., 0., 0.), boxes, grid, mask, static,
        2.269, 2.349, 1.006, .3, 3.8, 1.45, 15.,
    )


def obstacle(left, right):
    return [(12.8, left), (13., left), (13., right), (12.8, right)]


@pytest.mark.parametrize("side", [-1, 1])
def test_centered_obstacle_uses_the_side_that_fits_the_padded_car(side):
    bounds = (-4.2, 2.5) if side < 0 else (-2.5, 4.2)
    path = solve(bounds, [obstacle(-.55, .55)])
    assert path and path[0] == (0., 0.) and path[-1] == (40., 0.)
    points = np.asarray(path)
    beside = points[(points[:, 0] > 11) & (points[:, 0] < 15)]
    assert np.min(beside[:, 1] * side) > 1.006 + .55 + .3


def test_entire_road_blocked_has_no_passing_reference():
    assert not solve((-3.7, 3.7), [obstacle(-4., 4.)])


def test_mapped_obstacles_and_existing_bends_keep_the_global_reference():
    box = obstacle(-.55, .55)
    assert not solve((-3.7, 3.7), [box], known_obstacle=True)
    assert not solve((-3.7, 3.7), [box], path=((0., 0.), (9., 0.), (9., 30.)))

def test_range_clipped_first_return_does_not_trigger_a_premature_side_choice():
    box = [(x + 1.9, y) for x, y in obstacle(-.55, .55)]
    assert not solve((-4.2, 4.2), [box])


def test_a_standard_narrower_city_street_can_use_the_tighter_verified_pass():
    box = [(x + 1., y) for x, y in obstacle(-.55, .55)]
    assert solve((-3.7, 3.7), [box])

"""Continuous reference sampling for the official forward Ackermann RDA MPC."""

import numpy as np
from RDA_planner.mpc import MPC

from .algorithms import RouteProgress


class ProjectedAckermannMPC(MPC):
    """Sample the rear-axle path from the current projection at every solve."""

    def clear_obstacle_duals(self):
        """Zero every obstacle slot of the RDA solver (geometry and ADMM duals).

        The upstream solver only clears its last slot when no obstacle is
        present, so stale separating half-spaces from a vanished obstacle keep
        acting as an invisible wall and can stall the vehicle.
        """
        solver = self.rda
        for n in range(solver.max_obs_num):
            for params in (solver.para_obsA_lam_list, solver.para_obsb_lam_list,
                           solver.para_lam_list, solver.para_mu_list,
                           solver.para_z_list, solver.para_xi_list,
                           solver.para_zeta_list):
                params[n].value = np.zeros_like(params[n].value)
            for t in range(solver.T + 1):
                solver.para_obsA_rot_list[n][t].value = np.zeros_like(solver.para_obsA_rot_list[n][t].value)
                solver.para_obsA_trans_list[n][t].value = np.zeros_like(solver.para_obsA_trans_list[n][t].value)
                solver.para_obstacle_list[n]["A"][t].value = np.zeros_like(solver.para_obstacle_list[n]["A"][t].value)
                solver.para_obstacle_list[n]["b"][t].value = np.zeros_like(solver.para_obstacle_list[n]["b"][t].value)

    def reset(self):
        super().reset()
        self.clear_obstacle_duals()

    def control(self, state, ref_speed=5, obstacle_list=[], **kwargs):
        if not obstacle_list:
            self.clear_obstacle_duals()
        return super().control(state, ref_speed, obstacle_list, **kwargs)

    def update_ref_path(self, ref_path):
        samples = np.asarray(ref_path, dtype=float).reshape(-1, 3)
        if not len(samples):
            raise ValueError("Ackermann reference path must contain at least one pose")
        keep = np.r_[True, np.linalg.norm(np.diff(samples[:, :2], axis=0), axis=1) > 1.e-9]
        samples = samples[keep]
        self.route = RouteProgress(samples[:, :2])
        self.reference_samples = samples.copy()
        self.reference_samples[:, 2] = np.unwrap(samples[:, 2])
        super().update_ref_path([value[:, None] for value in samples])

    def pre_process(self, state, ref_path, cur_index, ref_speed, **kwargs):
        # At low speeds several control cycles fit between two reference
        # vertices. Starting every solve at the nearest discrete vertex can
        # leave its first targets behind the car and stop it short of a goal.
        station = self.route.update(float(state[0, 0]), float(state[1, 0]))
        indices = np.arange(self.receding + 1)
        stations = station + indices * (ref_speed * self.dt)
        refs = np.column_stack([
            np.interp(stations, self.route.stations, values)
            for values in self.reference_samples.T
        ])
        # At parking speeds a time-only steering preview collapses to a few
        # centimetres. Preview the upcoming terminal heading in space as well,
        # so the front wheels can turn before the rear axle reaches the bend.
        if getattr(self, "parking_preview", False):
            remaining = self.route.stations[-1] - station
            preview = .50 * self.L * np.clip(1. - remaining / (3. * self.L), 0., 1.)
            refs[:, 2] = np.interp(stations + preview, self.route.stations,
                                   self.reference_samples[:, 2])
        nominal = np.empty((3, self.receding + 1))
        nominal[:, :1] = state
        for i in range(self.receding):
            nominal[:, i + 1:i + 2] = self.motion_predict_model_acker(
                nominal[:, i:i + 1], self.cur_vel_array[:, i:i + 1], self.L, self.dt
            )
        delta = refs[:, 2] - nominal[2]
        refs[:, 2] = nominal[2] + np.arctan2(np.sin(delta), np.cos(delta))
        index = int(self.route.stations.searchsorted(station, side="right")) - 1
        return nominal, [row[:, None] for row in refs], index

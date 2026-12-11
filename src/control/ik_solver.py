"""Damped Least Squares (DLS) Inverse Kinematics solver using MuJoCo Jacobians."""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import mujoco
import numpy as np


@dataclass
class IKResult:
    """Result of an inverse kinematics solve."""

    success: bool
    q_target: np.ndarray
    pos_error: float
    rot_error: float
    iterations: int
    seed_name: str = "current"
    approach_axis: Optional[np.ndarray] = None


class MuJoCoDLSIKSolver:
    """Jacobian-based Damped Least Squares IK for a 6-DOF arm in MuJoCo.

    Uses a private MjData instance so IK queries never mutate live physics state.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str = "ee_site",
        num_arm_joints: int = 6,
        damping: float = 0.02,
        max_step: float = 0.2,
        pos_tol: float = 0.005,
        rot_tol: float = 0.05,
        max_iters: int = 120,
    ) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"Site '{site_name}' not found in MuJoCo model.")
        self.n_joints = num_arm_joints
        self.damping = damping
        self.max_step = max_step
        self.pos_tol = pos_tol
        self.rot_tol = rot_tol
        self.max_iters = max_iters

        self.jnt_min = model.jnt_range[: self.n_joints, 0].copy()
        self.jnt_max = model.jnt_range[: self.n_joints, 1].copy()

        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def solve(
        self,
        target_pos: np.ndarray,
        q_init: np.ndarray,
        target_z_axis: np.ndarray = np.array([0.0, 0.0, -1.0]),
        seed_name: str = "current",
    ) -> IKResult:
        """Solve for 6-DOF joint angles placing `ee_site` at `target_pos` pointing down.

        Aligns the site's local +Z axis with `target_z_axis` (default: straight down),
        leaving yaw free around world Z to maximize reachability.
        """
        target_pos = np.asarray(target_pos, dtype=np.float64)
        target_z = np.asarray(target_z_axis, dtype=np.float64)
        target_z = target_z / np.linalg.norm(target_z)

        q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), self.jnt_min, self.jnt_max)

        pos_err_norm = float("inf")
        rot_err_norm = float("inf")

        for it in range(1, self.max_iters + 1):
            self.data.qpos[: self.n_joints] = q
            mujoco.mj_fwdPosition(self.model, self.data)

            cur_pos = self.data.site_xpos[self.site_id]
            cur_mat = self.data.site_xmat[self.site_id].reshape(3, 3)
            cur_z = cur_mat[:, 2]

            pos_err = target_pos - cur_pos
            rot_err = np.cross(cur_z, target_z)

            pos_err_norm = float(np.linalg.norm(pos_err))
            rot_err_norm = float(np.linalg.norm(rot_err))

            if pos_err_norm <= self.pos_tol and rot_err_norm <= self.rot_tol:
                return IKResult(
                    success=True,
                    q_target=q,
                    pos_error=pos_err_norm,
                    rot_error=rot_err_norm,
                    iterations=it,
                    seed_name=seed_name,
                    approach_axis=target_z.copy(),
                )

            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            J_pos = self._jacp[:, : self.n_joints]
            J_rot = self._jacr[:, : self.n_joints]

            # Weight position slightly higher than orientation alignment
            J = np.vstack([J_pos, 0.6 * J_rot])
            err = np.concatenate([pos_err, 0.6 * rot_err])

            # Damped Least Squares: dq = J^T (J J^T + lambda^2 I)^-1 err
            JJT = J @ J.T + (self.damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJT, err)

            step_norm = np.linalg.norm(dq)
            if step_norm > self.max_step:
                dq = dq * (self.max_step / step_norm)

            q = np.clip(q + dq, self.jnt_min, self.jnt_max)

        return IKResult(
            success=(pos_err_norm <= self.pos_tol * 2.0 and rot_err_norm <= self.rot_tol * 2.0),
            q_target=q,
            pos_error=pos_err_norm,
            rot_error=rot_err_norm,
            iterations=self.max_iters,
            seed_name=seed_name,
            approach_axis=target_z.copy(),
        )

    @staticmethod
    def compute_tilted_approach_axis(target_pos: np.ndarray, tilt_rad: float) -> np.ndarray:
        """Compute an approach Z-axis tilted radially outward by `tilt_rad` from straight down."""
        if abs(tilt_rad) < 1e-6:
            return np.array([0.0, 0.0, -1.0], dtype=np.float64)
        radial = np.array([float(target_pos[0]), float(target_pos[1]), 0.0], dtype=np.float64)
        norm = float(np.linalg.norm(radial))
        if norm < 1e-6:
            radial = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            radial /= norm
        axis = np.sin(tilt_rad) * radial + np.cos(tilt_rad) * np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return axis / np.linalg.norm(axis)

    @staticmethod
    def generate_recovery_seeds(target_pos: np.ndarray, q_curr: np.ndarray) -> List[tuple]:
        """Generate diverse (seed_name, q_init) candidates to escape singularities/local minima."""
        pan = float(np.arctan2(target_pos[1], target_pos[0]))
        return [
            ("current", q_curr.copy()),
            ("aimed_elbow_up", np.array([pan, 0.35, 1.15, 1.55, 0.0, 0.0], dtype=np.float64)),
            ("aimed_extended", np.array([pan, 0.65, 0.75, 1.35, 0.0, 0.0], dtype=np.float64)),
            ("aimed_high_reach", np.array([pan, 0.90, 0.45, 1.10, 0.0, 0.0], dtype=np.float64)),
            ("aimed_wrist_flip", np.array([pan, 0.45, 1.05, 1.45, np.pi / 2.0, 0.0], dtype=np.float64)),
        ]

    def solve_with_recovery(
        self,
        target_pos: np.ndarray,
        q_curr: np.ndarray,
        tilt_angles_rad: Sequence[float] = (0.0, 0.38, 0.61),
    ) -> IKResult:
        """Try multiple IK seeds and outward approach tilt angles to recover from IK/singularity."""
        seeds = self.generate_recovery_seeds(target_pos, q_curr)
        best_res: Optional[IKResult] = None

        for tilt in tilt_angles_rad:
            axis = self.compute_tilted_approach_axis(target_pos, float(tilt))
            for seed_name, q_seed in seeds:
                res = self.solve(target_pos, q_seed, target_z_axis=axis, seed_name=f"{seed_name}@tilt={np.rad2deg(tilt):.0f}deg")
                if res.success:
                    return res
                if best_res is None or res.pos_error < best_res.pos_error:
                    best_res = res

        assert best_res is not None
        return best_res

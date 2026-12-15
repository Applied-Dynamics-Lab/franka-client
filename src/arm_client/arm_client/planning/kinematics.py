"""Forward and inverse kinematics of the FR3 arm (PyRoki + JAX). No ROS node, no robot.

    kin = FR3Kinematics()
    position, orientation = kin.fk(q)                 # where the end effector is at joints q
    solution = kin.ik(position, orientation, q_seed)  # joints that put it there, close to q_seed
    if solution.success:
        q = solution.q

`Robot.fk` and `Robot.ik` wrap this with the robot's current state as the default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import jaxls
import numpy as np
import pyroki as pk
from scipy.spatial.transform import Rotation

from arm_client.planning.ik_pyroki import _configure_quiet_ik_logging, load_fr3_urdf

__all__ = ["FR3Kinematics", "IKSolution"]

FR3_JOINT_NAMES = tuple(f"fr3_joint{i}" for i in range(1, 8))


@dataclass
class IKSolution:
    """Result of an inverse-kinematics solve.

    Attributes:
        q: arm joint positions [rad].
        position_error: distance between the requested position and the one ``q`` reaches [m].
        rotation_error: angle between the requested orientation and the one ``q`` reaches [rad].
        success: both errors are within the solver's tolerances and ``q`` is inside the joint limits.
    """

    q: np.ndarray
    position_error: float
    rotation_error: float
    success: bool


class FR3Kinematics:
    """Kinematics of the FR3 arm for one end-effector link.

    The first solve compiles the solver (a few seconds); later ones are fast.

    Args:
        joint_names: the arm joints, in the order ``q`` is given.
        target_link_name: the link whose pose ``fk`` returns and ``ik`` places.
        pos_weight: weight of the position error in ``ik``.
        ori_weight: weight of the orientation error in ``ik``.
        rest_weight: weight pulling the solution toward the seed, to pick the closest of the
            arm's redundant solutions.
        position_tolerance: ``ik`` succeeds within this distance of the target [m].
        rotation_tolerance: ``ik`` succeeds within this angle of the target [rad].
    """

    def __init__(
        self,
        joint_names: Sequence[str] = FR3_JOINT_NAMES,
        target_link_name: str = "fr3_hand_tcp",
        pos_weight: float = 100.0,
        ori_weight: float = 50.0,
        rest_weight: float = 0.001,
        position_tolerance: float = 1e-3,
        rotation_tolerance: float = 1e-2,
    ) -> None:
        _configure_quiet_ik_logging()
        self.joint_names = list(joint_names)
        self.target_link_name = target_link_name
        self.position_tolerance = position_tolerance
        self.rotation_tolerance = rotation_tolerance

        self._robot = pk.Robot.from_urdf(load_fr3_urdf())
        if target_link_name not in self._robot.links.names:
            raise ValueError(f"Link '{target_link_name}' is not in the FR3 model: {list(self._robot.links.names)}")
        self._link_index = self._robot.links.names.index(target_link_name)

        # The model has more actuated joints than the arm (a finger): where each arm joint sits in it
        actuated = list(self._robot.joints.actuated_names)
        missing = [name for name in self.joint_names if name not in actuated]
        if missing:
            raise ValueError(f"Joints {missing} are not in the FR3 model: {actuated}")
        self._arm_index = np.array([actuated.index(name) for name in self.joint_names])
        self._q_default = np.array(self._robot.joint_var_cls(0).default_factory(), dtype=float)

        self.lower_limits = np.array(self._robot.joints.lower_limits, dtype=float)[self._arm_index]
        self.upper_limits = np.array(self._robot.joints.upper_limits, dtype=float)[self._arm_index]
        self.velocity_limits = np.array(self._robot.joints.velocity_limits, dtype=float)[self._arm_index]

        robot, link_index = self._robot, self._link_index

        @jdc.jit
        def solve(target_wxyz, target_position, q_init):
            joint_var = robot.joint_var_cls(0)
            costs = [
                pk.costs.pose_cost_analytic_jac(
                    robot,
                    joint_var,
                    jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3(target_wxyz), target_position),
                    jnp.array(link_index),
                    pos_weight=pos_weight,
                    ori_weight=ori_weight,
                ),
                pk.costs.rest_cost(joint_var, q_init, jnp.array(rest_weight)),
                pk.costs.limit_constraint(robot, joint_var),
            ]
            solution = (
                jaxls.LeastSquaresProblem(costs=costs, variables=[joint_var])
                .analyze()
                .solve(
                    verbose=False,
                    linear_solver="dense_cholesky",
                    trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
                    initial_vals=jaxls.VarValues.make([joint_var.with_value(q_init)]),
                )
            )
            return solution[joint_var]

        self._solve = solve

    @property
    def nq(self) -> int:
        """Number of arm joints."""
        return len(self.joint_names)

    def _check_q(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if q.shape != (self.nq,):
            raise ValueError(f"Expected {self.nq} joint positions, got an array of shape {q.shape}")
        return q

    def _full_q(self, q: np.ndarray) -> np.ndarray:
        """The model's joint vector with the arm joints set to ``q``."""
        full = self._q_default.copy()
        full[self._arm_index] = q
        return full

    def within_limits(self, q, margin: float = 0.0) -> bool:
        """True if every joint of ``q`` is inside its position limits, by at least ``margin`` [rad]."""
        return not self.limit_violations(q, margin)

    def limit_violations(self, q, margin: float = 0.0) -> list[str]:
        """One line per joint of ``q`` outside its position limits (shrunk by ``margin`` [rad])."""
        q = self._check_q(q)
        lower, upper = self.lower_limits + margin, self.upper_limits - margin
        return [
            f"{name} = {value:.3f} rad, limits [{lo:.3f}, {hi:.3f}]"
            for name, value, lo, hi in zip(self.joint_names, q, lower, upper)
            if not lo <= value <= hi
        ]

    def fk(self, q) -> tuple[np.ndarray, Rotation]:
        """Pose of the target link at joint positions ``q``, in the robot base frame.

        Returns:
            ``(position [m], orientation)``.
        """
        q = self._check_q(q)
        wxyz_xyz = np.array(self._robot.forward_kinematics(jnp.array(self._full_q(q)))[self._link_index], dtype=float)
        return wxyz_xyz[4:].copy(), Rotation.from_quat(wxyz_xyz[[1, 2, 3, 0]])

    def ik(self, position, orientation: Rotation, q_seed) -> IKSolution:
        """Joint positions that place the target link at a pose, as close to ``q_seed`` as possible.

        The arm has 7 joints for a 6-DoF pose, so many joint positions reach the same pose: the
        solver starts from ``q_seed`` and stays near it. Use the current joints as the seed for
        a pose the robot will move to.

        Args:
            position: target position in the robot base frame [m].
            orientation: target orientation in the robot base frame.
            q_seed: arm joint positions to start from [rad].

        Returns:
            The solution, with the errors it reaches. Check ``success``: an unreachable pose
            still returns the closest joint positions found.
        """
        position = np.asarray(position, dtype=float)
        if position.shape != (3,):
            raise ValueError(f"Expected a position [x, y, z], got an array of shape {position.shape}")
        q_seed = self._check_q(q_seed)

        target_wxyz = orientation.as_quat()[[3, 0, 1, 2]]
        full = self._solve(jnp.array(target_wxyz), jnp.array(position), jnp.array(self._full_q(q_seed)))
        q = np.array(full, dtype=float)[self._arm_index]

        reached_position, reached_orientation = self.fk(q)
        position_error = float(np.linalg.norm(reached_position - position))
        rotation_error = float((orientation * reached_orientation.inv()).magnitude())
        success = (
            position_error <= self.position_tolerance
            and rotation_error <= self.rotation_tolerance
            and self.within_limits(q, margin=-1e-6)
        )
        return IKSolution(q=q, position_error=position_error, rotation_error=rotation_error, success=success)

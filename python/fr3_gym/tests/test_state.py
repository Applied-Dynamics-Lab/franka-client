import numpy as np
from fakes import R_DOWN, state_msg, transform
from fr3_gym.state import controller_target, flange_wrench, snapshot_from_state
from scipy.spatial.transform import Rotation

TIP = (0.0, 0.0, 0.1534)


def test_fingertip_below_flange_pointing_down():
    s = snapshot_from_state(state_msg(transform(R_DOWN, (0.4, 0.1, 0.5))), received=1.0, tip_in_flange=TIP)
    np.testing.assert_allclose(s.fingertip, [0.4, 0.1, 0.5 - 0.1534], atol=1e-12)
    np.testing.assert_allclose(s.T_flange[:3, :3], R_DOWN, atol=1e-12)


def test_flange_recovered_from_o_t_ee_and_f_t_ee():
    R = Rotation.from_euler("xyz", [0.3, -0.2, 1.1]).as_matrix()
    F_T_EE = transform(Rotation.from_euler("z", -np.pi / 4).as_matrix(), (0, 0, 0.2034))
    T = transform(R, (0.3, -0.1, 0.4))
    s = snapshot_from_state(state_msg(T, F_T_EE=F_T_EE), received=0.0)
    np.testing.assert_allclose(s.T_flange, T, atol=1e-12)
    np.testing.assert_allclose(s.F_T_EE, F_T_EE, atol=1e-12)


def test_wrench_sign_and_frame():
    # robot pushes down on the table with 10 N -> O_F_ext_hat_K = (0, 0, -10) (robot on environment)
    # the contact pushes the hand up: +10 N along base z, i.e. -z of a flange pointing down
    s = snapshot_from_state(state_msg(transform(R_DOWN, (0.4, 0, 0.5)), force=(0, 0, -10)), received=0.0)
    np.testing.assert_allclose(s.force_base, [0, 0, 10])
    np.testing.assert_allclose(s.wrench_flange[:3], [0, 0, -10], atol=1e-12)
    assert s.force_norm == 10.0


def test_moment_moved_from_K_to_flange():
    T_flange = np.eye(4)
    T_K = transform(p=(0, 0, 0.2))
    f = np.array([1.0, 0.0, 0.0])  # 1 N along x applied at K, 0.2 m along z from the flange
    force_F, moment_F = flange_wrench(T_flange, T_K, f, np.zeros(3))
    np.testing.assert_allclose(force_F, f)
    np.testing.assert_allclose(moment_F, [0.0, 0.2, 0.0])  # r x f = (0,0,0.2) x (1,0,0)


def test_moment_expressed_in_flange_frame():
    R = Rotation.from_euler("z", np.pi / 2).as_matrix()
    force_F, moment_F = flange_wrench(transform(R), transform(R), np.array([1.0, 0, 0]), np.array([0, 0, 0.5]))
    np.testing.assert_allclose(force_F, [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(moment_F, [0, 0, 0.5], atol=1e-12)


def test_joint_order_by_name():
    names = [f"fr3_joint{i}" for i in (7, 6, 5, 4, 3, 2, 1)]
    q = np.arange(7, 0, -1) * 0.1  # joint i has value 0.1 * i
    s = snapshot_from_state(state_msg(np.eye(4), q=q, names=names), received=0.0, joint_names=[f"fr3_joint{i}" for i in range(1, 8)])
    np.testing.assert_allclose(s.q, np.arange(1, 8) * 0.1)


def test_controller_target():
    R = R_DOWN
    tip = np.array(TIP)
    ee = np.array([0, 0, 0.1034])
    goal = np.array([0.5, 0.0, 0.35])
    p = controller_target(goal, R, tip, ee)
    # flange at goal + 0.1534 up, EE 0.1034 below the flange
    np.testing.assert_allclose(p, [0.5, 0.0, 0.35 + 0.1534 - 0.1034])
    np.testing.assert_allclose(controller_target(goal, R, tip, tip), goal)

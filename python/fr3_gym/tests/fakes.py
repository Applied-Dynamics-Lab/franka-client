"""The fakes live in the package (`fr3_gym.testing`), so other repos can drive `FR3Env` without a robot."""

from fr3_gym.testing import JOINT_NAMES, R_DOWN, FakeCamera, FakeRobot, FakeTime, pose_msg, state_msg, transform  # noqa: F401

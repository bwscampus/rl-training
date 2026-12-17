from types import SimpleNamespace

import numpy as np
import phone_pose
import pytest
from motion_library import JOINTS
from scipy.spatial.transform import Rotation


@pytest.fixture
def detection():
    points = np.zeros((33, 3))
    for i, side in enumerate((1, -1)):
        points[11 + i : 17 : 2] = [[side * 0.2, -0.5, 0], [side * 0.2, -0.25, 0], [side * 0.2, -0.25, -0.25]]
        points[23 + i : 33 : 2] = [
            [side * 0.1, 0, 0],
            [side * 0.1, 0.4, 0],
            [side * 0.1, 0.8, 0],
            [side * 0.1, 0.9, 0.05],
            [side * 0.1, 0.9, -0.15],
        ]
    return SimpleNamespace(
        pose_landmarks=[[SimpleNamespace(x=0.5, y=0.5, visibility=1, presence=1) for _ in points]],
        pose_world_landmarks=[[SimpleNamespace(x=x, y=y, z=z) for x, y, z in points]],
    )


class FakeGMR:
    def __init__(self):
        self.model = SimpleNamespace(nq=36, njnt=30, joint=self.joint)
        self.rot_offsets1 = {
            name: Rotation.from_euler("x", 45, degrees=True)
            for name in [
                "Hips",
                "Spine2",
                *(
                    side + part
                    for side in ("Left", "Right")
                    for part in ("UpLeg", "Leg", "FootMod", "Arm", "ForeArm", "Hand")
                ),
            ]
        }

    def joint(self, i):
        if isinstance(i, str):
            return SimpleNamespace(qposadr=[35 - JOINTS.index(i)])
        return SimpleNamespace(name=JOINTS[-i])

    def retarget(self, frame, *, offset_to_ground):
        assert offset_to_ground
        assert frame["LeftFootMod"][0] == pytest.approx([0, 0.1, -0.8])
        assert frame["RightHand"][0] == pytest.approx([0.25, -0.2, 0.25])
        for name, (_, quat) in frame.items():
            actual = Rotation.from_quat(quat, scalar_first=True) * self.rot_offsets1[name]
            assert actual.magnitude() == pytest.approx(0)
        return np.r_[1, 2, 3, 1, 0, 0, 0, np.arange(29)]


def test_frame_conversion_joint_order_and_offsets(detection):
    rows = phone_pose.retarget([(i / 30, detection) for i in range(3)], 30, FakeGMR())
    assert rows.shape == (3, 36)
    assert rows[0].tolist() == [1, 2, 3, 0, 0, 0, 1, *reversed(range(29))]


@pytest.mark.parametrize(
    "bad", ["timestamp", "missing", "multiple", "visibility", "crop", "nan", "model", "rate"]
)
def test_reject_bad_frames(detection, bad):
    solver = FakeGMR()
    if bad == "missing":
        detection.pose_world_landmarks.clear()
    if bad == "multiple":
        detection.pose_landmarks *= 2
    if bad == "visibility":
        detection.pose_landmarks[0][31].visibility = 0
    if bad == "crop":
        detection.pose_landmarks[0][28].x = 1.1
    if bad == "nan":
        detection.pose_world_landmarks[0][24].z = np.nan
    if bad == "model":
        solver.model.nq = 37
    interval = 0.5 if bad == "timestamp" else 1 / 30
    with pytest.raises(ValueError):
        phone_pose.retarget([(i * interval, detection) for i in range(3)], 0 if bad == "rate" else 30, solver)

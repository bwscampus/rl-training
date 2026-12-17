"""Experimental in-place CPU pose stage. Run only in the separate pinned GMR environment."""

import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from motion_library import GMR, JOINTS, check_pin, require
from scipy.spatial.transform import Rotation

LANDMARKS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)


def unit(vector):
    norm = np.linalg.norm(vector)
    require(np.isfinite(norm) and norm > 1e-5, "degenerate pose")
    return vector / norm


def torso(left, up):
    y = unit(left)
    x = unit(np.cross(y, up))
    return Rotation.from_matrix(np.column_stack([x, y, np.cross(x, y)]))


def swing(frame, axis, direction):
    start, end = frame.apply(axis), unit(direction)
    require(start @ end > -0.9999, "ambiguous limb rotation")
    return Rotation.from_quat(np.r_[np.cross(start, end), 1 + start @ end]) * frame


def targets(points, offsets):
    require(points.shape == (33, 3) and np.isfinite(points).all(), "expected 33 finite world landmarks")
    p = points[:, [2, 0, 1]] * [-1, 1, -1]
    pelvis = (p[23] + p[24]) / 2
    p -= pelvis
    chest = (p[11] + p[12]) / 2
    hips = torso(p[23] - p[24], [0, 0, 1])
    spine = torso(p[11] - p[12], chest)
    goals = {"Hips": (np.zeros(3), hips), "Spine2": (chest, spine)}
    for i, side in enumerate(("Left", "Right")):
        hip, knee, ankle, heel, toe = p[23 + i : 33 : 2]
        shoulder, elbow, wrist = p[11 + i : 17 : 2]
        thigh = swing(hips, [0, 0, -1], knee - hip)
        arm = swing(spine, [0, 0, -1], elbow - shoulder)
        forearm = swing(arm, [1, 0, 0], wrist - elbow)
        goals[side + "UpLeg"] = hip, thigh
        goals[side + "Leg"] = knee, swing(thigh, [0, 0, -1], ankle - knee)
        goals[side + "FootMod"] = ankle, swing(hips, [1, 0, 0], toe - heel)
        goals[side + "Arm"] = shoulder, arm
        goals[side + "ForeArm"] = elbow, forearm
        goals[side + "Hand"] = wrist, forearm
    require(goals.keys() == offsets.keys(), "unexpected GMR target mapping")
    return {
        name: (pos, (rot * offsets[name].inv()).as_quat(scalar_first=True))
        for name, (pos, rot) in goals.items()
    }


def retarget(frames, fps, solver):
    require(1 <= fps <= 120, "unsupported video rate")
    model = solver.model
    names = [model.joint(i).name for i in range(1, model.njnt)]
    require(model.nq == 36 and sorted(names) == sorted(JOINTS), "GMR model mismatch")
    order = [model.joint(name).qposadr[0] for name in JOINTS]
    rows = []
    for timestamp, result in frames:
        require(
            len(rows) < 600 and abs(timestamp - len(rows) / fps) <= 0.002,
            "expected a short constant-rate video",
        )
        require(len(result.pose_world_landmarks) == len(result.pose_landmarks) == 1, "expected one person")
        image = result.pose_landmarks[0]
        require(
            len(image) == 33
            and all(
                0 <= image[i].x <= 1
                and 0 <= image[i].y <= 1
                and image[i].visibility >= 0.5
                and image[i].presence >= 0.5
                for i in LANDMARKS
            ),
            "missing or occluded limbs",
        )
        xyz = np.array([[p.x, p.y, p.z] for p in result.pose_world_landmarks[0]])
        q = solver.retarget(targets(xyz, solver.rot_offsets1), offset_to_ground=True)
        require(q.shape == (36,) and np.isfinite(q).all(), "invalid GMR qpos")
        rows.append(np.r_[q[:3], q[4:7], q[3], q[order]])
    require(len(rows) >= 3, "empty or short video")
    return np.array(rows)


def detect(container, detector, mp):
    start = None
    for frame in container.decode(video=0):
        require(frame.time is not None and frame.width * frame.height <= 1920 * 1080, "bad video frame")
        if start is None:
            start = frame.time
        t = frame.time - start
        rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.to_ndarray(format="rgb24"))
        yield t, detector.detect_for_video(rgb, round(t * 1000))


def main(video, model, output):
    import av
    import general_motion_retargeting as gmr
    import mediapipe as mp

    check_pin(gmr, GMR)
    require(version("mediapipe") == "0.10.32" and version("av") == "16.1.0", "pose dependency mismatch")
    solver = gmr.GeneralMotionRetargeting("bvh_lafan1", "unitree_g1", solver="proxqp", verbose=False)
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(model), delegate=mp.tasks.BaseOptions.Delegate.CPU
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=2,
    )
    with (
        video.open("rb") as stream,
        av.open(stream, format="mov", options={"enable_drefs": "0"}) as container,
        vision.PoseLandmarker.create_from_options(options) as detector,
    ):
        require(len(container.streams.video) == 1, "expected one video stream")
        track = container.streams.video[0]
        require(track.average_rate and track.width * track.height <= 1920 * 1080, "unsupported video stream")
        fps = float(track.average_rate)
        rows = retarget(detect(container, detector, mp), fps, solver)
        require(not track.frames or len(rows) == track.frames, "incomplete decode")
        np.savez(output, rows=rows, fps=fps)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

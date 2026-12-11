"""폐루프 실습과 실험 결과 시각화."""

from __future__ import annotations

import numpy as np

COLUMNS = ["label", "simulated_frames", "requested_frames", "completed", "stop_reason",
           "min_root_z_m", "min_pelvis_up_cosine", "joint_rmse_deg", "mean_abs_joint_error_deg", "runtime_s"]

# SMPL 24관절 순서에서 1번부터 23번 관절까지의 부모 관절.
_SMPL_PARENT = [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]


def table(results: dict):
    """results: {라벨: (summary, arrays)} → pandas DataFrame."""
    import pandas as pd
    rows = []
    for label, (summary, _) in results.items():
        rows.append({k: summary.get(k) for k in COLUMNS[1:]} | {"label": label})
    df = pd.DataFrame(rows)[COLUMNS]
    return df.round(3)


_FONT_READY = False


def korean_font():
    """그래프의 한글이 □로 깨지지 않게 한글 글꼴을 설정합니다(없으면 Colab/CI에서 fonts-nanum 설치 시도)."""
    global _FONT_READY
    if _FONT_READY:
        return
    import os
    import shutil
    import subprocess
    from matplotlib import font_manager, rcParams
    wanted = ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic", "AppleGothic", "Noto Sans CJK JP")

    def find():
        names = {f.name for f in font_manager.fontManager.ttflist}
        return next((w for w in wanted if w in names), None)

    name = find()
    if name is None and shutil.which("apt-get") and hasattr(os, "geteuid") and os.geteuid() == 0:
        subprocess.run(["apt-get", "install", "-y", "-qq", "fonts-nanum"], capture_output=True)
        for path in font_manager.findSystemFonts():
            if "Nanum" in path:
                font_manager.fontManager.addfont(path)
        name = find()
    if name:
        rcParams["font.family"] = name
    rcParams["axes.unicode_minus"] = False
    _FONT_READY = True


def plot(results: dict, lab=None):
    """골반 높이와 (참조가 있으면) 관절 오차 시계열."""
    import matplotlib.pyplot as plt
    korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained")
    for label, (summary, arrays) in results.items():
        if not len(arrays["qpos"]):
            continue
        t = arrays["times_s"]
        axes[0].plot(t, arrays["qpos"][:, 2], label=label)
        if lab is not None and lab.motion.g1_q is not None and summary["name"] == lab.motion.name:
            ids = np.minimum(np.arange(len(t)) + 1, len(lab.motion.times) - 1)
            err = np.degrees(np.abs(arrays["qpos"][:, lab.sim.qaddr] - lab.motion.g1_q[ids]).mean(axis=1))
            axes[1].plot(t, err, label=label)
    axes[0].axhline(.35, color="#c2410c", ls="--", lw=1)
    axes[0].set(title="pelvis height (m) — 0.35 m 아래면 넘어짐 판정", xlabel="time (s)")
    axes[1].set(title="mean |joint - reference| (deg)", xlabel="time (s)")
    for ax in axes:
        ax.legend(fontsize=8)
    return fig


def plot_smpl_encoder_inputs(lab, results, baseline, comparison, frame=None):
    """같은 정책 스텝에서 기록한 모드 2의 사람 관절 입력과 상대 루트 방향을 비교합니다."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from scipy.spatial.transform import Rotation as R

    names = (baseline, comparison)
    inputs = [results[name][1]["encoder_input"] for name in names]
    common_frames = min(map(len, inputs))
    if not common_frames:
        raise ValueError("두 조건에 공통으로 기록된 Encoder 입력이 없습니다.")
    if frame is None:
        frame = common_frames - 1
    if not 0 <= frame < common_frames:
        raise ValueError(f"공통 프레임 범위는 0~{common_frames - 1}입니다.")

    observations = np.stack([run[frame] for run in inputs])
    sl = lab.contract.enc_slices
    joints = observations[:, sl["smpl_joints_10frame_step1"]].reshape(2, 10, 24, 3)
    wrists = observations[:, sl["motion_joint_positions_wrists_10frame_step1"]]
    rotation_columns = observations[:, sl["smpl_anchor_orientation_10frame_step1"]].reshape(2, 10, 3, 2)[:, 0]
    first, second = rotation_columns[:, :, 0], rotation_columns[:, :, 1]
    rotations = R.from_matrix(np.stack([first, second, np.cross(first, second)], axis=-1))
    local_pose = joints[:, 0]
    robot_frame_pose = [rotation.apply(pose) for rotation, pose in zip(rotations, local_pose)]
    metrics = {
        "frame": frame,
        "time_s": float(lab.motion.times[frame]),
        "smpl_max_delta_m": float(np.max(np.abs(joints[0] - joints[1]))),
        "wrist_max_delta_rad": float(np.max(np.abs(wrists[0] - wrists[1]))),
        "root_rotation_delta_deg": float(np.degrees((rotations[0].inv() * rotations[1]).magnitude())),
        "last_common_frame": common_frames - 1,
    }

    korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), subplot_kw={"projection": "3d"}, layout="constrained")
    poses = np.concatenate([local_pose, robot_frame_pose])
    lo, hi = poses.min(axis=(0, 1)), poses.max(axis=(0, 1))
    center = (lo + hi) / 2
    radius = max(np.max(hi - lo) * .55, .05)
    edges = np.column_stack((_SMPL_PARENT, np.arange(1, 24)))
    panels = (("Encoder에 들어간 SMPL 관절 좌표", local_pose),
              ("각 로봇의 기저 방향으로 회전한 관절 좌표", robot_frame_pose))
    styles = (("#2457a7", "-", 14, "#2457a7"), ("#c4501d", "--", 35, "none"))
    for ax, (title, panel) in zip(axes, panels):
        for name, pose, (color, line, size, fill) in zip(names, panel, styles):
            ax.add_collection3d(Line3DCollection(pose[edges], colors=color, linestyles=line))
            ax.scatter(*pose.T, s=size, facecolors=fill, edgecolors=color, depthshade=False, label=name)
        ax.set(title=title, xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
               xlim=center[0] + np.array([-radius, radius]),
               ylim=center[1] + np.array([-radius, radius]),
               zlim=center[2] + np.array([-radius, radius]))
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=18, azim=-57)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Encoder 입력 · 프레임 {frame} · {metrics['time_s']:.2f}초")
    return fig, metrics

"""MuJoCo 오프스크린 렌더러로 G1 메쉬 영상을 생성합니다."""

from __future__ import annotations

import ctypes.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def _has_gpu():
    if not shutil.which("nvidia-smi"):
        return False
    r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return r.returncode == 0 and bool(r.stdout.strip())


def _ensure_osmesa():
    if ctypes.util.find_library("OSMesa") is None and Path("/content").exists() and shutil.which("apt-get"):
        print("libosmesa6 설치 중(Colab, 1회)...", flush=True)
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "libosmesa6"], check=True)


def mesh_video(lab, arrays, out, label="", seconds=6.0, fps=25, width=640, height=480, backend="auto"):
    """기록된 G1 자세를 MuJoCo로 렌더링합니다. 모든 백엔드가 실패하면 None을 반환합니다."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent.resolve()) as tmp:
        npz = Path(tmp) / "states.npz"
        staged_out = Path(tmp) / out.name
        np.savez(npz, qpos=arrays["qpos"], times_s=arrays["times_s"])
        engines = [backend] if backend != "auto" else (["egl", "osmesa"] if _has_gpu() else ["osmesa", "egl"])
        for engine in engines:
            if engine == "osmesa":
                try:
                    _ensure_osmesa()
                except (OSError, subprocess.CalledProcessError) as exc:
                    print(f"OSMesa 준비 실패: {exc}", flush=True)
                    continue
            env = dict(os.environ, MUJOCO_GL=engine, PYOPENGL_PLATFORM=engine)
            if engine == "osmesa":
                env.update(LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe")
            cmd = [sys.executable, "-u", "-m", "sonic_lab.render_worker", "--scene", str(lab.assets.scene_xml),
                   "--npz", str(npz), "--out", str(staged_out), "--label", label, "--fps", str(fps),
                   "--width", str(width), "--height", str(height)]
            if seconds is not None:
                cmd += ["--seconds", str(seconds)]
            print(f"렌더링: {engine} ...", flush=True)
            r = subprocess.run(cmd, env=env, cwd=str(Path(__file__).resolve().parents[1]),
                               capture_output=True, text=True)
            if r.returncode == 0 and staged_out.is_file() and staged_out.stat().st_size:
                staged_out.replace(out)
                print(f"영상 저장: {out}")
                return out
            staged_out.unlink(missing_ok=True)
            detail = (r.stderr or r.stdout).strip().splitlines()
            print(f"  {engine} 실패: {detail[-1] if detail else '영상 파일이 생성되지 않았습니다.'}")
    print("MuJoCo 영상 렌더링에 실패했습니다. 위의 백엔드 오류를 확인하세요.")
    return None


def show(path, width=480):
    """Colab/Jupyter에서 mp4 표시."""
    if path is None:
        raise RuntimeError("MuJoCo 영상이 생성되지 않았습니다. EGL/OSMesa 설정과 위의 로그를 확인하세요.")
    from IPython.display import HTML, display
    import base64
    data = base64.b64encode(Path(path).read_bytes()).decode()
    display(HTML(f'<video width="{width}" controls loop autoplay muted src="data:video/mp4;base64,{data}"></video>'))

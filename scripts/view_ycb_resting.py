#!/usr/bin/env python3
"""Interactive viewer to watch YCB objects settle under gravity in MuJoCo."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


def _parse_objects(spec: str, config_path: Path, mjcf_root: Path) -> list[str]:
    token = spec.strip().lower()
    if token in {"", "all"}:
        if config_path.exists():
            payload = json.loads(config_path.read_text(encoding="utf-8"))
            return [str(item["object_id"]) for item in payload]
        return sorted(path.stem for path in mjcf_root.glob("*.xml") if path.stem not in {"library", "registry", "grasp_overrides"})
    return sorted({obj.strip() for obj in spec.split(",") if obj.strip()})


def _random_quaternion(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return q


def _scene_xml(object_xml_paths: list[Path], timestep: float) -> str:
    includes = "\n".join(f'  <include file="{path.resolve()}"/>' for path in object_xml_paths)
    return f"""
<mujoco model="ycb_resting_viewer">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="{timestep:.6f}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="3">
    <flag multiccd="enable"/>
  </option>
{includes}
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1" friction="0.8 0.01 0.001" condim="3"
      solref="0.008 1" solimp="0.97 0.995 0.001" margin="0.001" gap="0" priority="1"/>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
  </worldbody>
</mujoco>
""".strip()


def _grid_positions(count: int, spacing: float, z: float) -> list[np.ndarray]:
    side = int(math.ceil(math.sqrt(count)))
    offset = 0.5 * (side - 1) * spacing
    poses: list[np.ndarray] = []
    for index in range(count):
        row = index // side
        col = index % side
        x = col * spacing - offset
        y = row * spacing - offset
        poses.append(np.array([x, y, z], dtype=np.float64))
    return poses


def _seed_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    object_ids: list[str],
    *,
    drop_height: float,
    spacing: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    positions = _grid_positions(len(object_ids), spacing=spacing, z=drop_height)

    for object_id, pos in zip(object_ids, positions):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_id)
        if body_id < 0:
            continue

        joint_id = int(model.body_jntadr[body_id])
        if joint_id < 0 or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
            continue

        qpos_adr = int(model.jnt_qposadr[joint_id])
        qvel_adr = int(model.jnt_dofadr[joint_id])

        data.qpos[qpos_adr : qpos_adr + 3] = pos
        data.qpos[qpos_adr + 3 : qpos_adr + 7] = _random_quaternion(rng)
        data.qvel[qvel_adr : qvel_adr + 6] = 0.0

    mujoco.mj_forward(model, data)


def run(args: argparse.Namespace) -> int:
    object_ids = _parse_objects(args.objects, args.config, args.mjcf_root)
    if not object_ids:
        raise ValueError("No objects selected.")

    object_xml_paths: list[Path] = []
    for object_id in object_ids:
        xml_path = args.mjcf_root / f"{object_id}.xml"
        if not xml_path.exists():
            raise FileNotFoundError(f"Missing object XML: {xml_path}")
        object_xml_paths.append(xml_path)

    scene_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix="_ycb_resting_view.xml",
            delete=False,
            encoding="utf-8",
        ) as f:
            f.write(_scene_xml(object_xml_paths, args.timestep))
            scene_path = Path(f.name)

        model = mujoco.MjModel.from_xml_path(str(scene_path))
        data = mujoco.MjData(model)

        _seed_state(
            model,
            data,
            object_ids,
            drop_height=args.drop_height,
            spacing=args.grid_spacing,
            seed=args.seed,
        )

        max_steps = None if args.duration_sec <= 0 else int(args.duration_sec / model.opt.timestep)
        step_count = 0

        with mujoco.viewer.launch_passive(model, data, show_left_ui=True, show_right_ui=True) as viewer:
            mujoco.mjv_defaultFreeCamera(model, viewer.cam)
            side = int(math.ceil(math.sqrt(len(object_ids))))
            viewer.cam.lookat[:] = [0.0, 0.0, 0.0]
            viewer.cam.distance = max(1.5, side * args.grid_spacing * 1.4)
            viewer.cam.azimuth = 145
            viewer.cam.elevation = -25

            while viewer.is_running():
                if max_steps is not None and step_count >= max_steps:
                    viewer.sync()
                    continue
                mujoco.mj_step(model, data)
                viewer.sync()
                step_count += 1

        return 0
    finally:
        if scene_path is not None and scene_path.exists():
            os.remove(scene_path)


def make_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="View YCB objects resting in MuJoCo.")
    parser.add_argument("--objects", type=str, default="all", help="Comma-separated IDs or `all`.")
    parser.add_argument("--mjcf-root", type=Path, default=Path("mjcf/objects/ycb"))
    parser.add_argument("--config", type=Path, default=Path("config/ycb_objects.yaml"))
    parser.add_argument("--timestep", type=float, default=0.002)
    parser.add_argument("--drop-height", type=float, default=0.14)
    parser.add_argument("--grid-spacing", type=float, default=0.30)
    parser.add_argument("--duration-sec", type=float, default=20.0, help="0 means run forever.")
    parser.add_argument("--seed", type=int, default=7)
    return parser


def _maybe_reexec_with_mjpython() -> None:
    if sys.platform != "darwin":
        return
    if os.environ.get("MINK_MJPYTHON_REEXEC") == "1":
        return
    if "mjpython" in Path(sys.executable).name.lower():
        return

    mjpython = shutil.which("mjpython")
    if mjpython is None:
        return

    env = dict(os.environ)
    env["MINK_MJPYTHON_REEXEC"] = "1"
    print(f"[view_ycb_resting] Re-launching under mjpython: {mjpython}", file=sys.stderr)
    os.execvpe(mjpython, [mjpython, __file__, *sys.argv[1:]], env)


def main() -> int:
    _maybe_reexec_with_mjpython()
    parser = make_arg_parser()
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

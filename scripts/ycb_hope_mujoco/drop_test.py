"""MuJoCo stability regression for generated YCB/HOPE object MJCF files."""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class DropTestResult:
    object_name: str
    passed: bool
    reason: str
    max_speed: float
    final_height: float


def _parse_objects(objects_dir: Path, spec: str) -> list[str]:
    token = spec.strip().lower()
    if token in {"", "all"}:
        return sorted(path.stem for path in objects_dir.glob("*.xml"))
    return sorted({item.strip() for item in spec.split(",") if item.strip()})


def _scene_xml(object_name: str, object_xml_file: str, timestep: float) -> str:
    return f"""
<mujoco model="drop_test_{object_name}">
  <compiler angle="radian"/>
  <option timestep="{timestep:.6f}" gravity="0 0 -9.81"/>
  <include file="{object_xml_file}"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.85 0.85 0.85 1"/>
    <light name="key" pos="0 0 2" dir="0 0 -1"/>
  </worldbody>
</mujoco>
""".strip()


def _prepare_freejoint_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    object_name: str,
    drop_height: float,
) -> None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_name)
    if body_id < 0:
        raise ValueError(f"Object body `{object_name}` not found")

    joint_id = int(model.body_jntadr[body_id])
    if joint_id < 0:
        raise ValueError(f"Body `{object_name}` has no joints")
    if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"Body `{object_name}` must have a freejoint for drop testing")

    qpos_adr = int(model.jnt_qposadr[joint_id])
    qvel_adr = int(model.jnt_dofadr[joint_id])

    data.qpos[qpos_adr : qpos_adr + 3] = np.array([0.0, 0.0, drop_height])
    data.qpos[qpos_adr + 3 : qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[qvel_adr : qvel_adr + 6] = 0.0

    mujoco.mj_forward(model, data)


def _run_drop_for_object(
    *,
    library_root: Path,
    object_name: str,
    steps: int,
    timestep: float,
    drop_height: float,
    settle_window: int,
    settle_velocity: float,
    explosion_velocity: float,
) -> DropTestResult:
    object_xml_file = f"objects/{object_name}.xml"
    object_xml_path = library_root / object_xml_file
    if not object_xml_path.exists():
        return DropTestResult(
            object_name=object_name,
            passed=False,
            reason=f"Missing {object_xml_path}",
            max_speed=0.0,
            final_height=float("nan"),
        )

    scene_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=f"_drop_{object_name}.xml",
            dir=library_root,
            delete=False,
            encoding="utf-8",
        ) as temp_file:
            temp_file.write(_scene_xml(object_name, object_xml_file, timestep))
            scene_path = Path(temp_file.name)

        model = mujoco.MjModel.from_xml_path(str(scene_path))
        data = mujoco.MjData(model)

        _prepare_freejoint_state(
            model,
            data,
            object_name=object_name,
            drop_height=drop_height,
        )

        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_name)
        speed_window: deque[float] = deque(maxlen=settle_window)
        max_speed = 0.0

        for _ in range(steps):
            mujoco.mj_step(model, data)

            if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
                return DropTestResult(
                    object_name=object_name,
                    passed=False,
                    reason="Non-finite state detected",
                    max_speed=max_speed,
                    final_height=float(data.xpos[body_id, 2]),
                )

            speed = float(np.linalg.norm(data.qvel))
            max_speed = max(max_speed, speed)
            speed_window.append(speed)

            if speed > explosion_velocity:
                return DropTestResult(
                    object_name=object_name,
                    passed=False,
                    reason=f"Velocity spike (> {explosion_velocity:.2f} m/s)",
                    max_speed=max_speed,
                    final_height=float(data.xpos[body_id, 2]),
                )

        final_height = float(data.xpos[body_id, 2])
        if len(speed_window) < settle_window:
            return DropTestResult(
                object_name=object_name,
                passed=False,
                reason="Insufficient settle samples",
                max_speed=max_speed,
                final_height=final_height,
            )

        settled = max(speed_window) <= settle_velocity
        if not settled:
            return DropTestResult(
                object_name=object_name,
                passed=False,
                reason=f"Did not settle (window max speed {max(speed_window):.5f})",
                max_speed=max_speed,
                final_height=final_height,
            )

        return DropTestResult(
            object_name=object_name,
            passed=True,
            reason="stable",
            max_speed=max_speed,
            final_height=final_height,
        )
    finally:
        if scene_path is not None and scene_path.exists():
            os.remove(scene_path)


def run_drop_tests(args: argparse.Namespace) -> int:
    library_root = args.library_root.resolve()
    objects_dir = library_root / "objects"
    if not objects_dir.exists():
        raise FileNotFoundError(f"Missing object include directory: {objects_dir}")

    object_names = _parse_objects(objects_dir, args.objects)
    if not object_names:
        raise ValueError("No objects selected for testing")

    results: list[DropTestResult] = []
    for object_name in object_names:
        LOGGER.info("Drop test: %s", object_name)
        result = _run_drop_for_object(
            library_root=library_root,
            object_name=object_name,
            steps=args.steps,
            timestep=args.timestep,
            drop_height=args.drop_height,
            settle_window=args.settle_window,
            settle_velocity=args.settle_velocity,
            explosion_velocity=args.explosion_velocity,
        )
        results.append(result)

    failed = [result for result in results if not result.passed]
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(
            f"[{status}] {result.object_name:24s} "
            f"max_speed={result.max_speed:8.4f} "
            f"final_z={result.final_height:7.4f} "
            f"reason={result.reason}"
        )

    print(f"\nSummary: {len(results) - len(failed)} passed, {len(failed)} failed")
    return 1 if failed else 0


def make_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Load generated object MJCF files and verify they settle on a plane "
            "without unstable state explosions."
        )
    )
    parser.add_argument(
        "--library-root",
        type=Path,
        default=Path("examples/ycb_hope_library"),
        help="Library root containing objects/ and assets/.",
    )
    parser.add_argument(
        "--objects",
        type=str,
        default="all",
        help="Comma-separated object names to test, or `all`.",
    )
    parser.add_argument("--steps", type=int, default=3000, help="Simulation steps per object.")
    parser.add_argument(
        "--timestep",
        type=float,
        default=0.002,
        help="Simulation timestep in seconds.",
    )
    parser.add_argument(
        "--drop-height",
        type=float,
        default=0.25,
        help="Initial Z height (m) for each object.",
    )
    parser.add_argument(
        "--settle-window",
        type=int,
        default=400,
        help="Number of final steps used to evaluate settling.",
    )
    parser.add_argument(
        "--settle-velocity",
        type=float,
        default=0.05,
        help="Max allowable speed norm in settle window.",
    )
    parser.add_argument(
        "--explosion-velocity",
        type=float,
        default=25.0,
        help="Fail if speed norm exceeds this threshold.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    try:
        return run_drop_tests(args)
    except Exception as exc:
        LOGGER.exception("Drop test failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

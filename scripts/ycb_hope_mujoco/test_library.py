"""Validate YCB MuJoCo object library stability.

Outputs:
- reports/ycb_validation.json

Validation layers:
- Layer A: all-object randomized drop-and-settle tests.
- Layer B: optional scripted grasp/release cycles in an xArm+LEAP scene.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class ValidationRow:
    object_id: str
    resting_pass: bool
    settle_time_s: float | None
    max_penetration_m: float
    nan_detected: bool
    grasp_pass: bool | None
    notes: str


def _load_config(config_path: Path) -> list[dict[str, object]]:
    raw = config_path.read_text(encoding="utf-8")
    payload = json.loads(raw)
    if not isinstance(payload, list):
        raise ValueError(f"Expected list in {config_path}")
    return payload


def _random_quaternion(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return q


def _drop_scene_xml(object_xml_file: str, timestep: float) -> str:
    return f"""
<mujoco model="ycb_drop_scene">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="{timestep:.6f}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="3">
    <flag multiccd="enable"/>
  </option>
  <include file="{object_xml_file}"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="0.8 0.01 0.001" condim="3"
      solref="0.008 1" solimp="0.97 0.995 0.001" margin="0.001" gap="0" priority="1"/>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
  </worldbody>
</mujoco>
""".strip()


def _prepare_drop_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    object_id: str,
    rng: np.random.Generator,
    drop_height: float,
) -> tuple[int, int, int]:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_id)
    if body_id < 0:
        raise ValueError(f"Body `{object_id}` not found")

    joint_id = int(model.body_jntadr[body_id])
    if joint_id < 0 or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"Body `{object_id}` must expose a freejoint")

    qpos_adr = int(model.jnt_qposadr[joint_id])
    qvel_adr = int(model.jnt_dofadr[joint_id])

    xy = rng.uniform(-0.06, 0.06, size=2)
    quat = _random_quaternion(rng)

    data.qpos[qpos_adr : qpos_adr + 3] = np.array([xy[0], xy[1], drop_height])
    data.qpos[qpos_adr + 3 : qpos_adr + 7] = quat
    data.qvel[qvel_adr : qvel_adr + 6] = 0.0
    mujoco.mj_forward(model, data)

    floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    object_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{object_id}_collision_geom")
    return qvel_adr, floor_geom, object_geom


def _run_drop_trials(
    *,
    object_id: str,
    object_xml_path: Path,
    trials: int,
    steps: int,
    timestep: float,
    drop_height: float,
    settle_speed: float,
    settle_window: int,
    explosion_speed: float,
    penetration_limit: float,
    min_trial_pass_rate: float,
    rng: np.random.Generator,
) -> tuple[bool, float | None, float, bool, str]:
    scene_path: Path | None = None

    pass_count = 0
    settle_times: list[float] = []
    max_pen_overall = 0.0
    any_nan = False
    reasons: list[str] = []

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=f"_drop_{object_id}.xml",
            delete=False,
            encoding="utf-8",
        ) as temp_file:
            object_xml_file = str(object_xml_path)
            temp_file.write(_drop_scene_xml(object_xml_file, timestep))
            scene_path = Path(temp_file.name)

        model = mujoco.MjModel.from_xml_path(str(scene_path))

        for trial_index in range(trials):
            data = mujoco.MjData(model)
            qvel_adr, floor_geom, object_geom = _prepare_drop_state(
                model,
                data,
                object_id=object_id,
                rng=rng,
                drop_height=drop_height,
            )

            settled_counter = 0
            settled_time: float | None = None
            trial_max_pen = 0.0
            post_settle_pen = 0.0
            trial_failed = False

            for step_index in range(steps):
                mujoco.mj_step(model, data)

                if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
                    any_nan = True
                    trial_failed = True
                    reasons.append(f"trial {trial_index}: non-finite state")
                    break

                object_speed = float(np.linalg.norm(data.qvel[qvel_adr : qvel_adr + 6]))
                if object_speed > explosion_speed:
                    trial_failed = True
                    reasons.append(f"trial {trial_index}: speed spike {object_speed:.3f}")
                    break

                for contact_index in range(data.ncon):
                    contact = data.contact[contact_index]
                    pair_is_floor_object = (
                        (contact.geom1 == floor_geom and contact.geom2 == object_geom)
                        or (contact.geom2 == floor_geom and contact.geom1 == object_geom)
                    )
                    if not pair_is_floor_object:
                        continue
                    if contact.dist < 0.0:
                        trial_max_pen = max(trial_max_pen, -float(contact.dist))

                if object_speed <= settle_speed:
                    settled_counter += 1
                else:
                    settled_counter = 0

                if settled_counter >= settle_window and settled_time is None:
                    settled_time = (step_index + 1) * timestep

                if settled_time is not None:
                    post_settle_pen = max(post_settle_pen, trial_max_pen)

            if settled_time is not None:
                max_pen_overall = max(max_pen_overall, post_settle_pen)
            else:
                max_pen_overall = max(max_pen_overall, trial_max_pen)

            if settled_time is None:
                trial_failed = True
                reasons.append(f"trial {trial_index}: did not settle")

            pen_to_check = post_settle_pen if settled_time is not None else trial_max_pen
            if pen_to_check > penetration_limit:
                trial_failed = True
                reasons.append(
                    f"trial {trial_index}: penetration {pen_to_check:.5f} m exceeds {penetration_limit:.5f} m"
                )

            if not trial_failed:
                pass_count += 1
                settle_times.append(settled_time)

        pass_rate = pass_count / float(trials)
        resting_pass = pass_rate >= min_trial_pass_rate and not any_nan
        settle_time_s = float(np.median(np.asarray(settle_times))) if settle_times else None
        if resting_pass:
            notes = f"stable ({pass_count}/{trials} trials)"
        else:
            prefix = f"stable-trial-rate {pass_count}/{trials} ({pass_rate:.0%}) below {min_trial_pass_rate:.0%}"
            details = "; ".join(dict.fromkeys(reasons))
            notes = prefix if not details else f"{prefix}; {details}"
        return resting_pass, settle_time_s, max_pen_overall, any_nan, notes
    finally:
        if scene_path is not None and scene_path.exists():
            os.remove(scene_path)


def _grasp_scene_xml(*, hand_xml: Path, object_xml: Path, timestep: float) -> str:
    return f"""
<mujoco model="xarm_leap_grasp_scene">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="{timestep:.6f}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="3">
    <flag multiccd="enable"/>
  </option>
  <include file="{Path('examples/ufactory_xarm7/scene.xml').resolve()}"/>
  <include file="{hand_xml.resolve()}"/>
  <include file="{object_xml.resolve()}"/>
</mujoco>
""".strip()


def _make_named_leap_xml(temp_dir: Path) -> Path:
    source = Path("examples/leap_hand/right_hand.xml").resolve()
    root = ET.fromstring(source.read_text(encoding="utf-8"))

    fingertip_bodies = {"fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip"}

    for body in root.findall(".//body"):
        body_name = body.attrib.get("name", "")
        if body_name not in fingertip_bodies:
            continue
        for geom in body.findall("geom"):
            if geom.attrib.get("class") == "collision":
                geom.attrib["name"] = f"grasp_{body_name}_collision"

    target = temp_dir / "right_hand_named.xml"
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target


def _run_grasp_layer(
    *,
    object_id: str,
    object_xml_path: Path,
    cycles: int,
    timestep: float,
    close_ctrl: float,
    open_ctrl: float,
) -> tuple[bool | None, str]:
    scene_path: Path | None = None
    temp_dir = Path(tempfile.mkdtemp(prefix="grasp_scene_"))

    try:
        hand_xml = _make_named_leap_xml(temp_dir)

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=f"_grasp_{object_id}.xml",
            delete=False,
            encoding="utf-8",
        ) as temp_file:
            temp_file.write(
                _grasp_scene_xml(
                    hand_xml=hand_xml,
                    object_xml=object_xml_path,
                    timestep=timestep,
                )
            )
            scene_path = Path(temp_file.name)

        model = mujoco.MjModel.from_xml_path(str(scene_path))
        data = mujoco.MjData(model)

        object_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_id)
        if object_body < 0:
            return None, "grasp layer skipped: object body missing in composed scene"

        joint_id = int(model.body_jntadr[object_body])
        if joint_id < 0 or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
            return None, "grasp layer skipped: object freejoint missing"

        qpos_adr = int(model.jnt_qposadr[joint_id])
        qvel_adr = int(model.jnt_dofadr[joint_id])

        leap_actuator_ids = [
            i
            for i in range(model.nu)
            if model.actuator(i).name in {str(index) for index in range(16)}
        ]
        if not leap_actuator_ids:
            return None, "grasp layer skipped: LEAP actuators not found"

        fingertip_body_names = ["fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip"]
        fingertip_body_ids = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in fingertip_body_names
        }
        fingertip_body_ids.discard(-1)

        def set_object_pose() -> None:
            data.qpos[qpos_adr : qpos_adr + 3] = np.array([0.03, -0.035, 0.115])
            data.qpos[qpos_adr + 3 : qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
            data.qvel[qvel_adr : qvel_adr + 6] = 0.0
            mujoco.mj_forward(model, data)

        cycle_success = 0
        for _ in range(cycles):
            set_object_pose()

            # Open phase
            data.ctrl[:] = 0.0
            for actuator_id in leap_actuator_ids:
                data.ctrl[actuator_id] = open_ctrl
            for _ in range(120):
                mujoco.mj_step(model, data)

            # Close + hold phase
            contact_seen = False
            for actuator_id in leap_actuator_ids:
                data.ctrl[actuator_id] = close_ctrl
            hold_heights: list[float] = []
            for _ in range(240):
                mujoco.mj_step(model, data)
                hold_heights.append(float(data.xpos[object_body, 2]))
                for contact_index in range(data.ncon):
                    contact = data.contact[contact_index]
                    body1 = int(model.geom_bodyid[contact.geom1])
                    body2 = int(model.geom_bodyid[contact.geom2])
                    if (body1 in fingertip_body_ids and body2 == object_body) or (
                        body2 in fingertip_body_ids and body1 == object_body
                    ):
                        contact_seen = True

            # Release phase
            for actuator_id in leap_actuator_ids:
                data.ctrl[actuator_id] = open_ctrl
            release_heights: list[float] = []
            for _ in range(240):
                mujoco.mj_step(model, data)
                release_heights.append(float(data.xpos[object_body, 2]))

            if not hold_heights or not release_heights:
                continue

            hold_peak = max(hold_heights)
            release_end = release_heights[-1]
            if contact_seen and hold_peak > 0.06 and release_end < hold_peak - 0.01:
                cycle_success += 1

        pass_rate = cycle_success / float(cycles)
        grasp_pass = pass_rate >= 0.90
        return grasp_pass, f"grasp cycles passed {cycle_success}/{cycles} ({pass_rate:.2%})"
    except Exception as exc:
        return None, f"grasp layer skipped: {exc}"
    finally:
        if scene_path is not None and scene_path.exists():
            os.remove(scene_path)
        if temp_dir.exists():
            shutil.rmtree(temp_dir)


def run_validation(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    rng = np.random.default_rng(args.seed)

    rows: list[ValidationRow] = []

    for entry in config:
        object_id = str(entry["object_id"])
        object_xml_path = (args.mjcf_root / f"{object_id}.xml").resolve()
        if not object_xml_path.exists():
            rows.append(
                ValidationRow(
                    object_id=object_id,
                    resting_pass=False,
                    settle_time_s=None,
                    max_penetration_m=0.0,
                    nan_detected=False,
                    grasp_pass=None,
                    notes=f"missing object XML: {object_xml_path}",
                )
            )
            continue

        # Compile test first.
        try:
            mujoco.MjModel.from_xml_path(str(object_xml_path))
        except Exception as exc:
            rows.append(
                ValidationRow(
                    object_id=object_id,
                    resting_pass=False,
                    settle_time_s=None,
                    max_penetration_m=0.0,
                    nan_detected=False,
                    grasp_pass=None,
                    notes=f"compile failed: {exc}",
                )
            )
            continue

        resting_pass, settle_time_s, max_pen, nan_detected, notes = _run_drop_trials(
            object_id=object_id,
            object_xml_path=object_xml_path,
            trials=args.trials,
            steps=args.steps,
            timestep=args.timestep,
            drop_height=args.drop_height,
            settle_speed=args.settle_speed,
            settle_window=args.settle_window,
            explosion_speed=args.explosion_speed,
            penetration_limit=args.penetration_limit,
            min_trial_pass_rate=args.min_trial_pass_rate,
            rng=rng,
        )

        grasp_pass: bool | None = None
        grasp_note = "grasp layer skipped"
        if args.run_grasp_layer and resting_pass:
            grasp_pass, grasp_note = _run_grasp_layer(
                object_id=object_id,
                object_xml_path=object_xml_path,
                cycles=args.grasp_cycles,
                timestep=args.timestep,
                close_ctrl=args.grasp_close_ctrl,
                open_ctrl=args.grasp_open_ctrl,
            )

        if grasp_pass is None:
            combined_notes = notes if not args.run_grasp_layer else f"{notes}; {grasp_note}"
        else:
            combined_notes = f"{notes}; {grasp_note}"

        rows.append(
            ValidationRow(
                object_id=object_id,
                resting_pass=resting_pass,
                settle_time_s=settle_time_s,
                max_penetration_m=max_pen,
                nan_detected=nan_detected,
                grasp_pass=grasp_pass,
                notes=combined_notes,
            )
        )

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps([asdict(row) for row in rows], indent=2), encoding="utf-8")

    resting_ok = sum(1 for row in rows if row.resting_pass)
    grasp_attempted = [row for row in rows if row.grasp_pass is not None]
    grasp_ok = sum(1 for row in grasp_attempted if row.grasp_pass)

    print(f"Validation report written: {args.report_out}")
    print(f"Resting pass: {resting_ok}/{len(rows)}")
    if grasp_attempted:
        print(f"Grasp pass: {grasp_ok}/{len(grasp_attempted)}")
    else:
        print("Grasp pass: not attempted")

    return 0 if resting_ok == len(rows) else 1


def make_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate YCB object MJCFs with all-object drop tests and optional grasp/release cycles."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("config/ycb_objects.yaml"))
    parser.add_argument("--mjcf-root", type=Path, default=Path("mjcf/objects/ycb"))
    parser.add_argument("--report-out", type=Path, default=Path("reports/ycb_validation.json"))

    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--timestep", type=float, default=0.002)
    parser.add_argument("--drop-height", type=float, default=0.12)
    parser.add_argument("--settle-speed", type=float, default=0.08)
    parser.add_argument("--settle-window", type=int, default=200)
    parser.add_argument("--explosion-speed", type=float, default=25.0)
    parser.add_argument("--penetration-limit", type=float, default=0.002)
    parser.add_argument(
        "--min-trial-pass-rate",
        type=float,
        default=0.8,
        help="Minimum fraction of successful drop trials required for resting_pass.",
    )

    parser.add_argument("--run-grasp-layer", action="store_true")
    parser.add_argument("--grasp-cycles", type=int, default=20)
    parser.add_argument("--grasp-open-ctrl", type=float, default=0.0)
    parser.add_argument("--grasp-close-ctrl", type=float, default=1.2)

    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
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
        return run_validation(args)
    except Exception as exc:
        LOGGER.exception("Validation failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

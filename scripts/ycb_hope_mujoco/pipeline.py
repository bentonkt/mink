"""Build a YCB-focused MuJoCo object pipeline with stable-resting defaults.

Outputs (defaults):
- data/ycb/raw
- data/ycb/processed
- config/ycb_objects.yaml
- mjcf/objects/ycb/*.xml
- mjcf/objects/ycb/library.xml

This pipeline keeps raw downloads untouched, normalizes meshes for MuJoCo, assigns
physically-reasonable mass, and relies on MuJoCo compiler inertia inference via
`inertiafromgeom=true` + `exactmeshinertia=true`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh

from .ycb_masses import canonicalize_ycb_name, lookup_ycb_mass_kg

LOGGER = logging.getLogger(__name__)

YCB_BASE_URL = "https://ycb-benchmarks.s3.amazonaws.com/data/"
YCB_INDEX_URL = "https://ycb-benchmarks.s3.amazonaws.com/index.html"
YCB_TOOLS_REPO = "https://github.com/sea-bass/ycb-tools.git"

MESH_SUFFIXES = (".obj", ".ply", ".stl", ".off")

COLLISION_DEFAULTS = {
    "condim": "3",
    "friction": "0.8 0.01 0.001",
    "solref": "0.008 1",
    "solimp": "0.97 0.995 0.001",
    "margin": "0.001",
    "gap": "0",
    "priority": "1",
}

GRASP_PAIR_DEFAULTS = {
    "condim": "6",
    "friction": "1.4 0.02 0.002",
    "solref": "0.008 1",
    "solimp": "0.95 0.995 0.001",
}


def _supports_exactmeshinertia() -> bool:
    try:
        mujoco = importlib.import_module("mujoco")
    except Exception:
        # If MuJoCo is unavailable in this environment, preserve requested XML.
        return True

    xml = """
<mujoco model="probe">
  <compiler exactmeshinertia="true"/>
  <worldbody/>
</mujoco>
""".strip()
    try:
        mujoco.MjModel.from_xml_string(xml)
    except Exception:
        return False
    return True


@dataclass(slots=True)
class BuiltObject:
    object_id: str
    name: str
    visual_mesh: str
    collision_mesh: str
    scale: float
    mass_kg: float
    inertia_mode: str
    contact_class: str
    pose_offset: list[float]
    status: str
    source_mesh: str
    bbox_extents_m: list[float]
    implied_density_kg_m3: float
    notes: list[str]


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _format_scalar(value: float) -> str:
    return f"{value:.10g}"


def _write_xml(path: Path, root: ET.Element) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _safe_extract_tgz(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:gz") as tar:
        destination_real = destination.resolve()
        for member in tar.getmembers():
            member_path = (destination / member.name).resolve()
            if destination_real not in member_path.parents and member_path != destination_real:
                raise ValueError(f"Unsafe archive member: {member.name}")
        tar.extractall(destination)


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading %s -> %s", url, destination)
    with urllib.request.urlopen(url, timeout=120.0) as response:
        destination.write_bytes(response.read())


def _fetch_all_ycb_processed_objects() -> list[str]:
    with urllib.request.urlopen(YCB_INDEX_URL, timeout=30.0) as response:
        html = response.read().decode("utf-8", errors="ignore")

    pattern = re.compile(
        r"data/berkeley/([^/]+)/\1_berkeley_meshes\.tgz",
        flags=re.IGNORECASE,
    )
    names = sorted({canonicalize_ycb_name(match.group(1)) for match in pattern.finditer(html)})
    if not names:
        raise RuntimeError("Could not parse processed object list from YCB index page")
    return names


def _resolve_ycb_objects(spec: str, *, allow_network: bool) -> list[str]:
    token = spec.strip().lower()
    if token in {"", "none"}:
        return []
    if token == "all":
        if not allow_network:
            raise ValueError("`--ycb-objects all` requires network for remote index lookup")
        return _fetch_all_ycb_processed_objects()
    return sorted({canonicalize_ycb_name(name) for name in _parse_csv(spec)})


def _ycb_processed_url(object_name: str) -> str:
    return f"{YCB_BASE_URL}berkeley/{object_name}/{object_name}_berkeley_meshes.tgz"


def _download_ycb_s3(
    object_names: list[str],
    *,
    archive_root: Path,
    extracted_root: Path,
    force_download: bool,
) -> None:
    archive_root.mkdir(parents=True, exist_ok=True)
    extracted_root.mkdir(parents=True, exist_ok=True)

    for object_name in object_names:
        archive_path = archive_root / f"{object_name}_berkeley_meshes.tgz"
        extract_dir = extracted_root / object_name

        if force_download or not archive_path.exists():
            _download_file(_ycb_processed_url(object_name), archive_path)

        if force_download and extract_dir.exists():
            shutil.rmtree(extract_dir)

        if extract_dir.exists() and any(extract_dir.iterdir()):
            continue

        LOGGER.info("Extracting %s", archive_path)
        _safe_extract_tgz(archive_path, extract_dir)


def _try_ycb_tools_download(raw_root: Path, *, cache_root: Path, force_download: bool) -> bool:
    """Try downloading with sea-bass/ycb-tools.

    Returns True if command execution looked successful, False if we should fallback.
    """
    repo_dir = cache_root / "ycb-tools"
    if force_download and repo_dir.exists():
        shutil.rmtree(repo_dir)

    if not repo_dir.exists():
        clone = subprocess.run(
            ["git", "clone", YCB_TOOLS_REPO, str(repo_dir)],
            check=False,
            capture_output=True,
            text=True,
        )
        if clone.returncode != 0:
            LOGGER.warning("ycb-tools clone failed: %s", clone.stderr.strip())
            return False

    script = repo_dir / "download_ycb_dataset.py"
    if not script.exists():
        LOGGER.warning("ycb-tools downloader missing: %s", script)
        return False

    raw_root.mkdir(parents=True, exist_ok=True)

    # Different forks of this script use slightly different flags.
    attempts = [
        ["python", str(script)],
        ["python", str(script), "--output-directory", str(raw_root)],
        [
            "python",
            str(script),
            "--output-directory",
            str(raw_root),
            "--objects-to-download",
            "all",
        ],
    ]

    for command in attempts:
        LOGGER.info("Trying ycb-tools downloader: %s", " ".join(command))
        proc = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            cwd=raw_root,
        )
        if proc.returncode == 0:
            return True
        LOGGER.warning("ycb-tools attempt failed (%s): %s", proc.returncode, proc.stderr.strip())

    return False


def _load_single_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, process=False, force="mesh", maintain_order=True)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError(f"No geometry found in scene file {path}")
        mesh = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise TypeError(f"Unsupported mesh type for {path}: {type(loaded)!r}")

    mesh = mesh.copy()
    mesh.remove_unreferenced_vertices()
    return mesh


def _choose_best_visual_mesh(root: Path) -> Path:
    candidates = [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in MESH_SUFFIXES]
    if not candidates:
        raise FileNotFoundError(f"No mesh files found under {root}")

    preferred_rel_paths = [
        Path("google_16k/textured.obj"),
        Path("google_16k/nontextured.stl"),
        Path("google_16k/nontextured.ply"),
        Path("google_64k/textured.obj"),
        Path("google_64k/nontextured.stl"),
        Path("poisson/textured.obj"),
        Path("poisson/nontextured.stl"),
        Path("poisson/nontextured.ply"),
        Path("tsdf/textured.obj"),
        Path("tsdf/nontextured.stl"),
        Path("tsdf/nontextured.ply"),
    ]
    for relative in preferred_rel_paths:
        candidate = root / relative
        if candidate.exists() and candidate.is_file():
            return candidate

    def rank(path: Path) -> tuple[int, int, str]:
        name = path.name.lower()
        stem = path.stem.lower()
        path_str = str(path).lower()
        google_bonus = int("google_16k" in path_str) * 3 + int("google_64k" in path_str) * 2
        poisson_bonus = int("/poisson/" in path_str)
        tsdf_penalty = -int("/tsdf/" in path_str)
        textured_bonus = int("textured" in name or "texture" in name)
        visual_bonus = int("visual" in stem)
        ext_bonus = int(path.suffix.lower() == ".obj")
        return (google_bonus + poisson_bonus + tsdf_penalty + textured_bonus, visual_bonus + ext_bonus, str(path))

    shortlist = sorted(candidates, key=rank, reverse=True)[:8]
    scored: list[tuple[int, Path]] = []
    for path in shortlist:
        try:
            mesh = _load_single_mesh(path)
            scored.append((len(mesh.faces), path))
        except Exception:
            continue

    if scored:
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[0][1]

    return sorted(shortlist)[0]


def _unit_scale(unit: str, mesh: trimesh.Trimesh) -> float:
    if unit == "m":
        return 1.0
    if unit == "cm":
        return 0.01
    if unit == "mm":
        return 0.001

    extents = _safe_extents(mesh)
    max_extent = float(np.max(extents))
    if max_extent > 10.0:
        return 0.001
    if max_extent > 1.5:
        return 0.01
    return 1.0


def _rotation_to_z_up(source_up_axis: str) -> np.ndarray:
    if source_up_axis == "z":
        return np.eye(4)
    if source_up_axis == "y":
        # y-up -> z-up
        return trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])
    if source_up_axis == "x":
        # x-up -> z-up
        return trimesh.transformations.rotation_matrix(-np.pi / 2.0, [0.0, 1.0, 0.0])
    return np.eye(4)


def _guess_source_up_axis(mesh: trimesh.Trimesh) -> str:
    extents = _safe_extents(mesh)
    axis = int(np.argmax(extents))
    return ("x", "y", "z")[axis]


def _center_at_com(mesh: trimesh.Trimesh) -> None:
    center_mass = np.asarray(mesh.center_mass, dtype=np.float64)
    if not np.all(np.isfinite(center_mass)):
        center_mass = np.asarray(mesh.centroid, dtype=np.float64)
    mesh.apply_translation(-center_mass)


def _mesh_volume(mesh: trimesh.Trimesh) -> float:
    solid = mesh if mesh.is_volume and mesh.volume > 0 else mesh.convex_hull
    volume = abs(float(solid.volume))
    if volume > 0.0:
        return volume
    bbox = np.asarray(solid.bounding_box.extents, dtype=np.float64)
    return float(np.prod(np.maximum(bbox, 1e-6)))


def _safe_extents(mesh: trimesh.Trimesh) -> np.ndarray:
    extents = np.asarray(mesh.extents if mesh.extents is not None else [], dtype=np.float64)
    if extents.size == 3 and np.all(np.isfinite(extents)) and np.max(extents) > 0.0:
        return extents

    bounds = np.asarray(mesh.bounds if mesh.bounds is not None else [], dtype=np.float64)
    if bounds.shape == (2, 3):
        extents = bounds[1] - bounds[0]
        if np.all(np.isfinite(extents)) and np.max(extents) > 0.0:
            return extents

    return np.full(3, 1e-6, dtype=np.float64)


def _placeholder_mesh() -> trimesh.Trimesh:
    return trimesh.creation.box(extents=np.array([0.02, 0.02, 0.02], dtype=np.float64))


def _ensure_nonempty_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    if mesh.vertices is None or len(mesh.vertices) == 0 or mesh.faces is None or len(mesh.faces) == 0:
        return _placeholder_mesh()
    return mesh


def _load_json_map(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    mapped: dict[str, float] = {}
    for key, value in payload.items():
        mapped[canonicalize_ycb_name(str(key))] = float(value)
    return mapped


def _resolve_extracted_root(object_root: Path) -> Path:
    nested = object_root / object_root.name
    if nested.exists() and nested.is_dir():
        return nested
    return object_root


def _discover_object_roots(search_roots: list[Path], object_names: list[str]) -> dict[str, Path]:
    resolved: dict[str, Path] = {}

    for root in search_roots:
        if not root.exists() or not root.is_dir():
            continue
        preferred = root / "extracted"
        for object_name in object_names:
            if object_name in resolved:
                continue
            direct = root / object_name
            if direct.exists() and direct.is_dir():
                resolved[object_name] = _resolve_extracted_root(direct)
                continue
            candidate = preferred / object_name
            if candidate.exists() and candidate.is_dir():
                resolved[object_name] = _resolve_extracted_root(candidate)

    # Fallback recursive search if needed (e.g. ycb-tools layout).
    missing = [name for name in object_names if name not in resolved]
    if missing:
        by_name = {name: canonicalize_ycb_name(name) for name in missing}
        for root in search_roots:
            if not root.exists() or not root.is_dir():
                continue
            for path in root.rglob("*"):
                if not path.is_dir():
                    continue
                key = canonicalize_ycb_name(path.name)
                for object_name, canonical in by_name.items():
                    if key == canonical and object_name not in resolved:
                        resolved[object_name] = path

    return resolved


def _discover_local_object_names(search_roots: list[Path]) -> list[str]:
    names: set[str] = set()
    for root in search_roots:
        if not root.exists() or not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_dir():
                continue
            token = canonicalize_ycb_name(path.name)
            if re.match(r"^[0-9]{3}_[a-z0-9_]+$", token):
                names.add(token)
    return sorted(names)


def _export_meshes(mesh: trimesh.Trimesh, object_dir: Path) -> tuple[Path, Path]:
    if object_dir.exists():
        shutil.rmtree(object_dir)
    object_dir.mkdir(parents=True, exist_ok=True)

    visual_path = object_dir / "visual.obj"
    collision_path = object_dir / "collision.obj"

    mesh = _ensure_nonempty_mesh(mesh)
    mesh.export(visual_path)

    try:
        collision_mesh = mesh.convex_hull
    except Exception:
        collision_mesh = trimesh.creation.box(extents=np.maximum(_safe_extents(mesh), 1e-4))
    collision_mesh.export(collision_path)
    return visual_path, collision_path


def _validate_scale_and_density(
    *,
    bbox_extents_m: np.ndarray,
    implied_density: float,
    tabletop_min_extent: float,
    tabletop_max_extent: float,
    min_density: float,
    max_density: float,
) -> tuple[str, list[str]]:
    notes: list[str] = []
    status = "ready"

    max_extent = float(np.max(bbox_extents_m))
    min_extent = float(np.min(bbox_extents_m))

    if min_extent < tabletop_min_extent or max_extent > tabletop_max_extent:
        status = "manual_review"
        notes.append(
            "bbox extent outside tabletop range "
            f"[{tabletop_min_extent:.3f}, {tabletop_max_extent:.3f}] m"
        )

    if implied_density < min_density or implied_density > max_density:
        status = "manual_review"
        notes.append(
            "implied density outside plausible range "
            f"[{min_density:.1f}, {max_density:.1f}] kg/m^3"
        )

    return status, notes


def _write_object_mjcf(mjcf_root: Path, built: BuiltObject, *, use_exactmeshinertia: bool) -> Path:
    xml_path = mjcf_root / f"{built.object_id}.xml"

    visual_path = Path(built.visual_mesh)
    collision_path = Path(built.collision_mesh)

    visual_class = f"{built.object_id}_visual"
    collision_class = f"{built.object_id}_collision"

    visual_rel = Path(os.path.relpath(visual_path, start=mjcf_root))
    collision_rel = Path(os.path.relpath(collision_path, start=mjcf_root))

    root = ET.Element("mujoco", attrib={"model": built.object_id})
    compiler_attrs = {"angle": "radian", "inertiafromgeom": "true"}
    if use_exactmeshinertia:
        compiler_attrs["exactmeshinertia"] = "true"
    ET.SubElement(root, "compiler", attrib=compiler_attrs)

    default = ET.SubElement(root, "default")
    ET.SubElement(
        ET.SubElement(default, "default", attrib={"class": visual_class}),
        "geom",
        attrib={"type": "mesh", "group": "2", "contype": "0", "conaffinity": "0", "density": "0"},
    )
    local_collision_default = ET.SubElement(default, "default", attrib={"class": collision_class})
    local_collision_geom = ET.SubElement(local_collision_default, "geom", attrib={"type": "mesh", "group": "3"})
    for key, value in COLLISION_DEFAULTS.items():
        local_collision_geom.set(key, value)

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "mesh",
        attrib={"name": f"{built.object_id}_visual_mesh", "file": str(visual_rel)},
    )
    ET.SubElement(
        asset,
        "mesh",
        attrib={"name": f"{built.object_id}_collision_mesh", "file": str(collision_rel)},
    )

    worldbody = ET.SubElement(root, "worldbody")
    body = ET.SubElement(worldbody, "body", attrib={"name": built.object_id, "pos": "0 0 0"})
    ET.SubElement(
        body,
        "joint",
        attrib={
            "name": f"{built.object_id}_freejoint",
            "type": "free",
            "damping": "0.1",
        },
    )

    ET.SubElement(
        body,
        "geom",
        attrib={
            "name": f"{built.object_id}_visual_geom",
            "class": visual_class,
            "type": "mesh",
            "mesh": f"{built.object_id}_visual_mesh",
            "contype": "0",
            "conaffinity": "0",
            "group": "2",
            "density": "0",
        },
    )

    collision_attrib = {
        "name": f"{built.object_id}_collision_geom",
        "class": collision_class,
        "type": "mesh",
        "mesh": f"{built.object_id}_collision_mesh",
        "group": "3",
        "mass": _format_scalar(built.mass_kg),
    }
    collision_attrib.update(COLLISION_DEFAULTS)
    ET.SubElement(body, "geom", attrib=collision_attrib)

    _write_xml(xml_path, root)
    return xml_path


def _write_registry_mjcf(mjcf_root: Path, objects: list[BuiltObject]) -> Path:
    registry_path = mjcf_root / "registry.xml"
    root = ET.Element("mujoco", attrib={"model": "ycb_registry"})

    custom = ET.SubElement(root, "custom")
    for obj in objects:
        ET.SubElement(
            custom,
            "numeric",
            attrib={
                "name": f"{obj.object_id}_mass_kg",
                "data": _format_scalar(obj.mass_kg),
            },
        )

    for obj in sorted(objects, key=lambda item: item.object_id):
        ET.SubElement(root, "include", attrib={"file": f"{obj.object_id}.xml"})

    _write_xml(registry_path, root)
    return registry_path


def _write_grasp_override_mjcf(mjcf_root: Path, objects: list[BuiltObject], finger_geoms: list[str]) -> Path:
    path = mjcf_root / "grasp_overrides.xml"
    root = ET.Element("mujoco", attrib={"model": "ycb_grasp_overrides"})
    contact = ET.SubElement(root, "contact")

    if not finger_geoms:
        comment = ET.Comment(
            " No finger geom names provided. Re-run pipeline with --finger-geoms "
            "to emit explicit pair overrides. "
        )
        contact.append(comment)
    else:
        for obj in objects:
            object_geom = f"{obj.object_id}_collision_geom"
            for finger_geom in finger_geoms:
                pair_attrib = {
                    "geom1": finger_geom,
                    "geom2": object_geom,
                }
                pair_attrib.update(GRASP_PAIR_DEFAULTS)
                ET.SubElement(contact, "pair", attrib=pair_attrib)

    _write_xml(path, root)
    return path


def _write_library_mjcf(mjcf_root: Path, objects: list[BuiltObject], *, use_exactmeshinertia: bool) -> Path:
    library_path = mjcf_root / "library.xml"
    root = ET.Element("mujoco", attrib={"model": "ycb_library"})

    compiler_attrs = {"angle": "radian", "inertiafromgeom": "true"}
    if use_exactmeshinertia:
        compiler_attrs["exactmeshinertia"] = "true"
    ET.SubElement(root, "compiler", attrib=compiler_attrs)

    option = ET.SubElement(
        root,
        "option",
        attrib={
            "integrator": "implicitfast",
            "cone": "elliptic",
            "noslip_iterations": "3",
            "impratio": "10",
            "timestep": "0.002",
        },
    )
    ET.SubElement(option, "flag", attrib={"multiccd": "enable"})

    default = ET.SubElement(root, "default")
    ET.SubElement(
        ET.SubElement(default, "default", attrib={"class": "ycb_visual"}),
        "geom",
        attrib={"type": "mesh", "group": "2", "contype": "0", "conaffinity": "0", "density": "0"},
    )

    collision_default = ET.SubElement(default, "default", attrib={"class": "ycb_collision"})
    collision_geom = ET.SubElement(collision_default, "geom", attrib={"type": "mesh", "group": "3"})
    for key, value in COLLISION_DEFAULTS.items():
        collision_geom.set(key, value)

    for obj in sorted(objects, key=lambda item: item.object_id):
        ET.SubElement(root, "include", attrib={"file": f"{obj.object_id}.xml"})

    _write_xml(library_path, root)
    return library_path


def _write_config_yaml(path: Path, objects: list[BuiltObject]) -> None:
    """Write JSON-as-YAML to avoid external YAML dependencies.

    JSON is valid YAML 1.2 and keeps this script dependency-light.
    """
    payload = [
        {
            "object_id": obj.object_id,
            "name": obj.name,
            "visual_mesh": obj.visual_mesh,
            "collision_mesh": obj.collision_mesh,
            "scale": obj.scale,
            "mass_kg": obj.mass_kg,
            "inertia_mode": obj.inertia_mode,
            "contact_class": obj.contact_class,
            "pose_offset": obj.pose_offset,
            "status": obj.status,
            "source_mesh": obj.source_mesh,
            "bbox_extents_m": obj.bbox_extents_m,
            "implied_density_kg_m3": obj.implied_density_kg_m3,
            "notes": obj.notes,
        }
        for obj in objects
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")


def _build_objects(args: argparse.Namespace, object_roots: dict[str, Path]) -> list[BuiltObject]:
    mass_overrides = _load_json_map(args.mass_overrides)

    built_objects: list[BuiltObject] = []
    for object_id in sorted(object_roots):
        source_root = object_roots[object_id]
        source_mesh = _choose_best_visual_mesh(source_root)
        status_notes: list[str] = []
        status_override: str | None = None

        try:
            mesh = _load_single_mesh(source_mesh)
            mesh = _ensure_nonempty_mesh(mesh)
            scale = _unit_scale(args.source_unit, mesh)
            mesh.apply_scale(scale)

            source_up_axis = args.source_up_axis
            if source_up_axis == "auto":
                source_up_axis = _guess_source_up_axis(mesh)
            mesh.apply_transform(_rotation_to_z_up(source_up_axis))

            _center_at_com(mesh)
            mesh = _ensure_nonempty_mesh(mesh)
        except Exception as exc:
            LOGGER.warning("Falling back to placeholder mesh for %s: %s", object_id, exc)
            mesh = _placeholder_mesh()
            scale = 1.0
            status_override = "manual_review"
            status_notes.append(f"placeholder mesh used: {exc}")

        object_dir = args.processed_root / object_id
        visual_path, collision_path = _export_meshes(mesh, object_dir)

        volume = _mesh_volume(mesh)
        mass = mass_overrides.get(object_id)
        if mass is None:
            mass = lookup_ycb_mass_kg(object_id)
        if mass is None:
            mass = max(args.fallback_density * volume, 1e-4)

        implied_density = float(mass) / max(volume, 1e-12)
        bbox_extents = _safe_extents(mesh)
        status, notes = _validate_scale_and_density(
            bbox_extents_m=bbox_extents,
            implied_density=implied_density,
            tabletop_min_extent=args.tabletop_min_extent,
            tabletop_max_extent=args.tabletop_max_extent,
            min_density=args.min_density,
            max_density=args.max_density,
        )
        if status_override is not None:
            status = status_override
        notes = status_notes + notes

        built_objects.append(
            BuiltObject(
                object_id=object_id,
                name=object_id,
                visual_mesh=str(visual_path),
                collision_mesh=str(collision_path),
                scale=float(scale),
                mass_kg=float(mass),
                inertia_mode="auto_from_geom",
                contact_class="ycb_collision",
                pose_offset=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                status=status,
                source_mesh=str(source_mesh),
                bbox_extents_m=bbox_extents.tolist(),
                implied_density_kg_m3=float(implied_density),
                notes=notes,
            )
        )

    return built_objects


def build_library(args: argparse.Namespace) -> int:
    args.raw_root.mkdir(parents=True, exist_ok=True)
    args.processed_root.mkdir(parents=True, exist_ok=True)
    args.mjcf_root.mkdir(parents=True, exist_ok=True)

    search_roots = [
        args.raw_root,
        args.raw_root / "models" / "ycb",
        args.cache_root / "ycb-tools" / "models" / "ycb",
        Path.cwd() / "models" / "ycb",
    ]
    deduped_search_roots: list[Path] = []
    seen_roots: set[Path] = set()
    for root in search_roots:
        resolved_root = root.resolve()
        if resolved_root in seen_roots:
            continue
        seen_roots.add(resolved_root)
        deduped_search_roots.append(root)

    allow_network = not args.skip_download
    if args.ycb_objects.strip().lower() == "all" and args.skip_download:
        object_names = _discover_local_object_names(deduped_search_roots)
        if not object_names:
            raise ValueError(
                "`--ycb-objects all --skip-download` requested, but no local YCB object directories were found."
            )
    else:
        object_names = _resolve_ycb_objects(args.ycb_objects, allow_network=allow_network)

    downloaded_with_ycb_tools = False
    if object_names and not args.skip_download:
        downloaded_with_ycb_tools = False
        if args.download_method == "ycb-tools":
            downloaded_with_ycb_tools = _try_ycb_tools_download(
                args.raw_root,
                cache_root=args.cache_root,
                force_download=args.force_download,
            )

        if args.download_method == "s3" or (args.download_method == "ycb-tools" and not downloaded_with_ycb_tools):
            LOGGER.info("Using YCB S3 processed download path")
            _download_ycb_s3(
                object_names,
                archive_root=args.raw_root / "archives",
                extracted_root=args.raw_root / "extracted",
                force_download=args.force_download,
            )

    object_roots = _discover_object_roots(deduped_search_roots, object_names)

    # ycb-tools may succeed but still place outputs in an unexpected layout.
    if (
        not object_roots
        and object_names
        and not args.skip_download
        and args.download_method == "ycb-tools"
    ):
        LOGGER.warning(
            "No meshes discovered after ycb-tools run; falling back to direct YCB S3 processed archives."
        )
        _download_ycb_s3(
            object_names,
            archive_root=args.raw_root / "archives",
            extracted_root=args.raw_root / "extracted",
            force_download=False,
        )
        object_roots = _discover_object_roots(deduped_search_roots, object_names)
    missing = sorted(set(object_names) - set(object_roots))
    if missing:
        LOGGER.warning("Missing raw data for %d objects (first 10: %s)", len(missing), ", ".join(missing[:10]))

    if not object_roots:
        raise ValueError(
            "No YCB object meshes discovered. Check data/ycb/raw or rerun without --skip-download."
        )

    built_objects = _build_objects(args, object_roots)
    use_exactmeshinertia = args.exactmeshinertia and _supports_exactmeshinertia()
    if args.exactmeshinertia and not use_exactmeshinertia:
        LOGGER.warning(
            "MuJoCo runtime does not support compiler attribute exactmeshinertia; "
            "falling back to inertiafromgeom only."
        )

    for built in built_objects:
        _write_object_mjcf(
            args.mjcf_root,
            built,
            use_exactmeshinertia=use_exactmeshinertia,
        )

    library_xml = _write_library_mjcf(
        args.mjcf_root,
        built_objects,
        use_exactmeshinertia=use_exactmeshinertia,
    )
    registry_xml = _write_registry_mjcf(args.mjcf_root, built_objects)
    grasp_xml = _write_grasp_override_mjcf(args.mjcf_root, built_objects, args.finger_geoms)
    _write_config_yaml(args.config_out, built_objects)

    metadata_out = args.config_out.with_name("ycb_objects_full_metadata.json")
    metadata_out.write_text(json.dumps([asdict(obj) for obj in built_objects], indent=2), encoding="utf-8")

    LOGGER.info("Built %d objects", len(built_objects))
    LOGGER.info("Config: %s", args.config_out)
    LOGGER.info("Library MJCF: %s", library_xml)
    LOGGER.info("Registry MJCF: %s", registry_xml)
    LOGGER.info("Grasp Overrides: %s", grasp_xml)
    LOGGER.info("Metadata: %s", metadata_out)
    return 0


def make_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a full YCB MuJoCo object library with canonical paths, auto inertia from geometry, "
            "stable-first contact defaults, and generated MJCF includes."
        )
    )

    parser.add_argument("--raw-root", type=Path, default=Path("data/ycb/raw"))
    parser.add_argument("--processed-root", type=Path, default=Path("data/ycb/processed"))
    parser.add_argument("--config-out", type=Path, default=Path("config/ycb_objects.yaml"))
    parser.add_argument("--mjcf-root", type=Path, default=Path("mjcf/objects/ycb"))
    parser.add_argument("--cache-root", type=Path, default=Path(".cache/ycb_mujoco"))

    parser.add_argument(
        "--ycb-objects",
        type=str,
        default="all",
        help="`all`, `none`, or comma-separated canonical IDs (e.g. 002_master_chef_can).",
    )
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--download-method",
        choices=("ycb-tools", "s3"),
        default="ycb-tools",
        help="Try ycb-tools first (default) or use direct YCB S3 processed archives.",
    )

    parser.add_argument("--mass-overrides", type=Path, default=None)

    parser.add_argument("--source-unit", choices=("auto", "m", "cm", "mm"), default="auto")
    parser.add_argument(
        "--source-up-axis",
        choices=("auto", "x", "y", "z"),
        default="auto",
        help="Rotate source meshes to canonical z-up.",
    )

    parser.add_argument("--fallback-density", type=float, default=1000.0)
    parser.add_argument("--tabletop-min-extent", type=float, default=0.015)
    parser.add_argument("--tabletop-max-extent", type=float, default=0.45)
    parser.add_argument("--min-density", type=float, default=100.0)
    parser.add_argument("--max-density", type=float, default=8000.0)

    parser.add_argument(
        "--finger-geoms",
        type=_parse_csv,
        default=[],
        help="Comma-separated fingertip geom names for explicit grasp pair override generation.",
    )

    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    parser.add_argument(
        "--exactmeshinertia",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Emit compiler attribute exactmeshinertia when supported by the local MuJoCo runtime.",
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
        return build_library(args)
    except Exception as exc:
        LOGGER.exception("Pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

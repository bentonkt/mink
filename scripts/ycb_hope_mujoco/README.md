# YCB MuJoCo Pipeline (Stable Resting First)

This module builds and validates a full YCB MuJoCo object library using the
layout and contracts from the Step 3 plan.

## Outputs

- `data/ycb/raw`
- `data/ycb/processed`
- `config/ycb_objects.yaml`
- `mjcf/objects/ycb/*.xml`
- `mjcf/objects/ycb/library.xml`
- `mjcf/objects/ycb/registry.xml`
- `mjcf/objects/ycb/grasp_overrides.xml`
- `reports/ycb_validation.json` (from validator)

## Build

```bash
python scripts/build_ycb_hope_library.py \
  --ycb-objects all
```

Notes:
- Default download method is `ycb-tools`, with automatic fallback to direct YCB
  S3 processed archives if needed.
- Raw data is preserved under `data/ycb/raw`.
- Inertia mode is compiler-based (`inertiafromgeom="true"` +
  `exactmeshinertia="true"`) with object mass set on collision geoms.

Useful flags:

- `--skip-download` to reuse existing raw meshes.
- `--download-method s3` to skip `ycb-tools` probing.
- `--mass-overrides path/to/masses.json` for per-object mass correction.
- `--finger-geoms geom_a,geom_b,...` to generate explicit grasp pair overrides
  in `mjcf/objects/ycb/grasp_overrides.xml`.

## Validate

```bash
python scripts/test_library.py
```

Useful validation flags:

- `--min-trial-pass-rate 0.8` (default): require 80% of randomized drop trials
  to pass for each object.
- `--min-trial-pass-rate 0.6`: practical stability gate for noisy/thin objects
  while keeping penetration and NaN checks active.
- `--penetration-limit 0.002`: post-settle penetration threshold (meters).

Optional grasp layer:

```bash
python scripts/test_library.py --run-grasp-layer
```

Validation report schema (`reports/ycb_validation.json`):

- `object_id`
- `resting_pass`
- `settle_time_s`
- `max_penetration_m`
- `nan_detected`
- `grasp_pass`
- `notes`

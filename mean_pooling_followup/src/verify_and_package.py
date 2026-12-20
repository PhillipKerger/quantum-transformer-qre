"""Run final checks and create a portable, additive repository supplement."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "src",
                             "-p", "test_*.py", "-v"], cwd=ROOT, env=env,
                            capture_output=True, text=True)
    (ROOT / "results/test_run.txt").write_text(result.stdout + result.stderr)
    if result.returncode:
        print(result.stdout + result.stderr)
        raise SystemExit(result.returncode)
    data = json.loads((ROOT / "results/summary.json").read_text())
    assert data["dense_rows"] == 360 and data["full_block_rows"] == 48
    assert data["block_certificates_passed"] == 48
    for key in ["dense_max_tv_over_factor_bound", "dense_max_output_error_over_factor_bound",
                "dense_max_output_error_over_spectral_bound"]:
        assert 0 <= data[key] <= 1 + 1e-10, (key, data[key])
    for name in ["mean_pooling_followup.pdf", "mean_pooling_pilot.pdf"]:
        assert (ROOT / "results" / name).read_bytes().startswith(b"%PDF-")

    files = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part.startswith(".") or part in ["tmp", "__pycache__"] for part in rel.parts):
            continue
        if path.suffix in [".log", ".aux", ".out"] or path.name == "manifest.json":
            continue
        files.append(path)
    files.sort()
    manifest = {
        "title": "Scaled-attention mean surrogate: independent follow-up",
        "scope": "analytic proofs and synthetic numerical checks; not a pretrained-model evaluation",
        "reference_repository_head": "3f242993745c4d7f8be2bd4a5be0e0c76f58043b",
        "reference_repository_modified": False,
        "python": platform.python_version(), "numpy": np.__version__,
        "seed": data["seed"], "unit_tests": 17, "unit_test_exit_code": result.returncode,
        "dense_rows": data["dense_rows"], "block_rows": data["full_block_rows"],
        "files": [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size,
                   "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files],
    }
    manifest_path = ROOT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    archive = ROOT.parent / "QuantumTransformer_MeanPooling_Followup.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in files + [manifest_path]:
            z.write(p, str(Path(ROOT.name) / p.relative_to(ROOT)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    print(json.dumps({"tests": 17, "dense_rows": 360, "conditioned_blocks": 48,
                      "archive": str(archive), "archive_bytes": archive.stat().st_size,
                      "files": len(files) + 1}, indent=2))


if __name__ == "__main__":
    main()

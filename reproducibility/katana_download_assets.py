#!/usr/bin/env python3
"""Download all source, external cross-atlas, and 1M-cell H5AD datasets on UNSW Katana / KDM."""
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(os.environ.get("SCSKETCH_DATA_DIR", "./sc_sketch_data"))
DATA_DIR = ROOT / "data"
EXT_DIR = ROOT / "ext_data"
MILLION_DIR = ROOT / "million_data"
ASSETS_DIR = ROOT / "assets"

for d in (DATA_DIR, EXT_DIR, MILLION_DIR):
    d.mkdir(parents=True, exist_ok=True)

TASKS = []

# 1. All 10 source H5AD files (9 atlases; intestine has large + small components)
with open(ASSETS_DIR / "datasets.tsv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        key = row["benchmark_key"]
        comp = row["component_index"]
        url = row["asset_url"].strip()
        fname = f"{key}_c{comp}.h5ad"
        TASKS.append((fname, url, DATA_DIR / fname, int(row["asset_filesize_bytes"])))

# 2. All CELLxGENE external cross-atlas H5AD files + clean Mouse Bone Marrow external tracks
with open(ASSETS_DIR / "cross_atlas_manifest.lock.json", "r", encoding="utf-8") as f:
    ext_manifest = json.load(f)
for row in ext_manifest["rows"]:
    if row["source_system"] == "cellxgene":
        key = row["benchmark_key"]
        url = row["asset_url"].strip()
        fname = f"ext_{key}.h5ad"
        TASKS.append((fname, url, EXT_DIR / fname, int(row["asset_filesize_bytes"])))

# Clean Mouse Bone Marrow external candidates from CELLxGENE
TASKS.append(("ext_bone_marrow_ss2.h5ad", "https://datasets.cellxgene.cziscience.com/ed851cb0-43de-4d66-8a82-ef9a05113394.h5ad", EXT_DIR / "ext_bone_marrow_ss2.h5ad", 0))
TASKS.append(("ext_bone_marrow_cns_immune.h5ad", "https://datasets.cellxgene.cziscience.com/6724fc4c-b2e5-4b99-9ee5-232b28258992.h5ad", EXT_DIR / "ext_bone_marrow_cns_immune.h5ad", 0))

# 3. Million-cell scale atlases (AIDA 1.06M immune cells + Embryo 1.00M cells)
TASKS.append(("aida_1m.h5ad", "https://datasets.cellxgene.cziscience.com/c51e913d-832a-44a1-8f43-d20c51a1799f.h5ad", MILLION_DIR / "aida_1m.h5ad", 0))
TASKS.append(("embryo_1m.h5ad", "https://datasets.cellxgene.cziscience.com/f6271b1a-71f7-4c4e-a109-c9949ac42bc1.h5ad", MILLION_DIR / "embryo_1m.h5ad", 0))


def download_one(item):
    name, url, dest, expected_bytes = item
    if dest.exists() and dest.stat().st_size > 1_000_000:
        if expected_bytes == 0 or dest.stat().st_size == expected_bytes:
            return f"[SKIP] {name} already exists ({dest.stat().st_size / 1e6:.1f} MB)"
    tmp = dest.with_suffix(dest.suffix + ".part")
    cmd = [
        "curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
        "-s", "-S", "-o", str(tmp), url
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return f"[FAIL] {name}: {res.stderr.strip()}"
    sz = tmp.stat().st_size
    if expected_bytes > 0 and sz != expected_bytes:
        return f"[SIZE_MISMATCH] {name}: got {sz}, expected {expected_bytes}"
    tmp.replace(dest)
    return f"[OK] {name} ({sz / 1e6:.1f} MB)"


if __name__ == "__main__":
    print(f"Starting parallel download of {len(TASKS)} H5AD assets...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(download_one, t) for t in TASKS]
        for fut in concurrent.futures.as_completed(futs):
            print(fut.result(), flush=True)
    print("ALL DOWNLOADS FINISHED.", flush=True)

import os
#!/usr/bin/env python3
"""Dedicated parallel runner for 1.00M-cell Human Embryo atlas (Cao et al. 2020 Science)."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from katana_million_and_synth import run_million_benchmark

if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("SCSKETCH_DATA_DIR", "./sc_sketch_data"))
    out_dir = root / "results" / "million_and_synth"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_million_benchmark("embryo_1m", root / "million_data" / "embryo_1m.h5ad", out_dir)
    print("[Embryo-1M] COMPLETED.", flush=True)

#!/bin/bash
set -euo pipefail
ROOT=${SCSKETCH_DATA_DIR:-$PWD/sc_sketch_data}
mkdir -p "$ROOT/logs"
module load python/3.11.3

if [ ! -d "$ROOT/venv" ]; then
    python3 -m venv "$ROOT/venv"
fi
source "$ROOT/venv/bin/activate"
pip install --upgrade "pip<26" "setuptools==80.9.0" wheel
pip install "numpy==1.26.4" "scipy==1.14.1" "scikit-learn==1.5.2" "pandas==2.2.3" \
    "anndata==0.10.9" "scanpy==1.10.4" "h5py" "joblib==1.4.2" "fbpca==1.0" \
    "igraph" "leidenalg" "matplotlib"

# Install locked official baselines
pip install "https://files.pythonhosted.org/packages/63/af/5159cc0d7de2260985a78bf973279647d6f58156e7ed2b74f66b5006a925/geosketch-1.3-py3-none-any.whl"
pip install "https://files.pythonhosted.org/packages/5e/a0/3af5d6b273cce4f5e3f378dd2ce6d897ff218c5d721273efa97d98bf34a3/scsampler-1.0.2-py3-none-any.whl"
pip install "https://files.pythonhosted.org/packages/59/b4/6db22a4945fc4b77df454558421c11671d1e10dd57672da44a4a59c6cc9b/scvalue-0.1.0-py3-none-any.whl"
pip install --no-build-isolation "$ROOT/assets/hopper-35bc7cfbf50f6bfcedf30ad2593a1201d33998f8.tar.gz"

python3 -c '
import numpy, scipy, sklearn, scanpy, anndata, geosketch, scsampler, scvalue, treehopper
print("VENV_VERIFIED_OK:", numpy.__version__, scanpy.__version__, geosketch.__name__, treehopper.__name__)
'

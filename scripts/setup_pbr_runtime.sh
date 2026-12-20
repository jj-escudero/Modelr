#!/bin/bash
# Provision an isolated local CPU worker. Never install packages while painting.
set -eu
runtime="${MODELR_PBR_RUNTIME:-$HOME/Library/Application Support/Modelr-Multiview/pbr-runtime}"
python="${PYTHON:-python3}"
"$python" -m venv "$runtime"
"$runtime/bin/python3" -m pip install numpy scipy Pillow scikit-learn
"$runtime/bin/python3" -c 'import numpy, scipy, PIL, sklearn'

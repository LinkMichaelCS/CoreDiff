#!/bin/bash
#SBATCH --job-name=corediff_test
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=4
#SBATCH --time=4:00:00
#SBATCH --output=logs/corediff_test_%j.out
#SBATCH --error=logs/corediff_test_%j.err
#SBATCH --mem=100G
#SBATCH --account=undergrad_research

mkdir -p logs

source /usr/local/miniforge/miniforge3/etc/profile.d/conda.sh
conda activate corediff

export OMP_NUM_THREADS=1
export NCCL_IB_DISABLE=1

cd /home/ad.msoe.edu/linkm/UGR/paper_implementations/CoreDiff

# Force-clean NUL bytes from Python sources in case of transient file corruption.
find . -name "*.py" -type f -exec sed -i 's/\x0//g' {} +

# Preflight in the active corediff environment.
export PYTHONDONTWRITEBYTECODE=1
find . -type d -name "__pycache__" -prune -exec rm -rf {} +
python - <<'PY'
from pathlib import Path
bad = []
for p in Path('.').rglob('*.py'):
    b = p.read_bytes()
    if b'\x00' in b:
        bad.append(str(p))
if bad:
    print('ERROR: null bytes found in source files:')
    for p in bad:
        print(' -', p)
    raise SystemExit(1)
print('Preflight OK: no null-byte corruption detected.')
PY
python -m py_compile main.py models/__init__.py models/basic_template.py utils/dataset.py
python - <<'PY'
import importlib
importlib.import_module('models.basic_template')
print('Preflight OK: models.basic_template import succeeded.')
PY

python -B main.py \
    --model_name corediff \
    --run_name mayo2020_custom \
    --batch_size 4 \
    --max_iter 150000 \
    --test_dataset mayo_2020 \
    --test_batch_size 1 \
    --test_id 0 \
    --patient_list_file ../fair_comparison_patients.json \
    --patient_list_key test_35 \
    --context \
    --only_adjust_two_step \
    --save_freq 2500 \
    --mode test \
    --test_iter 150000
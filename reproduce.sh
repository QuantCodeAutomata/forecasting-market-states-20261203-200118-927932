#!/usr/bin/env bash
# Run the full replication pipeline end-to-end.
set -euo pipefail

python -m pip install -r requirements.txt

python -m pytest -m "not market_data"

python -m exp.exp1
python -m exp.exp2
python -m exp.exp3

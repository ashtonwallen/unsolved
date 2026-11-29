#!/usr/bin/env bash
# Recheck the three strongest ambiguous marks from the final PHerc. 125 survey.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH=/var/tmp/ashton_scroll_torch_v1:/var/tmp/ashton_scroll_tv_v1:/var/tmp/ashton_scroll_deps_v1:/var/tmp/ashton_scroll_extra_v1:/var/tmp/ashton_scroll_model_deps_v1
export SCROLL_VILLA_SRC=/var/tmp/ashton_villa_6847063
export PYTHONUNBUFFERED=1
common=(--windows ../scroll_target/release_expansion --out ../scroll_pilot/expansion_predictions
        --treatment original --pattern 'z9344_w015*' --pattern 'z15936_w040*' --pattern 'z9936_w025*')
.venv/bin/python run_release_search.py --model seed42 --batch-size 3 "${common[@]}"
.venv/bin/python run_release_search.py --model reader-v3 --batch-size 1 --offsets -4 4 "${common[@]}"

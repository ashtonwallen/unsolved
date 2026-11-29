#!/usr/bin/env bash
# Run with Ubuntu on WSL from the project directory. Outputs stay in work/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH=/var/tmp/ashton_scroll_torch_v1:/var/tmp/ashton_scroll_tv_v1:/var/tmp/ashton_scroll_deps_v1:/var/tmp/ashton_scroll_extra_v1:/var/tmp/ashton_scroll_model_deps_v1
if [[ -d /var/tmp/ashton_villa_6847063/vesuvius ]]; then
    export SCROLL_VILLA_SRC=/var/tmp/ashton_villa_6847063
fi
export PYTHONUNBUFFERED=1
python=.venv/bin/python
"$python" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'

if [[ ! -s ../scroll_pilot/w035_original.tif || ! -s ../scroll_pilot/w035_original_reverse.tif ]]; then
    "$python" infer_npy.py w035_center.npy ../scroll_pilot/w035_original.tif --batch-size 2
fi

"$python" run_search.py pilots --model reader-v3 --batch-size 1 --offsets 0 -3 3
"$python" run_search.py controls --model seed42 --batch-size 3

for cycle in $(seq 1 4); do
    "$python" run_search.py wide --model reader-v3 --batch-size 1 --offsets 0 -4 4
    rendered=$(find ../scroll_target/search_windows -name provenance.json -type f | wc -l)
    if [[ $rendered -ge 12 ]]; then break; fi
    if [[ $cycle -eq 4 ]]; then break; fi
    sleep 30
done
"$python" run_search.py wide --model seed42 --batch-size 3 --offsets 0

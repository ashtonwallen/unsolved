#!/usr/bin/env bash
# Run in Ubuntu on WSL. Wait for the earlier survey so the GPU is used serially.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH=/var/tmp/ashton_scroll_torch_v1:/var/tmp/ashton_scroll_tv_v1:/var/tmp/ashton_scroll_deps_v1:/var/tmp/ashton_scroll_extra_v1:/var/tmp/ashton_scroll_model_deps_v1
export SCROLL_VILLA_SRC=/var/tmp/ashton_villa_6847063
export PYTHONUNBUFFERED=1
python=.venv/bin/python
prior_pid="${1:-}"
if [[ -n "$prior_pid" ]]; then
    while [[ -r "/proc/$prior_pid/cmdline" ]] && grep -aq 'night_run.sh' "/proc/$prior_pid/cmdline"; do
        sleep 15
    done
fi
if ! "$python" -c 'import torch; assert torch.cuda.is_available()'; then
    exit 1
fi

atlas=(--treatment original --stack-name surface.npy --windows ../scroll_target/atlas_windows
      --out ../scroll_pilot/atlas_predictions)
claim=(--treatment original --stack-name ct.npy --windows ../scroll_control
      --out ../scroll_pilot/positive_predictions --pattern claim_0306b)
"$python" run_release_search.py --model reader-v3 --batch-size 1 "${atlas[@]}" \
    --pattern 'PHerc0358*' --offsets 0 -4 4
"$python" run_release_search.py --model seed42 --batch-size 3 "${atlas[@]}" --pattern 'PHerc0358*'
"$python" run_release_search.py --model reader-v3 --batch-size 1 "${claim[@]}"
"$python" run_release_search.py --model seed42 --batch-size 3 "${claim[@]}"

control=../scroll_control/diagnostics/w00_isotropic/ct.npy
if [[ -f "$control" && ! -f ../scroll_pilot/known_official/seed42_isotropic_+0_reverse.tif ]]; then
    "$python" infer_npy.py "$control" ../scroll_pilot/known_official/seed42_isotropic_+0.tif \
        --batch-size 3 --direction both
fi

mapfile -t strongest < <(find ../scroll_target/release_windows -name corrected.npy -path '*z14144_w045*' | sort)
samples=('pherc358=../scroll_target/atlas_windows/PHerc0358_z11280_w020/surface.npy'
         'native841=../scroll_control/native_tile_03/ct.npy')
if [[ "${#strongest[@]}" -gt 0 ]]; then
    samples+=("pherc125_w045=${strongest[0]}")
fi
if [[ -f ../scroll_control/claim_0306b/ct.npy ]]; then
    samples+=('claim0306b=../scroll_control/claim_0306b/ct.npy')
fi
if [[ -f ../scroll_pilot/focus_s0_r47c114.npy ]]; then
    samples+=('pherc125_focus=../scroll_pilot/focus_s0_r47c114.npy')
fi
"$python" run_studio.py ../scroll_pilot/studio_pass "${samples[@]}"

"$python" run_release_search.py --model reader-v3 --batch-size 1 --treatment original corrected
"$python" run_release_search.py --model seed42 --batch-size 3 --treatment original corrected
"$python" run_release_search.py --model reader-v3 --batch-size 1 "${atlas[@]}" --pattern 'PHerc0813*'
"$python" run_release_search.py --model reader-v3 --batch-size 1 --treatment original \
    --windows ../scroll_target/release_expansion --out ../scroll_pilot/expansion_predictions

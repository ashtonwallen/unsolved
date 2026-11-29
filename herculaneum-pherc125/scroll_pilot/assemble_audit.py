"""Bundle the scroll search's figures, controls and reproducible small crop."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    patterns = (
        "work/scroll_pilot/RUN_STATE.txt",
        "work/scroll_pilot/*.py",
        "work/scroll_pilot/pherc125*.png",
        "work/scroll_pilot/pherc125*.csv",
        "work/scroll_pilot/pherc125_grid_reader.json",
        "work/scroll_pilot/coverage*.json",
        "work/scroll_pilot/independent_review/*.py",
        "work/scroll_pilot/independent_review/mesh_*.json",
        "work/scroll_pilot/independent_review/*mesh_lattice_flags.json",
        "work/scroll_pilot/independent_review/gaussian_positions_provenance.json",
        "work/scroll_pilot/independent_review/coverage*.json",
        "work/scroll_pilot/independent_review/expansion_review_*.png",
        "work/scroll_pilot/independent_review/exp_*_overlay.png",
        "work/scroll_pilot/independent_review/pherc125_mesh*.png",
        "work/scroll_pilot/independent_review/pherc125_focus_three_models.png",
        "work/scroll_pilot/independent_review/pherc358_studio_*.png",
        "work/scroll_pilot/independent_review/w060_ct_overlay.png",
        "work/scroll_pilot/atlas_predictions/PHerc0813_z12496_w060/pherc813_comparison.png",
        "work/scroll_pilot/interpolation_predictions/s7_dots/*.tif",
        "work/scroll_pilot/expansion_predictions/*/shortlist_review.png",
        "work/scroll_pilot/known_official/*_scores.json",
        "work/scroll_pilot/positive_predictions/claim_0306b/*_score.json",
        "work/scroll_pilot/positive_predictions/claim_0306b/reader_reference.png",
        "work/scroll_target/*.py",
        "work/scroll_target/PHerc0125_v3_s7.tifxyz/*",
        "work/scroll_target/release_expansion_selection.json",
        "work/scroll_target/search_windows/*/provenance.json",
        "work/scroll_target/release_windows/*/provenance.json",
        "work/scroll_target/release_expansion/*/provenance.json",
        "work/scroll_target/atlas_windows/*/provenance.json",
        "work/scroll_target/pherc358_atlas/registration.json",
        "work/scroll_target/interpolation/s7_dots/*.npy",
        "work/scroll_target/interpolation/s7_dots/provenance.json",
        "work/scroll_baseline/*.py",
        "work/scroll_baseline/*.sh",
        "work/scroll_control/diagnostics/prepare_isotropic_w00.py",
        "work/scroll_control/diagnostics/control_verification.json",
        "work/scroll_control/diagnostics/m7_donor_summary.json",
        "work/scroll_control/diagnostics/m7_donor_pooled.csv",
        "work/scroll_control/diagnostics/native_shift_scores.csv",
        "work/scroll_control/diagnostics/w00_isotropic/metadata.json",
        "work/scroll_control/claim_0306b/provenance.json",
        "work/scroll_control/claim_0306b/physics_pivot_0846a/*/provenance.json",
        "work/scroll_control/claim_0306b/physics_pivot_0846a/canonical_positive/scores.json",
        "work/scroll_control/claim_0306b/physics_pivot_0846a/canonical_wide/wide_review.png",
    )
    files = sorted({path for pattern in patterns for path in ROOT.glob(pattern) if path.is_file()})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    temporary = args.output.with_suffix(".zip.part")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with ZipFile(temporary) as archive:
        if (bad := archive.testzip()) is not None:
            raise OSError(f"Archive verification failed on {bad}")
    temporary.replace(args.output)
    print(f"{len(files)} files, {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()

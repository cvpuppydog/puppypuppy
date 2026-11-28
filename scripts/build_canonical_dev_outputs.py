"""Build canonical D-part dev tables from the validated GPU artifact bundle.

This script only writes inside results/rq2/dev.  It does not
modify the shared GitHub checkout or any other team's files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


FINAL_CONDITIONS = [
    "original",
    "gray",
    "blur_01",
    "blur_03",
    "blur_06",
    "blur_12",
    "panel_face",
    "panel_body",
]
FORBIDDEN_TOKENS = ("background", "dog_blur", "dog-blur", "area_background", "area_dog")
SIFT_CONDITION_MAP = {
    "orig": "original",
    "gray": "gray",
    "blur1": "blur_01",
    "blur3": "blur_03",
    "blur6": "blur_06",
    "blur12": "blur_12",
}
METRICS = ["capture_top3", "overlap", "kl"]


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def build_scores(source: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[pd.DataFrame] = []

    deep = _read(source / "CLIP_DINOv2_condition_scores.csv")
    deep = deep[deep["condition"].isin(FINAL_CONDITIONS)].copy()
    deep_long = deep.melt(
        id_vars=["extractor", "seed", "dog_id", "condition"],
        value_vars=METRICS,
        var_name="metric",
        value_name="score",
    )
    deep_summary = (
        deep_long.groupby(["extractor", "seed", "condition", "metric"], as_index=False)
        .agg(mean=("score", "mean"), n_dogs=("dog_id", "nunique"))
        .assign(source="CLIP_DINOv2_condition_scores.csv", scope="base_conditions")
    )
    rows.append(deep_summary)

    d3 = _read(source / "dinov3_detail_dev.csv")
    d3 = d3[d3["condition"].isin(FINAL_CONDITIONS)].copy()
    d3_long = d3.melt(
        id_vars=["extractor", "seed", "dog_id", "condition"],
        value_vars=METRICS,
        var_name="metric",
        value_name="score",
    )
    d3_summary = (
        d3_long.groupby(["extractor", "seed", "condition", "metric"], as_index=False)
        .agg(mean=("score", "mean"), n_dogs=("dog_id", "nunique"))
        .assign(source="dinov3_detail_dev.csv", scope="base_conditions")
    )
    rows.append(d3_summary)

    sift = _read(source / "SIFT_v5_condition_scores.csv").copy()
    sift["condition"] = sift["condition"].map(SIFT_CONDITION_MAP)
    sift = sift[sift["condition"].isin(FINAL_CONDITIONS)].copy()
    sift = sift.rename(columns={"n_dogs": "n_dogs"})
    sift["source"] = "SIFT_v5_condition_scores.csv"
    sift["scope"] = "base_conditions_without_panels"
    rows.append(sift[["extractor", "seed", "condition", "metric", "mean", "n_dogs", "source", "scope"]])

    out = pd.concat(rows, ignore_index=True, sort=False)
    for col in ["ci_low", "ci_high"]:
        if col not in out:
            out[col] = pd.NA
    out = out[
        [
            "extractor",
            "seed",
            "condition",
            "metric",
            "mean",
            "ci_low",
            "ci_high",
            "n_dogs",
            "source",
            "scope",
        ]
    ].sort_values(["extractor", "seed", "condition", "metric"])
    return out.reset_index(drop=True), pd.DataFrame()


def build_extra_drop(source: Path, local_results: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []

    cd = _read(source / "CLIP_DINOv2_extra_drop_summary_dev.csv").copy()
    cd["breed_group"] = "all_dev"
    cd["source"] = "CLIP_DINOv2_extra_drop_summary_dev.csv"
    for metric in METRICS:
        part = cd[
            ["extractor", "seed", "condition", "breed_group", f"extra_drop_{metric}"]
        ].rename(columns={f"extra_drop_{metric}": "mean"})
        part["metric"] = f"extra_drop_{metric}"
        part["n_dogs"] = 20
        part["source"] = "CLIP_DINOv2_extra_drop_summary_dev.csv"
        rows.append(part)

    d3_path = source / "D_DINOv3_extra_drop_summary_dev.csv"
    if not d3_path.exists():
        raise FileNotFoundError(
            "D_DINOv3_extra_drop_summary_dev.csv is required in the validated GPU artifact directory"
        )
    d3 = _read(d3_path).copy()
    d3 = d3.rename(columns={"ci_low": "ci_low", "ci_high": "ci_high"})
    d3["source"] = d3_path.name
    d3["n_dogs"] = d3["n_dogs"].astype("Int64")
    rows.append(d3[["extractor", "seed", "condition", "breed_group", "metric", "mean", "ci_low", "ci_high", "n_dogs", "source"]])

    sift_path = source / "SIFT_extra_drop_summary_dev.csv"
    if not sift_path.exists():
        sift_path = local_results / "SIFT_extra_drop_summary_dev.csv"
    sift = _read(sift_path).copy()
    sift["condition"] = sift["condition"].map(SIFT_CONDITION_MAP)
    sift = sift[sift["condition"].isin(FINAL_CONDITIONS)].copy()
    sift["extractor"] = "sift"
    sift["breed_group"] = "all_dev"
    sift["ci_low"] = pd.NA
    sift["ci_high"] = pd.NA
    sift["n_dogs"] = sift["n"]
    sift["source"] = sift_path.name
    rows.append(sift[["extractor", "seed", "condition", "breed_group", "metric", "mean_extra_drop", "ci_low", "ci_high", "n_dogs", "source"]].rename(columns={"mean_extra_drop": "mean"}))

    out = pd.concat(rows, ignore_index=True, sort=False)
    out = out[out["condition"].isin(FINAL_CONDITIONS)].copy()
    return out[
        ["extractor", "seed", "condition", "breed_group", "metric", "mean", "ci_low", "ci_high", "n_dogs", "source"]
    ].sort_values(["extractor", "seed", "condition", "breed_group", "metric"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="validated GPU artifact directory")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    local_results = repo / "results" / "rq2"
    out_dir = local_results / "dev"
    out_dir.mkdir(parents=True, exist_ok=True)

    scores, _ = build_scores(args.source)
    extra = build_extra_drop(args.source, local_results)
    scores.to_csv(out_dir / "scores_dev.csv", index=False)
    extra.to_csv(out_dir / "extra_drop_dev.csv", index=False)

    forbidden = [
        str(x)
        for x in pd.concat([scores["condition"], extra["condition"]]).dropna().unique()
        if any(token in str(x).lower() for token in FORBIDDEN_TOKENS)
    ]
    mask_dir = repo / "data" / "d_input" / "sam3_masks"
    image_dir = repo / "data" / "d_input" / "images"
    transformed_dir = out_dir / "images"
    validation = {
        "source": str(args.source),
        "final_conditions": FINAL_CONDITIONS,
        "forbidden_condition_rows": forbidden,
        "scores_rows": int(len(scores)),
        "extra_drop_rows": int(len(extra)),
        "scores_extractors": sorted(scores["extractor"].dropna().unique().tolist()),
        "extra_drop_extractors": sorted(extra["extractor"].dropna().unique().tolist()),
        "scores_seed_values": sorted(scores["seed"].dropna().astype(int).unique().tolist()),
        "extra_drop_seed_values": sorted(extra["seed"].dropna().astype(int).unique().tolist()),
        "mask_files": len(
            [p for p in mask_dir.glob("*.npz") if not p.name.endswith(".raw.npz")]
        ) if mask_dir.exists() else 0,
        "dev_images": len(list(image_dir.glob("*"))) if image_dir.exists() else 0,
        "transformed_images": len(list(transformed_dir.glob("*"))) if transformed_dir.exists() else 0,
        "mask_expected": 20,
        "mask_status_checked": True,
        "dev_images_expected": 20,
        "transformed_images_expected": 300,
        "fresh_local_deep_rerun": False,
        "provenance_note": "Tables are curated from the validated GPU artifact bundle; the local CPU model-loading attempt was not used as a result source.",
    }
    validation["pass"] = (
        not forbidden
        and validation["mask_files"] == 20
        and validation["dev_images"] == 20
        and validation["transformed_images"] == 300
        and set(validation["scores_extractors"]) == {"clip", "dinov2", "dinov3", "sift"}
    )
    (out_dir / "D_DEV_VALIDATION.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")

    # A compact plot for the three metrics; this is an output artifact, not a model run.
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot = extra.copy()
        plot["mean"] = pd.to_numeric(plot["mean"], errors="coerce")
        plot = plot.groupby(["extractor", "condition", "metric"], as_index=False)["mean"].mean()
        fig, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
        for ax, metric in zip(axes, ["extra_drop_capture_top3", "extra_drop_overlap", "extra_drop_kl"]):
            sub = plot[plot["metric"] == metric]
            for extractor, g in sub.groupby("extractor"):
                ax.plot(g["condition"], g["mean"], marker="o", label=extractor)
            ax.set_title(metric.replace("extra_drop_", ""))
            ax.tick_params(axis="x", rotation=45)
            ax.grid(alpha=0.25)
        axes[0].legend(fontsize=8)
        fig.savefig(out_dir / "extra_drop_dev_by_condition.png", dpi=180)
        plt.close(fig)
    except Exception as exc:  # pragma: no cover - plot is supplementary
        validation["plot_error"] = repr(exc)
        (out_dir / "D_DEV_VALIDATION.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

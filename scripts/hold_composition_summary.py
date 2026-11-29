"""[B] 믹스견 평가셋의 혈통 구성 집계 (dev · test). 예측이나 채점은 다시 하지 않고 정답 파일만 읽는다.

원고 숫자의 근거 파일을 만든다.
  - 평균 커버리지(정확 매핑 학습 품종이 덮는 DNA 비율의 개체 평균)
  - DNA 미보고 비율, 학습 품종 밖 비율과 그 합(= 1 − 평균 커버리지)
  - 불리 계열 혈통이 있는 개체 수 (정확 매핑 기준, feature_diagnostics.py 와 같은 정의)

정의는 failure_stage_dev.py(미보고 · 학습 품종 밖)와 feature_diagnostics.py(불리 계열)를 따른다.
  미보고          1 − min(pct_sum/100, 1)
  학습 품종 밖    min(pct_sum/100, 1) − coverage
  불리 계열 개체  정확 대응 클래스가 American_Staffordshire_terrier · Staffordshire_bullterrier 인 DNA 비율 > 0

출력은 지표 이름과 값뿐이다(개체 ID 없음). split 이름은 평가 인덱스의 값(dev / hold)을 원고 표기(dev / test)로 바꿔 적는다.

예 (저장소 루트에서)
  python scripts/hold_composition_summary.py --uf-dir <UF 정답 폴더> --out results/rq1/prototype/hold_composition_summary.csv
  <UF 정답 폴더>에는 truth_UF.csv 와 eval_index_UF.csv 가 있어야 한다 (저장소에 올리지 않는 파일).
"""
import argparse
from pathlib import Path

import pandas as pd

EXACT = "정확"
BULLY = {"American_Staffordshire_terrier", "Staffordshire_bullterrier"}
SPLIT_NAME = {"dev": "dev", "hold": "test", "test": "test"}


def summarize(uf_dir: Path) -> pd.DataFrame:
    truth = pd.read_csv(uf_dir / "truth_UF.csv", encoding="utf-8-sig")
    index = pd.read_csv(uf_dir / "eval_index_UF.csv", encoding="utf-8-sig")
    split_of = index.groupby("dog_id")["split"].first()

    per_dog = truth.groupby("dog_id").agg(coverage=("coverage", "first"), pct_sum=("pct_sum", "first"))
    exact = truth[truth["status"] == EXACT]
    bully = exact[exact["target_classes"].isin(BULLY)].groupby("dog_id")["pct"].sum() / 100
    per_dog["bully_share"] = bully.reindex(per_dog.index).fillna(0.0)
    per_dog["reported"] = (per_dog["pct_sum"] / 100).clip(upper=1.0)
    per_dog["split"] = split_of.reindex(per_dog.index).map(SPLIT_NAME)
    if per_dog["split"].isna().any():
        raise SystemExit("평가 인덱스에 없는 개체가 정답 파일에 있음")

    rows = []
    for split in ["dev", "test"]:
        g = per_dog[per_dog["split"] == split]
        stats = {
            "n_dogs": len(g),
            "mean_coverage": g["coverage"].mean(),
            "mean_unreported": (1 - g["reported"]).mean(),
            "mean_outside_training": (g["reported"] - g["coverage"]).mean(),
            "mean_unreported_or_outside": (1 - g["coverage"]).mean(),
            "bully_dogs_exact": int((g["bully_share"] > 0).sum()),
        }
        rows += [{"split": split, "metric": k, "value": round(float(v), 4)} for k, v in stats.items()]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--uf-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/rq1/prototype/hold_composition_summary.csv"))
    a = ap.parse_args()
    df = summarize(a.uf_dir)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(a.out)
    print(df.to_string(index=False))
    print("저장:", a.out)


if __name__ == "__main__":
    main()

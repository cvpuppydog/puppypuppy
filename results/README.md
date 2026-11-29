# `results/` 안내

집계 결과만 둔다. **개 ID 가 붙은 개체별 예측·점수는 들어 있지 않다.**
모든 수치는 개체를 식별할 수 없는 집계값이다.

연구 질문으로 나눴다. RQ1 은 방법이 셋이라 아래를 또 나눴고, RQ2 는
단계(`dev` / `hold`)로 나눴다.

```
results/
├── rq1/
│   ├── classifier/    순종 분류기            8개
│   ├── prototype/     프로토타입 분해(FCLS)  27개
│   └── mixing/        합성 혼합 학습          2개
├── rq2/               단서 변형              19개 + dev/ + hold/
└── logs/              실험 기록                   1개
```

---

## rq1/classifier 

| 파일 | 내용 |
|---|---|
| `dev_top1_model_summary.csv` | dev 믹스견 Top-1 요약 |
| `dev_ratio_metrics_exact.csv` | 공통 비율 지표 (정확 매핑만) |
| `dev_ratio_metrics_exact_similar.csv` | 위에 유사 매핑까지 포함한 참고값 |
| `model_summary.csv` | 실행별 지표 모음 |
| `final_purebred_vs_mixed_top1.csv` | 순종 대비 믹스견 Top-1 |
| `A_vs_B_captured_ancestry_dev.csv` | A·B 포착 혈통 비율 비교 |
| `hold_top1_seed_ensemble_summary.csv` | **최종 1회 평가** 결과 |
| `HOLD_EVALUATED_ONCE.json` | 최종 평가 실행 기록. 한 번만 돌렸다는 증거 |

## rq1/prototype 

**정본**은 아래 넷이다.

| 파일 | 내용 |
|---|---|
| `dev_rq1_comparison.csv` | **세 방법 RQ1 비교 (dev)** |
| `dev_rq1_paired.csv` | 개체 단위 짝 차이 ± 2SE 판정 |
| `hold_rq1_comparison.csv` | 최종 1회 평가 비교 |
| `hold_rq1_paired.csv` | 〃 짝 차이 판정 |

그 외는 기준선·진단·중간 집계다.

- 평가셋 구성 — `hold_composition_summary.csv` (dev·test 혈통 구성 집계:
  평균 커버리지, DNA 미보고·학습 품종 밖 비율, 불리 계열 개체 수)
- 기준선 — `dev_human_baseline.csv`, `hold_human_baseline.csv` (사람 설문),
  `dev_purebred_vs_mixed_top1.csv`, `purebred_top1_same_set.csv`
- 진단 — `feature_separability.csv`, `feature_eval_shift.csv`,
  `pred_concentration.csv`, `dog_difficulty.csv`, `dev_failure_stages.csv`,
  `purebred_confusions.csv`, `bully_bias.csv`, `sift_keypoints.csv`
- 참고 — `dev_rq1_equal_weight.csv`, `hold_rq1_equal_weight.csv` (동일 가중),
  `dev_combo_analysis.csv` (결합 모델을 **쓰지 않기로 한 근거**),
  `improve_dev.csv`, `improve_dev_full.csv` (개선 시도, 채택 안 함)
- 입력 — `raw_dev_scores.csv`, `dev_scores_final.csv`,
  `dev_captured_share_summary.csv`, `dev_top1_model_summary.csv`,
  `model_summary.csv`

> `raw_dev_scores.csv` 는 이름과 달리 **결과가 아니라 입력**이다.
> `scripts/summarize_prototype.py` 와 `scripts/plot_results.py` 가 읽는다.
> 지우면 두 스크립트가 동작하지 않는다.

## rq1/mixing 

| 파일 | 내용 |
|---|---|
| `RQ1_dev_metrics_final.csv` | 합성 혼합 학습 dev 지표 (시드 3개 평균) |
| `RQ1_ablation_purebred_v2.csv` | 순종만 학습한 대조군 |

개체별 예측(`pred_eval_uf-*`)과 개체별 점수(`perdog_*`)는 개 ID 가 붙어 있어
저장소에 두지 않는다.

## rq2 

**원고 수치의 근거는 `hold/` 다.**

| 위치 | 내용 |
|---|---|
| `hold/scores_hold.csv` | **최종 1회 평가** (77마리). 조건별 포착@3·겹침·Top-1 |
| `hold/extra_drop_hold.csv` | 〃 조건별 추가 하락 |
| `dev/scores_dev.csv` | 설정 고정 전 조건 비교 (20마리, 시드 3개) |
| `dev/extra_drop_dev.csv` | 〃 추가 하락 |
| `dev/DEV_RESULT_STATUS.md` | **해석 조건 8개 고정 선언**과 자산 범위 설명 |
| `dev/D_DEV_VALIDATION.json` | dev 실행 검증 기록 |
| 루트 19개 | 조건별·추출기별 중간 집계와 검증 기록 |

**해석 조건은 8개다.**

```
original · gray · blur_01 · blur_03 · blur_06 · blur_12 · panel_face · panel_body
```

결과 파일에는 이보다 많은 조건이 들어 있다. `extra_drop` 계산에 필요한 짝
대조군(`control_*`)과 초기 탐색 조건(`area_background`, `blurdog_*`)이 함께
저장되어 `scores_hold.csv` 기준으로 13개가 보인다. **해석은 8개로 한정한다**
(`dev/DEV_RESULT_STATUS.md` 에 고정 선언).

SIFT 의 조건 수는 단계마다 다르다. dev 에서는 패널 자산이 없어 6개이며
`dev/scores_dev.csv` 의 `scope` 열에 `base_conditions_without_panels` 로
표시된다. 최종 test 에서는 `scripts/final_rq2.py` 가 `models/sift_v3/` 의
코드북으로 패널 이미지에서 BoVW 를 직접 뽑아 **8개 조건을 모두 돌렸고**,
`hold/extra_drop_hold.csv` 에 추출기 4개 × 변형 7개 = 28행이 다 있다.
`source` 열은 각 수치가 어느 산출물에서 왔는지 가리킨다.

### rq2 루트 19개

**코드가 읽는 것 7개** — 조건별 집계의 원본이다.

`CLIP_DINOv2_extra_drop_summary_dev.csv` · `D_DINOv3_extra_drop_summary_dev.csv` ·
`SIFT_extra_drop_summary_dev.csv` · `D_breed_group_extra_drop_summary.csv` ·
`condition_summary_dev.csv` · `condition_matrix_validation_dev.csv` ·
`final_test_summary_integrated.csv`

**검증 기록 5개** — GPU 산출물을 통합할 때 값이 보존됐는지 확인한 것이다.

`CLIP_DINOv2_CONTROL_VERIFICATION.json` · `CONTROL_RERUN_VERIFICATION.json` ·
`SIFT_CONTROL_VERIFICATION.json` · `SIFT_gray_sanity_check.csv` ·
`sift_sanity_dev.json`

**범위·정의 기록 4개** — 어떤 추출기에 어떤 조건이 있었는지, 품종 묶음을
어떻게 정의했는지.

`D_RQ2_extractor_scope_v3.csv` · `D_SIFT_integration_status_v2.csv` ·
`D_breed_group_definition.csv` · `D_DINOv3_panel_summary.csv`

**중간 집계 3개** — 정본이 나오기 전 단계의 표다.

`D_DINOv3_condition_summary_combined.csv` · `breed_group_summary_dev.csv` ·
`D_breed_group_summary_provisional.csv` (뒤 둘은 내용이 같다)

## logs

`experiment_log_RQ1.csv` — RQ1 실행 기록 (설정, 시드, 산출 파일).

---

## 읽는 순서

| 알고 싶은 것 | 볼 파일 |
|---|---|
| RQ1 결론 | `rq1/prototype/dev_rq1_comparison.csv` → `dev_rq1_paired.csv` |
| RQ1 최종 평가 | `rq1/prototype/hold_rq1_comparison.csv`, `rq1/classifier/hold_top1_seed_ensemble_summary.csv` |
| RQ2 결론 | `rq2/hold/scores_hold.csv` → `extra_drop_hold.csv` |
| 섞기 학습이 효과가 있었나 | `rq1/mixing/RQ1_dev_metrics_final.csv` vs `RQ1_ablation_purebred_v2.csv` |
| SIFT 가 왜 낮은가 | `rq1/prototype/feature_separability.csv`, `sift_keypoints.csv` |

지표 정의와 판정 기준은 루트 [`README.md`](../README.md) 4단계에 있다.

# `scripts/` 안내

이 폴더의 파일 49개를 파이프라인 단계순으로 적었다.
**본문의 경로 표기는 저장소 루트 기준이다** (`configs/...` = `../configs/...`). `run_all.sh` 가
1~6단계를 이 순서대로 부른다. **보조**로 표시한 것은 `run_all.sh` 에 없고
분석·점검용으로 따로 돌린다.

담당 표기: **A** 순종 분류기 · **B** 특징·프로토타입 분해 · **C** 합성 혼합 학습 ·
**D** RQ2 단서 변형.

---

## 1단계 — 데이터 준비

| 스크립트 | 담당 | 하는 일 | 주요 출력 |
|---|:--:|---|---|
| `make_val_split.py` | B | Tsinghua val 을 클래스별로 반씩 dev / test 로 나눈다 | `val_split_seed1.csv` |
| `index_build.py` | C | 이미지 경로 → `image_id`, 품종, 분할, 127클래스 필터, 몸통 박스 | `index_local_v2.csv` |
| `download_uf_dogs.py` | B | UF Shelter Medicine 사진표를 받는다 (요청 간격 1초) | `uf_dogs/` |
| `split_uf_panels.py` | B | UF 원본 한 장을 얼굴 칸 · 전신 칸으로 나눈다 | `panels/*.jpg` |
| `parse_uf_dna.py` | B | UF 페이지 → DNA 표 · 개 표 · 설문 표 | `dna_UF.csv`, `human_UF.csv` |
| `draft_uf_breed_map.py` | B | DNA 품종 표기 → Tsinghua 클래스 매핑 **초안** | `breed_map_UF_draft.csv` |
| `make_uf_eval_index.py` | B | 평가셋 인덱스 (`image_id, dog_id, path, split, panel`) | `eval_index_UF_panels.csv` |
| `build_uf_truth.py` | B | 개체별 커버리지와 정답 비율 | `truth_UF.csv` |
| `build_top1_truth.py` | A | **전체** DNA 기록에서 정확 매핑만으로 Top-1 정답표 | Top-1 정답 CSV |

> `draft_uf_breed_map.py` 는 초안만 만든다. 최종 `configs/breed_map.csv` 는
> 사람이 확정한 것이고, `status=정확` 행만 채점에 쓴다.
>
> Top-1 정답은 반드시 전체 `dna_UF.csv` 로 만든다. 비율 평가용 파생표
> `truth_UF.csv` 에는 `없음` 혈통 행이 빠져 있어 Top-1 정답이 달라진다.

## 2단계 — 특징 추출

| 스크립트 | 담당 | 하는 일 | 주요 출력 |
|---|:--:|---|---|
| `src/features/extract_deep.py` (모듈) | B | CLIP 512 / DINOv2 768 / DINOv3 768. 5,000장 단위 샤드로 원자적 저장 | `features/{bb}/{subset}/shard_*.npz` |
| `sift_extract_train.py` | C | SIFT 코드북(K=512) 생성 + 학습·검증 전체 추출 | `sift_codebook.npy`, `sift_all_v3.npy` |
| `import_sift_from_c.py` | B | C 의 `.npy` 한 덩어리를 공용 샤드 형식으로 변환 | `features/sift/...` |
| `make_uf_features.py` | C | UF 패널 평가 입력 (원본 · 변형 이미지 1,200행) | `sift_eval_uf_v5_all.npy` |

## 3단계 — 추정기 학습

| 스크립트 | 담당 | 하는 일 | 주요 출력 |
|---|:--:|---|---|
| `train_from_feature_zips.py` | A | 딥 특징 ZIP 에서 선형 소프트맥스 분류기 학습 | `RQ1-{bb}-clf-s{n}` |
| `train_sift_npy.py` | A | SIFT 특징으로 같은 분류기 학습 | `RQ1-sift-clf-s{n}` |
| `src/prototype/prototype_fcls.py` (모듈) | B | 품종 평균점 + FCLS. **학습 없음** | `pred_RQ1-{bb}-proto-r{n}` |
| `deep_mix_train.py` | C | 합성 혼합 학습 (k∈{2,3,4}, Dirichlet α=1.0) | `.pt` 12개, 예측 CSV |
| `ablation_purebred.py` | C | 순종만 학습한 대조군. 같은 헤드·LR·에폭·배치 | `RQ1_ablation_purebred.csv` |

세 방법 모두 같은 특징을 입력으로 받는 선형 모델이다. 인자 없이 돌리면
추출기 4개 × 시드(반복) 3개를 전부 만든다.

## 4단계 — 채점 (RQ1)

| 스크립트 | 담당 | 하는 일 | 주요 출력 |
|---|:--:|---|---|
| `evaluate_dev_top1.py` | A | 믹스견 Top-1 (dev 만). hold 는 절대 채점하지 않는다 | `dev_top1_model_summary.csv` |
| `evaluate_dev_ratio_metrics.py` | A | 공통 비율 지표로 dev 채점 | `dev_ratio_metrics_exact.csv` |
| `score_dev.py` | C | 같은 정의로 C 예측 채점 | `RQ1_dev_metrics.csv` |
| `collect_rq1_preds.py` | B | A · B · C 예측을 공용 형식 한 폴더로 모은다 (원본 불변) | 예측 폴더 |
| `compare_rq1_dev.py` | B | 같은 채점 코드로 세 방법 한 번에 비교 | `dev_rq1_comparison.csv`, `_paired.csv` |
| `score_human_uf.py` | B | 사람 기준선 (설문 Top Responses) | `dev_human_baseline.csv` |
| `evaluate_hold_once.py` | A | **최종 1회 평가.** 설정을 다 고정한 뒤 한 번만 | `HOLD_EVALUATED_ONCE.json` |

`evaluate_hold_once.py` 는 `run_all.sh` 에서 주석으로 막아 두었다.
실행 기록이 `results/rq1/classifier/HOLD_EVALUATED_ONCE.json` 에 남는다.

## 5단계 — 단서 변형 (RQ2)

| 스크립트 | 담당 | 하는 일 | 주요 출력 |
|---|:--:|---|---|
| `prepare_d_inputs.py` | D | RQ2 입력 묶음 준비 | `d_input/` |
| `run_d_experiment.py` | D | 조건별 변형 이미지 생성 + 특징 추출 + 예측 | `pred_dev_{bb}_{cond}_seed{n}.csv` |
| `validate_condition_matrix.py` | D | 추출기 × 조건 × 시드 행렬이 다 찼는지 검사 | `condition_matrix_validation_dev.csv` |
| `summarize_extra_drop.py` | D | 조건별 추가 하락 상세·요약표 | `*_extra_drop_summary_dev.csv` |
| `apply_classifier_rq2.py` | A | A 분류기를 변형 특징에 적용해 Top-1 채점 | 조건별 점수 |
| `final_rq2.py` | B | RQ2 최종 채점 (dev 확인 → hold 1회) | `final_test_summary_integrated.csv` |
| `build_canonical_dev_outputs.py` | D | 흩어진 조건별 dev 집계를 정본 두 개로 통합 | `results/rq2/dev/scores_dev.csv`, `extra_drop_dev.csv` |
| `build_breed_group_aggregation.js` | D | 품종 묶음 집계 (**Node 필요**: `node scripts/...`) | `outputs/` 아래 |

**최종 해석 조건은 8개다** — `original · gray · blur_01 · blur_03 ·
blur_06 · blur_12 · panel_face · panel_body`. 정의는
`configs/conditions.yaml` 에 있다.

- 블러는 사진 크기에 비례한다. `σ = max(0.5, 비율 × min(높이, 너비))`,
  비율은 0.01 / 0.03 / 0.06 / 0.12
- `panel_face` / `panel_body` 는 SAM 3 로 만든 영역 마스크다 (이름은 초기
  버전에서 이어진 것)
- 흑백은 SIFT 에도 적용한다. 다만 SIFT 는 전달된 자산 범위상 패널 두 조건이
  없어 **6개 조건**이고, 나머지 추출기는 8개다
- 조건마다 짝 대조군(`control_*`)이 있고 `extra_drop` 계산에 쓰인다
- 변형 이미지는 PNG 로 저장해 재저장 손실을 없앤다
- **결과 파일에는 해석 대상보다 많은 조건이 들어 있다.** 대조군과 초기 탐색
  조건(`area_background`, `blurdog_*`)이 함께 저장되어 `scores_hold.csv`
  기준으로 13개가 보인다. 해석은 위 8개로 한정한다

**원고 수치의 근거는 `results/rq2/hold/`** (`scores_hold.csv`,
`extra_drop_hold.csv`)다. `results/rq2/dev/` 는 설정 고정 전 조건 비교용이다.

## 6단계 — 표와 그림

| 스크립트 | 담당 | 하는 일 | 주요 출력 |
|---|:--:|---|---|
| `summarize_classifier.py` | A | 실행별 지표를 회의용 표와 비교 그림으로 | `results/rq1/classifier/` |
| `summarize_prototype.py` | B | 임시 채점 집계를 A 와 같은 형식의 요약 CSV 로 | `results/rq1/prototype/` |
| `report_figures.py` | B | 보고서 그림 4장 (집계값만 쓴다) | `report/figures/` |
| `plot_results.py` | B | FCLS dev 결과 그림 | `figures/prototype/` |

그림은 저장소에 커밋하지 않는다 (`.gitignore`). 위 스크립트를 돌리면 커밋된
집계 CSV 로부터 로컬에 다시 만들어진다.

---

## 보조 — `run_all.sh` 에 없는 것 (14개)

### 설정

| 스크립트 | 담당 | 하는 일 |
|---|:--:|---|
| `config.py` | C | C 스크립트의 경로와 하이퍼파라미터. 환경변수 `C_WORK`, `C_IMAGES`, `C_ANN`, `C_LST`, `C_EVALSET` 로 덮어쓴다 |

### 진단·해석 (결과 판정에는 쓰지 않는다)

| 스크립트 | 담당 | 하는 일 |
|---|:--:|---|
| `feature_diagnostics.py` | B | SIFT 가 왜 낮은지, 예측이 어디로 쏠리는지, 어떤 개가 어려운지 |
| `failure_stage_dev.py` | B | dev 예측이 어느 단계에서 실패하는지 |
| `count_sift_keypoints.py` | B | 사진당 SIFT 키포인트 수 (Tsinghua 크롭 vs UF 패널) |
| `combo_analysis_dev.py` | B | 결합 모델 검토. **연구 질문 판정에 쓰지 않는다** |
| `parent_projection.py` | B | 믹스견 특징이 두 부모 평균점 선분 어디에 놓이는지 2D 그림 |
| `src/prototype/sanity_mix.py` (모듈) | B | 특징 공간 가짜 믹스를 FCLS 가 되찾는지. **RQ1 결과가 아니다** (상한 참고값) |

### 임시 채점 (정식 채점 이전 버전, 기록용)

| 스크립트 | 담당 | 하는 일 |
|---|:--:|---|
| `provisional_score_uf.py` | B | UF 임시 채점. `compare_rq1_dev.py` 가 이 함수들을 가져다 쓴다 |
| `provisional_score_purebred.py` | B | 순종 보조 평가 임시 채점 |

### 개선 시도 (참고 실험)

| 스크립트 | 담당 | 하는 일 |
|---|:--:|---|
| `improve_extract.py` | B | 개선 실험용 특징 추출. 공용 `features/` 와 섞지 않는다 |
| `improve_from_shards.py` | B | 공용 샤드에서 개선 실험 입력 생성 (추출 없음) |
| `improve_eval.py` | B | 미리 정한 후보만 비교 (dev) |

### 유틸리티

| 스크립트 | 담당 | 하는 일 |
|---|:--:|---|
| `export_portable_weights.py` | A | joblib 체크포인트 → 이식 가능한 선형 가중치 `.npz` |
| `build_d_notebook.py` | D | D 의 Colab 노트북을 생성한다 (SAM 3 설치 셀 포함) |
| `DINOv3_control_rerun.py` | D | DINOv3 대조군만 다시 돌린다. **단독 실행용이 아니다** — 노트북 안에서 `%run` 으로 부르며, `meta`·`dna`·`groups`·`MASK_ROOT`·`OUTPUT_ROOT` 가 이미 정의돼 있어야 한다 |

---

## 공용 라이브러리 `src/`

스크립트가 아니라 모듈이다. `python -m src.<경로>` 로 부르거나 import 한다.

| 모듈 | 하는 일 |
|---|---|
| `src/common/config.py` | `configs/*.yaml` 읽기, 루트 경로 |
| `src/common/evalset.py` | 평가셋 인덱스 로딩 |
| `src/common/features_io.py` | 특징 샤드 읽기·쓰기 (원자적 저장) |
| `src/common/tsinghua.py` | Tsinghua 데이터셋 탐색 |
| `src/common/check_data.py`, `status.py` | 데이터 점검, 진행 상태 |
| `src/features/backbones.py` | CLIP · DINOv2 · DINOv3 로더 |
| `src/features/extract_deep.py` | 딥 특징 추출 본체 |
| `src/features/d_bridge.py` | D 에게 특징을 넘기는 다리 |
| `src/features/check_models.py` | 체크포인트 접근 확인 |
| `src/prototype/prototype_fcls.py` | 품종 평균점 + FCLS (RQ1 프로토타입 분해) |
| `src/prototype/sanity_mix.py` | FCLS 점검 실험 |
| `src/demo/app.py` | Gradio 데모 |

> `src/prototype/` 은 **추정기 중 유일하게 라이브러리로 만든 것**이다.
> 분류기(A)·혼합 학습(C)·RQ2(D) 코드는 전부 `scripts/` 안에 있다.

---

## 왜 이 파일이 여기 있나 — 지워도 될 것 같지만 아닌 것들

폴더가 커 보여서 정리하고 싶어지는데, 실제로 따져 보면 뺄 수 있는 게 거의 없다.
아래는 "필요 없어 보이는데 남겨 둔" 파일과 그 이유다.

| 파일 | 왜 남겨 뒀나 |
|---|---|
| `report_figures.py` | 원고의 그림 1~5 를 만든 코드다. **그 그림이 어떤 집계값에서 어떻게 나왔는지는 이 파일에만 있다.** 데이터 없이 바로 돌아간다 |
| `plot_results.py` | 위와 같다. FCLS dev 그림의 생성 코드 |
| `export_portable_weights.py` | `models/classifier/*.npz` 12개를 만든 코드다 (joblib → npz). 저장소에 있는 가중치의 출처 |
| `build_d_notebook.py` | `notebooks/D_colab_run.ipynb` 를 생성한 코드. 노트북이 손으로 쓴 게 아니라는 근거 |
| `provisional_score_uf.py` | "임시"라는 이름과 달리 **8곳에서 import 한다.** `compare_rq1_dev.py` 가 이 함수들로 채점한다. 지우면 RQ1 비교가 통째로 깨진다 |
| `provisional_score_purebred.py` | 순종 쪽 짝. `parent_projection.py` 가 쓴다 |
| `DINOv3_control_rerun.py` | 단독 실행이 안 되지만(`NameError: OUTPUT_ROOT`), D 노트북이 `%run` 으로 부른다 |
| `combo_analysis_dev.py` | 결합 모델을 **쓰지 않기로 한 근거**다. 출력 `dev_combo_analysis.csv` 가 저장소에 있다 |
| `count_sift_keypoints.py`, `failure_stage_dev.py`, `feature_diagnostics.py` | SIFT 가 왜 낮은지 분석한 근거. 출력 7개가 `results/rq1/prototype/` 에 커밋돼 있다 |
| `improve_extract.py`, `improve_from_shards.py`, `improve_eval.py` | 보고 수치에는 안 들어가지만 "이것도 해 봤다"의 기록. `improve_dev.csv` 가 저장소에 있다 |
| `parent_projection.py` | 믹스견 특징이 두 부모 평균점 사이 어디에 있는지 본 탐색 분석 |

판정에 쓴 기준은 셋이다. **`run_all.sh` 에 있는가 · 다른 코드가 import 하는가 ·
저장소에 커밋된 결과를 만들거나 읽는가.** 49개 중 셋 다 해당하지 않는 파일은
없었다.

> **하위 폴더로 나누지 않는 이유.** B 패키지 코드가 `Path(__file__).parents[1]`
> 로 저장소 루트를 찾는다. `scripts/탐색/x.py` 로 옮기면 그 계산이 `scripts/` 를
> 루트로 잡아서 깨진다. 그래서 평면으로 두고 이 문서로 구분한다.

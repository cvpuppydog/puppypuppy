# 사진으로 믹스견의 품종 혼합 비율 추정

사진 한 장에서 개의 품종 혼합 비율을 추정한다.

- **RQ1** — 합성 혼합으로 학습한 추정기가 순종 분류기나 고정 프로토타입 분해보다 나은가
- **RQ2** — 어떤 시각적 단서(머리·몸 영역, 블러, 흑백)가 추정에 기여하는가

이 저장소에는 **실행에 필요한 코드·설정·학습된 가중치·집계 결과**만 둔다.
사진, DNA 원자료, 개체별 예측, 특징 묶음은 포함하지 않는다 

---

## 1. 실행 환경

Python 3.10 이상. Colab 과 로컬(VS Code) 모두에서 가능.

```bash
pip install -r requirements.txt
```

경로 설정은 이미 들어 있다. `configs/paths.yaml` 과 `scripts/config.py` 모두
**저장소 루트 기준 상대 경로**를 쓰므로, 데이터를 `data/` 아래에 넣으면
그대로 동작한다. 데이터를 다른 곳에 두었다면 `configs/paths.yaml` 을 고치거나
(C 스크립트는) 환경변수로 덮는다.

```bash
export C_WORK=outputs/c_work        # C 작업 폴더 (기본값)
export C_IMAGES=data/tsinghua/low-resolution
export C_ANN=data/tsinghua/Low-Annotations
export C_LST=data/tsinghua/TrainValSplit
export C_EVALSET=data/evalset
```

실행 중 만들어지는 것은 전부 `outputs/` 아래로 간다 (`features/`, `preds/`,
`logs/`, `c_work/`, `demo/`). `.gitignore` 가 막고 있어 커밋되지 않는다.

딥 특징 추출은 GPU 가 있으면 빠르지만 없어도 된다. 공개 체크포인트
(`openai/clip-vit-base-patch16`, `facebook/dinov2-base`,
`facebook/dinov3-vitb16-pretrain-lvd1689m`)를 내려받으므로 처음 실행할 때
네트워크가 필요하다.

## 2. 폴더

| 폴더 | 내용 |
|---|---|
| `configs/` | 품종 매핑, 127클래스 목록, 백본·조건 설정, 전처리 규격 |
| `data/` | **빈 placeholder CSV.** 코드가 참조하는 경로와 파일명만 보여 준다 → [`data/README.md`](data/README.md) |
| `src/` | 공용 라이브러리 (`common` 설정·입출력, `features` 추출, `prototype` 프로토타입 분해, `demo`) |
| `scripts/` | 실행 스크립트 50개. 파일별 설명은 [`scripts/README.md`](scripts/README.md) |
| `models/` | 학습된 선형 가중치. `classifier/` 12개(`.npz`), `mixing/` 12개(`.pt`), `sift_v3/` RQ2용 3개 + 코드북 |
| `results/` | 집계 결과. 파일별 설명은 [`results/README.md`](results/README.md) |
| `notebooks/` | Colab 노트북 `{A,B,C,D}_colab_run.ipynb`. 스크립트를 부르기만 한다 |
| `tests/` | 단위 테스트 (`python -m pytest tests/`) |
| `demo/` | Gradio 데모 빌드 |

이름 규칙. 
**`src/` 는 기능 이름**(공용·특징·프로토타입·데모),
**`results/` 는 연구 질문 이름**(`rq1/`, `rq2/`)이다. 
RQ1 은 방법이 셋이라 `rq1/` 아래를 `classifier`(A) · `prototype`(B) · `mixing`(C) 로 또 나눴고, RQ2 는 `dev`(조건 비교)와 `hold`(최종 1회)로 나눴다.

`src/prototype/` 은 추정기 중 **유일하게 라이브러리로 만든 것**이다.
분류기·혼합 학습·RQ2 코드는 전부 `scripts/` 안에 있다.

그림과 원고 파일은 저장소에 없다. `scripts/report_figures.py`,
`scripts/plot_results.py` 를 돌리면 커밋된 집계 CSV 만으로 로컬에 다시 만들어진다.

## 3. 실행

`run_all.sh` 는 전체 단계의 순서를 보여 주다. 그대로 실행하면
인자가 필요한 스크립트에서 멈추므로, 각 스크립트의 필수 인자는 `--help` 로
확인하고 실제 경로를 넣어 돌린다.

```bash
python scripts/<이름>.py --help
```

데이터 없이도 **바로 돌아가는 것**이 다섯 개 있다. 커밋된 집계 CSV 만 읽기
때문이다 — `report_figures.py`, `plot_results.py`, `summarize_prototype.py`,
`build_d_notebook.py`, `config.py`.

### 1단계 — 데이터 준비

| 스크립트 | 하는 일 |
|---|---|
| `make_val_split.py` | Tsinghua validation 을 dev / test 로 나눈다 |
| `index_build.py` | Tsinghua 127클래스 인덱스 (제외 3클래스: `chinese_rural_dog`, `dhole`, `African_hunting_dog`) |
| `download_uf_dogs.py` | UF 공개 페이지에서 사진표를 받는다 |
| `split_uf_panels.py` | 개체당 한 장인 원본에서 얼굴·전신 부분을 잘라 낸다 |
| `parse_uf_dna.py` | DNA 결과 표 파싱 |
| `draft_uf_breed_map.py` | 품종 매핑 초안 → 손으로 확정해 `configs/breed_map.csv` |
| `make_uf_eval_index.py` | 평가셋 인덱스 |
| `build_uf_truth.py` | 정답 비율표 (DNA % / 100, 합이 100 이 아니어도 늘리지 않는다) |
| `build_top1_truth.py` | Top-1 정답표 (`status=정확` 매핑만) |

`data/` 의 빈 CSV 가 이 단계의 입출력 파일명과 위치를 그대로 보여 준다.

### 2단계 — 특징 추출

```bash
python -m src.features.extract_deep        # CLIP 512 / DINOv2 768 / DINOv3 768
python scripts/sift_extract_train.py       # SIFT BoVW 코드북(K=512) + 학습·검증 특징
python scripts/import_sift_from_c.py       # SIFT 를 공용 특징 형식으로 변환
python scripts/make_uf_features.py         # UF 평가 입력 (원본·변형 이미지)
```

특징은 5,000장 단위 묶음으로 원자적으로 저장되고 세 추정기가 공유한다.
전처리 규격은 `configs/preprocessing_features.md`(딥),
`configs/preprocessing_classifier.md`(분류기 입력).

SIFT 는 `bodybndbox` 로 잘라 336×336 흑백으로 바꾼 뒤 기술자를 뽑고,
L1 정규화 후 제곱근을 취한다(Hellinger / RootSIFT). 코드북은 학습 이미지
20,000장에서 MiniBatchKMeans 로 만들며, 재현을 위해 `random_state` 를 고정하고
중심 할당은 최근접 중심으로 직접 계산한다.

### 3단계 — 추정기 학습

| 방법 | 스크립트 | 학습 목표 |
|---|---|---|
| 순종 분류기 | `train_from_feature_zips.py`, `train_sift_npy.py` | 127클래스 one-hot 교차엔트로피 |
| 프로토타입 분해 | `python -m src.prototype.prototype_fcls` | 학습 없음. 클래스 평균 벡터에 FCLS 로 분해 |
| 합성 혼합 학습 | `deep_mix_train.py` | 섞은 특징에 섞은 비율을 soft target 으로 |
| 대조군 | `ablation_purebred.py` | 순종만, 같은 손실·같은 설정 |

합성 혼합은 품종 k∈{2,3,4}개를 뽑아 Dirichlet(α=1.0) 가중치 w 로
`x_mix = Σ wⱼ·xⱼ`, 목표는 w 자체다. 에폭마다 혼합 20,000개와 순종 전체를 쓴다.
`nn.Linear(d,127)`, AdamW lr 3e-3, wd 1e-4, 20 에폭, batch 512, 시드 1·2·3.
대조군은 혼합을 뺀 것만 다르다(혼합 ≈3,200 step, 대조군 ≈2,420 step).

학습을 건너뛰려면 `models/` 의 가중치를 그대로 쓴다.

> `torch.randperm` 의 난수는 장치에 따라 다르다. GPU 에서 학습한 체크포인트는
> GPU 에서만 똑같이 재현된다(T4 에서 확률 최대 차이 0.000000 확인).
> CPU 에서 다시 돌리면 가중치가 달라진다.

### 4단계 — 채점 (RQ1)

```bash
python scripts/evaluate_dev_top1.py
python scripts/evaluate_dev_ratio_metrics.py
python scripts/score_dev.py
python scripts/collect_rq1_preds.py        # 세 방법의 개체 단위 예측을 한 형식으로
python scripts/compare_rq1_dev.py          # 같은 코드로 한 번에 채점
python scripts/score_human_uf.py           # 사람 기준선
```

- **주 지표** — 원래 DNA 비율 기준 포착 혈통 비율@3 + coverage
- 보조 — 재정규화 포착@3, 재정규화 분포 겹침 `Σ min(pred, truth_norm)`,
  Top-1 + Wilson 95% CI
- 기준선 — 찍기(학습 클래스 빈도), 상한(정확 매핑된 DNA 비율 중 큰 3개의 합)
- 판정 — 개체 단위 짝 차이 평균 ± 2SE. 구간이 0 을 포함하면 판정 보류
- 매핑은 `status=정확`만 쓴다. 푸들 계열 4클래스는 top-3 전에 합친다
  (Top-1 은 합치기 전 127클래스로 낸다)

시드 3개의 개체별 확률을 평균한 뒤 채점한 값이 대표값이고, 시드별
최소~최대 범위를 함께 본다.

> **최종 1회 평가.** `scripts/evaluate_hold_once.py` 는 `run_all.sh` 에서
> 주석으로 막아 두었다. 모든 설정을 고정한 뒤 **한 번만** 돌린다.
> 실행 기록은 `results/rq1/classifier/HOLD_EVALUATED_ONCE.json` 에 남는다.

### 5단계 — 단서 변형 (RQ2)

```bash
python scripts/prepare_d_inputs.py
python scripts/run_d_experiment.py
python scripts/validate_condition_matrix.py
python scripts/summarize_extra_drop.py
python scripts/apply_classifier_rq2.py     # 분류기를 변형 특징에 적용
python scripts/final_rq2.py
node   scripts/build_breed_group_aggregation.js   # 품종 묶음 집계 (Node 필요)
```

**최종 해석 조건은 8개다.**

```
original · gray · blur_01 · blur_03 · blur_06 · blur_12 · panel_face · panel_body
```

- **블러는 사진 크기에 비례한다.** `σ = max(0.5, 비율 × min(높이, 너비))` 이고
  비율은 `blur_01`=0.01, `blur_03`=0.03, `blur_06`=0.06, `blur_12`=0.12 다.
  고정 σ 값이 아니라서 사진 크기가 달라도 흐림 정도가 같다
- **`panel_face` / `panel_body` 는 SAM 3 로 만든 영역 마스크**를 적용한 것이다.
  이름은 초기 버전에서 이어진 것이고, 실제로는 분할 마스크 기반이다
- **흑백(`gray`)은 SIFT 에도 적용한다.** 단 SIFT 의 조건 수는 단계마다 다르다.
  dev 에서는 전달된 패널 자산이 없어 **6개 조건**이고
  (`scores_dev.csv` 의 `scope` = `base_conditions_without_panels`),
  최종 test 에서는 `scripts/final_rq2.py` 가 `models/sift_v3/` 의 코드북으로
  패널 이미지에서 직접 BoVW 를 뽑아 **8개 조건을 모두 돌렸다**.
  그래서 `results/rq2/hold/` 는 추출기 4개 × 변형 7개 = 28개 비교가 다 채워져 있다
- 조건마다 **짝 대조군**(`control_*`)이 있다. 변형 때문에 떨어진 것인지
  단순히 이미지가 바뀌어서 떨어진 것인지 가르기 위한 비교군이고,
  `extra_drop` 계산에 쓰인다
- 변형 이미지는 PNG 로 저장해 재저장 손실을 없앤다

조건 정의는 `configs/conditions.yaml` 에 있다.

> **결과 파일에는 해석 대상보다 많은 조건이 들어 있다.** 계산에 쓰인 짝
> 대조군(`control_*`)과 초기 탐색 조건(`area_background`, `blurdog_*`)이
> 함께 저장되어 있고, `scores_hold.csv` 기준으로 13개가 보인다.
> **해석은 위 8개로 한정한다** (`results/rq2/dev/DEV_RESULT_STATUS.md` 에
> 고정 선언). SIFT 는 **dev 에서만** 6개이며, `scores_dev.csv` 의 `scope`
> 열에 `base_conditions_without_panels` 로 표시된다. 최종 test
> (`results/rq2/hold/`)에서는 SIFT 도 8개 조건을 모두 돌렸다. `source` 열은
> 각 수치가 어느 산출물에서 왔는지 가리킨다.

> **`results/rq2/hold/` 가 원고 수치의 근거다.** `scores_hold.csv`,
> `extra_drop_hold.csv` 두 파일이다. `results/rq2/dev/` 는 설정을 고정하기 전
> 조건 비교에 쓴 것이고, 나머지 `results/rq2/*.csv` 는 그 과정의 중간 집계다.
> 실행 상태는 `results/rq2/dev/DEV_RESULT_STATUS.md` 에 적혀 있다.

### 6단계 — 표와 그림

```bash
python scripts/summarize_classifier.py
python scripts/summarize_prototype.py
python scripts/report_figures.py
python scripts/plot_results.py
```

그림은 저장소에 커밋하지 않는다 (`.gitignore`). 위 두 스크립트를 돌리면
커밋된 집계 CSV 로부터 로컬에 다시 만들어진다.

### 테스트

```bash
python -m pytest tests/ -q
```

## 4. 학습된 모델

| 폴더 | 파일 | 형식 |
|---|---|---|
| `models/classifier/` | `RQ1-{clip,dinov2,dinov3,sift}-clf-s{1,2,3}_linear_weights.npz` (12개) | `weight (127,d)`, `bias (127,)`, `classes (127,)` |
| `models/mixing/` | `RQ1-{clip,dinov2,dinov3,sift}-mix-v2-s{1,2,3}-lr3e-3.pt` (12개) | `state`, `classes`, `mu`, `sd` |
| `models/sift_v3/` | `RQ1-sift-mix-v3-s{1,2,3}.pt` + `sift_codebook.npy` | `scripts/final_rq2.py` 가 쓰는 RQ2용 SIFT 자산 |

분류기 입력은 행별 L2 정규화, 섞기 모델은 체크포인트에 든 `mu`/`sd` 로
표준화한다. 각 폴더의 `README` 에 추론 식이 있다.

가중치는 Tsinghua Dogs 로만 학습했다. UF 자료에서 유래한 정보는 들어 있지 않다.

## 5. 시연

사진 한 장을 올리면 품종 혼합 비율을 추정해 보여 주는 Gradio 데모다.

**▶ <https://huggingface.co/spaces/alsrudee/cvpuppy>** (Hugging Face Spaces, ZeroGPU)

DINOv2 특징에 세 방법을 모두 얹어 돌린다 — A 의 순종 분류기, B 의 품종
평균점 섞기, C 의 섞기 학습 헤드. 확신이 낮으면 비율을 내지 않고 판단 보류로
표시한다. UF 사진과 DNA 결과는 데모에 들어가지 않는다.

직접 빌드하려면:

```bash
python demo/build_demo_assets.py        # 품종 평균점 + 판단 보류 기준값
python demo/build_space.py \
    --assets outputs/demo/demo_dinov2.npz \
    --a-weights models/classifier \
    --c-weights models/mixing
cd outputs/space && python app.py --local        # 127.0.0.1:7861
```

`build_space.py` 는 Spaces 에 올릴 폴더를 만들기만 하고 업로드는 하지 않는다.

## 6. 데이터 준비

저장소에는 **코드·설정·가중치·집계 결과만** 둔다. 아래는 포함하지 않는다.

- UF 사진과 변형 이미지
- 개체별 DNA 결과(`dna_UF.csv`), 그 파생표(`truth_UF.csv`), 설문 응답(`human_UF.csv`)
- 개 ID 가 붙은 예측·점수
- 특징 `.npy` / `.npz` 묶음
- dev/test 분할(`split.csv`)

`data/` 에 **같은 이름의 빈 CSV** 를 두어 코드가 참조하는 경로와 파일명을
그대로 보여 준다. 준비 순서는 [`data/README.md`](data/README.md) 에 있다.
실제 데이터를 넣으면 1단계부터 그대로 돌아간다.

보고하는 수치는 전부 집계값이며 개체를 식별할 수 없다.

## 7. 데이터·모델 출처

두 데이터셋을 쓴다. 어떤 자료를 **어떻게 썼는지**는
[`data/README.md`](data/README.md) 에 적었다.

### 학습 데이터 — Tsinghua Dogs

- 공식 배포처: <https://cg.cs.tsinghua.edu.cn/ThuDogs/>
- Zou, D.-N. 외 (2020). A new dataset of dog breed images and a benchmark for
  fine-grained classification. *Computational Visual Media*, 6(4), 477–487.
  <https://doi.org/10.1007/s41095-020-0184-6>
- 130품종 중 **127품종**을 쓴다. 제외: `chinese_rural_dog`, `dhole`,
  `African_hunting_dog`
- 같이 배포되는 몸통 바운딩 박스 어노테이션을 SIFT 크롭에 쓴다
- 저장소에 포함하지 않는다. 공식 배포처에서 직접 받는다

### 평가 데이터 — UF Shelter Medicine Program

- University of Florida College of Veterinary Medicine, Maddie's Shelter
  Medicine Program. *Dog Breed Identification: Dog Breed DNA and Survey
  Results*. 접속 2026-11-28
- 보호소 개 100마리의 사진, DNA 검사 결과, 개 전문가 5,000명 이상의 설문
  응답이 함께 있는 공개 자료다
- 믹스견 **97마리**만 평가에 쓴다. 단일 품종 3마리는 제외
- 이 자료는 DNA 검사 회사와 품종 패널을 밝히지 않는다
- 자료 이용 조건을 고려해 직접 링크는 걸지 않는다. 주소는
  `scripts/download_uf_dogs.py` 안에 있고, 그 스크립트가 요청 간격 1초로
  받아 온다
- **사진, 개체별 DNA 결과, 그로부터 만든 특징은 재배포하지 않는다.**
  자료 제공처에 사용 허가를 요청했고 회신을 기다리고 있다

### 사전학습 모델

Hugging Face Hub 에서 받는다. 미세조정 없이 특징 추출에만 쓴다.

| 추출기 | 체크포인트 | 차원 | 원 논문 |
|---|---|---:|---|
| CLIP ViT-B/16 | `openai/clip-vit-base-patch16` | 512 | Radford 외 (2021) |
| DINOv2 ViT-B/14 | `facebook/dinov2-base` | 768 | Oquab 외 (2024) |
| DINOv3 ViT-B/16 | `facebook/dinov3-vitb16-pretrain-lvd1689m` | 768 | Siméoni 외 (2025) |
| SIFT BoVW | 사전학습 없음. 코드북을 직접 학습 | 512 | Lowe (2004) |

RQ2 의 영역 마스크에는 SAM 3 (Carion 외, 2025) (`facebookresearch/sam3`) 을
쓴다. `scripts/build_d_notebook.py` 가 만드는 Colab 노트북이 설치한다.

#### 참고문헌

- **Radford 외 (2021)** — Learning Transferable Visual Models From Natural
  Language Supervision. *ICML 2021*, PMLR 139:8748–8763.
  arXiv:2103.00020, doi:10.48550/arXiv.2103.00020
- **Oquab 외 (2024)** — DINOv2: Learning Robust Visual Features without
  Supervision. *TMLR*, 2024. arXiv:2304.07193,
  doi:10.48550/arXiv.2304.07193
- **Siméoni 외 (2025)** — DINOv3. arXiv:2508.10104, 2025.
  doi:10.48550/arXiv.2508.10104. *NeurIPS 2026* 채택
- **Lowe (2004)** — Distinctive Image Features from Scale-Invariant Keypoints.
  *International Journal of Computer Vision*, 60(2):91–110, 2004.
  doi:10.1023/B:VISI.0000029664.99615.94
- **Carion 외 (2025)** — SAM 3: Segment Anything with Concepts.
  *ICLR 2026*, pp. 138846–138923. arXiv:2511.16719,
  doi:10.48550/arXiv.2511.16719

> 학회 논문집(PMLR · OpenReview · ICLR)은 DOI 를 발급하지 않아 arXiv 가 발급한
> DataCite DOI 를 적었다. Lowe (2004) 만 출판사 DOI 가 있다.


## 8. 라이선스

코드는 MIT (`LICENSE`). UF 자료와 Tsinghua Dogs 데이터셋은 각자의 이용 조건을
따르며 이 라이선스가 적용되지 않는다.

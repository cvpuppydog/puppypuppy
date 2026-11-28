# 사진으로 믹스견의 품종 혼합 비율 추정

컴퓨터비전 팀 프로젝트. 사진 한 장에서 개의 품종 혼합 비율을 추정한다.

- **RQ1** — 합성 혼합으로 학습한 추정기가 순종 분류기나 고정 프로토타입 분해보다 나은가
- **RQ2** — 어떤 시각적 단서(얼굴·몸·배경, 블러, 흑백)가 추정에 기여하는가

이 저장소에는 **실행에 필요한 코드·설정·학습된 가중치·집계 결과**만 둔다.
방법론 문서, 그림, 원고, 발표자료는 팀 Drive 에 있다 (아래 5절).

---

## 1. 실행 환경

Python 3.10 이상. Colab 과 로컬(VS Code) 모두에서 돌아간다.

```bash
pip install -r requirements.txt
cp configs/paths.example.yaml configs/paths.yaml   # 데이터 경로를 적는다
```

딥 특징 추출은 GPU 가 있으면 빠르지만 없어도 된다. 공개 체크포인트
(`openai/clip-vit-base-patch16`, `facebook/dinov2-base`,
`facebook/dinov3-vitb16-pretrain-lvd1689m`)를 내려받으므로 처음 실행할 때
네트워크가 필요하다.

## 2. 폴더

| 폴더 | 내용 |
|---|---|
| `configs/` | 품종 매핑, 127클래스 목록, 백본·조건 설정, 전처리 규격 |
| `src/` | 공용 라이브러리 (`common` 설정·입출력, `features` 추출, `prototype` 프로토타입 분해, `demo`) |
| `scripts/` | 실행 스크립트 48개. 파일별 설명은 [`scripts/README.md`](scripts/README.md) |
| `models/` | 학습된 선형 가중치. `classifier/` 12개(`.npz`), `mixing/` 12개(`.pt`) |
| `results/` | 집계 결과. `rq1/{classifier,prototype,mixing}/`, `rq2/`, `logs/` |
| `notebooks/` | Colab 노트북 `{A,B,C,D}_colab_run.ipynb`. 스크립트를 부르기만 한다 |
| `tests/` | 단위 테스트 (`python -m pytest tests/`) |
| `demo/` | Gradio 데모 빌드 |

이름 규칙은 이렇다. **`src/` 는 기능 이름**(공용·특징·프로토타입·데모),
**`results/` 는 연구 질문 이름**(`rq1/`, `rq2/`)이다. RQ1 은 방법이 셋이라
`rq1/` 아래를 `classifier`(A) · `prototype`(B) · `mixing`(C) 로 또 나눴고,
RQ2 는 실험이 하나라 `rq2/` 하나다.

`src/prototype/` 은 추정기 중 **유일하게 라이브러리로 만든 것**이다.
분류기·혼합 학습·RQ2 코드는 전부 `scripts/` 안에 있다.

그림과 원고는 저장소에 없다. `scripts/report_figures.py`,
`scripts/plot_results.py` 를 돌리면 로컬에 다시 만들어진다.

## 3. 실행

전체는 `run_all.sh` 에 단계별로 적혀 있다.

```bash
bash run_all.sh
```

단계별로 나눠 돌리려면 필요한 줄만 복사해 쓰면 된다.

### 1단계 — 데이터 준비

| 스크립트 | 하는 일 |
|---|---|
| `make_val_split.py` | Tsinghua validation 을 dev / test 로 나눈다 |
| `index_build.py` | Tsinghua 127클래스 인덱스 (제외 3클래스: `chinese_rural_dog`, `dhole`, `African_hunting_dog`) |
| `download_uf_dogs.py` | UF 공개 페이지에서 사진표를 받는다 |
| `split_uf_panels.py` | 개체당 한 장인 원본을 얼굴 칸·전신 칸으로 나눈다 |
| `parse_uf_dna.py` | DNA 결과 표 파싱 |
| `draft_uf_breed_map.py` | 품종 매핑 초안 → 손으로 확정해 `configs/breed_map.csv` |
| `make_uf_eval_index.py` | 평가셋 인덱스 |
| `build_uf_truth.py` | 정답 비율표 (DNA % / 100, 합이 100 이 아니어도 늘리지 않는다) |
| `build_top1_truth.py` | Top-1 정답표 (`status=정확` 매핑만) |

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

조건은 `configs/conditions.yaml` 에 있다. 원본, 얼굴 칸, 전신 칸, 배경,
블러(Gaussian σ = 1, 3, 6, 12), 흑백. 변형 이미지는 PNG 로 저장해 재저장
손실을 없앤다. 흑백은 SIFT 에서 원본과 같아지므로 SIFT 조건에서 뺀다.

> 얼굴·전신은 UF 원본의 좌우 칸을 나눈 것이고 분할 마스크가 아니다.
> 결과에서 `panel_face` / `panel_body` 로 적으며 영역 제거 실험으로
> 해석하지 않는다.

### 6단계 — 표와 그림

```bash
python scripts/summarize_classifier.py
python scripts/summarize_prototype.py
python scripts/report_figures.py
python scripts/plot_results.py
```

그림은 저장소에 커밋하지 않는다. 최종본은 Drive 에 있다.

### 테스트

```bash
python -m pytest tests/ -q
```

## 4. 학습된 모델

| 폴더 | 파일 | 형식 |
|---|---|---|
| `models/classifier/` | `RQ1-{clip,dinov2,dinov3,sift}-clf-s{1,2,3}_linear_weights.npz` | `weight (127,d)`, `bias (127,)`, `classes (127,)` |
| `models/mixing/` | `RQ1-{clip,dinov2,dinov3,sift}-mix-v2-s{1,2,3}-lr3e-3.pt` | `state`, `classes`, `mu`, `sd` |

분류기 입력은 행별 L2 정규화, 섞기 모델은 체크포인트에 든 `mu`/`sd` 로
표준화한다. 각 폴더의 `README` 에 추론 식이 있다. 합계 7.4MB 라 저장소에 둔다.

## 5. 데모

사진 한 장을 올리면 품종 혼합 비율을 추정해 보여 주는 Gradio 데모다.

**▶ <https://huggingface.co/spaces/alsrudee/cvpuppy>** (Hugging Face Spaces, ZeroGPU)

DINOv2 특징에 A 분류기와 C 섞기 학습 헤드를 얹어 돌린다. 확신이 낮으면
비율을 내지 않고 판단 보류로 표시한다. UF 사진과 DNA 결과는 데모에
들어가지 않는다.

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

## 6. Drive 에 있는 것

저장소에는 코드·설정·가중치·집계 결과만 둔다. 나머지는 팀 Drive 다.

**▶ [팀 공유 Drive](https://drive.google.com/drive/folders/1zi4-NJa_IP67x02UJDq7QVUFX-v-znOQ)**
— 접근 권한을 받은 팀원과 평가자만 열 수 있다. 권한이 필요하면 팀에 요청한다.

| Drive 폴더 | 들어 있는 것 |
|---|---|
| `00_COMMON` | DNA 정답(`dna_UF.csv`), 최종 `breed_map.csv`, `split.csv`, 개체 index, 평가 정의 |
| `A` | 분류기 학습 산출물, 방법론·결과 문서 |
| `B` | 특징 `.npy` 묶음, 프로토타입 분해 문서 |
| `C` | SIFT 코드북·특징, 체크포인트 사본, 섞기 학습 방법론·SIFT 분석 문서 |
| `D` | SAM3 체크포인트, 마스크, 변형 이미지, RQ2 문서 |
| `99_REPORT_PRESENTATION` | 원고(영문·국문), 그림, 발표자료, 시연 영상 |

UF 자료의 이용 조건에 따라 **개별 사진, 개체별 DNA 결과, 그로부터 만든 특징을
이 저장소에 올리지 않는다.** 집계 결과만 보고한다. 출처와 받는 방법은 7절에 있다.

## 7. 데이터·모델 출처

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

- 페이지: <https://sheltermedicine.vetmed.ufl.edu/research/current-studies/dog-breed-identification/dog-breed-dna-and-survey-results/>
- University of Florida College of Veterinary Medicine, Maddie's Shelter
  Medicine Program 이 공개한 개 품종 식별 자료. 보호소 개 100마리의 사진,
  DNA 검사 결과, 개 전문가 5,000명 이상의 설문 응답이 함께 있다
- 믹스견 **97마리**만 평가에 쓴다. 단일 품종 3마리는 제외
- 이 페이지는 DNA 검사 회사와 품종 패널을 밝히지 않는다
- `scripts/download_uf_dogs.py` 가 공개 페이지에서 직접 받아 온다
  (요청 간격 1초). **사진, 개체별 DNA 결과, 그로부터 만든 특징은
  재배포하지 않는다.** 자료 제공처에 사용 허가를 요청했고 회신을 기다리고 있다

### 사전학습 모델

Hugging Face Hub 에서 받는다. 미세조정 없이 특징 추출에만 쓴다.

| 추출기 | 체크포인트 | 차원 | 원 논문 |
|---|---|---:|---|
| CLIP ViT-B/16 | `openai/clip-vit-base-patch16` | 512 | Radford 외 (2021) |
| DINOv2 ViT-B/14 | `facebook/dinov2-base` | 768 | Oquab 외 (2024) |
| DINOv3 ViT-B/16 | `facebook/dinov3-vitb16-pretrain-lvd1689m` | 768 | Siméoni 외 (2025) |
| SIFT BoVW | 사전학습 없음. 코드북을 직접 학습 | 512 | Lowe (2004) |

RQ2 의 영역 분할에는 SAM 3 (`facebookresearch/sam3`) 를 쓴다.
`scripts/build_d_notebook.py` 가 만드는 Colab 노트북이 설치한다.

전체 참고문헌은 Drive `99_REPORT_PRESENTATION` 의 원고에 있다.

## 8. 담당

| 담당 | 맡은 부분 |
|---|---|
| A | 순종 분류기, 평가 정의와 채점 |
| B | 특징 추출, 프로토타입 분해(FCLS), 원고 |
| C | 합성 혼합 학습, SIFT BoVW, SIFT 실패 분석 |
| D | RQ2 단서 변형 실험 |

## 9. 라이선스

코드는 MIT (`LICENSE`). UF 자료와 Tsinghua Dogs 데이터셋은 각자의 이용 조건을
따르며 이 라이선스가 적용되지 않는다.

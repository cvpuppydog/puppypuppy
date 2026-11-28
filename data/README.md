# 데이터 폴더 안내

이 폴더의 CSV 파일은 제출용 경로 연결을 위한 빈 placeholder다. 실제 사진, DNA 결과, 개체별 예측값, 특징 파일은 포함하지 않는다.

실행할 때는 각 파일을 실제 데이터로 교체해야 한다. 빈 파일 상태에서는 데이터 준비 단계가 실행되지 않으며, 코드가 참조할 상대 경로와 파일명만 확인할 수 있다.

## 데이터 준비 순서

1. Tsinghua Dogs 원본 이미지·annotation·train/validation 목록을 `data/tsinghua/` 아래에 둔다.
2. UF 공개 평가 자료를 별도 권한이 있는 위치에서 준비한다.
3. `dna_UF.csv`와 `breed_map.csv`를 이용해 평가 정답을 확정한다.
4. `eval_index_UF_panels.csv`에 평가 이미지의 상대 경로, 개체 ID, split, panel 정보를 만든다.
5. `truth_UF.csv`와 Top-1 정답표를 만든다.
6. 특징 추출 결과는 `outputs/features/`, 예측 결과는 `outputs/preds/`, 실행 로그는 `outputs/logs/`, C 파트 작업 파일은 `outputs/c_work/`에 저장한다. `outputs/`는 `.gitignore`가 막고 있어 커밋되지 않는다.

## 공개 범위

사진, DNA 원자료, 개체별 정답·예측, `.npy`/`.npz` 특징 묶음은 제출본에 넣지 않는다. 제출본에는 코드, 설정, 모델 가중치, 개인 식별이 불가능한 집계 결과만 둔다.

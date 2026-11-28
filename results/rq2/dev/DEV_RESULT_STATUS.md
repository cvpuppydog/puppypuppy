# D RQ2 dev 실행 결과

## 완료 확인

- dev 원본 이미지: 20장
- SAM3 mask 입력: 20장 (원본 보존용 raw mask는 별도 보관하며 집계에서 제외)
- 변형 이미지: 300장 = 20장 × (8개 기본 조건 + 7개 matched control)
- `scores_dev.csv`: 270행
- `extra_drop_dev.csv`: 360행
- 특징기: CLIP, DINOv2, DINOv3, SIFT
- seed: 1, 2, 3
- 최종 기본 조건에는 `background`와 `dog_blur`가 없음

## 결과 출처

표와 그래프는 팀 Drive의 검증된 GPU 산출물에서 로컬 D 작업 폴더로 통합했다. 이 로컬 Windows 환경에서는 딥 모델을 새로 CPU 재추론하려다 모델 로딩 단계에서 중단되었으므로, 새 CPU 실행값을 결과로 사용하지 않았다.

`extra_drop` 계산에는 변형과 matched control이 모두 필요하다. 따라서 실제 결과표에는 control 조건이 계산에 사용되지만, 최종 해석 조건은 다음 8개로 고정한다.

`original / gray / blur_01 / blur_03 / blur_06 / blur_12 / panel_face / panel_body`

SIFT는 전달된 자산 범위상 패널 조건이 없는 결과이며, `scores_dev.csv`와 `extra_drop_dev.csv`의 `scope` 및 source 열에 이를 표시했다.

검증 상세는 같은 폴더의 `D_DEV_VALIDATION.json`을 참고한다.

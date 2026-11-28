A파트 순종 분류기 (12개 = 추출기 4종 x 시드 3)

RQ1-{clip,dinov2,dinov3,sift}-clf-s{1,2,3}_linear_weights.npz

키: weight (127, d) float32, bias (127,) float32, classes (127,) 문자열

  추출기    d      입력 배열
  clip      512    CLS 벡터
  dinov2    768    CLS 벡터
  dinov3    768    CLS 벡터
  sift      512    BoVW 히스토그램

입력 전처리: 행별 L2 정규화. 섞기 모델과 달리 mu/sd 표준화를 쓰지 않는다.
전처리 규격 전문은 ../../configs/preprocessing_classifier.md 참고.

사용:
  import numpy as np
  ck = np.load(path, allow_pickle=True)
  Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
  logits = Xn @ ck["weight"].T + ck["bias"]
  P = np.exp(logits - logits.max(1, keepdims=True))
  P /= P.sum(1, keepdims=True)          # P[:, i] -> ck["classes"][i]

학습: Tsinghua Dogs 127클래스 one-hot 교차엔트로피. UF 자료에서 유래한
      정보는 들어 있지 않다.

채점: 시드 3개의 개체별 확률을 평균한 뒤 채점한 값이 대표값이고,
      시드별 최소~최대 범위를 함께 본다. 푸들 계열 4클래스는 top-3 전에
      합치며, Top-1 은 합치기 전 127클래스로 낸다.

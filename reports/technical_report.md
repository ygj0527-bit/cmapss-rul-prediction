# R-003 | Technical analysis and validation report
2026-12-31 · Fixed protocol · NASA FD001

## Problem and data
단일 운전 조건과 단일 열화 모드의 공개 민간 항공 엔진 시뮬레이션을 이용한 RUL 회귀 실습. SHA-256 `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f` 검증. 학습 20,631행/100대, 테스트 13,096행/100대. 각 학습 엔진에서 마지막 고장 사이클 − 현재 사이클을 RUL로 정의한다.

## Evaluation protocol
GroupShuffleSplit(seed 42) 80대/20대 분리. 검증 엔진의 가상 종료점은 seed 2026, 수명 30~90% 중 사전 고정 방식 선택. 현재 cycle + 학습 변동 센서 15개의 현재값과 최근 5회 평균 = 31개. 미래 데이터·엔진 ID 제외. 학습 표준화. Age baseline = 학습 총수명 중앙값 199 − 현재 cycle, 0 하한. Ridge alpha10, RF 160 trees/depth14/min leaf5/seed42.

| 검증 모델 | RMSE |
|---|---:|
| 나이 기준 | 40.68 |
| Ridge | 28.45 |
| RF | 24.02 |

## Test results (100 engines, one final observation per engine)
| Model | RMSE | MAE | 평균 오차 |
|---|---:|---:|---:|
| Age baseline | 39.85 | 31.05 | -4.89 |
| RF | 29.46 | 21.39 | +10.04 |

![Error distribution](../figures/error_hist.png)

RF가 기준선 대비 RMSE 26.1% 감소. 과대평가 64대, 과소평가 36대. 절대오차 90번째 백분위수 47.48 cycles. 5,000회 엔진 단위 짝지어진 부트스트랩(고정 seed 42)의 기술적 95% 구간: RF RMSE 24.28~34.58, 기준선 대비 RMSE 감소율 9.51~39.89%. 학습 불확실성 전체 또는 다른 설비로의 일반화 평가가 아니다.

## Independent validation
- 원본 SHA-256 일치, 코드 전체 재학습·모델 선택·공식 테스트 재실행.
- 선택 모델, 엔진 분할, 시드, RMSE/MAE 및 오차 방향 재현; JSON의 일부 수치 차이는 1e-13 미만의 부동소수점 차이.
- 독립 코드로 생성 예측의 RMSE, MAE, 편향, 과대추정 수, 오차 분위수 재계산.
- [Audit JSON](independent_audit.json). 행 단위 데이터·예측은 저장소에서 제외, 재실행 시 생성한다.

## Limitations and next study
검증 엔진 20대, 가상 절단 분포와 실제 테스트 차이, FD001 단일 모의 조건, 실제 실무 장비 안전 판정에 사용할 수 없음. 후속 개발은 독립 조건과 데이터로 설계하며 동일 테스트 결과에 맞춰 튜닝하지 않는다.

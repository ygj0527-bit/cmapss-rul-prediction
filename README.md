# C-MAPSS FD001 | Remaining Useful Life Prediction
**엔진 단위 분할과 과거 시계열 특징으로 민간 항공 엔진 모의 데이터의 잔여수명을 추정하는 예지보전 학습 프로젝트**

[기술 분석 보고서](reports/technical_report.md) · [독립 검증 코드](audit_fixed_results.py) · [검증 결과](reports/independent_audit.json)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikit-learn&logoColor=white) ![Reproduction](https://img.shields.io/badge/2026--12--31-metrics_reproduced-238636)

| 평가 항목 | 결과 |
|---|---:|
| 공식 테스트 | 100대 엔진 |
| RMSE | **29.46 cycles** (기준선 39.85) |
| MAE | **21.39 cycles** |
| 기준선 대비 RMSE 감소 | 26.1% |
| 평균 오차 (예측−정답) | +10.04 cycles |

![Test RUL predictions](figures/test_scatter.png)

**판단:** 모의 데이터의 고정 테스트에서 오차 감소를 확인했지만 과대예측 64/100대. 이 모델을 실제 보전이나 안전판정에 사용하지 않는다.

## Evaluation design
```mermaid
flowchart LR
 A[NASA FD001 trajectories] --> B[80 train engines / 20 validation engines]
 B --> C[Current plus trailing 5-cycle sensors]
 C --> D[Validation RMSE: baseline vs Ridge vs RF]
 D --> E[Fixed RF / official test 100 engines]
 E --> F[RMSE, MAE, bias and tail errors]
```

100대 학습 엔진의 경로로 학습·검증을 분리하고, 검증 엔진은 가상 종료점까지만 관측한다. 31개 특징 및 시간 방향 이동평균을 사용한다.

## Reproduce
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_cmapss.py
python audit_fixed_results.py
```
Python 3.12.16. 원본 ZIP은 공식 NASA 주소에서 받아 고정 SHA-256을 검증한다. 실제 원자료와 행 단위 예측은 Git에 포함하지 않는다. 스크립트 실행 시 생성되며 독립 검증 코드는 해당 파일을 사용한다. Colab에서는 실습 노트북을 순서대로 실행한다.

## Evidence
`run_cmapss.py` 분석 파이프라인 · `selection.json` 검증 모델 선택 · `results.json` 고정 최종 결과 · `reports/` 재검증/불확실성 분석.

**데이터:** [NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), Saxena et al. (2008). 공개 접근 모의 데이터로, 원본 파일은 재배포하지 않는다.

**기여 범위:** AI 보조 학습 프로젝트로 코드 재현은 AI 지원 환경에서 수행. 연기정의 독립 재현 및 결과 해석은 별도 과제. 신규 학술 성과 또는 실제 안전·설비 상태 판정 성능을 주장하지 않는다.

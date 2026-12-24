# Phase 17: 저가권 전수 무누수 백테스트 × AI 머신러닝 v3 진화 스펙

## 1. 배경 및 목표
Run #51589075539 실전 결과 분석에서 확인된 두 가지 병목을 동시에 해결한다.
1. **ML 표본 부족 및 선택 편향**: 기존 `ml-bootstrap`은 시총 상위 600종목·오프셋당 20건·`min_score=35`·수급 컷오프 조건으로 184건(`train 106 / OOS 78`)만 수집했다. 그 결과 OOS 승률(`42.2%` vs 규칙 `39.7%`)과 수익률(`+0.96%` vs `-0.32%`)은 규칙을 앞섰으나 표본 부족으로 확률 보정이 흔들려 `Brier 0.261 > 0.25`, `OOS AUC 0.485`로 `SHADOW` 상태에 머물렀다.
2. **저가권 전수 패턴 학습 부재**: 실전 기준 저가권(52주 저점 +2%~+35%, 고점 -25% 이하)에는 매 거래일 **240종목 이상**이 존재한다. 규칙 상위 소수 종목만 학습하면 "같은 저가권에서 왜 어떤 종목은 60일 뒤 +30%↑ 급등하고 어떤 종목은 더 하락하는가"의 경계면을 학습하지 못한다.

**목표**:
- 전 종목(`KOSPI+KOSDAQ`)의 **저가권 전체(Stage 1 통과 & 저점 +2~35% & 고점 -25%↓)**를 과거 12개 시점(`70..235`거래일 전)에 걸쳐 **무누수 전수 백테스트**하여 **1,500~2,500건 이상**의 균형 학습 원장을 구축한다.
- Phase 15에서 검증된 **T0 이륙 패턴 4피처**를 추가해 ML을 **20피처 v3 (`ml-lowzone-v3`)**로 업그레이드하고, **학습셋 내부 시계열 분할 기반 Platt 확률 보정**을 도입해 `Brier ≤ 0.25` 및 `OOS AUC` 개선(`SHADOW → ACTIVE` 승격)을 달성한다.

---

## 2. Part A — 저가권 전수 무누수 백테스트 (`ml/bootstrap.py`, `cli.py`)

### 2.1 CLI 확장 (`python -m k_bottom_radar ml-bootstrap`)
- `--max-stocks`: 기존 양수 정수 외에 `0` 또는 `"all"` 허용(`None`으로 처리하여 KOSPI·KOSDAQ 전 종목 수집).
- `--low-zone-all` (`action="store_true"`): 저가권 전수 백테스트 모드 활성화.
- `--top-per-offset`: `0`이면 오프셋당 상한 해제(저가권 전체 기록).
- `--summary-output` (`Path`, optional): 저가권 전수 백테스트 집계 JSON 저장 경로 (예: `data/history/low_zone_backtest_summary.json`).

### 2.2 `--low-zone-all` 필터 및 무누수 규칙
각 과거 오프셋 `anchor_index = len(daily) - offset - 1` (`anchor_index >= 60`, `anchor_index + 60 < len(daily)`)에서:
1. **무누수 시점 고정**: `anchor_index` 이후 일봉·수급·지수는 일절 참조 금지. 현재 시점 재무(`pbr`, `roe_pct`, `debt_ratio_pct`, `op_margin_pct`, `earnings_turnaround`, `overhang`)는 `_masked_profile()`로 마스킹.
2. **저가권 전수 대상 조건**:
   - 역사적 Stage 1 통과(`normal_listing`, `is_common_stock`, 역사적 추정 시총 >= `config.min_market_cap_eok`, 20D 평균 거래대금 >= `config.min_avg_value_20d_eok`)
   - `2.0 <= dist_from_52w_low_pct <= 35.0` AND `dist_from_52w_high_pct <= -25.0`
3. **선택 편향 제거**:
   - `--low-zone-all` 모드에서는 `min_score` 컷오프, `passes_smart_flow_cutoff`, 업종당 종목 수 캡(`max_candidates_per_sector`)을 **적용하지 않는다**. (오르는 저가주와 못 오르는 저가주 전체를 그대로 기록)
   - `top_per_offset == 0`이면 해당 오프셋의 저가권 전체 종목을 원장에 저장한다.
4. **성과 채점**:
   - `score_future_bars(entry_price, daily[anchor+1:anchor+61])`로 `return_20d_pct`, `return_60d_pct`, `max_return_60d_pct`, `min_return_60d_pct`, `hit_tp1_60d` 채점.
5. **요약 JSON (`--summary-output`, 선택)**:
   - `total_samples`, `offset_count`, `hit_rate_20d_pct`, `hit_rate_60d_pct`, `tp1_hit_rate_60d_pct`, `avg_return_20d_pct`, `avg_return_60d_pct`, `t0_top_quartile_hit_rate_60d_pct`, `t0_bottom_quartile_hit_rate_60d_pct`, `periods` 배열.

---

## 3. Part B — 20피처 ML v3 확장 (`ml_models.py`, `models.py`, `pipeline.py`, `ml/ledger.py`, `ml/trainer.py`)

### 3.1 신규 T0 이륙 패턴 4피처 (기존 16피처 뒤에 추가, 100% 하위 호환)
| # | 필드명 (`FEATURE_NAMES`) | 한글 라벨 (`FEATURE_LABELS`) | 산출식 |
|---:|---|---|---|
| 17 | `ma20_gap_pct` | `20일선 이격도(%)` | `(close / ma20 - 1) * 100` (`ma20 > 0`일 때, 아니면 `None`) |
| 18 | `ma20_slope_pct` | `20일선 기울기(%)` | `(ma20 / prev_ma20 - 1) * 100` (20거래일 전 `ma20 > 0`일 때, 아니면 `None`) |
| 19 | `vol_breakout_10d` | `최근 10일 기준봉 출현` | 최근 10봉 내 `close >= open * 1.03` & `volume >= 1.8 * prior_20d_avg_vol`이면 `1.0`, 아니면 `0.0` |
| 20 | `t0_match_score` | `T0 이륙 패턴 점수` | `score_t0_launch_match(stock, flow_available=...)` (`0.0 ~ 100.0`) |

### 3.2 계약 하위 호환성
- `MLFeatureVector`와 `CandidateStock`에 위 4개 필드를 모두 `float | None = None` 선택 필드로 추가한다 (`DATA_CONTRACT v1.0.0` 기존 JSON 100% 호환).
- `ml/trainer.py`의 `_load_active()`는 기존 `14피처`, `16피처`, 신규 `20피처` 모델 아티팩트를 모두 호환 로드할 수 있어야 한다.
- `pipeline.py` (`_build_stock_features`, 후보 생성) 및 `ml/bootstrap.py` (`_feature_vector`) 및 `ml/ledger.py` (`_extract_features_from_candidate`) 및 `ml/trainer.py` (`_candidate_features`)에서 4개 필드를 일관되게 채운다.

---

## 4. Part C — 무누수 확률 보정(Platt Calibration) 및 튜닝 (`ml/trainer.py`, `ml_models.py`)

1. **L2 정규화 그리드 확장**: `L2_REG_GRID = (0.5, 1.0, 3.0, 10.0, 30.0, 100.0)`
2. **학습셋 내부 시계열 분할 기반 Platt 확률 보정**:
   - `train_rows` 내부를 시간순 75%/25%(`inner_train`, `inner_val`)로 분할한다.
   - `inner_train`으로 로지스틱+스텀프 앙상블을 적합하고, `inner_val`의 예측 로짓 `z = log(p / (1 - p))`에 대해 1차원 정규화 로지스틱(`sigmoid(a * z + b)`, `a > 0`)을 적합해 `(calibration_slope, calibration_intercept)`를 구한다.
   - 보정 적용 후 `inner_val`의 Brier 점수가 보정 전보다 개선될 때만 보정 계수를 채택하고, 아니면 `(1.0, 0.0)` 항등 변환을 유지한다.
   - `MLModelArtifact`에 선택 필드 `calibration_slope: float = 1.0`, `calibration_intercept: float = 0.0`을 추가한다 (기존 아티팩트 호환).
3. **고확신 구간 컷오프 보정 (`_decision_threshold`)**:
   - 저가권 전수 표본은 양성 비율이 낮으므로 `train_rows` 내부 `inner_val` 보정 확률의 상위 구간(예: 50~80 백분위 후보 중 `min_selected_ratio >= 0.15` 조건에서 평균 60D 수익률·승률이 가장 높은 컷오프, `[0.20, 0.70]` 클램핑)을 선택한다. `inner_val`이 작으면 기존 중앙값 fallback을 사용한다.
4. **모델 버전 & 승격 가드레일**:
   - 모델 버전: `"ml-lowzone-v3"`
   - 승격 가드레일 유지: `brier <= 0.25`, `ml_hit >= rule_hit`, `ml_return >= rule_return`, `ml_selected_count >= min_oos_selected`.

---

## 5. 검증 기준
- `python -m py_compile $(git ls-files '*.py')` 통과
- `pytest -q` 전체 통과 (기존 238개 + 신규 회귀 테스트):
  - `ml-bootstrap --low-zone-all`이 저가권 상승·하락 종목을 모두(선택 편향 없이) 무누수로 수집하고 20피처를 채우는지 검증
  - 14/16/20피처 아티팩트·원장 하위 호환 검증
  - Platt 확률 보정이 `inner_val` Brier를 개선할 때만 적용되고 `oos_rows` 누수가 없는지 검증
  - `validate-ml` 및 `data/ml_snapshot.sample.json` 통과

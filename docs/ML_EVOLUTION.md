# Phase 4: 자가학습 머신러닝 진화 명세 및 계약 (`ML_EVOLUTION.md`)

> **목적**: 매일 생성되는 추천 종목과 당시 피처를 영구 누적(`data/history/picks_ledger.jsonl`)하고, 20·60거래일 뒤 실제 수익률을 자동 채점한 뒤, **해석 가능한 경량 ML 모델(L2 규제 로지스틱 회귀)**을 시간순 워크포워드(Walk-Forward) 가드레일 하에 주기적으로 재학습·승격하는 3단계 진화 시스템 명세입니다.
>
> **호환성 원칙**: 기존 `data/radar_snapshot.json` (`DATA_CONTRACT.md` v1.0.0)과 `data/exit_snapshot.json` (`EXIT_CONTRACT.md` v1.0.0) 스키마는 변경하지 않고, ML 전용 출력 파일 `data/ml_snapshot.json`을 별도로 생성해 프론트엔드에서 결합 표시합니다.

---

## 1. 3단계 진화 파이프라인

### Stage 1: 일일 추천 히스토리 누적 & 실전 성과 자동 채점 (`ml/ledger.py`)
- **저장 위치**: `data/history/picks_ledger.jsonl` (JSON Lines, `(market_date, ticker)` 기준 멱등 업서트)
- **일일 기록 (`track`)**: `data/radar_snapshot.json`의 후보 종목(`data_mode == "live"`일 때 기본 기록, `--allow-sample`로 테스트 가능)을 12개 정규화 피처 벡터와 함께 기록합니다.
- **표준 12개 피처 (Look-ahead 금지)**:
  1. `dist_from_52w_low_pct` — 52주 저점 이격 (%)
  2. `dist_from_52w_high_pct` — 52주 고점 할인 (%)
  3. `volume_ratio_20d` — 20일 평균 대비 거래량 배수
  4. `smart_money_mcap_pct` — 20D 외인·기관 순매수 시총비 (%)
  5. `twin_buy_days` — 20D 외인·기관 쌍끌이 일수
  6. `divergence_detected` — 주가-수급 괴리 여부 (`0.0` 또는 `1.0`)
  7. `catchup_gap_pct` — 업종 대장주 대비 키맞추기 갭 (%p)
  8. `leader_dist_52w_high_pct` — 업종 대장주 52주 고점 이격 (%)
  9. `pbr` — PBR (결측 시 학습셋 중앙값 대체)
  10. `roe_pct` — ROE (%)
  11. `debt_ratio_pct` — 부채비율 (%)
  12. `op_margin_pct` — 영업이익률 (%)
- **자동 성과 채점 (`evaluate_outcomes`)**:
  - `market_date` 이후 20거래일 이상 경과하고 `return_20d_pct`가 `null`인 항목 → 20거래일 종가 수익률 채점
  - 60거래일 이상 경과하고 `return_60d_pct`가 `null`인 항목 → 60거래일 종가 수익률, 기간 최고 수익률(`max_return_60d_pct`), 최저 수익률(`min_return_60d_pct`), 익절 성공 여부(`hit_tp1_60d`: 60거래일 내 `-8%` 손절 전 `+18%` 도달 또는 60일 수익률 `>= +10%`) 채점

---

### Stage 2: 해석 가능한 경량 ML 모델 (`ml/trainer.py`)
- **알고리즘**: **순수 NumPy 기반 L2 규제 로지스틱 회귀(L2-Regularized Logistic Regression)**
  - 추가 무거운 라이브러리 없이 `numpy`만으로 100% 결정적(deterministic) 학습 및 JSON 직렬화(`data/ml/model_active.json`)
  - 전처리: 결측치 중앙값 대체(train fold 통계만 사용) + Z-score 표준화(train fold 평균/표준편차만 사용, 분산 0 방어)
  - 목적함수: 가중 이진 교차 엔트로피 + `0.5 * l2_reg * ||w||^2` (초기 `l2_reg = 1.0`)
- **학습 표본 구성**:
  - 실전 채점 완료된 `picks_ledger.jsonl` 행(가중치 `2.0x`) + (초기 부트스트랩용) 과거 컷오프 학습 번들 행(가중치 `1.0x`)
  - 타깃 라벨 `y = 1`: `hit_tp1_60d is True` 또는 `return_60d_pct >= 10.0`, 그 외 `y = 0`
- **예측 출력**: 현재 `radar_snapshot.json`의 각 후보 종목에 대해 60일 상승 확률 `win_prob_60d_pct` (`0.0 ~ 100.0`) 및 주요 기여 팩터 2개를 산출합니다.

---

### Stage 3: 시간순 Walk-Forward 승격 가드레일 (Champion vs Challenger)
- **누수 방지 분할**: 절대로 무작위 셔플(random split)하지 않고, 반드시 `market_date` 기준 시간순 분할(과거 70% 학습 → 최근 30% 미학습 Out-of-Sample 검증)을 수행합니다.
- **자동 승격 조건 (모두 충족해야 `ACTIVE` 승격)**:
  1. `train_samples >= 30` AND `oos_samples >= 10`
  2. `ml_oos_hit_rate_60d_pct >= rule_oos_hit_rate_60d_pct`
  3. `ml_oos_avg_return_60d_pct >= rule_oos_avg_return_60d_pct`
  4. 기존 Champion 모델(`model_active.json`)이 존재하면, 새 Challenger의 OOS 평균 수익률 및 Brier 점수가 기존 Champion 이상일 것
- **미충족 시 안전 동작 (`SHADOW` 모드)**:
  - 기존 Champion을 덮어쓰지 않고(최초엔 `SHADOW` 유지), `promotion_verdict = "REJECTED_GUARDRAIL"` 또는 `"INSUFFICIENT_DATA"`와 구체적 사유를 `ml_snapshot.json`에 투명하게 기록합니다.

---

## 2. 출력 파일 계약: `data/ml_snapshot.json` (`schema_version: "1.0.0"`)

```json
{
  "schema_version": "1.0.0",
  "meta": {
    "generated_at": "2026-12-23T16:40:00+09:00",
    "market_date": "2026-12-23",
    "data_mode": "sample",
    "model_status": "SHADOW",
    "model_version": "ml-logreg-v0",
    "last_trained_at": "2026-12-23T16:40:00+09:00",
    "promotion_verdict": "INSUFFICIENT_DATA",
    "promotion_reason": "실전 채점 표본이 최소 기준(30건) 미만이라 SHADOW 모드로 누적 중입니다."
  },
  "ledger_stats": {
    "total_logged_picks": 33,
    "evaluated_20d_count": 12,
    "evaluated_60d_count": 0,
    "live_hit_rate_20d_pct": 58.3,
    "live_avg_return_20d_pct": 4.2,
    "live_hit_rate_60d_pct": null,
    "live_avg_return_60d_pct": null,
    "first_logged_date": "2026-12-23",
    "latest_logged_date": "2026-12-23"
  },
  "validation": {
    "train_samples": 0,
    "oos_samples": 0,
    "ml_oos_hit_rate_60d_pct": 0.0,
    "rule_oos_hit_rate_60d_pct": 0.0,
    "ml_oos_avg_return_60d_pct": 0.0,
    "rule_oos_avg_return_60d_pct": 0.0,
    "brier_score": 0.25
  },
  "feature_importances": [
    {
      "feature": "smart_money_mcap_pct",
      "label": "20D 외인·기관 시총비 수급",
      "weight": 0.64,
      "direction": "positive"
    }
  ],
  "predictions": [
    {
      "ticker": "102710",
      "name": "이엔에프테크놀로지",
      "win_prob_60d_pct": 67.4,
      "confidence": "MEDIUM",
      "top_drivers": ["20D 외인·기관 시총비 수급(+)", "업종 대장주 키맞추기 갭(+)"]
    }
  ]
}
```

### 필수 불변식
1. `meta.model_status`는 `"ACTIVE" | "SHADOW"` 중 하나여야 합니다.
2. `meta.promotion_verdict`는 `"PROMOTED" | "KEPT_CHAMPION" | "REJECTED_GUARDRAIL" | "INSUFFICIENT_DATA"` 중 하나여야 합니다.
3. `validation.brier_score`는 `0.0 <= brier_score <= 1.0` 범위여야 합니다.
4. `predictions[].win_prob_60d_pct`는 `0.0 <= p <= 100.0` 범위여야 합니다.
5. `feature_importances`는 `abs(weight)` 내림차순으로 정렬되어야 합니다.

---

## 3. Phase 5: 무누수 역사적 부트스트랩 · 피처 정밀화 · 하이브리드 랭킹

초기 실전 원장(`picks_ledger.jsonl`)이 60거래일 성숙 표본 40건에 도달하기까지 약 3개월의 공백을 해소하고, 실전 스캔에서 발견된 피처 왜곡을 보정하기 위한 고도화 규격입니다.

### 3.1 무누수 역사적 부트스트랩 (`ml-bootstrap` → `data/history/bootstrap_ledger.jsonl`)
- **과거 시점 재생**: 최근 550일 이상의 일봉·투자자 수급 이력에서 20거래일 간격으로 최소 8개 과거 컷오프(`offset = 70, 90, 110, 130, 150, 170, 190, 210` 거래일 전)를 재생합니다.
- **Zero-Leakage 규칙**:
  1. 각 과거 시점 `anchor_index` 이후의 가격·거래량·수급 데이터는 피처 계산에 절대 포함하지 않습니다 (`end_index=anchor_index`).
  2. 네이버 연간 재무 API는 과거 시점 스냅샷을 제공하지 않으므로, 부트스트랩 레코드의 재무 피처 4개(`pbr`, `roe_pct`, `debt_ratio_pct`, `op_margin_pct`)는 반드시 **`null`로 마스킹**해 미래 재무 누수를 차단합니다.
  3. 각 과거 시점 후보에 대해 실제 경과한 20·60거래일 수익률(`return_20d_pct`, `return_60d_pct`, `max_return_60d_pct`, `min_return_60d_pct`, `hit_tp1_60d`)을 즉시 채점합니다.
  4. 실전 원장(`picks_ledger.jsonl`)과 분리 저장(`data/history/bootstrap_ledger.jsonl`)하며, 학습 시 실전 표본에는 `2.0x` 가중치를 부여하고, **실전 60D 채점 완료 표본이 60건 이상 누적되면 부트스트랩을 제외하고 실전 표본만으로 자동 전환**합니다.

### 3.2 Walk-Forward 승격 가드레일 보강 (`ml/trainer.py`)
- 기존 승격 기준(`train >= 30`, `oos >= 10`, `ml_hit >= rule_hit`, `ml_return >= rule_return`, Champion 비교)에 아래 두 가지를 추가합니다:
  1. **최소 선택 표본 방어**: OOS 검증셋에서 ML이 `p >= 0.5`로 선택한 종목이 최소 `3`건 이상이어야 승격 가능(1~2건 우연 적중 과적합 차단).
  2. **확률 보정 하한**: `brier_score <= 0.25` (무작위 동전 던지기 수준보다 나쁜 확률 예측 모델 승격 차단).

### 3.3 실전 피처 정밀화 (`pipeline.py`, `collectors/naver.py`)
- **업종 대장주 선정 & 키맞추기 갭 정규화**:
  - 동일 업종 내 52주 신고가 근접(`dist_from_52w_high_pct >= -15%`) 종목 중 시가총액 최대 종목을 우선 대장주로 선정하고, 해당 종목이 없을 때만 업종 시총 최대 종목으로 폴백합니다.
  - `catchup_gap_pct`는 무제한 `leader_low - own_low` 대신 **52주 레인지 내 상대 위치 차이** (`pos_52w = clamp((close - low_52w) / (high_52w - low_52w) * 100, 0, 100)`, `catchup_gap_pct = round(max(0.0, leader_pos_52w - own_pos_52w), 2)`)로 계산해 `0 ~ 100%p` 범위로 정규화합니다.
- **2-Pass 후보 분기 실적 모멘텀 보강**:
  - 600종목 전체 속도를 유지하기 위해 2-Pass 생존 후보에만 네이버 `/finance/quarter`에서 최근 2개 확정 분기 영업이익률 변화(`op_margin_change_qoq_pct`) 및 분기 흑자 전환(`earnings_turnaround`)을 보강 파싱합니다.

### 3.4 UI 하이브리드 랭킹 (`web/app.js`)
- `data/ml_snapshot.json`의 예측값이 존재할 때 레이더 테이블에 종목별 AI 60D 상승확률 배지를 표시하고, `규칙+AI 하이브리드순`(`0.6 * total_score + 0.4 * win_prob_60d_pct`) 및 `AI 60D 상승확률순` 정렬을 지원합니다.


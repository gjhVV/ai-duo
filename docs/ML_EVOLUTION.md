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

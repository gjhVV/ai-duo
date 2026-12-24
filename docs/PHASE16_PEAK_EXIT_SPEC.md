# Phase 16 Technical Specification — 52주 신고가 고가 전후(Peak) 데이터 검증 · 예술적 매도 시점 백테스트 엔진

> **Collaboration Split (`AGENTS.md`)**
> - **Antigravity**: 본 스펙 정의(`docs/PHASE16_PEAK_EXIT_SPEC.md`), 샘플 픽스처(`data/peak_exit_snapshot.sample.json`), `매도 시그널 (Exit)` 탭 하단 예술적 매도 랩 UI(`web/`), PR 검수 및 워크플로 연동(`.github/workflows/`)
> - **Codex**: 백엔드 Pydantic 계약·52주 고가 전후 분배 분석·5종 매도 전략 백테스트·실시간 천장 위험도 레이더·CLI·회귀 테스트(`src/`, `tests/`)

---

## 0. 목적 — "예술적 매수(Phase 15)"와 대칭되는 "예술적 매도(Phase 16)" 완성

- **Phase 15 (`t0_pattern_snapshot.json`)**: 52주 신고가 종목들의 **저가 전후(`T0 -20D ~ +20D`)** 데이터를 검증·백테스트해 최적의 저가 매수 타점을 발굴.
- **Phase 16 (`peak_exit_snapshot.json`)**: 52주 신고가 종목들의 **고가 전후(`Peak -10D ~ +20D`)** 데이터를 정량 검증하고, **5가지 매도 전략을 동일 표본·동일 비용(왕복 0.35%)으로 백테스트**해 **"최고가 포착률(Peak Capture %)과 순수익률을 극대화하는 예술적 3단 분할 매도 시점"**을 입증·실시간 적용합니다.
- **추가 외부 API 호출 0건**: 기존 `pipeline.py` 라이브 수집 번들(252일 일봉 + 수급)만으로 동시 산출 (`run --peak-output data/peak_exit_snapshot.json`).

---

## 1. 52주 최고가(Peak) 전후 정량 분배 분석 (`peak_metrics`)

### 1.1 표본 분류 (Stage 1 통과 & 252일 일봉 ≥ 120거래일 종목)
- **천장 하락 전환군 (`peaked_cases`)**:
  - 52주 최저가 대비 52주 최고가(`peak_index`)까지 `+50%` 이상 상승한 뒤,
  - `peak_index` 이후 60거래일 이내(최소 20거래일 경과) 최대 낙폭이 `-15%` 이하로 꺾인 종목.
- **고점 추세 유지 대조군 (`continued_cases`)**:
  - 52주 최저가 대비 `+50%` 이상 상승해 고점을 찍은 뒤, 이후 20거래일 이상 종가 기준 고점 대비 `-10%` 이내로 추세를 유지·재돌파한 종목.

### 1.2 고점 직전(`pre_peak`: Peak-10D ~ Peak) & 천장 직후(`post_peak`: Peak ~ Peak+20D) 8대 지표
| ID | 구간 | 지표명 | 단위 | 정의 |
|---|---|---|---|---|
| `peak_ma20_gap_pct` | `pre_peak` | 고점 당일 20일선 과열 이격 | `%` | `(peak_close / ma20_at_peak - 1) * 100` |
| `peak_vol_ratio_20d` | `pre_peak` | 고점 부근 최대 거래량 배수 | `배` | `Peak-3D ~ Peak` 구간 최대 `volume_ratio_20d` |
| `peak_upper_wick_rate_pct` | `pre_peak` | 고점 부근 긴 윗꼬리·장대음봉 출현율 | `%` | `Peak-3D ~ Peak+2D` 중 윗꼬리≥3% 또는 음봉몸통≥3% 비율 |
| `pre_peak_smart_flow_mcap_pct` | `pre_peak` | 고점 직전 10D 외인·기관 수급 | `%` | `Peak-10D ~ Peak-1D` 외인·기관 시총비 순매수 중앙값 |
| `post_peak_days_to_ma20_break` | `post_peak` | 고점 후 20일선 첫 이탈 소요일 | `일` | `Peak` 이후 `close < ma20` 첫 발생 거래일 수 |
| `post_peak_flow_reversal_rate_pct` | `post_peak` | 고점 후 10D 외인·기관 매도 전환율 | `%` | `Peak ~ Peak+10D` 외인·기관 합산 순매도(<0) 비율 |
| `post_peak_drawdown_20d_pct` | `post_peak` | 고점 후 20거래일 평균 낙폭 | `%` | `(close[peak+20] / peak_high - 1) * 100` |
| `post_peak_drawdown_60d_pct` | `post_peak` | 고점 후 60거래일 평균 낙폭 | `%` | `(close[peak+60] / peak_high - 1) * 100` |

---

## 2. "예술적 매도 시점" 5대 전략 백테스트 (`exit_strategy_backtests`)

### 2.1 공통 시뮬레이션 규칙 (무누수, 왕복 거래비용 `0.35%` 차감)
- **대상 트레이드**: 52주 최저가(`t0_index`) 이후 52주 고점(`peak_index > t0_index + 10`)을 향해 `+30%` 이상 랠리한 Stage 1 통과 종목들.
- **공통 진입 시점 (무누수)**: `t0_index` 이후 종가가 처음으로 `MA20`을 상향 돌파한 날(`entry_index`) 종가 매수 (미래 고점 정보 사용 금지!).
- **최대 보유 기간**: 진입 후 최대 `120`거래일 또는 가용 마지막 거래일.
- **핵심 평가 지표**:
  - `avg_net_return_pct`: 거래별 가중 평균 매도가 기준 순수익률(`gross_return_pct - 0.35%`) 평균.
  - `avg_peak_capture_pct`: `mean(effective_exit_price / max_high_during_trade * 100)` — **보유 중 최고점 대비 몇 % 가격에 팔았는가(예술적 매도 정밀도)**.
  - `avoided_crash_pct`: 매도 후 20거래일 뒤 종가 대비 매도가가 방어한 하락폭 평균 `mean((effective_exit_price - close_after_20d) / effective_exit_price * 100)`.
  - `max_drawdown_pct`: 트레이드 수익률 시퀀스 누적 자산곡선 기준 MDD (`<= 0`).

### 2.2 비교 대상 5대 매도 전략
1. **`buy_and_hold_60d`** — `단순 60일 보유 (기준선)`: 진입 후 60거래일(또는 최종일) 종가 일괄 청산.
2. **`fixed_tp_sl`** — `고정 익절/손절 (+20% / -8%)`: `+20%` 도달 시 전량 익절, `-8%` 도달 시 손절.
3. **`ma20_break_exit`** — `20일선 이탈 청산`: 종가가 `MA20 * 0.98` 이하 또는 2일 연속 `MA20` 하회 시 전량 청산 (절대 손절 `-8%` 포함).
4. **`atr_trailing_exit`** — `ATR 동적 트레일링 (2.5×ATR)`: 수익 `+8%↑` 시 `2.5×ATR20` (`[4%, 11%]`) 트레일링, `+12%↑` 시 본전(`+1%`) 잠금, 절대 손절 `-8%`.
5. **`artistic_split_exit`** — `🎨 예술적 3단 분할 매도 (권장)`:
   - **1차 분할 (30%)**: `MA20` 이격 `+22%↑` 단기 과열 또는 수익률 `+18%↑` 도달 시 익절.
   - **2차 분할 (30%)**: 수익 `+10%↑` 상태에서 고점 분배 신호(거래량 `2.5x↑` 음봉/긴 윗꼬리 ≥3%, 또는 최근 5D 수급 매도 반전) 발생하거나 수익률 `+35%↑` 도달 시 익절.
   - **잔여 물량 (40%)**: `+12%` 도달 시 본전(`+1%`) 잠금 + `ATR 동적 트레일링` 또는 `20일선 확정 이탈(-2% / 2일)` 시 전량 청산 (초기 절대 손절 `-8%`).

---

## 3. 실시간 천장 위험도 / 예술적 매도 레이더 (`score_peak_risk`, 0~100점)

현재 52주 고점권(`dist_from_52w_high_pct >= -15%` & `dist_from_52w_low_pct >= 40%`, Stage 1 통과) 종목들에 대해 천장 위험도 점수(`peak_risk_score`)와 권고 매도 액션을 산출합니다.

| 영역 | 배점 | 산정 기준 |
|---|---:|---|
| **단기 과열 이격** | **30점** | `MA20` 대비 이격 `+25%↑` (30점), `+18%~25%` (22점), `+12%~18%` (12점), `+8%~12%` (5점) |
| **고점 분배 캔들·거래량** | **25점** | 최근 3거래일 중 거래량 `2.5x↑` 음봉/긴 윗꼬리(≥3%) 출현 시 최대 25점, `1.8x↑` 음봉/윗꼬리 14점 |
| **외인·기관 수급 이탈** | **25점** | 최근 5일 외인·기관 순매도(`flow_5d < 0`) + 시총비 매도 강도에 따라 최대 25점 |
| **고점 추세 훼손** | **20점** | `close < ma20` (14점) + 최근 52주 고점 대비 `-6% ~ -15%` 이탈(6점) |

- **매도 단계 (`sell_stage`)**:
  - `EXIT_TOP_ALERT` (`peak_risk_score >= 70`): `🔴 천장 분배 경보 — 잔여 물량 방어 청산`
  - `SPLIT_SELL_2` (`50 <= peak_risk_score < 70`): `🟠 2차 분할 매도 구간 (30% 추가 익절)`
  - `SPLIT_SELL_1` (`32 <= peak_risk_score < 50`): `🟡 1차 분할 익절 구간 (30% 수익 확정)`
  - `HOLD_TREND` (`peak_risk_score < 32`): `🟢 상승 추세 유지 (트레일링 보유)`
- `peak_risk_score` 내림차순 상위 **최대 20종목**을 `peak_radar_items`로 출력.

---

## 4. Pydantic 계약 (`src/k_bottom_radar/peak_models.py`) 및 CLI (`cli.py`)

모든 모델 `ConfigDict(extra="forbid")`, `schema_version: Literal["1.0.0"] = "1.0.0"`:
- `PeakPhaseMetric`: `id`, `phase` (`"pre_peak"`/`"post_peak"`), `label`, `unit`, `peaked_median`, `continued_median`, `diff`, `direction` (`"higher"`/`"lower"`/`"neutral"`), `insight`
- `ExitStrategyBacktestRow`: `strategy_id`, `label`, `is_recommended: bool = False`, `trade_count`, `win_rate_pct`, `avg_net_return_pct`, `avg_peak_capture_pct`, `avg_holding_days`, `max_drawdown_pct`, `avoided_crash_pct`, `verdict`
- `PeakCaseStudy`: `ticker`, `name`, `market`, `sector`, `peak_date`, `peak_price`, `days_to_ma20_break: int | None`, `drawdown_20d_pct: float | None`, `drawdown_60d_pct: float | None`, `ma20_gap_at_peak_pct`, `artistic_exit_capture_pct: float | None`, `top_signals: list[str]`, `naver_url`
- `PeakRadarItem`: `rank`, `ticker`, `name`, `market`, `sector`, `current_price`, `change_1d_pct`, `dist_from_52w_high_pct`, `ma20_gap_pct`, `flow_5d_eok`, `volume_ratio_20d`, `peak_risk_score` (`0..100`), `sell_stage` (`HOLD_TREND`/`SPLIT_SELL_1`/`SPLIT_SELL_2`/`EXIT_TOP_ALERT`), `recommended_action`, `triggered_signals: list[str]`, `price_series: list[PricePoint]` (`min_length=10`), `naver_url`
- `PeakExitSnapshotMeta`: `generated_at`, `market_date`, `data_mode`, `market_regime`, `peaked_sample_count`, `continued_sample_count`, `backtest_trade_count`, `radar_item_count`, `recommended_strategy_id`, `data_sources`
- `PeakExitSnapshot`: `schema_version`, `meta`, `peak_metrics`, `strategy_backtests`, `peak_cases` (`max_length=10`), `peak_radar_items` (`max_length=20`).
  - 불변식: `peak_radar_items`는 `rank == 1..N`, `peak_risk_score` 내림차순, `meta.radar_item_count == len(peak_radar_items)`.
- **CLI**:
  - `run` 커맨드에 `--peak-output PATH` 옵션 추가 (미지정 시 기존 동작 유지, 샘플 모드 시 `data/peak_exit_snapshot.sample.json` 복사).
  - `validate-peak [--input data/peak_exit_snapshot.json]` 추가.

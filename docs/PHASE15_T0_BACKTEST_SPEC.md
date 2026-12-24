# Phase 15 Technical Specification — 52주 신고가 저가 전후(T0) 정량 분석 · 무누수 백테스트 · 저가 종목 매칭 발굴

> **Collaboration Split (`AGENTS.md`)**
> - **Antigravity**: 본 스펙 정의(`docs/PHASE15_T0_BACKTEST_SPEC.md`), 샘플 픽스처(`data/t0_pattern_snapshot.sample.json`), `52주 신고가 역추적 · 백테스트` 탭 고도화 UI(`web/`), PR 검수 및 워크플로 연동(`.github/workflows/`)
> - **Codex**: 백엔드 Pydantic 계약·T0 저가 전후 분석·무누수 백테스트·저가 종목 매칭 엔진·일일 백테스트 `0.0%` 수정·CLI·회귀 테스트(`src/`, `tests/`)

---

## 0. 해결 목표 (3대 핵심 과제)

1. **일일 `radar_snapshot.json` 백테스트 `0.0%` 버그 완전 해결**:
   - 기존 `_make_backtest_periods`는 `offset=(120, 180, 240)`에서 `full_history=False`일 때 과거 수급(`Stage 3` 35점)이 비어 `min_score=50`을 통과하는 종목이 0건이 되어 매일 `20D 0.0% · 60D 0.0%`로 출력되었습니다.
   - 유효 오프셋 `(70, 95, 120, 145, 170)`과 가용 점수 비율 보정(과거 수급 미존재 시 `score_floor * 0.65`)을 적용해 일일 백테스트 지표를 정상화합니다.
2. **52주 신고가 종목의 저가 전후(`T0 -20D ~ T0 +20D`) 정량 분석 & 실제 선행 사례 제시**:
   - 52주 신고가 달성 성공군(`dist_from_52w_high_pct >= -5` & `dist_from_52w_low_pct >= 50`) vs 저가 정체 대조군(`hit_52w_low` & `return_60d_pct < 10`)의 **저점 직전(`pre_t0`: T-20~T-1)**과 **오르기 시작할 때(`launch`: T0~T+20)** 8개 정량 지표 중앙값·차이·변별력을 직접 산출하고, 실제 신고가 달성 대표 사례 최대 10종목을 공개합니다.
3. **무누수(Walk-Forward) 과거 백테스트 검증 → 검증된 T0 이륙 패턴으로 오늘의 저가 종목 Top 20 발굴**:
   - 과거 복수 리밸런싱 시점(70·95·120·145·170거래일 전)에서 **"당시 저가권 종목 중 T0 이륙 패턴 매칭 상위 종목"**을 미래 정보 유출 없이 선정해 20D/60D 승률·평균 수익률·KOSPI 초과수익(Alpha)·MDD·최고 수익 사례를 검증합니다.
   - 검증된 동일한 T0 이륙 매칭 엔진으로 **오늘의 저가권 종목(52주 저점 대비 `+3% ~ +35%`, 고점 대비 `-25%` 이하, Stage 1 통과)** 중 과거 신고가 선행주들의 이륙 초입과 가장 유사한 **Top 20**을 `data/t0_pattern_snapshot.json`으로 출력합니다 (추가 외부 API 호출 0건).

---

## 1. Part A — 기존 `radar_snapshot.json` 백테스트 `0.0%` 수정 (`src/k_bottom_radar/pipeline.py`)

- `BACKTEST_TRADING_DAY_OFFSETS`: `(70, 95, 120, 145, 170)`으로 조정 (약 250거래일 일봉에서 5개 시점 모두 `anchor_index >= 60` 및 `anchor_index + 60 < len(daily)` 만족).
- `_make_backtest_periods`:
  - `has_anchor_flow = bool(anchor_days.intersection(flow_days))`
  - `has_anchor_flow`가 `True`이면 기존 `item_score_floor`와 `passes_smart_flow_cutoff`를 그대로 적용.
  - `has_anchor_flow`가 `False`이면 Stage 3(35%) 부재를 감안해 `effective_floor = round(item_score_floor * 0.65, 2)`로 비례 보정하고 `passes_smart_flow_cutoff`는 건너뜀.
- `backtest_lookback_label`: `"70·95·120·145·170거래일 전 워크포워드 컷오프 검증"`으로 갱신.
- 기존 `test_live_pipeline.py` 등 모든 기존 테스트가 통과하도록 하위 호환 유지.

---

## 2. Part B — T0 패턴 분석 · 무누수 백테스트 · 저가 매칭 계약 (`src/k_bottom_radar/t0_models.py`)

모든 모델은 `ConfigDict(extra="forbid")`를 사용합니다.

### 2.1 모델 구조 (`schema_version: Literal["1.0.0"] = "1.0.0"`)
1. `T0PhaseMetric`:
   - `id: str`
   - `phase: Literal["pre_t0", "launch"]` (`pre_t0` = 저점 직전 T-20~T-1, `launch` = 오르기 시작할 때 T0~T+20)
   - `label: str` (한국어 지표명)
   - `unit: str` (`"%"`, `"배"`, `"일"`, `"%p"` 등)
   - `winner_median: float`
   - `control_median: float`
   - `diff: float` (`round(winner_median - control_median, 3)`)
   - `direction: Literal["higher", "lower", "neutral"]` (성공군이 더 높음 / 더 낮음)
   - `insight: str` (한국어 1줄 해석)
2. `T0WinnerCase`:
   - `ticker: str` (`^[0-9A-Z]{6}$`, `normalize_ticker_code`)
   - `name: str`, `market: Literal["KOSPI", "KOSDAQ"]`, `sector: str`
   - `t0_date: date` (52주 최저가 기록일)
   - `t0_price: int` (`> 0`), `current_price: int` (`> 0`)
   - `gain_from_t0_pct: float` (`(current / t0 - 1) * 100`)
   - `return_60d_from_t0_pct: float | None = None` (저점 후 60거래일 수익률)
   - `days_to_ma20: int | None = Field(default=None, ge=0)` (저점 후 20일선 첫 회복 소요일)
   - `launch_smart_flow_mcap_pct: float = 0.0` (T0~T+20 외인·기관 시총비 순매수 %)
   - `launch_signals: list[str] = Field(default_factory=list)` (이륙 초입 확인 시그널)
   - `naver_url: HttpUrl`
3. `T0BacktestPeriod`:
   - `anchor_date: date`
   - `pick_count: int` (`>= 0`)
   - `hit_rate_20d_pct: float` (`0..100`)
   - `hit_rate_60d_pct: float` (`0..100`)
   - `avg_return_20d_pct: float`
   - `avg_return_60d_pct: float`
   - `kospi_return_60d_pct: float`
   - `alpha_60d_pct: float` (`round(avg_return_60d_pct - kospi_return_60d_pct, 2)`)
   - `best_pick_name: str | None = None`
   - `best_pick_return_60d_pct: float | None = None`
4. `T0BacktestReport`:
   - `lookback_label: str`
   - `total_periods: int` (`>= 0`)
   - `total_picks: int` (`>= 0`)
   - `hit_rate_20d_pct: float` (`0..100`)
   - `hit_rate_60d_pct: float` (`0..100`)
   - `avg_return_20d_pct: float`
   - `avg_return_60d_pct: float`
   - `kospi_benchmark_60d_pct: float`
   - `alpha_60d_pct: float`
   - `max_drawdown_pct: float` (`<= 0`)
   - `periods: list[T0BacktestPeriod]`
5. `T0LowCandidate`:
   - `rank: int` (`>= 1`)
   - `ticker: str` (`^[0-9A-Z]{6}$`), `name: str`, `market: Literal["KOSPI", "KOSDAQ"]`, `sector: str`
   - `current_price: int` (`> 0`), `change_1d_pct: float`, `market_cap_eok: int` (`>= 0`)
   - `dist_from_52w_low_pct: float`, `dist_from_52w_high_pct: float`
   - `t0_match_score: float` (`0..100`), `grade: Literal["S", "A", "B"]` (`S >= 80`, `A >= 68`, `B < 68`)
   - `rebound_confirmed: bool = False`
   - `matched_signals: list[str] = Field(default_factory=list)`
   - `similar_winners: list[str] = Field(default_factory=list, max_length=3)` (예: `["유니퀘스트 (+142%)", "케이씨텍 (+96%)"]`)
   - `flow_20d_mcap_pct: float = 0.0`
   - `vol_dryup_10_60_ratio: float | None = Field(default=None, ge=0)`
   - `relative_strength_20d_pct: float | None = None`
   - `price_series: list[PricePoint]` (`min_length=10`)
   - `evidence_reasons: list[str]`
   - `naver_url: HttpUrl`
6. `T0PatternSnapshotMeta`:
   - `generated_at: datetime`, `market_date: date`, `data_mode: Literal["live", "sample"]`
   - `market_regime: Literal["BULL", "NEUTRAL", "BEAR"] | None = None`
   - `winner_count: int` (`>= 0`), `control_count: int` (`>= 0`)
   - `low_zone_scanned_count: int` (`>= 0`), `matched_candidate_count: int` (`>= 0`)
   - `data_sources: list[str]`
7. `T0PatternSnapshot`:
   - `schema_version: Literal["1.0.0"] = "1.0.0"`
   - `meta: T0PatternSnapshotMeta`
   - `phase_metrics: list[T0PhaseMetric]`
   - `winner_cases: list[T0WinnerCase]` (`max_length=10`)
   - `backtest: T0BacktestReport`
   - `matched_low_candidates: list[T0LowCandidate]`
   - 불변식: `matched_low_candidates`는 `rank == 1..N`, `t0_match_score` 내림차순, `meta.matched_candidate_count == len(matched_low_candidates)`, `grade` 일치, `backtest.total_periods == len(backtest.periods)`.

---

## 3. 분석 · 무누수 백테스트 · 매칭 알고리즘 (`src/k_bottom_radar/analysis/t0_pattern.py`)

### 3.1 52주 신고가 성공군 vs 대조군 `T0` 전후 8개 정량 지표
`_reference_observation` 또는 `entries`의 252일 일봉·수급에서 52주 최저가 기록일(`low_index = T0`)을 찾고,
- **성공군 (`winners`)**: Stage 1 통과 + `dist_from_52w_high_pct >= -5.0` + `dist_from_52w_low_pct >= 50.0` (`low_index`가 최근 252일 내 존재).
- **대조군 (`controls`)**: Stage 1 통과 + 52주 저점 이후 60거래일 수익률 `return_60d_from_t0_pct < 10.0` (저가 정체군).
- 각 종목의 **`pre_t0` (`T0-20 ~ T0-1`)** 와 **`launch` (`T0 ~ T0+20`)** 구간에서 아래 8개 지표의 중앙값을 비교:
  1. `pre20_vol_dryup_ratio` (`pre_t0`): T0 직전 10일 평균 거래량 / 60일 평균 거래량 (`배`)
  2. `pre20_avg_range_pct` (`pre_t0`): T0 직전 20일 평균 일중 변동폭 `(high-low)/close*100` (`%`)
  3. `pre20_smart_flow_mcap_pct` (`pre_t0`): T0 직전 20일 외인·기관 합산 시총비 (`%`)
  4. `launch_days_to_ma20` (`launch`): T0 이후 종가가 20일선을 첫 돌파하는 데 걸린 거래일 수 (`일`)
  5. `launch_vol_breakout_rate_pct` (`launch`): T0~T+20 내 거래량 2배↑ 양봉(+3%↑) 출현 비율 (`%`)
  6. `launch_smart_flow_mcap_pct` (`launch`): T0~T+20 외인·기관 시총비 순매수 (`%`)
  7. `launch_twin_buy_days` (`launch`): T0~T+20 외인·기관 쌍끌이 일수 (`일`)
  8. `launch_rs_20d_pct` (`launch`): T0~T+20 KOSPI/KOSDAQ 지수 대비 상대강도 (`%p`)

### 3.2 `T0` 이륙 패턴 유사도 점수 (`score_t0_launch_match`, 0~100점)
과거 시점(백테스트)과 현재 시점(오늘의 저가 종목 발굴)에 **완전히 동일한 점수 함수**를 적용합니다 (미래 정보 절대 사용 금지!).
- **대상 저가권 조건**: Stage 1 통과 + `dist_from_52w_low_pct` in `[2.0, 35.0]` + `dist_from_52w_high_pct <= -25.0`.
- **100점 배점 (4대 검증 영역)**:
  1. **바닥 압축 · 이륙 위치 (30점)**: 저점 이격(`+5%~+25%` 만점 12점), 거래량 응축(`vol_dryup_10_60_ratio <= 0.85` 10점), 변동폭 안정/탄력(`avg_range_20d_pct`가 성공군 중앙값 근접 8점).
  2. **오르기 시작할 때 반등 신호 (30점)**: 20일선 회복·기울기 양전환(12점), 거래량 기준봉 1.8x↑ 양봉(10점), 20D 지수 대비 상대강도 `RS >= 0`(8점).
  3. **외인·기관 수급 지문 (25점)**: 20D 시총비 순매수(13점), 쌍끌이 일수·5D 가속(7점), 주가-수급 다이버전스(5점). *(백테스트에서 과거 수급이 비어 있는 종목은 가용 75점 기준을 100점으로 정규화해 무누수 평가)*
  4. **실적·업종 선행 확인 (15점)**: 영업이익 흑자/턴어라운드(8점), 업종 대장주 신고가 선행 키맞추기 갭(7점).
- **최종 저가 매칭 후보 선정**:
  - `t0_match_score >= 55.0` (수급 데이터 존재 시 `20D 수급 > 0` 또는 `5D 수급 > 0` 요구, `--allow-negative-flow` 시 해제), 업종당 최대 `max_per_sector=2`, 상위 **최대 20종목** 선정.
  - 각 후보마다 성공군 사례(`winner_cases`) 중 같은 업종 또는 가장 유사한 이륙 지표(거래량 응축·20선 회복·수급 전환)를 가진 최대 2~3개 선행 사례를 `similar_winners`에 연결.

### 3.3 무누수 과거 백테스트 (`run_t0_walk_forward_backtest`)
- 오프셋 `(70, 95, 120, 145, 170)` 거래일 전 각 `anchor_date`마다:
  - 오직 `bar.date <= anchor_date` 데이터만 사용하여 저가권 종목에 `score_t0_launch_match` 적용.
  - `t0_match_score >= 55.0` 상위 최대 10종목(`max_per_sector=2`) 매수 가정.
  - `anchor_index + 20` 및 `anchor_index + 60`의 실제 수익률, 동기간 KOSPI 60일 수익률, 초과수익(Alpha), 전체 누적 MDD 계산.

### 3.4 CLI 확장 (`src/k_bottom_radar/cli.py`)
- `run` 커맨드에 `--t0-output PATH` 옵션 추가 (미지정 시 기존 동작 100% 동일, 샘플 모드 시 `data/t0_pattern_snapshot.sample.json` 복사).
- `validate-t0 [--input data/t0_pattern_snapshot.json]` 추가.

---

## 4. 대시보드 UI 고도화 (`web/` — Antigravity 구현)
`52주 신고가 역추적 · 백테스트` 탭(`#panel-retro`)을 3단 실전 검증 랩으로 확장합니다:
1. **상단 백테스트 KPI 5종** (T0 패턴 백테스트 우선 표시, 미존재 시 기존 `radar_snapshot.backtest` 폴백) + **과거 시점별 백테스트 검증 테이블** (기준일 · 선정 종목 수 · 20D/60D 승률 · 60D 평균 vs KOSPI 초과수익 · 최고 수익 사례).
2. **52주 신고가 저가 전후(`T-20 ~ T+20`) 정량 비교표** (`저점 직전` vs `이륙 초입` 배지 · 성공군 중앙값 vs 대조군 중앙값 · 차이 · 인사이트) + **실제 52주 신고가 선행 사례(Case Study) 표** + 기존 7개 시그널 변별력(Lift) 표 유지.
3. **검증된 T0 이륙 패턴으로 찾은 오늘의 저가 종목 Top 20** (순위 · 종목/업종 · 20D 미니차트 · 현재가/저점 이격 · 일치 이륙 신호 & 유사 신고가 선행 사례 · `T0 유사도 점수` · 클릭 시 `🔍 종목 조회·진단` 바로 열기!).

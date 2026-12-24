# Phase 13 (Wave 1) Technical Specification — `stockList` 핵심 자산 1~3 통합

> **Collaboration Split (`AGENTS.md`)**
> - **Antigravity**: 본 스펙 정의(`docs/PHASE13_WAVE1_SPEC.md`), 대시보드 UI 업그레이드(`web/`), 통합 검수 및 배포 워크플로 연동(`.github/workflows/`)
> - **Codex**: 백엔드 Pydantic 계약 확장·알고리즘·CLI·단위 테스트 구현(`src/`, `tests/`)

---

## 0. 전체 2-Wave 통합 로드맵 (`gjhVV/stockList` 5대 핵심 자산)

`gjhVV/stockList`에서 검증된 5가지 실전 자산을 회귀 위험 없이 깔끔하게 흡수하기 위해 2개 Wave로 나눠 단계 배포합니다.

| Wave | Phase | 포함 자산 | 핵심 가치 |
|---|---|---|---|
| **Wave 1 (본 스펙)** | **Phase 13** | **① Exit Monitor v3** (ATR 동적 트레일링·20일 좀비 감지·실질 순수익률)<br>**② ML 16피처 + 순수 NumPy 앙상블 + OOS AUC**<br>**③ Pipeline Health Check** (`pipeline_health.json` + 대시보드 상태 배지) | 매도 방어 정밀화, ML 예측력(변동폭·거래량 응축) 강화, 자동 운영 무결성 감시 |
| **Wave 2 (차기)** | **Phase 14** | **④ Track B — 52주 신고가 눌림목 전략** (`pullback_snapshot.json` + `🚀 신고가 눌림목` 탭)<br>**⑤ KIS(한국투자증권) 계좌·모의투자 보유종목 동기화 브릿지** (`kis-sync` CLI + 5대 안전 가드레일) | 상승장 추세 추종 트랙 병행 + 실전/모의 계좌 보유종목 자동 Exit 연동 |

> ⚠️ **안티-누수 원칙**: `stockList`의 `blueprint_52w_report.json`에서 확인된 `daysAfterT0Auc: 0.796` 후향적 편향은 절대 가져오지 않으며, `ai-duo`의 시간순 Walk-Forward·무누수 부트스트랩 원칙을 100% 유지합니다.

---

## 1. 자산 ① — Exit Monitor v3 (ATR 동적 트레일링 + 20일 좀비 횡보 + 실질 순수익률)

### 1.1 계약 모델 확장 (`src/k_bottom_radar/exit_models.py`)
모든 신규 필드는 기본값을 가져 기존 `exit_snapshot.sample.json`, `watchlist.json`, 기존 194개 테스트와 100% 하위 호환됩니다 (`extra="forbid"` 유지).

1. `WatchlistPosition`:
   - `use_atr_trailing: bool = False` — `True`이면 `dynamic_trailing_stop_pct`를 트레일링 폭으로 적용 (`False`면 기존 `trailing_stop_pct` 고정값 유지로 기존 단위 테스트 100% 보존).
2. `ExitSignals`:
   - `zombie_stagnant: bool = False` 추가.
   - `EXIT_ALERT_SIGNALS`에 `"zombie_stagnant"` 포함.
3. `ExitPosition`:
   - `net_return_pct: float | None = None` — 왕복 거래비용(수수료+세금+슬리피지 **0.35%**) 차감 실질 순수익률 (`round(return_pct - 0.35, 4)`).
   - `atr_20d_pct: float | None = None` — 최근 20거래일 평균 True Range를 현재 종가 대비 %로 환산한 값 (`>= 0`).
   - `dynamic_trailing_stop_pct: float | None = Field(default=None, le=0)` — ATR 기반 권장 동적 트레일링 폭(%).

### 1.2 계산 규칙 (`src/k_bottom_radar/exit_monitor.py`)
- **20일 ATR (%)**:
  - 최근 20거래일 봉에 대해 `TR_i = max(high_i - low_i, abs(high_i - prev_close_i), abs(low_i - prev_close_i))` (첫 봉은 `high - low`).
  - `atr_20d_pct = round((mean(TR_20) / current_price) * 100, 4)` (종가 > 0, 데이터 1개 이상일 때 항상 산출).
- **ATR 동적 트레일링 폭 (`dynamic_trailing_stop_pct`)**:
  - 기본 폭: `raw = -min(11.0, max(4.0, atr_20d_pct * 2.5))` (즉 `[-11.0%, -4.0%]` 클램핑).
  - 하락장(`market_regime == "BEAR"`): `min(-3.0, raw + 2.0)`로 2%p 타이트하게 축소.
  - `holding.use_atr_trailing`가 `True`인 경우 `effective_trailing_pct = dynamic_trailing_stop_pct` 적용 및 `peak_return_pct >= 8.0 - THRESHOLD_EPSILON`부터 트레일링 활성화 (`stockList` `atrTrailActivatePct: 8.0`).
  - `holding.use_atr_trailing`가 `False`인 경우 기존 로직(`peak_return_pct >= 10.0`, `holding.trailing_stop_pct` + BEAR `+2.0%p`)을 그대로 유지.
- **20일 좀비 횡보 (`zombie_stagnant`)**:
  - `zombie_stagnant = (holding_days >= 20 and return_pct < 3.0)` (`stockList` `zombieCheckDays: 20, zombieMinRetPct: 3.0`).
  - `alert_labels["zombie_stagnant"] = "20일 좀비 횡보"`.
  - 근거 문구: `"보유 {holding_days}거래일 경과에도 수익률 {return_pct:+.2f}%로 20일 횡보(좀비) 기준(+3.0% 미만)에 해당해 자금 회전 교체를 검토하세요."`
- **실질 순수익률 (`net_return_pct`)**:
  - `ROUND_TRIP_COST_PCT = 0.35`
  - `net_return_pct = round(return_pct - ROUND_TRIP_COST_PCT, 4)`

---

## 2. 자산 ② — ML 16피처 업그레이드 + 순수 NumPy 앙상블 + OOS AUC

### 2.1 신규 2개 피처 (기존 14개 → 16개, 기존 원장 100% 하위 호환)
`stockList`의 167개 표본 학습에서 최상위 변별력을 입증한 2개 가격·거래량 압축 피처를 추가합니다.

| 피처 키 | 한국어 라벨 | 정의 | 하위 호환 |
|---|---|---|---|
| `avg_range_20d_pct` | `20D 평균 일중 변동폭(%)` | 최근 20거래일 `(high - low) / close * 100` 산술평균 | `float \| None = None` |
| `vol_dryup_10_60_ratio` | `10D/60D 거래량 응축비` | 최근 10거래일 평균 거래량 / 최근 60거래일 평균 거래량 (`avg_vol_60d > 0`일 때, 60일 미만이면 가용 전체 평균) | `float \| None = None` |

- `src/k_bottom_radar/models.py` (`CandidateStock`): 선택 필드 `avg_range_20d_pct: float | None = None`, `vol_dryup_10_60_ratio: float | None = None` 추가.
- `src/k_bottom_radar/pipeline.py` & `src/k_bottom_radar/ml/bootstrap.py`: 일봉 데이터에서 두 피처를 계산해 `CandidateStock` 및 부트스트랩 `MLFeatureVector`에 채움.
- `src/k_bottom_radar/ml/ledger.py` (`_candidate_features`): `CandidateStock`의 두 필드를 `MLFeatureVector`로 전달.
- `src/k_bottom_radar/ml_models.py`:
  - `FEATURE_NAMES` 및 `FEATURE_LABELS`에 위 2개 피처 추가 (총 16개).
  - `MLFeatureVector`에 `avg_range_20d_pct: float | None = None`, `vol_dryup_10_60_ratio: float | None = None` 추가 → 기존 14피처 JSONL 행은 `None`으로 파싱되고 학습 시 train-only median imputation으로 안전하게 처리.

### 2.2 OOS ROC-AUC & 순수 NumPy 선형 + 결정 스텀프 앙상블 (`src/k_bottom_radar/ml/trainer.py`)
- **외부 패키지 추가 금지**: `numpy`와 표준 라이브러리만 사용 (`scikit-learn` 불필요).
- **순수 NumPy ROC-AUC (`compute_roc_auc`)**:
  - 동점(tie) 평균 순위(Mann-Whitney U) 방식으로 정확히 계산.
  - 양성/음성 클래스 중 하나라도 없으면 `None` 반환.
- **계약 모델 확장 (`src/k_bottom_radar/ml_models.py`)**:
  - `MLValidationSummary`:
    - `oos_auc: float | None = Field(default=None, ge=0, le=1)`
    - `ensemble_blend_weight: float | None = Field(default=None, ge=0, le=1)` (0.0 = 순수 로지스틱, >0 = 로지스틱+스텀프 앙상블)
  - `DecisionStump(MLContractModel)`:
    - `feature_index: int = Field(ge=0)`
    - `threshold: float`
    - `left_value: float`
    - `right_value: float`
    - `weight: float`
  - `MLModelArtifact`:
    - `oos_auc: float | None = Field(default=None, ge=0, le=1)`
    - `ensemble_blend_weight: float = Field(default=0.0, ge=0, le=1)`
    - `stumps: list[DecisionStump] = Field(default_factory=list)`
    - 기존 14피처·`stumps=[]` 아티팩트 파일도 오류 없이 로드·추론 가능해야 함 (`len(artifact.feature_names)` 기준 정합성 유지).
- **앙상블 학습 절차 (무누수 시간순 내부 검증)**:
  1. 기존과 동일하게 train-only 내부 시간순 분할(75/25)로 최적 L2 정규화 계수 선택.
  2. 동일 train 데이터에서 잔차(`y - p_logreg`)에 대해 소규모 결정 스텀프(예: 최대 12개, 학습률 0.25, 각 피처 분위수 후보 분할)를 결정론적으로 학습 (`StumpEnsembleFit`).
  3. 내부 시간순 검증셋에서 `alpha in (0.0, 0.2, 0.35)` 후보의 블렌드 확률 `p = (1 - alpha) * p_logreg + alpha * p_stump`의 `(Brier, LogLoss)`를 비교해 최적 `alpha`를 자동 선택 (스텀프가 Brier/LogLoss를 개선하지 못하면 자동으로 `alpha = 0.0` 순수 로지스틱 유지).
  4. 최종 모델은 `train_rows` 전체로 재학습하고 OOS 구간에서 `oos_hit_rate_60d_pct`, `oos_avg_return_60d_pct`, `brier_score`, `oos_auc`를 산출해 기존 승격 가드레일(표본 수, Brier <= 0.25, 승률/수익률)을 통과할 때만 Champion 승격.

---

## 3. 자산 ③ — Pipeline Health Check (`data/pipeline_health.json` + `health` / `validate-health` CLI)

### 3.1 계약 모델 (`src/k_bottom_radar/health_models.py`)
```json
{
  "schema_version": "1.0.0",
  "checked_at": "2026-12-24T17:30:00+09:00",
  "overall_status": "OK",
  "summary": "5개 핵심 파이프라인 산출물 정상 (최신 거래일 2026-12-24)",
  "files": [
    {
      "name": "radar_snapshot",
      "label": "발굴 후보 스냅샷",
      "path": "data/radar_snapshot.json",
      "exists": true,
      "status": "OK",
      "size_bytes": 42150,
      "market_date": "2026-12-24",
      "record_count": 20,
      "age_hours": 1.2,
      "note": "live 모드 · 후보 20개"
    }
  ],
  "alerts": []
}
```
- `HealthStatus = Literal["OK", "WARN", "ERROR"]`
- `HealthFileStatus`: `name`, `label`, `path`, `exists`, `status`, `size_bytes (>= 0)`, `market_date: str | None = None`, `record_count: int | None = None`, `age_hours: float | None = None`, `note: str = ""`
- `HealthReport`: `schema_version: Literal["1.0.0"] = "1.0.0"`, `checked_at: datetime`, `overall_status: HealthStatus`, `summary: str`, `files: list[HealthFileStatus]`, `alerts: list[str] = Field(default_factory=list)`
- 불변식: `overall_status`는 `files` 중 최악 상태와 일치 (`ERROR` > `WARN` > `OK`; `files`가 비어 있으면 `ERROR`).

### 3.2 점검 대상 및 판정 기준 (`src/k_bottom_radar/health.py`)
기본 `--max-age-hours 72` (주말 포함 허용):
1. **`radar_snapshot`** (`radar_snapshot.json`):
   - 미존재 또는 JSON/스키마 오류 → `ERROR`
   - `data_mode != "live"` 또는 `age_hours > max_age_hours` 또는 `final_candidate_count == 0` → `WARN`
   - 그 외 → `OK` (`record_count = final_candidate_count`)
2. **`stock_lookup`** (`stock_lookup.json`):
   - 미존재 또는 파싱 오류 → `WARN` (핵심 레이더가 동작해도 조회 인덱스 누락 경고)
   - `indexed_count < 2000` 또는 `age_hours > max_age_hours` → `WARN`
   - 그 외 → `OK` (`record_count = indexed_count`)
3. **`exit_snapshot`** (`exit_snapshot.json`):
   - 미존재 → `WARN` (보유종목 미등록 환경 허용), 파싱 오류 → `ERROR`
   - `age_hours > max_age_hours` → `WARN`, 그 외 → `OK` (`record_count = total_positions`)
4. **`ml_snapshot`** (`ml_snapshot.json`):
   - 미존재 → `WARN`, 파싱 오류 → `ERROR`
   - `age_hours > max_age_hours` → `WARN`, 그 외 → `OK` (`record_count = ledger_stats.total_logged_picks`)
5. **`picks_ledger`** (`history/picks_ledger.jsonl`):
   - 미존재 또는 0건 → `WARN`, 파싱 오류 → `ERROR`
   - 그 외 → `OK` (`record_count = 유효 행 수`, note에 `60D 채점 N건` 표시)

### 3.3 CLI (`src/k_bottom_radar/cli.py`)
- `python -m k_bottom_radar health [--data-dir data] [--output data/pipeline_health.json] [--max-age-hours 72]`
  - `HealthReport` 생성·저장 후 한 줄 요약 출력. 파일 쓰기 성공 시 종료 코드 `0` (리포트 `overall_status`가 `ERROR`여도 `--strict` 플래그가 없으면 모니터링 파이프라인 중단을 막기 위해 `0` 반환, `--strict` 지정 시 `ERROR`면 `1` 반환).
- `python -m k_bottom_radar validate-health [path]` (기본 `data/pipeline_health.json`)
  - Pydantic 계약 검증 후 `OK: ...` 출력.

---

## 4. 대시보드 UI 반영 사항 (`web/`) — Antigravity 구현
1. **상단 배너 파이프라인 상태 배지 (`#health-pill`)**:
   - `./data/pipeline_health.json` 비동기 로드(미존재 시 조용히 숨김).
   - `🟢 시스템 정상` / `🟡 점검 N건` / `🔴 오류 N건` 배지 + hover 툴팁(각 산출물 건수·갱신 경과시간·경고 메시지).
2. **Exit Monitor v3 UI**:
   - 수익률 셀/인스펙터에 `실질 순수익률(비용 0.35% 반영)` 보조 표시.
   - `ATR 20D 변동성 · 동적 트레일링(%)` KPI 셀 추가.
   - 11개 매도 시그널 점검 칩에 `⏳ 20일 좀비 횡보` (`zombie_stagnant`) 추가.
   - 브라우저 즉시 분석(`evaluateCustomHolding`)에도 `0.35%` 순수익률 및 `20일 좀비 횡보` 판정 반영.
3. **ML 자가학습 탭**:
   - `Brier Score` 옆에 `OOS AUC` 및 앙상블 상태(`선형+스텀프 앙상블` / `L2 로지스틱`) 표시.
   - 16개 피처 중요도 테이블 자동 표시.

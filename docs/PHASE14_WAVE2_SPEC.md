# Phase 14 (Wave 2) Technical Specification — Track B (52주 신고가 눌림목) + KIS 보유종목 동기화 브릿지

> **Collaboration Split (`AGENTS.md`)**
> - **Antigravity**: 본 스펙 정의(`docs/PHASE14_WAVE2_SPEC.md`), `🚀 신고가 눌림목` 탭 UI(`web/`), 샘플 데이터(`data/pullback_snapshot.sample.json`), PR 검수 및 워크플로 연동(`.github/workflows/`)
> - **Codex**: 백엔드 Pydantic 계약·눌림목 스코어링 엔진·KIS 잔고 동기화 브릿지·CLI·회귀 테스트(`src/`, `tests/`)

---

## 1. 자산 ④ — Track B: 52주 신고가 눌림목 전략 (`data/pullback_snapshot.json`)

### 1.1 전략 목적 (Track A 바닥 반등과의 상호 보완)
- **Track A (기존 `radar_snapshot.json`)**: 52주 고점 대비 `-30%` 이상 깊은 할인 구간의 바닥 반등 발굴 (횡보장·하락장·전환 초입에 강점).
- **Track B (신규 `pullback_snapshot.json`)**: 52주 신고가를 강하게 돌파한 주도주가 **건전한 `-20% ~ -5%` 눌림 조정**을 받으며 20일선·60일선 지지와 외인·기관 수급을 유지하는 구간 포착 (상승장 `BULL` 국면에서 핵심 수익 엔진).
- **추가 API 호출 0건**: 기존 `pipeline.py` 라이브 실행에서 1단계 통과 종목의 일봉·수급·재무·공시를 이미 수집하므로, `--pullback-output data/pullback_snapshot.json` 옵션으로 **단일 실행 내에서 동시 생성**합니다.

### 1.2 Hard Gate (진입 필터)
1. 1단계 지뢰 제거(`Stage1Checks`) 통과 (`normal_listing`, `liquidity_ok`, `financial_safe`, `debt_ok`, `overhang_safe`).
2. 20일 평균 거래대금 `avg_value_20d_eok >= 10.0` (10억 원 이상 — `stockList` `MIN_INVEST_VAL_20D_KRW` 기준).
3. 52주 고점 대비 이격 `dist_from_52w_high_pct`가 `[-20.0, -5.0]` 범위 (과열 추격 `-5%` 이내 제외, 추세 훼손 `-20%` 초과 제외).
4. 60일 이동평균선 추세 유지: `current_price >= ma60 * 0.98` (60일선 데이터 존재 시).
5. 수급 조건: 20일 시총비 수급 `smart_money_mcap_pct > 0` 또는 최근 5일 외인·기관 합산 순매수 `flow_5d_eok > 0` (`--allow-negative-flow` 지정 시 해제 가능).

### 1.3 100점 배점 및 티어 분류 (`src/k_bottom_radar/screener/pullback.py`)
| 영역 | 배점 | 세부 산정 기준 |
|---|---:|---|
| **추세 · 눌림 위치 (`trend_pullback`)** | **35점** | • 이상적 눌림 깊이 (`-14% ~ -7%` 만점 12점, `-20% ~ -14%` 및 `-7% ~ -5%` 선형 차등)<br>• 이동평균 지지 (`close >= ma20` 10점, `ma20 * 0.98 <= close < ma20` 6점, 60일선 상회 +5점)<br>• 20D 지수 대비 상대강도 `RS >= +5%p` 8점, `0 ~ +5%p` 5점, 음수 차등 |
| **수급 · 거래량 응축 (`flow_dryup`)** | **35점** | • 20D 외인·기관 시총비 순매수 강도 (최대 16점)<br>• 쌍끌이 일수 및 최근 5일 수급 가속 (최대 11점)<br>• 건전한 눌림 거래량 응축 (`vol_dryup_10_60_ratio <= 0.85` 시 가점 최대 8점 — 조정 시 매도세 고갈) |
| **실적 · 반등 확인 (`catalyst_rebound`)** | **30점** | • 영업이익 흑자/성장·ROE·건전 부채비율 (최대 16점)<br>• 반등 확인 신호(`20일선 회복`·`거래량 기준봉`·`추세 양전환`) 보유 시 가점 최대 14점 (미확인 시 최대 4점) |

- **티어 (`pullback_tier`)**:
  - `A_DOUBLE_PASS`: `total_score >= 76` AND `rebound_confirmed == True` AND `smart_money_mcap_pct > 0` (수급+반등 동시 통과)
  - `B_TREND_READY`: `total_score >= 62` AND (`close >= ma20 * 0.98`) (추세 지지·반등 대기)
  - `C_WATCH`: `total_score >= 50` (관찰 후보)
- `total_score < 50`은 제외, 상위 **최대 20종목**을 `total_score` 내림차순으로 정렬 (`rank` 1..N).
- `grade`: `S` (`>= 80`), `A` (`>= 68`), `B` (`< 68`).

### 1.4 Pydantic 계약 (`src/k_bottom_radar/pullback_models.py`)
모든 모델은 `ConfigDict(extra="forbid")`를 사용합니다.

- `PullbackStageScores`: `trend_pullback` (0..35), `flow_dryup` (0..35), `catalyst_rebound` (0..30)
- `PullbackCandidate`:
  - `rank`, `ticker` (`^[0-9A-Z]{6}$`), `name`, `market`, `sector`
  - `current_price`, `change_1d_pct`, `market_cap_eok`, `avg_value_20d_eok`
  - `dist_from_52w_high_pct`, `dist_from_52w_low_pct`, `ma20`, `ma60`
  - `volume_ratio_20d`, `vol_dryup_10_60_ratio: float | None = None`, `relative_strength_20d_pct: float | None = None`
  - `total_score`, `grade` (`S`/`A`/`B`), `pullback_tier` (`Literal["A_DOUBLE_PASS", "B_TREND_READY", "C_WATCH"]`)
  - `scores: PullbackStageScores`
  - `flow_20d: FlowSummary`, `smart_money_5d_eok: float = 0.0`
  - `fundamentals: Fundamentals`
  - `rebound_confirmed: bool = False`, `rebound_signals: list[str] = Field(default_factory=list)`
  - `price_series: list[PricePoint]` (`min_length=10`)
  - `evidence_reasons: list[str]`, `risk_notes: list[str]`
  - `quarterly_trend: list[QuarterlyFinancialPoint] = Field(default_factory=list, max_length=4)`
  - `recent_disclosures: list[DisclosureItem] = Field(default_factory=list, max_length=5)`
  - `naver_url: HttpUrl`
- `PullbackSnapshotMeta`:
  - `generated_at`, `market_date`, `data_mode` (`live`/`sample`), `market_regime` (`BULL`/`NEUTRAL`/`BEAR` | `None`)
  - `universe_count`, `stage1_passed_count`, `pullback_qualified_count`, `final_candidate_count`, `data_sources: list[str]`
- `PullbackSnapshot`:
  - `schema_version: Literal["1.0.0"] = "1.0.0"`
  - `meta: PullbackSnapshotMeta`
  - `candidates: list[PullbackCandidate]`
  - 불변식: `rank == 1..N`, `total_score` 내림차순, `meta.final_candidate_count == len(candidates)`, `abs(total_score - sum(scores)) <= 0.2`, `grade` 일치.

### 1.5 CLI 확장 (`src/k_bottom_radar/cli.py`)
- `run` 서브커맨드에 선택 옵션 `--pullback-output PATH` 추가 (미지정 시 기존 동작과 100% 동일, 지정 시 `data/pullback_snapshot.json` 동시 저장; 샘플 모드 시 `data/pullback_snapshot.sample.json` 복사).
- `validate-pullback [--input data/pullback_snapshot.json]` 추가.

### 1.6 Phase 14.1 — Track B 실전 정밀 튜닝 (3대 방어 필터)
최초 실전 배포 검증에서 확인된 테마 편중 및 당일 급등·급락 혼재를 차단하기 위해 다음 3가지 규칙을 추가합니다.
1. **당일 급락 장대음봉 Hard Gate (`pullback_gate_failures`)**:
   - `change_1d_pct <= -4.0`이면 Hard Gate 탈락 (`"당일 -4% 이하 급락 음봉 (하락 진정 확인 필요)"`) — 투매 진행 중인 당일 진입을 차단하고 진정·반등 시 재편입.
2. **당일 급등 추격 과열 제어 (`score_pullback`)**:
   - `change_1d_pct >= 12.0`: `trend_pullback`에서 `-10.0`점 감점(최저 `0.0`), `pullback_tier` 최대 `B_TREND_READY`로 제한(`A_DOUBLE_PASS` 불가), 리스크 문구 `"당일 +12% 이상 급등 슈팅 구간으로 추격 매수 리스크가 높습니다."` 추가.
   - `8.0 <= change_1d_pct < 12.0`: `trend_pullback`에서 `-5.0`점 감점(최저 `0.0`), 리스크 문구 `"당일 +8% 이상 단기 급등 구간이므로 눌림 재확인 후 분할 접근을 권장합니다."` 추가.
   - 감점은 `trend_pullback`에 반영한 뒤 `total_score = round(trend + flow + catalyst, 1)`로 합산하므로 `total_score == sum(scores)` 불변식이 그대로 유지됩니다.
3. **업종 분산 캡 (`pipeline.py`)**:
   - Track A와 동일하게 Track B 최종 후보(Top 20) 선정에도 `max_per_sector` (기본값 `2`, `0`이면 무제한) 업종 분산 캡을 적용해 단일 테마 과다 편중을 방지합니다.

---

## 2. 자산 ⑤ — KIS (한국투자증권) 보유종목 자동 동기화 브릿지 (`kis-sync` CLI)

### 2.1 설계 원칙 (읽기 전용 잔고 동기화 + 5대 안전 가드레일)
`stockList`의 자동매매 중 **실거래 주문 리스크는 완전히 배제**하고, 한국투자증권 OpenAPI 잔고 조회(`inquire-balance`)만 수행해 `data/watchlist.json`으로 동기화함으로써 **Exit Monitor v3**가 실전/모의 보유종목을 수동 입력 없이 매일 자동 감시하도록 연결합니다.

1. **읽기 전용(Read-Only)**: 주문 TR(`0802U`/`0801U`)을 절대 호출하지 않으며, 오직 토큰 발급(`/oauth2/tokenP`)과 잔고 조회(`/uapi/domestic-stock/v1/trading/inquire-balance`, VTS=`VTTC8434R`, REAL=`TTTC8434R`)만 사용합니다.
2. **실전 계좌 이중 잠금**: `KIS_ENV=REAL`일 때 `KIS_CONFIRM_REAL=YES_I_UNDERSTAND`가 정확히 일치하지 않으면 API 호출을 차단하고 안전 종료합니다.
3. **시크릿 미설정 시 무중단 스킵**: `KIS_APP_KEY`, `KIS_APP_SECRET`, `KIS_ACCOUNT_NO` 중 하나라도 비어 있으면 예외 없이 종료 코드 `0`으로 스킵하고 기존 `data/watchlist.json`을 보존합니다.
4. **기존 보유종목 메타데이터 보존 병합**:
   - 이미 `data/watchlist.json`에 존재하는 종목은 기존 `buy_date`, `stop_loss_pct`, `take_profit_1_pct`, `take_profit_2_pct`, `trailing_stop_pct`, `use_atr_trailing`, `notes`를 유지하고 `avg_buy_price`·`shares`·`name`만 최신 계좌 값으로 갱신합니다.
   - 계좌에서 새로 매수된 종목은 `buy_date = market_date(오늘)`, `use_atr_trailing = True`, 선택한 `--preset` (`smallcap` 또는 `standard`) 기준값을 적용합니다.
   - 계좌에서 전량 매도(`hldg_qty == 0`)되어 사라진 기존 KIS 동기화 종목(`notes`에 `[KIS:` 태그 포함)은 자동 제거하고, 사용자가 수동 등록한 종목은 `--replace-all` 플래그가 없는 한 유지합니다.
5. **민감정보 비노출 & 일시 오류 재시도**: `appkey`, `appsecret`, `access_token`, 전체 계좌번호는 로그나 파일에 절대 출력하지 않으며, KIS `OPSQ0008` 일시 오류 발생 시 1회 재시도합니다.

### 2.2 모듈 및 CLI (`src/k_bottom_radar/collectors/kis.py`, `src/k_bottom_radar/cli.py`)
- 환경변수:
  - `KIS_APP_KEY`, `KIS_APP_SECRET`, `KIS_ACCOUNT_NO` (8자리 또는 10자리 숫자 파싱, 상품코드 기본 `"01"`)
  - `KIS_ENV` (`VTS` 기본값 / `REAL`)
  - `KIS_CONFIRM_REAL` (`REAL` 모드 시 `YES_I_UNDERSTAND` 필수)
- CLI:
  - `python -m k_bottom_radar kis-sync [--watchlist data/watchlist.json] [--preset smallcap|standard] [--date YYYY-MM-DD] [--replace-all] [--dry-run]`
  - 출력: 동기화 상태(`SKIPPED_NO_CREDENTIALS`, `BLOCKED_REAL_CONFIRM`, `SYNCED`, `DRY_RUN`), 보유종목 수, 신규/갱신/제거 건수 (토큰·계좌번호 마스킹).

---

## 3. 대시보드 UI 반영 사항 (`web/`) — Antigravity 구현
1. **신규 탭 `🚀 신고가 눌림목`** (`#tab-btn-pullback`, `#panel-pullback`):
   - 상단 트랙 배너(시장 국면 + Track B 설명) & 티어 필터(`전체`, `A 더블패스`, `B 추세준비`, `C 관찰`) + `🔥 반등확인만` 토글 + 검색창.
   - 테이블 컬럼: `#`, `티어`, `종목 / 업종`, `20D 추이`(미니 스파크라인), `현재가 / RS`, `고점 이격 / MA20`, `20D 수급 / 응축비`, `종합 점수`.
   - 오른쪽 상세 인스펙터: 3영역 배점 바(`추세·눌림 35` / `수급·응축 35` / `실적·반등 30`), 20일 종가+수급 듀얼 차트, 최근 4분기 실적 표, 최근 OpenDART 공시 링크, 선정 근거 및 주의사항.
2. **Exit Monitor 탭 KIS 동기화 안내**:
   - `KIS 자동 동기화(VTS/REAL)` 안내 배지를 추가해 계좌 연동 시 자동으로 `watchlist.json`이 최신화됨을 표시.

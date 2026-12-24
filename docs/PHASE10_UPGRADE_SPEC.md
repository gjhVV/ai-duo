# Phase 10: 진짜 전 종목 100% 조회 + 상승 확률 극대화 스크리닝 v2 명세 (`PHASE10_UPGRADE_SPEC.md`)

> **목표**:
> 1. **진짜 전 종목 100% 즉시 검색**: 추가 외부 API 호출 0건으로 KOSPI·KOSDAQ 상장 전 종목(~4,000+개, 시총 300억 미만·거래대금 5억 미만·우선주 포함)을 `data/stock_lookup.json`에 담아 어떤 종목을 쳐도 0.01초 만에 1단계 통과/탈락 사유를 확인.
> 2. **상승 확률 극대화 스크리닝 로직 최적화 (v2)**: 자체 203건 Walk-Forward ML 검증에서 **1위 예측 팩터(`20D 지수 대비 상대강도 +0.24`)**로 입증된 지표와 단기 수급 가속·밸류트랩 방어를 2~4단계 점수 및 컷오프에 반영.
> 3. **대시보드 통합 검색 UI 개선**: 첫 화면 검색창에서도 전 종목 결과 즉시 연결, 공백 무시 검색, 전 종목 탭 다중 정렬(종합 점수순·20D RS순·수급순·저점 근접순·시총순), 모바일 캐시 갱신.

---

## 1. 진짜 전 종목 100% 조회 인덱스 확장 (추가 API 호출 0건)

### 문제점
- 기존 `build_live_bundle`은 `preselected_master` 단계에서 `common_stock=False`(우선주·ETF·스팩 등) 또는 `market_cap < 300억` 종목을 건너뛰고, `collect_one` 단계에서 `avg_value_20d_eok < 5억` 또는 거래량 0 종목을 `None`으로 버렸습니다.
- 그 결과 `data/stock_lookup.json`에 전체 상장 종목 중 `1,098`개만 남아 절반 이상 종목이 검색되지 않았습니다.

### 해결 설계 (`src/k_bottom_radar/pipeline.py`)
- `build_live_bundle`은 기존 `bundle["stocks"]` (전체 피처·수급·재무·DART가 수집된 종목 목록 — 기존 스코어링·깔때기·백테스트 100% 불변!) 외에 **`bundle["lookup_only_stocks"]`** 리스트를 추가 반환합니다.
- `lookup_only_stocks` 대상 (추가 HTTP 요청 **0건**):
  1. **`collect_one`에서 `average_value_eok < 5억` 또는 `volume <= 0`으로 조기 탈락한 종목**: 이미 가져온 `daily` 일봉으로 `current_price`, `change_1d_pct`, `market_cap_eok`, `avg_value_20d_eok`, `dist_from_52w_low_pct`, `dist_from_52w_high_pct`, `ma20`, `recent_closes`(최근 최대 20거래일), `relative_strength_20d_pct`를 계산해 담고, `stage1_failed_reasons`에 `"20일 평균 거래대금 X.X억 원으로 최소 유동성(5억 원) 미달"` / `"최근 거래량 0(거래정지 가능)"`을 기록합니다.
  2. **`preselected_master`에서 `not common_stock` 또는 `market_cap < min_market_cap_eok`로 건너뛴 종목** (단 `current_price > 0`인 유효 종목): 이미 수집된 네이버 `master`/`naver_row` 정보(`ticker`, `name`, `market`, `sector`, `current_price`, `change_1d_pct`, `market_cap_eok`)로 경량 `STAGE1_FAILED` 항목을 생성합니다. `stage1_failed_reasons`에 `"보통주 외 종목(우선주·ETF·스팩·리츠 등)"` 및/또는 `"시가총액 N억 원으로 최소 기준(300억 원) 미만"`을 명시하고 `recent_closes=[]`, `total_score=0.0`, `scores={0,0,0}`로 안전하게 채웁니다.
- `build_lookup_snapshot`:
  - `bundle["stocks"]` 항목을 기존처럼 전체 4단계 평가하고, `bundle.get("lookup_only_stocks", [])` 중 아직 포함되지 않은 ticker를 경량 `STAGE1_FAILED` `StockLookupItem`으로 합산해 시가총액 내림차순으로 정렬합니다.
  - `selection_summary`: `"1단계 지뢰/기준 미달: <사유>. 정밀 재무·수급 진단은 상단 '실시간 1종목 정밀 조회'를 이용하세요."`
- **파일 크기 최적화 (`write_lookup_snapshot`)**:
  - `len(snapshot.stocks) > 50`이면 컴팩트 JSON(`separators=(",", ":")`, `ensure_ascii=False`)으로 저장해 ~4,000종목도 gzip 기준 ~350KB 이하로 빠르게 로드되도록 합니다 (`len <= 50`일 때는 가독성 위해 `indent=2` 유지).

---

## 2. 상승 확률 극대화 스크리닝 로직 최적화 (v2)

> 기존 `DATA_CONTRACT.md` v1.0.0 스키마 및 3개 단계 배점 상한(`stage2_price ≤ 30`, `stage3_flow ≤ 35`, `stage4_catalyst ≤ 35`)을 100% 유지하면서, 실제 상승 종목 변별력을 높입니다.

### 2-1. Stage 2: 20D 지수 대비 상대강도(RS) 점수화 + 급락 소외주 차단
- **근거**: 자체 203건 Walk-Forward ML에서 `20D 지수 대비 상대강도`가 **가중치 `+0.24`로 압도적 1위 팩터**였으나, 기존 규칙 엔진은 RS를 점수·컷오프에 반영하지 않아 `RS -25.7%p` 같은 낙하 칼날 종목이 Top 20에 진입했습니다.
- **점수 반영 (`stage2_price.py` `_trend_reversal`, 기존 8점 상한 유지)**:
  - `relative_strength_20d_pct >= +3.0`: **+2.0점** (`min(8.0, ...)`) + 긍정 근거 `"지수 대비 20일 상대강도 강세 (+X.X%p)"`
  - `0.0 <= relative_strength_20d_pct < +3.0`: **+1.0점** (`min(8.0, ...)`)
  - `relative_strength_20d_pct <= -8.0`: **-2.0점** (`max(0.0, ...)`) + 리스크 `"지수 대비 20일 상대강도 부진 (X.X%p)"`
- **급락 소외주(낙하 칼날) 하드 컷오프 (`config.py`, `cli.py`, `pipeline.py`)**:
  - `RadarConfig.min_candidate_rs_20d_pct: float = -15.0` (환경변수 `RADAR_MIN_CANDIDATE_RS_20D_PCT`, `None` 또는 극단값으로 해제 가능)
  - `relative_strength_20d_pct is not None and relative_strength_20d_pct < min_candidate_rs_20d_pct`인 종목은 Top 20 후보 선정 및 백테스트 픽에서 제외하고, `StockLookupItem.selection_status`를 **`"CUTOFF_RS"`**로 분류합니다.

### 2-2. Stage 3: 최근 5거래일 외인·기관 수급 가속 가점 & 단기 이탈 감점 (`stage3_flow.py`, 35점 상한 유지)
- 20일 누적 수급이 양수라도 최근 5거래일에 외인·기관이 순매도로 돌아선 종목(차익실현)보다, **최근 5거래일에 매집이 가속되는 종목**이 실제 단기·중기 반등 확률이 높습니다.
- `twenty_day = foreign_eok + inst_eok`, `five_day = smart_money_5d_eok`:
  - **5일 매집 가속**: `twenty_day > 0`이고 `five_day > 0`이며 `five_day >= 0.35 * twenty_day` → **+2.0점** (Stage 3 총점 `min(35.0, ...)`) + 긍정 근거 `"최근 5거래일 외인·기관 순매수 가속 (+X.X억)"`
  - **5일 수급 이탈(차익실현) 주의**: `twenty_day > 0`이나 `five_day < 0`이고 `abs(five_day) >= 0.30 * twenty_day` → **-3.0점** (`max(0.0, ...)`) + 리스크 `"20일 누적은 순매수이나 최근 5거래일 외인·기관 순매도 전환 (X.X억)"`

### 2-3. Stage 4: 수익성 동반 저평가 가점 & 적자 밸류트랩 방어 (`stage4_catalyst.py`, 35점 상한 유지)
- 단순 저PBR(< 1.0)은 만년 저평가(밸류트랩) 위험이 있습니다.
- `valuation_score` 정밀화 (기존 8점 예산 → 10점 이내, Stage 4 총점 `min(35.0, ...)`):
  - **수익성 동반 저평가**: `PBR < 1.0`이면서 (`0 < PER <= 12.0` 또는 `ROE >= 10.0%`) → 저평가 **+7.0점** (기존 5점 + 수익성 보너스 2점) + 근거 `"저PBR·수익성 동반 저평가"`
  - **적자 밸류트랩 감점**: `PBR < 1.0`이나 영업이익률 `< 0%`이고 턴어라운드가 아닌 경우 → 저평가 가점을 **+2.5점**으로 절반 축소 + 리스크 `"저PBR이나 영업적자 상태(밸류트랩 주의)"`

---

## 3. 대시보드 UI 업그레이드 (Antigravity 담당)
1. **첫 화면(`발굴 후보 레이더`) 통합 검색 연동**: Top 20 안에 검색어가 없으면 즉시 `stock_lookup.json` 전 종목에서 일치하는 상위 5종목을 바로 보여주고, 클릭 1번으로 **`🔍 종목 조회·진단`** 상세 카드로 이동.
2. **공백·대소문자 무시 검색**: `"SK 하이닉스"`, `"삼성 전자"`, 영문혼합 코드(`0008z0`) 모두 매칭.
3. **`🔍 종목 조회·진단` 탭 다중 정렬 추가**: `시가총액순(기본)` / `종합 점수 높은순` / `20D 상대강도(RS)순` / `20D 외인·기관 수급순` / `52주 저점 근접순` — Top 20 밖 숨은 강세주·수급주를 직접 발굴.
4. **전 종목 수 배지 & `CUTOFF_RS` 상태 배지 & 모바일 캐시 갱신 (`?v=20261224b`)**.

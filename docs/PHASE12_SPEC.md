# Phase 12: 실제 반등 신호 우선 랭킹 + 최근 4분기 실적 추이 + OpenDART 공시 링크 + 실전 3원칙 체크리스트 (`PHASE12_SPEC.md`)

> **목표**:
> 1. **실제 반등 신호 확인 우선 랭킹 (`rebound_confirmed`)**: 저점권에서 아직 움직이지 않은 종목(미반등)에 `-6.0점` 감점을 적용해, 20일선 돌파·거래량 기준봉·추세 양전환이 실제로 확인된 종목이 Top 1~10 최상단에 올라오도록 정렬.
> 2. **후보 카드 내 최근 4분기 실적 추이 + 최근 OpenDART 공시 목록(직접 링크 포함)**을 추가 API 호출 0건으로 한 화면에 바로 표시해, 매수 전 2분 최종 검증을 대시보드 안에서 완결.
> 3. **대시보드 `🔥 반등 신호 확인만 보기` 원클릭 토글 + `🔥 반등확인` / `⏳ 반등대기` 배지 + 실전 투자 3대 원칙 체크리스트 UI** 제공.

---

## 1. 실제 반등 신호 정의 & 감점 규칙 (`src/k_bottom_radar/screener/stage2_price.py`)

### 반등 신호 3종 (`rebound_signals: list[str]`)
1. **`"20일선 회복"`**: `current_price >= ma20` (`ma20 > 0`)
2. **`"거래량 기준봉"`**: 최근 10거래일 내 20일 평균 대비 거래량 2배 이상 + `+3%` 이상 양봉 (`volume_breakout` 점수 > 0)
3. **`"추세 양전환"`**: `ma20_slope_positive == True` 또는 `above_ma60 == True` (`current_price >= ma60 > 0`)

- **`rebound_confirmed: bool`** = `len(rebound_signals) >= 1`
- **반등 미확인 감점**:
  - `not rebound_confirmed`(위 3가지 중 단 1개도 충족하지 않은 종목)인 경우, Stage 2 총점에서 **`-6.0점` 감점** (`max(0.0, score - 6.0)`)하고 `risks`에 `"아직 20일선 회복·거래량 기준봉·추세 전환 등 실제 반등 신호가 확인되지 않았습니다."`를 추가합니다.
  - `StageResult.details`에 `"rebound_confirmed": bool`, `"rebound_signals": tuple[str, ...]`를 포함하고, `score_candidate()` 반환 딕셔너리에도 `"rebound_confirmed"`와 `"rebound_signals"`를 노출합니다.

---

## 2. 데이터 계약 확장 (v1.0.0 하위 호환 · 선택 필드)

### 2-1. `QuarterlyFinancialPoint` (`models.py`)
```json
{
  "period": "2026.09",
  "revenue_eok": 1240.5,
  "op_profit_eok": 142.3,
  "op_margin_pct": 11.5,
  "is_consensus": false
}
```
- `period: str` (예: `"2025.12"`, `"2026.03"`, `"2026.06"`, `"2026.09"`)
- `revenue_eok: float | None = None`
- `op_profit_eok: float | None = None`
- `op_margin_pct: float | None = None`
- `is_consensus: bool = False`

### 2-2. `DisclosureItem` (`models.py`)
```json
{
  "date": "2026-12-10",
  "title": "단일판매ㆍ공급계약체결",
  "category": "catalyst",
  "url": "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20261210000123"
}
```
- `date: str` (`YYYY-MM-DD`)
- `title: str`
- `category: Literal["catalyst", "overhang", "general"] = "general"`
- `url: HttpUrl | None = None` (`rcept_no`가 있을 때 `https://dart.fss.or.kr/dsaf001/main.do?rcpNo={rcept_no}`)

### 2-3. `CandidateStock` (`models.py`) 및 `StockLookupItem` (`lookup_models.py`) 선택 필드 추가
- `CandidateStock` (기본값으로 100% 하위 호환):
  - `rebound_confirmed: bool | None = None`
  - `rebound_signals: list[str] = Field(default_factory=list)`
  - `quarterly_trend: list[QuarterlyFinancialPoint] = Field(default_factory=list, max_length=4)`
  - `recent_disclosures: list[DisclosureItem] = Field(default_factory=list, max_length=5)`
- `StockLookupItem` (기본값으로 100% 하위 호환):
  - `rebound_confirmed: bool | None = None`
  - `rebound_signals: list[str] = Field(default_factory=list)`
  - `quarterly_trend: list[QuarterlyFinancialPoint] = Field(default_factory=list, max_length=4)`
  - `recent_disclosures: list[DisclosureItem] = Field(default_factory=list, max_length=5)`

---

## 3. 수집기 무추가 API 연결 (`naver.py`, `dart.py`, `pipeline.py`, `cli.py`)
- **`naver.py` (`_quarter_finance_metrics`)**: 이미 호출하는 `/stock/{code}/finance/quarter` 응답에서 최신 확정/컨센서스 최근 최대 4개 분기(오래된 분기 → 최신 분기 순)의 `매출액(억)`, `영업이익(억)`, `영업이익률(%)`, `is_consensus`를 `"quarterly_trend"` 리스트로 함께 반환.
- **`dart.py` (`classify_disclosures`)**: 이미 호출하는 OpenDART `list.json` 공시 목록에서 최신순 최대 5건(`overhang`·`catalyst` 우선, 부족분은 최신 일반 공시 포함)을 `{"date": "YYYY-MM-DD", "title": ..., "category": ..., "url": "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=..."}` 형식의 `"recent_disclosures"`로 함께 반환.
- **`pipeline.py` & `cli.py`**:
  - `stock["quarterly_trend"]` (Pass-2 생존 후보 & `inspect` 대상), `stock["recent_disclosures"]` (DART 조회 대상)를 `CandidateStock` 및 `StockLookupItem`으로 전달.
  - `rebound_confirmed` 및 `rebound_signals`를 `CandidateStock` 및 `StockLookupItem`으로 전달 (`lookup_only_stocks` 경량 항목은 `rebound_confirmed=None, rebound_signals=[]`).

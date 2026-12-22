# Data Contract (`radar_snapshot.json`)

> **목적**: Codex가 구현하는 Python 백엔드(`src/k_bottom_radar`)와 Antigravity가 관리하는 프론트엔드 대시보드(`web/`) 사이의 **단일 JSON 인터페이스 계약**입니다.  
> 백엔드는 실행 결과로 `data/radar_snapshot.json`을 출력하며, 프론트엔드는 해당 파일이 없을 경우 자동으로 `data/radar_snapshot.sample.json`을 불러와 미리보기 모드로 동작합니다.

---

## 1. 최상위 스키마 구조

```json
{
  "schema_version": "1.0.0",
  "meta": { ... },
  "funnel_stats": [ ... ],
  "retrospective": { ... },
  "backtest": { ... },
  "candidates": [ ... ]
}
```

---

## 2. 필드 상세 명세

### 2.1 `meta` (object, required)
| 필드 | 타입 | 설명 | 예시 |
|---|---|---|---|
| `generated_at` | string (ISO 8601) | 스냅샷 생성 시각 | `"2026-12-22T15:40:00+09:00"` |
| `market_date` | string (`YYYY-MM-DD`) | 기준 거래일 | `"2026-12-22"` |
| `data_mode` | `"live" \| "sample"` | 실데이터 여부 (`web/` 배너 표시에 사용) | `"live"` |
| `universe_count` | integer | 초기 분석 대상 전체 종목 수 | `2640` |
| `passed_stage1_count` | integer | 1단계 지뢰 제거 통과 종목 수 | `1412` |
| `final_candidate_count` | integer | 최종 리포트 포함 후보 종목 수 | `10` |
| `data_sources` | string[] | 사용된 데이터 소스 목록 | `["pykrx", "naver_stock_api"]` |

### 2.2 `funnel_stats` (array of 5 objects, required)
4단계 깔때기 각 구간별 생존 종목 수를 순서대로 제공합니다.

| 필드 | 타입 | 설명 |
|---|---|---|
| `stage` | string | `"universe" \| "stage1" \| "stage2" \| "stage3" \| "stage4"` |
| `label` | string | UI 표시용 단계명 (예: `"1단계 지뢰 제거"`) |
| `count` | integer | 통과 종목 수 |
| `note` | string | 핵심 필터 한 줄 요약 |

### 2.3 `retrospective` (object, required)
엔진 A(52주 신고가 성공군 vs 대조군 바닥 전후 역추적) 분석 요약입니다.

| 필드 | 타입 | 설명 |
|---|---|---|
| `period_label` | string | 분석 기간 설명 (예: `"최근 52주 (2025.12 ~ 2026.12)"`) |
| `window_label` | string | 최저가 전후 관찰 구간 (예: `"최저가 T0 기준 -30D ~ +30D"`) |
| `winner_count` | integer | 52주 신고가 성공군 표본 수 |
| `control_count` | integer | 저가 정체/하락 대조군 표본 수 |
| `calibrated_weights` | object | `{ "stage2_price": number, "stage3_flow": number, "stage4_catalyst": number }` (합계 100) |
| `signals` | array | 시그널별 성공군 vs 대조군 비교 목록 |

**`retrospective.signals[]` 항목**:
- `id` (string): 시그널 식별자
- `name` (string): 한국어 시그널명
- `stage` (string): `"stage2" | "stage3" | "stage4"`
- `winner_rate_pct` (number): 성공군 출현율 (0~100)
- `control_rate_pct` (number): 대조군 출현율 (0~100)
- `lift` (number): 변별력 배수 (`winner_rate_pct / control_rate_pct`)
- `weight_delta` (number): 기본 가중치 대비 보정 증감치
- `insight` (string): 한 줄 해석

### 2.4 `backtest` (object, required)
과거 시점 기준 4단계 스크리너 적용 검증 요약입니다.

| 필드 | 타입 | 설명 |
|---|---|---|
| `lookback_label` | string | 검증 기간 (예: `"최근 12개월 월간 리밸런싱 시뮬레이션"`) |
| `sample_picks` | integer | 누적 검증 종목 수 |
| `hit_rate_20d_pct` | number | 20거래일 양수 수익 비율 (%) |
| `hit_rate_60d_pct` | number | 60거래일 양수 수익 비율 (%) |
| `avg_return_60d_pct` | number | 60거래일 평균 수익률 (%) |
| `kospi_benchmark_60d_pct` | number | 동일 기간 KOSPI 평균 수익률 (%) |
| `max_drawdown_pct` | number | 최대 낙폭 (음수, 예: `-11.4`) |

### 2.5 `candidates` (array of objects, required)
총점 내림차순으로 정렬된 최종 후보 종목 목록입니다.

| 필드 | 타입 | 설명 |
|---|---|---|
| `rank` | integer | 1부터 시작하는 순위 |
| `ticker` | string | 6자리 KRX 종목코드 (예: `"005930"`) |
| `name` | string | 종목명 |
| `market` | `"KOSPI" \| "KOSDAQ"` | 시장 구분 |
| `sector` | string | 업종명 |
| `current_price` | integer | 현재가 (원) |
| `change_1d_pct` | number | 전일 대비 등락률 (%) |
| `market_cap_eok` | integer | 시가총액 (억 원) |
| `avg_value_20d_eok` | number | 최근 20거래일 일평균 거래대금 (억 원) |
| `dist_from_52w_low_pct` | number | 52주 최저가 대비 상승률 (%) — 예: `14.2` |
| `dist_from_52w_high_pct` | number | 52주 최고가 대비 하락률 (%) — 예: `-38.6` |
| `volume_ratio_20d` | number | 최근 기준봉/당일 거래량 ÷ 20일 평균 거래량 |
| `total_score` | number | 종합 점수 (0~100, 소수점 1자리) |
| `grade` | `"S" \| "A" \| "B"` | 등급 (`>=80` S, `>=68` A, 그 외 B) |
| `scores` | object | `{ "stage2_price": number, "stage3_flow": number, "stage4_catalyst": number }` |
| `stage1_checks` | object | `{ "normal_listing": bool, "liquidity_ok": bool, "financial_safe": bool, "debt_ok": bool, "overhang_safe": bool }` |
| `flow_20d` | object | `{ "foreign_eok": number, "inst_eok": number, "retail_eok": number, "smart_money_mcap_pct": number, "twin_buy_days": integer, "divergence_detected": bool }` |
| `sector_context` | object | `{ "leader_name": string, "leader_ticker": string, "leader_dist_52w_high_pct": number, "catchup_gap_pct": number, "sector_high_count": integer }` |
| `fundamentals` | object | `{ "per": number \| null, "pbr": number \| null, "roe_pct": number \| null, "debt_ratio_pct": number \| null, "op_margin_pct": number \| null, "turnaround_label": string }` |
| `price_series` | array | 최근 20~30거래일 시계열 (`{ "date": "MM-DD", "close": int, "cum_smart_flow_eok": number }`) — 차트 렌더링용 |
| `evidence_reasons` | string[] | 추천/발굴 핵심 근거 3~4개 (한국어) |
| `risk_notes` | string[] | 반드시 확인해야 할 리스크 1~2개 (한국어) |
| `naver_url` | string | 네이버 증권 종목 상세 URL (`https://stock.naver.com/domestic/stock/{ticker}/price`) |

---

## 3. 계약 검증 규칙 (Codex 테스트 필수 항목)
1. `schema_version`은 `"1.0.0"`이어야 합니다.
2. `candidates`의 각 종목은 `stage1_checks` 주요 항목(`normal_listing`, `liquidity_ok`, `financial_safe`, `debt_ok`)이 모두 `true`여야 합니다.
3. `total_score`는 `scores.stage2_price + scores.stage3_flow + scores.stage4_catalyst`의 합과 오차 `0.2` 이내로 일치해야 합니다.
4. `candidates`는 `total_score` 내림차순이며 `rank`가 `1..N`으로 연속되어야 합니다.
5. `price_series`는 최소 10개 이상의 시계열 포인트를 포함해야 합니다.

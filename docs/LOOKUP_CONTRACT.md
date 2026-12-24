# 전 종목 즉시 조회·진단 명세 및 계약 (`LOOKUP_CONTRACT.md`)

> **목적**: 오늘 Top 20에 들지 않은 종목이라도 사용자가 궁금한 한국 주식(KOSPI·KOSDAQ)을 검색하면 **4단계 점수 · 1단계 지뢰 체크 · Top 20 선정/미선정 사유 · 수급 · 업종 키맞추기 · 재무 · 최근 20거래일 종가**를 대시보드에서 0.1초 만에 즉시 진단하고, 원클릭으로 매도 시그널(Exit Monitor)까지 연결할 수 있는 조회 인덱스 계약입니다.

---

## 1. 생성 방식 (일반 보통주 100% 정밀 수집 + 상장 전 종목 100% 커버)
- `python -m k_bottom_radar run --live --output data/radar_snapshot.json --lookup-output data/stock_lookup.json`
- `build_live_bundle`에서 **KOSPI·KOSDAQ 일반 보통주 100%(시총 300억 미만 소형주 포함)**에 대해 일봉·수급·재무·공시를 수집해 `stock_lookup.json`에 차트·외인/기관 수급·재무·참고 점수를 제공합니다(단, Top 20 매수 후보의 1단계 시총 300억↑·거래대금 5억↑·재무·오버행 하드 게이트는 그대로 유지).
- 1단계 지뢰에서 탈락한 보통주(`selection_status == "STAGE1_FAILED"`)라도 전체 피처가 수집된 경우, 대시보드 진단을 위해 **2·3·4단계 참고 점수(`scores`, `total_score`, `grade`)와 근거(`evidence_reasons`)**를 함께 기록합니다.
- ETF·ETN·스팩·리츠·우선주 및 거래대금 5억 미만 조기 탈락 종목은 추가 API 호출 0건의 경량 `STAGE1_FAILED` 항목으로 포함해 **KOSPI·KOSDAQ 상장 전 종목(~4,340개+)**을 모두 커버합니다.
- 50종목 초과 인덱스 저장 시에는 컴팩트 JSON(`separators=(",", ":")`)으로 직렬화해 모바일 로딩 속도를 최적화합니다.
- 장중 실시간 재조회나 저유동성·우선주의 4단계 정밀 분석이 필요할 때는 `python -m k_bottom_radar inspect --query "<종목명 또는 6자리 코드>"` CLI로 1종목만 즉시 네이버·OpenDART에서 직접 조회해 동일한 진단 객체를 출력합니다.

---

## 2. 출력 파일 계약: `data/stock_lookup.json` (`schema_version: "1.0.0"`)

```json
{
  "schema_version": "1.0.0",
  "meta": {
    "generated_at": "2026-12-24T10:52:00+09:00",
    "market_date": "2026-12-24",
    "data_mode": "live",
    "market_regime": "NEUTRAL",
    "effective_min_score": 50.0,
    "total_stocks": 4200
  },
  "stocks": [
    {
      "ticker": "005930",
      "name": "삼성전자",
      "market": "KOSPI",
      "sector": "반도체와반도체장비",
      "current_price": 74500,
      "change_1d_pct": 1.22,
      "market_cap_eok": 4447500,
      "avg_value_20d_eok": 11250.4,
      "dist_from_52w_low_pct": 48.2,
      "dist_from_52w_high_pct": -8.4,
      "volume_ratio_20d": 1.15,
      "relative_strength_20d_pct": 3.8,
      "ma20": 72100.0,
      "stage1_passed": true,
      "stage1_failed_reasons": [],
      "selection_status": "CUTOFF_LOW_HIGH",
      "selection_summary": "52주 저점 대비 +48.2% 상승 및 고점 대비 -8.4% 구간으로 바닥 초입 컷오프(저점 +35% 이하 · 고점 -15% 이하)를 벗어났습니다.",
      "rank": null,
      "total_score": 56.4,
      "grade": "B",
      "scores": {
        "stage2_price": 8.0,
        "stage3_flow": 24.4,
        "stage4_catalyst": 24.0
      },
      "flow_20d": {
        "foreign_eok": 12450.2,
        "inst_eok": 4820.5,
        "smart_money_mcap_pct": 0.39,
        "twin_buy_days": 6,
        "divergence_detected": false
      },
      "smart_money_5d_eok": 3120.0,
      "sector_context": {
        "leader_name": "삼성전자",
        "leader_dist_52w_high_pct": -8.4,
        "catchup_gap_pct": 0.0
      },
      "fundamentals": {
        "per": 14.2,
        "pbr": 1.38,
        "roe_pct": 9.8,
        "debt_ratio_pct": 26.4,
        "op_margin_pct": 13.5,
        "turnaround_label": "흑자 유지"
      },
      "evidence_reasons": ["종가가 20일 이동평균선을 웃돌고 있습니다."],
      "risk_notes": ["고점 대비 낙폭이 15% 미만이라 저가 매력 구간으로 보기 어렵습니다."],
      "naver_url": "https://stock.naver.com/domestic/stock/005930/price",
      "recent_closes": [71200, 71800, 72500, 73100, 74500]
    }
  ]
}
```

### `selection_status` 열거값 (우선순위 판정)
1. `"TOP_CANDIDATE"`: 오늘 Top 20 최종 후보 선정 (`rank` 1~20 부여)
2. `"STAGE1_FAILED"`: 1단계 지뢰 제거 탈락 (시총·거래대금 미달, 보통주 외 종목, 재무/오버행 탈락 등 `stage1_failed_reasons`에 구체 사유 포함)
3. `"CUTOFF_LOW_HIGH"`: 1단계 통과했으나 52주 저점/고점 바닥권 컷오프 미충족 (`low > 35%` 또는 `high > -15%`)
4. `"CUTOFF_RS"`: 1단계·바닥권 통과했으나 최근 20거래일 지수 대비 상대강도(RS)가 `-15%p` 미만인 급락 소외주(낙하 칼날)
5. `"CUTOFF_FLOW"`: 20일 및 5일 외인·기관 합산 수급 모두 순매도
6. `"CUTOFF_SCORE"`: 종합 점수가 `effective_min_score` 미만
7. `"SECTOR_CAPPED"`: 점수·바닥·수급 모두 충족했으나 동일 업종 분산 캡(최대 3종목) 초과로 제외
8. `"RANK_OUTSIDE_TOP20"`: 모든 기준 충족했으나 상위 20위권 밖

### 불변식
1. `meta.total_stocks == len(stocks)`
2. `ticker`는 6자리 KRX 코드(`^[0-9A-Z]{6}$`, 영문혼합 코드 포함)로 대문자 정규화합니다.
3. `stocks`는 시가총액 내림차순(`market_cap_eok` desc, 동점 시 `ticker` asc)으로 정렬합니다.
4. `recent_closes`는 최근 최대 20거래일 종가(양의 정수) 리스트입니다(마스터 전용 경량 항목은 `[]` 허용).
5. `selection_status == "TOP_CANDIDATE"`이면 `rank`는 `1` 이상 정수, 그 외에는 `null`입니다.

---

## 3. 단일 종목 실시간 정밀 조회 CLI (`inspect`)
- 명령어: `python -m k_bottom_radar inspect --query "<종목명 또는 6자리 코드>" [--date YYYY-MM-DD] [--cache-dir data/cache] [--disable-dart] [--output /tmp/stock_inspect.json]`
- 네이버 종목 마스터에서 종목명(정확 일치 → 부분 일치) 또는 6자리 코드(영문혼합 포함)를 해석해 실시간 네이버 시세·수급·연간/분기 재무·업종·지수(시장 국면 & 20D RS)·OpenDART 오버행/촉매 공시를 직접 조회하고 `StockLookupItem`과 동일한 구조로 출력합니다.

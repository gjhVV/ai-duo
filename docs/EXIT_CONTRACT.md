# Exit Monitor 명세 및 데이터 계약 (`EXIT_CONTRACT.md`)

> **목적**: 사용자가 보유 중인 종목(`data/watchlist.json`)을 매일 장 마감 후 자동 점검해, **🟢 보유 유지 / 🟡 1·2차 분할 익절 구간 도달 / 🔴 20일선 이탈·수급 반전·오버행 공시 경보**를 판정하고 `data/exit_snapshot.json`으로 출력하는 **매도 시그널 레이더**의 단일 명세·계약 문서입니다.

---

## 1. 매도 시그널 판정 로직 (우선순위 순)

### 1.1 🔴 `EXIT_ALERT` (즉시 점검 / 방어·청산 경보 — 최우선)
아래 7가지 중 **1개 이상** 해당하면 상태는 `EXIT_ALERT`가 됩니다.

| 시그널 키 | 조건 | 설명 |
|---|---|---|
| `stop_loss_hit` | `return_pct <= stop_loss_pct` (기본 `-8.0%`) | 매수가 대비 절대 손절선 이탈 |
| `trailing_stop_hit` | `peak_return_pct >= 10.0` **AND** `drawdown_from_peak_pct <= trailing_stop_pct` (기본 `-11.0%`) | 수익권 도달 후 매수 이후 최고가 대비 트레일링 스탑 이탈 |
| `below_ma20` | `ma20 > 0` **AND** `current_price < ma20` | 종가 기준 20일 이동평균선 이탈 (잔여 물량 청산·축소 검토) |
| `flow_reversal` | 최근 5거래일 외인·기관 합산 순매수 `< 0` **AND** 최근 5거래일 중 동반 순매도(또는 합산 순매도) `>= 3일` **AND** `flow_5d_mcap_pct <= -0.3%` | 고점·보유 구간 외인·기관 수급 이탈 반전 |
| `climax_volume` | `volume_ratio_20d >= 3.0` **AND** `change_1d_pct <= -2.0%` (또는 장대 음봉) | 거래량 폭증(3배↑) 동반 투매/물량 넘기기 음봉 |
| `overhang_alert` | 매수일(`buy_date`) 이후 OpenDART 유상증자·CB·BW 발행 공시 `>= 1건` | 보유 중 희석·오버행 공시 발생 |
| `time_stop_hit` | `holding_trading_days >= 25` **AND** `return_pct < 3.0` **AND** `flow_20d_eok <= 0` | 장기 횡보·수급 부재에 따른 시간 손절 |

### 1.2 🟡 `TAKE_PROFIT` (1·2차 분할 익절 구간 도달)
`EXIT_ALERT`에 해당하지 않으면서 아래 조건을 만족할 때 부여합니다.

| 시그널 키 | 조건 | 권고 액션 |
|---|---|---|
| `take_profit_2_hit` | `return_pct >= take_profit_2_pct` (기본 `+40.0%`) **OR** (`return_pct >= 20.0` AND `dist_from_52w_high_pct >= -8.0`) | **🟡 2차 분할 익절 (30%)** — 잔여 40%는 20일선/트레일링 스탑 유지 |
| `take_profit_1_hit` | `return_pct >= take_profit_1_pct` (기본 `+18.0%`) | **🟡 1차 분할 익절 (30%)** — 잔여 70% 손절선을 본전(매수가)으로 상향 |

### 1.3 🟢 `HOLD` (보유 유지)
위 경보·분할 익절 조건이 모두 `false`일 때 `HOLD`를 부여합니다.

### 1.4 자동 방어 손절가 (`suggested_stop_price`)
- 기본: `round(avg_buy_price * (1 + stop_loss_pct / 100))`
- `return_pct >= take_profit_1_pct` 달성 시(1차 익절권): 최소 `avg_buy_price`(본전 방어)로 상향
- `peak_return_pct >= 10.0` 달성 시: `max(기본/본전 손절가, round(peak_price_since_buy * (1 + trailing_stop_pct / 100)), round(ma20))`

---

## 2. 입력 파일 계약: `data/watchlist.json`

```json
{
  "schema_version": "1.0.0",
  "positions": [
    {
      "ticker": "102710",
      "name": "이엔에프테크놀로지",
      "avg_buy_price": 41300,
      "buy_date": "2026-12-23",
      "shares": 100,
      "stop_loss_pct": -8.0,
      "take_profit_1_pct": 18.0,
      "take_profit_2_pct": 40.0,
      "trailing_stop_pct": -11.0,
      "notes": "1차 30% 정찰병 진입"
    }
  ]
}
```

- 필수 필드: `ticker` (6자리 문자열), `avg_buy_price` (`> 0`), `buy_date` (`YYYY-MM-DD`)
- 선택 필드 (기본값): `name` (`""`, 수집기 자동 보완), `shares` (`0`), `stop_loss_pct` (`-8.0`), `take_profit_1_pct` (`18.0`), `take_profit_2_pct` (`40.0`), `trailing_stop_pct` (`-11.0`), `notes` (`""`)

---

## 3. 출력 파일 계약: `data/exit_snapshot.json`

### 3.1 최상위 구조
```json
{
  "schema_version": "1.0.0",
  "meta": {
    "generated_at": "2026-12-23T16:35:00+09:00",
    "market_date": "2026-12-23",
    "data_mode": "live",
    "total_positions": 3,
    "hold_count": 1,
    "take_profit_count": 1,
    "exit_alert_count": 1,
    "data_sources": ["naver_stock_api", "opendart"]
  },
  "positions": [ ... ]
}
```

### 3.2 `positions[]` 항목
| 필드 | 타입 | 설명 |
|---|---|---|
| `ticker` | string (`^\d{6}$`) | 6자리 종목코드 |
| `name` | string | 종목명 |
| `market` | `"KOSPI" \| "KOSDAQ"` | 시장 구분 |
| `sector` | string | 업종명 |
| `avg_buy_price` | integer (`> 0`) | 평균 매수가 (원) |
| `buy_date` | string (`YYYY-MM-DD`) | 매수 기준일 |
| `shares` | integer (`>= 0`) | 보유 수량 (미입력 시 0) |
| `holding_trading_days` | integer (`>= 0`) | 매수일 이후 경과 거래일 수 |
| `current_price` | integer (`> 0`) | 현재가 (원) |
| `change_1d_pct` | number | 전일 대비 등락률 (%) |
| `return_pct` | number | 매수가 대비 수익률 (%) |
| `peak_price_since_buy` | integer (`> 0`) | 매수일 이후 최고가 (원) |
| `drawdown_from_peak_pct` | number (`<= 0`) | 매수 이후 최고가 대비 낙폭 (%) |
| `dist_from_52w_high_pct` | number | 52주 최고가 대비 이격 (%) |
| `ma20` | number (`>= 0`) | 20일 이동평균선 (원) |
| `volume_ratio_20d` | number (`>= 0`) | 당일 거래량 ÷ 20일 평균 거래량 |
| `flow_5d_eok` | number | 최근 5거래일 외인·기관 합산 순매수 (억) |
| `flow_20d_eok` | number | 최근 20거래일 외인·기관 합산 순매수 (억) |
| `suggested_stop_price` | integer (`> 0`) | 자동 계산된 현재 방어 손절가 (원) |
| `status` | `"HOLD" \| "TAKE_PROFIT" \| "EXIT_ALERT"` | 종합 매도 시그널 상태 |
| `action_label` | string | UI/리포트용 권고 액션 문구 |
| `signals` | object | 9개 boolean 시그널 맵 (`stop_loss_hit`, `trailing_stop_hit`, `below_ma20`, `flow_reversal`, `climax_volume`, `overhang_alert`, `time_stop_hit`, `take_profit_1_hit`, `take_profit_2_hit`) |
| `reasons` | string[] | 판정 근거 한국어 목록 (1~4개) |
| `notes` | string | 사용자 메모 |
| `naver_url` | string (URL) | 네이버 증권 종목 상세 URL |
| `price_series` | array | 최근 20거래일 `{ "date": "MM-DD", "close": int, "ma20": number }` |

### 3.3 정렬 및 불변식
1. `positions`는 긴급도 순(`EXIT_ALERT` → `TAKE_PROFIT` → `HOLD`), 동일 상태 내에서는 `return_pct` 내림차순으로 정렬합니다.
2. `meta.total_positions == len(positions)` 및 상태별 합계(`hold_count + take_profit_count + exit_alert_count == total_positions`)가 일치해야 합니다.
3. `status == "EXIT_ALERT"`이면 7개 경보 시그널 중 최소 1개가 `true`여야 합니다.
4. `status == "TAKE_PROFIT"`이면 경보 시그널은 모두 `false`이고 `take_profit_1_hit` 또는 `take_profit_2_hit`이 `true`여야 합니다.

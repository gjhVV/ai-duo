# Phase 19: 장중 매매 전용 · 장외/주말 자동 연구 닫힌 루프 스펙

## 1. 시간대 분리 원칙 (`market_guard.py`)
한국 표준시(`Asia/Seoul`) 기준 KRX 정규장·동시호가 구간과 장외·주말·휴장일 연구 구간을 코드 레벨에서 강제 분리한다.

- **개장일 판단 (`is_krx_trading_day(day)`)**: 토·일요일 및 한국 공휴일(신정·삼일절·어린이날·현충일·광복절·개천절·한글날·성탄절·근로자의날·12/31 연말휴장 및 2025~2027 설·추석·부처님오신날·대체공휴일 목록) 제외.
- **장중 시간 (`is_krx_trading_hours(now_kst)`)**: 개장일 `08:50 <= HH:MM <= 15:40`.
- **차단 규칙**:
  - 연구·학습 명령(`ml-train`, `ml-bootstrap`, `research-cycle`)은 장중에 실행 시 **자동 차단**(exit code `0` 스킵 또는 `--force` 시에만 허용; CLI 기본값은 차단 로그 출력 후 안전 중단).
  - 장중 자동매매 명령(`intraday-trade`)은 장중에만 실주문(VTS)을 허용하고 장외에는 `--dry-run`만 허용한다.

---

## 2. 자동 연구 & 실험 저널 루프 (`research_journal.py`, `research-cycle` CLI)
평일 장 마감 후(`daily-radar.yml`) 및 토·일/휴장일(`weekend-research.yml`)에 실행되어 결과를 누적 기록하고 다음 훈련에 반영한다.

1. `track --evaluate`: 과거 추천 원장(`picks_ledger.jsonl`) 20D/60D 실제 수익률·KOSPI 알파 사후 채점.
2. `ml-train`: 최신 실전 원장 + 저가권 전수 부트스트랩(`bootstrap_ledger.jsonl`)으로 재훈련 및 Champion 승격 검증.
3. `research-cycle`: `radar_snapshot.json`, `t0_pattern_snapshot.json`, `peak_exit_snapshot.json`, `ml_snapshot.json`, `vts_trades.jsonl`의 핵심 성과를 `data/history/research_journal.jsonl`에 1행 누적하고 최신 요약을 `data/research_snapshot.json`에 저장한다.

---

## 3. KIS 모의투자(`VTS`) 장중 자동매매 (`vts_trader.py`, `intraday-trade` CLI)
`KISCollector`를 확장한 읽기/주문 엔진으로 **5대 하드 가드레일**을 강제한다.

1. **VTS 전용 잠금**: `KIS_ENV == "VTS"`만 주문 허용. `KIS_ENV == "REAL"`이면 즉시 예외 발생(`REAL account auto-trading is hard-blocked`).
2. **`DRY_RUN` 기본**: `--execute` 플래그를 명시하지 않으면 주문 API를 호출하지 않고 계획만 기록(`status="DRY_RUN"`).
3. **장중 시간 잠금**: `is_krx_trading_hours()`가 아니면 `--execute` 차단(`status="BLOCKED_OUTSIDE_HOURS"`).
4. **포지션·손실 하드캡**:
   - 최대 동시 보유 `5`종목, 종목당 최대 `2,000,000`원(`--max-order-krw`), 총 포트폴리오 일일 손실 `-3.0%` 이하 시 신규 매수 자동 중단.
   - 시장 국면(`market_regime`)이 `BEAR`이면 신규 매수 중단(기존 보유 종목 방어 매도만 실행).
5. **매수/매도 규칙**:
   - **매도**: `exit_snapshot.json`의 `STOP_LOSS` / `MA20_BREAK` / `TRAILING_STOP` / `OVERHANG_ALERT` → 전량 매도, `TAKE_PROFIT_1` / `TAKE_PROFIT_2` → 30% 분할 매도.
   - **매수**: `radar_snapshot.json`에서 `grade in ("S", "A")` + `rebound_confirmed == True` + (ML `ACTIVE` 시 `win_prob_60d_pct >= 55.0`) 상위 후보를 미보유 종목 중에서만 매수.
   - 모든 계획/체결 내역은 `data/history/vts_trades.jsonl`에 멱등 기록한다.

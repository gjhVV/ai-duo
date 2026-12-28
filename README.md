# K-Bottom Radar (`ai-duo`)

> **국내 주식 52주 신고가 역추적 × 4단계 저가 반등 종목 발굴 레이더**  
> **Antigravity**(스펙·대시보드 UI·화면 검증·PR 검수)와 **Codex**(데이터 수집·역추적 분석·스코어링 엔진·테스트)의 협업 프로젝트입니다.

---

## 핵심 아이디어

1. **엔진 A — 52주 신고가 역추적 비교 (Winner vs Control)**  
   현재 52주 신고가 종목(성공군)과 바닥 이후 못 오른 종목(대조군)의 **최저가 전후(`T-30 ~ T+30`) 수급·거래량·업종·실적 패턴**을 비교해 실제 변별력(Lift)이 높은 신호를 검증하고 가중치를 보정합니다.
2. **엔진 B — 현실적인 최적 4단계 저가 반등 깔때기**
   - **1단계 (지뢰 제거)**: 관리종목·스팩·초저유동성·적자지속·고부채·오버행 종목 하드 필터링
   - **2단계 (바닥 확인 + 첫 반등 초입, 30점)**: 신저가 칼날을 피하고, 52주 저점 대비 `+5~25%` 구간에서 거래량 건조 후 기준봉·20일선 전환 포착
   - **3단계 (시총 대비 외인·기관 수급, 35점)**: 시가총액 대비 외인·기관 순매수 강도, 쌍끌이 전환, 주가-수급 다이버전스 추적
   - **4단계 (촉매 & 업종 키맞추기, 35점)**: 같은 업종 대장주가 이미 52주 신고가를 돌파한 건강한 2~3등 후발주, 실적 턴어라운드, 밸류에이션 하단 평가

---

## 문서 및 구조

- [시스템 상세 명세서 (`docs/SPEC.md`)](docs/SPEC.md)
- [백엔드 ↔ UI JSON 계약 (`docs/DATA_CONTRACT.md`)](docs/DATA_CONTRACT.md)
- [Codex 백엔드 구현 마일스톤 (`docs/CODEX_TASKS.md`)](docs/CODEX_TASKS.md)
- [협업 규칙 (`AGENTS.md`)](AGENTS.md)

---

## 빠른 미리보기 (웹 대시보드)

Codex 백엔드가 실데이터(`data/radar_snapshot.json`)를 생성하기 전에도, `data/radar_snapshot.sample.json` 샘플 데이터로 전체 대시보드 화면을 바로 확인할 수 있습니다.

```bash
python3 -m http.server 8000
# 브라우저에서 http://localhost:8000/web/ 접속
```

실데이터 수집 및 대시보드 반영:
```bash
pip install -r requirements.txt
pip install -e .

# (선택) OpenDART 공시 연동 활성화 (유상증자·CB 오버행 차단 및 자사주·대형 수주 촉매)
export OPENDART_API_KEY="발급받은_API_키"

# 빠른 실데이터 테스트 (상위 50종목)
python3 -m k_bottom_radar run --live --max-stocks 50 --output data/radar_snapshot.json

# 전체 KOSPI · KOSDAQ 실데이터 실행 (최근 거래일 자동 탐색)
python3 -m k_bottom_radar run --live --output data/radar_snapshot.json

# 생성된 스냅샷 계약 검증
python3 -m k_bottom_radar validate --input data/radar_snapshot.json
```

### GitHub Actions 일일 자동 실행 (PC 없이 폰에서도 확인)
- 워크플로우: `.github/workflows/daily-radar.yml`
- **자동 실행**: 평일 한국 장 마감 후 `16:30 KST` (`07:30 UTC`)
- **수동 실행**: GitHub 저장소 **Actions → Daily K-Bottom Radar → Run workflow**
- **결과 확인**:
  1. Actions 실행 화면 **Summary**에 오늘의 Top 후보 테이블과 네이버 증권 링크가 바로 출력됩니다(Private 저장소에서도 무료).
  2. `radar-snapshot` 아티팩트에서 `data/radar_snapshot.json`을 다운로드할 수 있습니다.
  3. GitHub Pages가 활성화된 경우 대시보드 웹페이지도 자동 배포됩니다.

---

## 연구 검증과 모의매매 운영

- ML 학습, 내부 튜닝, Qlib CSV는 검증 시작일 **이전**에 60일 결과가 확정된 표본만 학습에 씁니다. 확정일이 없는 원장은 제외합니다. 기존 모델에 학습 결과의 최종 확정일이 없으면 다시 검증한 모델이 승격될 때까지 자동 매수에 쓰지 않습니다.
- `ml_snapshot.json`의 `validation`에서 제외 건수, 국면별 검증 수, 선택 수, 순수익과 KOSPI 대비 초과수익을 확인할 수 있습니다. ML 비용 가정은 왕복 수수료 35bp와 편도 슬리피지 5bp를 합한 0.45%입니다. KOSPI 수익률이 있는 선택 표본의 평균 순초과수익이 0 이하이면 승격을 거부합니다.
- `research-cycle`은 `research_snapshot.json` 옆에 `research_report.md`와 `similar_cases.json`을 만듭니다. 유사도는 확정된 과거 표본의 피처별 사분위 범위로 차이를 나눈 뒤 공통 피처 8개 이상에서 계산합니다. 평균제곱근 거리가 1.5 이하인 종목을 종목당 1건, 최대 30건까지 보여줍니다. 과거 상승 비율은 비용 차감 전 60거래일 종가 수익률이 양수였던 비율입니다. 종목 순위나 주문에는 반영하지 않습니다.
- 일일 및 주말 Actions에서 보고서를 확인할 수 있습니다. `--notify`는 변경된 실전 결과만 `TELEGRAM_BOT_TOKEN`과 `TELEGRAM_CHAT_ID` 또는 `DISCORD_WEBHOOK_URL`로 보냅니다. 주말 전송은 저장소 변수 `ENABLE_WEEKEND_ALERTS=true`로 켭니다. 전송 실패는 채널별로 표시하며 자동 재전송하지 않습니다.
- `intraday-trade`는 기본 모의계획 모드입니다. VTS 주문은 당일 실전 매도 스냅샷과 당일 또는 직전 거래일 신호를 요구합니다. 손익 미확인 시 매수를 중단합니다. 당일 같은 종목에 같은 방향의 주문이 있으면 추가 주문을 보류합니다. `RECONCILIATION_REQUIRED`가 나오면 모의계좌 주문 내역과 저널을 대조하세요. `PENDING`은 전송 전 기록이며 `SUBMITTED`는 접수 상태입니다.

### 오프라인 실행 예시

```bash
# 이미 생성된 실전 스냅샷과 ML 결과로 보고서만 갱신
python -m k_bottom_radar research-cycle --cycle-type post_close --skip-train

# 시간순 검증 데이터와 분할 정보를 data/research/qlib/로 내보내기
python -m k_bottom_radar ml-export-qlib

# Python 정적 import 경로와 영향받는 테스트 목록 확인
python tools/research_context.py impact src/k_bottom_radar/ml/ledger.py --limit 10

# 원장을 한 줄씩 읽고 전체 통계와 마지막 3건의 요약만 출력
python tools/research_context.py summary data/history/bootstrap_ledger.jsonl --limit 3
```

## 면책 조항
본 프로젝트는 공개 시장 데이터를 기반으로 투자 리서치 후보를 정리하는 분석 도구입니다. 모든 투자 판단과 책임은 사용자 본인에게 있으며, 과거 패턴 및 백테스트 결과가 미래 수익을 보장하지 않습니다.
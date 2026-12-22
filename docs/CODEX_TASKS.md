# Codex 구현 가이드 (`CODEX_TASKS.md`)

> **역할 분담 (`AGENTS.md`)**: Antigravity가 `docs/` 명세와 `web/` 대시보드 UI 및 샘플 스냅샷(`data/radar_snapshot.sample.json`)을 선행 구축했습니다.  
> **Codex**는 아래 마일스톤 순서대로 `src/k_bottom_radar/` 백엔드 엔진과 `tests/`를 구현하고, `data/radar_snapshot.json`을 생성하는 PR을 올려주세요.

---

## 작업 전 필수 확인
1. **브랜치 규칙**: `main`에 직접 push 금지. 반드시 `feat/codex-<작업명>` 브랜치에서 작업 후 PR 생성.
2. **수정 경계**: `src/`, `tests/`, `requirements.txt`를 소유합니다. (`web/` 및 `docs/DATA_CONTRACT.md` 스키마를 깨뜨리지 않도록 유지)
3. **계약 준수**: 출력 파일 `data/radar_snapshot.json`은 반드시 [DATA_CONTRACT.md](DATA_CONTRACT.md) 스키마와 [radar_snapshot.sample.json](../data/radar_snapshot.sample.json) 구조를 만족해야 합니다.
4. **검증 명령**:
   ```bash
   python -m py_compile $(git ls-files '*.py')
   pytest -q
   ```

---

## Milestone 1: 프로젝트 골격 & Pydantic 계약 모델 (`feat/codex-models`)
- [ ] `src/k_bottom_radar/config.py`: 4단계 임계값·기본 가중치·캐시 경로 설정 (환경변수 오버라이드 지원)
- [ ] `src/k_bottom_radar/models.py`: `RadarSnapshot`, `CandidateStock`, `RetrospectiveSummary`, `BacktestSummary` 등 Pydantic v2 모델 구현
- [ ] `tests/test_contract.py`: `data/radar_snapshot.sample.json`을 `RadarSnapshot.model_validate_json(...)`으로 검증하는 계약 테스트 통과

## Milestone 2: 데이터 수집기 & 로컬 캐시 (`feat/codex-collectors`)
- [ ] `src/k_bottom_radar/collectors/krx.py`: `pykrx` 기반 KOSPI/KOSDAQ 전 종목 마스터, 일별 OHLCV, 시가총액, 투자자별 거래대금 수집
- [ ] `src/k_bottom_radar/collectors/naver.py`: 네이버 증권 API 기반 업종 분류, 52주 신고/신저, 기본 재무지표(PER/PBR/ROE/부채비율/영업이익률) 수집
- [ ] `src/k_bottom_radar/collectors/cache.py`: 일자별 로컬 파일 캐시(`data/cache/`, `.gitignore` 적용) 및 요청 간 rate-limit(`0.2~0.5s`)·재시도 로직 구현
- [ ] `tests/test_collectors.py`: 네트워크 없이 mock 응답으로 파싱·정규화·에러 복원력 검증

## Milestone 3: 4단계 깔때기 스코어링 엔진 (`feat/codex-screener`)
- [ ] `src/k_bottom_radar/screener/stage1_filter.py`: 지뢰 제거 Hard Gate (관리종목/스팩/ETF/시총/거래대금/재무/부채비율)
- [ ] `src/k_bottom_radar/screener/stage2_price.py`: 52주 저점 이격(`+5~25%`), 고점 낙폭(`<=-30%`), 거래량 건조→기준봉, 20일선 추세 전환 (30점)
- [ ] `src/k_bottom_radar/screener/stage3_flow.py`: 시총 대비 외인·기관 20D/60D 순매수 비율, 쌍끌이 일수, 주가-수급 다이버전스 탐지 (35점)
- [ ] `src/k_bottom_radar/screener/stage4_catalyst.py`: 동일 업종 52주 신고가 대장주 탐색 및 키맞추기 갭 계산, 실적 턴어라운드, PBR/ROE 평가 (35점)
- [ ] 근거 문장(`evidence_reasons`) 및 리스크 경고(`risk_notes`) 자동 생성기 구현
- [ ] `tests/test_screener.py`: 각 단계 경계값·지뢰 차단·점수 합산 단위 테스트

## Milestone 4: 52주 신고가 역추적 보정 & 백테스트 & CLI (`feat/codex-retrospective`)
- [ ] `src/k_bottom_radar/analysis/retrospective.py`: 성공군(52주 신고가) vs 대조군(저가 정체)의 `T0 ± 30D` 시그널 비교, Lift 산출 및 `±20%` 클램핑 가중치 보정
- [ ] `src/k_bottom_radar/analysis/backtest.py`: 과거 기준일 워크포워드 검증 (20D/60D 승률, 평균 수익률, KOSPI 벤치마크, MDD)
- [ ] `src/k_bottom_radar/cli.py`:
  - `python -m k_bottom_radar run --output data/radar_snapshot.json` (실데이터 실행)
  - `python -m k_bottom_radar validate --input data/radar_snapshot.json` (계약 검증)
- [ ] `tests/test_retrospective.py` 및 통합 파이프라인 테스트

## Phase 2 (선택 확장)
- [ ] OpenDART API 연동(`OPENDART_API_KEY`): 최근 1년 유상증자/CB 오버행 필터 및 자사주/대형 수주 공시 촉매 자동 반영
- [ ] GitHub Actions 일일 장 마감 후 자동 스냅샷 갱신 워크플로우 (`.github/workflows/daily-radar.yml`)

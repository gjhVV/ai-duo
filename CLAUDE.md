# CLAUDE.md — ai_duo (K-Bottom Radar)

이 저장소는 **Antigravity × Claude Code** 2인 에이전트 협업 프로젝트입니다. 공통 규칙은 [AGENTS.md](AGENTS.md)를 따릅니다.

## 역할 분담
- **Claude Code**: 백엔드 Python(`src/`, `tools/`), 스크리닝·ML·백테스트 알고리즘, 리팩토링, 테스트(`tests/`), 독립 코드 리뷰
- **Antigravity**: 스펙(`docs/`), 웹 대시보드(`web/`), GitHub Actions(`.github/workflows/`), 샘플 픽스처(`data/*.sample.json`), PR 검수/머지, 브라우저 실화면 검증

## 핵심 작업 규칙
- `main` 브랜치에 직접 push 금지 → 반드시 `feat/<작업명>` 또는 `fix/<작업명>` 브랜치를 만들어 PR로 올릴 것
- 한 에이전트가 작업 중인 브랜치/영역(예: Claude Code는 `src/`·`tests/`, Antigravity는 `web/`·`docs/`·`.github/`)을 동시에 수정하지 말 것
- PR 본문은 `.github/pull_request_template.md` 양식에 맞춰 3~5줄로 간결하게 작성하고 이슈가 있으면 `Closes #<번호>` 포함
- 임시 파일·캐시(`__pycache__/`, `.agent/`, `*.log`, `data/cache/`) 절대 커밋 금지
- 최소 변경 원칙: 기존 데이터 계약(`models.py`, `ml_models.py`, `t0_models.py`, `peak_models.py`, `exit_models.py`)을 깨지 않고 요청 범위만 수정

## 검증 커맨드
- 문법 체크: `python -m py_compile $(git ls-files '*.py')`
- 전체 테스트: `pytest -q`
- 프론트 문법: `node --check web/app.js`
- 연구 컨텍스트 점검: `python tools/research_context.py`

## 아키텍처 요약 (`src/k_bottom_radar/`)
- `pipeline.py` / `cli.py`: 라이브 수집(`run`), 종목 진단(`inspect`), 워크플로우 진입점
- `screener/`: 4단계 저점 발굴(`stage1_filter`~`stage4_catalyst`) + 신고가 눌림목(`pullback.py`)
- `analysis/`: `t0_pattern.py`(T0 저점 패턴·워크포워드), `peak_exit.py`(고점 분배·5대 매도 전략), `ai_brief.py`(Top 5 Gemini 요약)
- `ml/`: `ledger.py`(원장 채점), `bootstrap.py`(전수 무누수 백테스트), `trainer.py`(α4/HGB v5 학습·승격), `qlib_export.py`, `similar_cases.py`
- `exit_monitor.py` / `vts_trader.py` / `market_guard.py` / `research_journal.py` / `research_report.py`: 장중 VTS 매매 가드(`REAL` 차단·`DRY_RUN` 기본) 및 장외/주말 자동 연구 루프
- `collectors/`: `naver.py`, `krx.py`, `dart.py`, `kis.py`, `cache.py`

## 연구·ML·KIS 변경 시 주의사항
- 연구/ML 수정 시 기준일, 학습·검증 기간 분리(무누수), 표본 수, 거래비용(`0.35%`), 승격 가드레일(`Brier ≤ 0.25`)을 반드시 확인한다.
- KIS 변경은 `KIS_ENV=REAL` 자동매매 차단과 모의 응답 기준 주문·재시도·중복 방지를 검증한다.

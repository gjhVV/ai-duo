# Phase 18: Top100 정밀 진화 스펙 (AI Bull/Bear · 알림 · ML v5 · ECharts)

`EvanLi/Github-Ranking/Top100` 벤치마크 분석에서 도출한 고효율 4대 업그레이드를 최소 변경(Ponytail 원칙)으로 통합한다.

## 1. Top 5 AI Bull vs Bear 반론 + 뉴스·공시 요약 (`models.py`, `analysis/ai_brief.py`, `cli.py`)
- **계약 (`CandidateStock.ai_brief`)**:
  - `CandidateAIBrief`: `bull_points: list[str]`, `bear_points: list[str]`, `news_summary: list[str]`, `action_plan: str`, `model_name: str`
  - `CandidateStock`에 `ai_brief: CandidateAIBrief | None = None` 선택 필드 추가 (기존 v1.0.0 100% 하위 호환).
- **생성 규칙 (`enrich_candidates_with_ai_brief`)**:
  - `data_mode == "live"`이고 `GEMINI_API_KEY` 환경변수가 있을 때만 최종 Top 5(`max_items=5`) 후보에 대해 Gemini REST API (`gemini-2.5-flash`, `requests.post`, timeout 12s, `responseMimeType: "application/json"`)로 간결한 한국어 Bull/Bear/요약/실행 계획을 생성한다.
  - 키가 없거나 API 오류·파싱 실패 시 예외 없이 `ai_brief=None`으로 폴백해 기존 정량 파이프라인에 절대 영향을 주지 않는다.

## 2. 텔레그램 / 디스코드 장 마감 자동 푸시 (`.github/workflows/daily-radar.yml`)
- `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` 또는 `DISCORD_WEBHOOK_URL` 시크릿이 설정된 경우에만, `radar_snapshot.json` Top 5 + `exit_snapshot.json` 경보 요약을 자동 전송한다 (미설정 시 정상 스킵).

## 3. `scikit-learn` ML v5 (`requirements.txt`, `pyproject.toml`, `ml/trainer.py`)
- `requirements.txt`·`pyproject.toml`에 `scikit-learn>=1.5.0` 추가.
- `ml/trainer.py`에서 기존 `ml-alpha-v4` (L2 로지스틱+스텀프)와 `HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=30, l2_regularization=10.0, max_iter=80, random_state=42)` + Platt 보정을 `train_rows` 내부 시간순 검증(`inner_val`) Brier 기준으로 비교해 더 우수한 엔진을 선택한다 (`MLModelArtifact` JSON 호환성 유지, `model_version="ml-hgb-v5"`).

## 4. 인터랙티브 `ECharts` 차트 + AI Bull/Bear 카드 (`web/index.html`, `web/app.js`, `web/styles.css`)
- `web/index.html`에 `echarts@5` CDN(`defer`) 추가.
- 상세 인스펙터(`renderInspector`)에서 `echarts`가 로드된 경우 20일 종가 + 외인·기관 누적 수급 듀얼 인터랙티브 차트를 렌더링하고, 오프라인/차단 시 기존 `buildDualChartSvg`로 자동 폴백한다.
- `c.ai_brief`가 존재할 때만 Bull vs Bear 반론·뉴스 요약·실행 계획 카드를 표시한다.

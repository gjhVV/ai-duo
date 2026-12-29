# AGENTS.md — ai_duo

## 작업 책임

- Claude Code가 백엔드(`src/`, `tools/`, `tests/`) 구현, 명세 확인, 테스트, 독립 코드 리뷰를 맡는다. (세부 가이드는 `CLAUDE.md` 참고)
- Antigravity가 명세(`docs/`), 웹 UI(`web/`), 워크플로우(`.github/workflows/`), PR 통합 검수와 브라우저 실화면 검증을 맡는다.

## 구현과 검증

- 구현 전에 결과에 영향을 주는 가정과 확인 방법을 정한다. 코드와 명세로 해소할 수 있는 선택은 직접 처리한다.
- 기존 구현과 데이터 계약을 재사용하고 변경 범위를 요청과 재현된 문제에 맞춘다.
- 버그는 재현 테스트로 확인하고 수정 후 다시 실행한다. PR에는 통과한 검사와 확인하지 못한 범위를 함께 적는다.
- 연구·ML 변경은 기준일, 학습과 검증의 기간 분리, 표본 수와 거래일 수를 확인한다. 동일한 검증 표본과 거래비용으로 성과를 비교하고 승격 기준을 유지한다.
- KIS 변경은 모의 응답으로 주문·재시도·중복 방지를 검증한다.

개발 원칙은 [Karpathy Guidelines](https://github.com/multica-ai/andrej-karpathy-skills/blob/2c606141936f1eeef17fa3043a72095b4765b9c2/skills/karpathy-guidelines/SKILL.md)를 참고했다.

## Workflow Rules
- `main` 브랜치에 직접 push하지 말고 반드시 `feat/<작업명>` 또는 `fix/<작업명>` 브랜치를 만들어 PR로 올릴 것
- 한 에이전트가 작업 중인 브랜치/폴더를 다른 에이전트가 동시에 수정하지 말 것
- PR 본문은 `.github/pull_request_template.md` 양식에 맞춰 3~5줄로 간결하게 작성할 것
- 임시 파일, 캐시(`__pycache__/`, `.agent/`, `*.log`)는 절대 커밋하지 말 것

## Commands
- 문법 체크는 `python -m py_compile $(git ls-files '*.py')`로 실행한다.
- 전체 Python 검증은 `pytest -q`로 실행한다.

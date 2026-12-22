# AGENTS.md — ai_duo

## Collaboration Model
- **Antigravity**: 스펙 정리, UI/HTML 수정, 브라우저 화면 검증, 통합 PR 검수
- **Codex**: 백엔드 Python·알고리즘 구현, 리팩토링, 테스트 작성, 독립 코드 리뷰

## Workflow Rules
- `main` 브랜치에 직접 push하지 말고 반드시 `feat/<작업명>` 또는 `fix/<작업명>` 브랜치를 만들어 PR로 올릴 것
- 한 에이전트가 작업 중인 브랜치/폴더를 다른 에이전트가 동시에 수정하지 말 것
- PR 본문은 `.github/pull_request_template.md` 양식에 맞춰 3~5줄로 간결하게 작성할 것
- 임시 파일, 캐시(`__pycache__/`, `.agent/`, `*.log`)는 절대 커밋하지 말 것

## Commands
- 문법 체크: `python -m py_compile $(git ls-files '*.py')`

"""Offline change impact and bounded JSONL summaries for development.

python tools/research_context.py impact src/k_bottom_radar/ml/ledger.py
python tools/research_context.py summary data/history/bootstrap_ledger.jsonl --ticker 000210
"""

import argparse
import ast
from collections import defaultdict, deque
from datetime import date
from importlib.util import resolve_name
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
# Never copy arbitrary log text, feature vectors, credentials or account identifiers.
FIELDS = (
    "market_date", "ticker", "grade", "rule_score", "return_20d_pct", "return_60d_pct",
    "benchmark_return_60d_pct", "evaluated_60d_at", "cycle_type", "market_regime",
    "ml_status", "ml_oos_auc", "ml_brier", "side", "signal", "status",
)


def module_name(path: Path) -> str:
    parts = path.with_suffix("").parts
    if parts[0] == "src":
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def imports(path: Path, module: str) -> set[str]:
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def impact(paths: list[Path], limit: int) -> dict:
    files = {
        module_name(p.relative_to(ROOT)): p
        for folder in ("src/k_bottom_radar", "tests")
        for p in (ROOT / folder).rglob("*.py")
    }
    users = defaultdict(set)
    for name, path in files.items():
        for dep in imports(path, name).intersection(files):
            users[dep].add(name)
    roots = [module_name(p.resolve().relative_to(ROOT)) for p in paths]
    missing = set(roots).difference(files)
    if missing:
        raise ValueError(f"Unknown source modules: {sorted(missing)}")
    queue = deque(roots)
    seen = set(roots)
    edges = []
    while queue:
        dep = queue.popleft()
        for user in sorted(users[dep] - seen):
            seen.add(user)
            queue.append(user)
            edges.append([dep, user])
    tests = sorted(str(files[name].relative_to(ROOT)) for name in seen if name.startswith("tests."))
    return {
        "changed": roots, "affected_count": len(edges), "first_import_paths": edges[:limit],
        "test_count": len(tests), "tests": tests[:limit],
        "truncated": max(len(edges), len(tests)) > limit,
    }


def summary(path: Path, ticker: str | None, since: date | None, limit: int) -> dict:
    recent = deque(maxlen=limit)
    scanned = matched = invalid = scored = positive = 0
    total = 0.0
    with path.open(encoding="utf-8") as source:
        for line in source:
            scanned += 1
            try:
                row = json.loads(line)
                day = date.fromisoformat(row["market_date"])
            except (ValueError, KeyError, TypeError):
                invalid += 1
                continue
            if (ticker and row.get("ticker") != ticker.strip().upper().zfill(6)) or (since and day < since):
                continue
            matched += 1
            value = row.get("return_60d_pct")
            if type(value) in (float, int) and math.isfinite(value):
                scored += 1
                positive += value > 0
                total += value
            recent.append({
                key: v[:40] if isinstance(v, str) else v
                for key in FIELDS if isinstance((v := row.get(key)), (str, int, float))
                and (not isinstance(v, float) or math.isfinite(v))
            })
    return {
        "scanned": scanned, "invalid": invalid, "matched": matched, "scored_60d": scored,
        "positive_60d_pct": round(100 * positive / scored, 2) if scored else None,
        "mean_60d_pct": round(total / scored, 2) if scored else None,
        "last_matching_rows": list(recent), "truncated": matched > limit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    graph = sub.add_parser("impact", help="trace transitive Python importers and affected tests")
    graph.add_argument("paths", type=Path, nargs="+")
    graph.add_argument("--limit", type=int, default=20)
    ledger = sub.add_parser("summary", help="stream JSONL and return only aggregate stats and selected fields")
    ledger.add_argument("path", type=Path)
    ledger.add_argument("--ticker")
    ledger.add_argument("--since", type=date.fromisoformat)
    ledger.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    if not 0 <= args.limit <= 100:
        parser.error("--limit must be in 0..100")
    try:
        result = (impact(args.paths, args.limit) if args.command == "impact"
                  else summary(args.path, args.ticker, args.since, args.limit))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

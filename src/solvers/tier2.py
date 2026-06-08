"""Tier 2 — corpus-level aggregation.

SQL queries over the structured fact tables. Examples:
  - "List every dataset used"           → SELECT DISTINCT dataset_name FROM datasets
  - "Most common evaluation metric"     → GROUP BY metric_name ORDER BY count DESC
  - "How many papers use ImageNet?"     → COUNT DISTINCT paper_id WHERE dataset = 'imagenet'

Uses a model to translate the question into the right SQL pattern, with
hand-tuned templates for the most common cases.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from .base import SolverContext, SolverResult


TIER2_SYSTEM = """You translate corpus-aggregation questions into SQL queries against this schema:

papers(id, title, year, venue, citation_count, abstract)
datasets(paper_id, dataset_name, role, confidence)
metrics(paper_id, dataset, metric_name, value, conditions, confidence)
architectures(paper_id, family, backbone, params_millions, confidence)
methodology(paper_id, choice_name, choice_value, confidence)

Return ONLY a JSON object:
{
  "sql": "SELECT ... FROM ... WHERE ... GROUP BY ...",
  "explanation": "one sentence about what this returns",
  "answer_template": "Found {N} ... — {top_5}"
}

Rules:
- Use LOWER() for case-insensitive matching on dataset_name, choice_name, etc.
- For "most common" → GROUP BY ... ORDER BY COUNT(*) DESC LIMIT 10
- For "list all" → SELECT DISTINCT ...
- For counting papers → COUNT(DISTINCT paper_id)
- Never modify data (no INSERT/UPDATE/DELETE)
- Output JSON only, no markdown fences"""


def _safe_parse(text: str) -> dict | None:
    import json
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return None


# Hand-tuned shortcuts: common questions → SQL with no API call.
HAND_TUNED = [
    (re.compile(r"list (?:every|all) datasets?", re.I),
     "SELECT dataset_name, COUNT(DISTINCT paper_id) AS n FROM datasets "
     "WHERE dataset_name IS NOT NULL GROUP BY LOWER(dataset_name) "
     "ORDER BY n DESC"),
    (re.compile(r"most common (?:evaluation )?metric", re.I),
     "SELECT metric_name, COUNT(*) AS n FROM metrics "
     "WHERE metric_name IS NOT NULL GROUP BY LOWER(metric_name) "
     "ORDER BY n DESC LIMIT 10"),
    (re.compile(r"median.*(?:model size|parameter count|params)", re.I),
     "WITH p AS (SELECT params_millions FROM architectures WHERE params_millions IS NOT NULL ORDER BY params_millions) "
     "SELECT (SELECT params_millions FROM p LIMIT 1 OFFSET (SELECT COUNT(*)/2 FROM p)) AS median_params"),
    (re.compile(
        r"how many papers\b.*?\b(?:use|using|with|on|evaluate(?:d)?\s+on|report(?:ing)?\s+on)\s+"
        r"(?:the\s+)?([a-z0-9][a-z0-9_+\-]*(?:\s+[a-z0-9][a-z0-9_+\-]*){0,2})",
        re.I),
     None),  # special — uses dynamic captured group
]


def _is_safe_select(sql: str) -> bool:
    """Reject anything that mutates data."""
    sql_lower = sql.lower()
    forbidden = ("insert ", "update ", "delete ", "drop ", "alter ", "create ",
                 "attach ", "pragma ")
    return not any(f in sql_lower for f in forbidden) and "select" in sql_lower


def _execute(conn: sqlite3.Connection, sql: str) -> list[tuple]:
    return conn.execute(sql).fetchall()


def _is_empty_scalar(value: Any) -> bool:
    """True for a numeric zero (COUNT=0, SUM=0) or NULL (median or
    min/max/avg over an empty set returns NULL). Booleans excluded so a
    legitimate 0/1 flag column is not misread; non-numeric strings are
    not empty."""
    if value is None:
        return True
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value == 0
    )


def _format_rows(rows: list[tuple], limit: int = 30) -> str:
    if not rows:
        return "(no rows)"
    out = []
    for r in rows[:limit]:
        if len(r) == 1:
            out.append(f"  - {r[0]}")
        else:
            out.append(f"  - {r[0]} ({', '.join(str(x) for x in r[1:])})")
    if len(rows) > limit:
        out.append(f"  ... and {len(rows) - limit} more")
    return "\n".join(out)


def solve(question: str, ctx: SolverContext) -> SolverResult:
    conn = ctx.conn()
    sql = None
    cost = 0.0
    cached = False

    # Try hand-tuned shortcuts first (no API cost)
    for pattern, template_sql in HAND_TUNED:
        m = pattern.search(question)
        if m and template_sql:
            sql = template_sql
            break
        if m and template_sql is None:
            # "how many papers use X" — normalize the target so dashes/spaces
            # in the database name don't cause false negatives (e.g., "FER2013"
            # vs "FER-2013" vs "FER 2013")
            target = m.group(1).strip().lower()
            # Strip noise words that the regex may capture
            target = re.sub(r"\s+(benchmark|dataset|database|corpus|paper|papers)\b.*$", "", target)
            target_clean = re.sub(r"[\-_ ]", "", target)
            if not target_clean:
                continue
            # Also strip non-alphanumeric from dataset_name in the comparison
            sql = (
                "SELECT COUNT(DISTINCT paper_id) FROM datasets "
                "WHERE REPLACE(REPLACE(REPLACE(LOWER(dataset_name), '-', ''), '_', ''), ' ', '') "
                f"LIKE '%{target_clean}%'"
            )
            break

    # Fall back to model-generated SQL
    if sql is None and ctx.llm_client is not None:
        model = "claude-haiku-4-5"
        resp = ctx.llm_client.call(
            model=model, system=TIER2_SYSTEM, user=f"Q: {question}\nA:",
            max_tokens=500, temperature=0.0,
        )
        cost = resp.cost_usd
        cached = resp.cached
        parsed = _safe_parse(resp.text)
        if parsed and parsed.get("sql"):
            sql = parsed["sql"]

    if sql is None:
        conn.close()
        return SolverResult(
            text="Could not generate SQL for this question",
            confidence=0.0, tier="T2",
        )

    if not _is_safe_select(sql):
        conn.close()
        return SolverResult(
            text=f"Generated SQL was unsafe: {sql}",
            confidence=0.0, tier="T2", sql_used=sql,
        )

    try:
        rows = _execute(conn, sql)
    except sqlite3.Error as e:
        conn.close()
        return SolverResult(
            text=f"SQL error: {e}",
            confidence=0.0, tier="T2", sql_used=sql,
        )

    # Build answer text
    n = len(rows)
    text = f"Found {n} result{'s' if n != 1 else ''}.\n{_format_rows(rows)}"

    # Confidence downgrade for no-evidence results. A clean SELECT that
    # returns zero rows, or a single scalar that is zero or NULL (COUNT=0,
    # SUM=0, or an aggregate over an empty set), carries no evidence even
    # though the query executed successfully. Reporting 0.9 here is what
    # let "how many papers report GPU-hours?" clear the confidence floor
    # with an empty answer. Downgrade to 0.3 so the pipeline routes it to
    # a limited-evidence response.
    confidence = 0.9
    if n == 0:
        confidence = 0.3
    elif n == 1 and len(rows[0]) == 1 and _is_empty_scalar(rows[0][0]):
        confidence = 0.3

    # Pull paper_ids if present in results
    paper_ids: list[str] = []
    if rows and len(rows[0]) >= 1 and isinstance(rows[0][0], str) and rows[0][0].startswith("P"):
        paper_ids = [r[0] for r in rows if isinstance(r[0], str) and r[0].startswith("P")]

    conn.close()
    return SolverResult(
        text=text,
        paper_ids=paper_ids,
        evidence=[{"row": r} for r in rows[:50]],
        confidence=confidence,
        cost_usd=cost,
        cached=cached,
        tier="T2",
        sql_used=sql,
    )

import ast
import operator
import re
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

NOTES_DB_PATH = "notes.db"


def _init_notes_db() -> None:
    with sqlite3.connect(NOTES_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


_init_notes_db()


# ---------------------------------------------------------------------------
# 1. Tavily Search (Real-time career/job news with source links)
# ---------------------------------------------------------------------------
tavily_tool = TavilySearch(
    max_results=3,
    topic="general",
    search_depth="basic",
)
tavily_tool.name = "tavily_search"
tavily_tool.description = (
    "Search the web for real-time job market news, tech hiring trends, salaries, "
    "certifications, and career updates with source URLs."
)


# ---------------------------------------------------------------------------
# 2. Wikipedia (Background knowledge & concept explanations)
# ---------------------------------------------------------------------------
wikipedia_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1000)
wikipedia_tool = WikipediaQueryRun(api_wrapper=wikipedia_wrapper)
wikipedia_tool.name = "wikipedia_search"
wikipedia_tool.description = (
    "Look up foundational concepts, technologies, career roles, definitions, and history on Wikipedia."
)


# ---------------------------------------------------------------------------
# 3. Calculator (Multi-step safe AST evaluation — NO eval())
# ---------------------------------------------------------------------------
_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """Safely evaluate multi-step arithmetic expressions (e.g., '(31 - 18) * 24') without eval()."""
    try:
        parsed = ast.parse(expression.strip(), mode="eval")
        result = _eval_node(parsed.body)
        return f"Result: {result}"
    except Exception as exc:
        return f"ERROR: Invalid calculation '{expression}': {exc}"


# ---------------------------------------------------------------------------
# 4. Date and Time (Current date, time, day for any IANA timezone)
# ---------------------------------------------------------------------------
@tool
def get_datetime(timezone: str = "Asia/Karachi") -> str:
    """Get the current date, day of the week, time, and days remaining in the month for any IANA timezone."""
    try:
        tz = ZoneInfo(timezone)
        now = datetime.now(tz)
        if now.month == 12:
            next_month = datetime(now.year + 1, 1, 1, tzinfo=tz)
            days_in_month = 31
        else:
            next_month = datetime(now.year, now.month + 1, 1, tzinfo=tz)
            days_in_month = (
                next_month - now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            ).days

        days_left = days_in_month - now.day
        return (
            f"Timezone: {timezone}\n"
            f"Date: {now.strftime('%Y-%m-%d')} ({now.strftime('%A')})\n"
            f"Time: {now.strftime('%H:%M:%S')}\n"
            f"Day of Month: {now.day}\n"
            f"Total Days in {now.strftime('%B')}: {days_in_month}\n"
            f"Days Remaining Until End of Month: {days_left}"
        )
    except Exception as exc:
        return (
            f"ERROR: Invalid timezone '{timezone}': {exc}. "
            "Example valid zones: 'Asia/Karachi', 'UTC', 'America/New_York'."
        )


# ---------------------------------------------------------------------------
# 5. Notes Manager (save, list, search, delete)
# ---------------------------------------------------------------------------
@tool
def save_note(title: str, content: str, tags: str = "") -> str:
    """Save a new career note to the persistent SQLite notes database. Requires user approval."""
    created_at = datetime.now(ZoneInfo("Asia/Karachi")).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(NOTES_DB_PATH) as conn:
        cur = conn.execute(
            "INSERT INTO notes (title, content, tags, created_at) VALUES (?, ?, ?, ?)",
            (title.strip(), content.strip(), tags.strip(), created_at),
        )
        conn.commit()
        note_id = cur.lastrowid
    return f"Note saved successfully (ID: {note_id}, Title: '{title}')."


@tool
def list_notes() -> str:
    """List all saved notes with their IDs, titles, tags, and timestamps."""
    with sqlite3.connect(NOTES_DB_PATH) as conn:
        rows = conn.execute(
            "SELECT id, title, tags, created_at FROM notes ORDER BY id DESC"
        ).fetchall()
    if not rows:
        return "No notes found."
    return "\n".join(
        f"- [ID {r[0]}] {r[1]} (tags: {r[2] or 'none'}) — {r[3]}" for r in rows
    )


@tool
def search_notes(query: str) -> str:
    """Search saved notes by keyword across title, content, or tags."""
    pattern = f"%{query.strip()}%"
    with sqlite3.connect(NOTES_DB_PATH) as conn:
        rows = conn.execute(
            "SELECT id, title, content, tags, created_at FROM notes "
            "WHERE title LIKE ? OR content LIKE ? OR tags LIKE ? ORDER BY id DESC",
            (pattern, pattern, pattern),
        ).fetchall()
    if not rows:
        return f"No notes matching '{query}'."
    return "\n\n".join(
        f"[ID {r[0]}] {r[1]} ({r[4]})\nTags: {r[3] or 'none'}\n{r[2]}" for r in rows
    )


@tool
def delete_note(note_id: int) -> str:
    """Delete a note by its numeric ID. Requires user approval."""
    with sqlite3.connect(NOTES_DB_PATH) as conn:
        cur = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        conn.commit()
        if cur.rowcount == 0:
            return f"ERROR: Note with ID {note_id} not found."
    return f"Note ID {note_id} deleted successfully."


# ---------------------------------------------------------------------------
# 6. Custom Domain Tool (Career: Resume & Job Skill Matcher)
# ---------------------------------------------------------------------------
def _normalize_skills(text: str) -> set[str]:
    """Split comma/newline/semicolon-separated skills or extract tokens."""
    items = [s.strip().lower() for s in re.split(r"[,;\n|/]+", text) if s.strip()]
    return set(items)


@tool
def resume_job_matcher(candidate_skills: str, job_required_skills: str) -> str:
    """Compare a candidate's skills against a job's required skills (comma-separated).
    Returns match percentage, matched skills, and missing skill gaps for career planning."""
    try:
        cand = _normalize_skills(candidate_skills)
        req = _normalize_skills(job_required_skills)

        if not req:
            return "ERROR: Please provide at least one required job skill."
        if not cand:
            return "ERROR: Please provide at least one candidate skill."

        matched = sorted(cand & req)
        missing = sorted(req - cand)
        match_pct = round((len(matched) / len(req)) * 100, 1)

        return (
            f"Skill Match Score: {match_pct}% ({len(matched)}/{len(req)} required skills)\n"
            f"Matched Skills: {', '.join(matched) if matched else 'None'}\n"
            f"Missing Skills (Gaps to Learn): {', '.join(missing) if missing else 'None — strong match!'}"
        )
    except Exception as exc:
        return f"ERROR: Failed to match skills: {exc}"


# Tools requiring human approval before execution
SENSITIVE_TOOLS = {"save_note", "delete_note"}

ALL_TOOLS = [
    tavily_tool,
    wikipedia_tool,
    calculator,
    get_datetime,
    save_note,
    list_notes,
    search_notes,
    delete_note,
    resume_job_matcher,
]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}

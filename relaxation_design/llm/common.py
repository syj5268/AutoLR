from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DEFAULT_MAX_PROMPT_CHARS = 350_000


def load_graph(instance: dict[str, Any]) -> dict[str, Any]:
    graph_path = Path(instance["structure_detection_dir"]) / "graphs.json"
    with graph_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def builder_source_path(repo_root: str | Path, paper_id: str) -> Path:
    import sys
    root = str(Path(repo_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from benchmarks.registry import get
    return get(str(paper_id), root=repo_root).model_path


_INDEX_TOKEN = re.compile(r"^[A-Za-z]*\(?\d+[.,)\]]*$")


def family_of(name: str) -> str:
    tokens = name.split("_")
    end = len(tokens)
    while end > 1 and _INDEX_TOKEN.match(tokens[end - 1]):
        end -= 1
    return "_".join(tokens[:end])


def constraint_families(
    graph: dict[str, Any], max_families: int
) -> tuple[list[dict[str, Any]], dict[str, list[str]], dict[str, str], bool]:
    names = graph.get("con_names") or []

    family_indices: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        family_indices.setdefault(family_of(name), []).append(i)
    ordered = sorted(family_indices.items())

    truncated = len(family_indices) > max_families
    rows: list[dict[str, Any]] = []
    members: dict[str, list[str]] = {}
    aliases: dict[str, str] = {}
    for position, (fam, idxs) in enumerate(ordered[:max_families], start=1):
        alias = f"family_{position:04d}"
        aliases[alias] = fam
        members[alias] = [names[i] for i in idxs]
        rows.append({"family": alias, "count": len(idxs)})
    return rows, members, aliases, truncated


_LEAK_PATTERN = re.compile(
    r"relax\s*target"
    r"|lr\s*target"
    r"|relaxe[sd]?\s+(?:the\s+)?constraint"
    r"|lagrangian\s+relax"
    r"|relax\s*하여|relax\s*하고|완화\s*하여|완화\s*하고|를\s*완화",
    re.IGNORECASE,
)

_TAG_BRACKETED = re.compile(r"\[[^\[\]\n]*(?:relax\s+target|lr\s+target)[^\[\]\n]*\]", re.IGNORECASE)
_TAG_COMMENT_TAIL = re.compile(r"(\[[^\[\]\n]*\]\s*)?(?:LR\s+)?relax\s+target[^\n#]*", re.IGNORECASE)


def _blank_leak_prose_lines(text: str) -> str:
    lines = text.split("\n")
    doomed = {i for i, line in enumerate(lines) if _LEAK_PATTERN.search(line)}
    for index in sorted(doomed):
        back = index - 1
        while back >= 0 and lines[back].strip() and not lines[back].rstrip().endswith((".", "。", ":", "：")):
            doomed.add(back)
            back -= 1
        forward = index
        while (
            forward < len(lines)
            and lines[forward].strip()
            and not lines[forward].rstrip().endswith((".", "。"))
        ):
            doomed.add(forward)
            forward += 1
        if forward < len(lines) and lines[forward].strip():
            doomed.add(forward)
    return "\n".join("" if i in doomed else line for i, line in enumerate(lines))


def sanitize_relax_target_tags(text: str) -> str:
    cleaned = _TAG_BRACKETED.sub("", text)
    cleaned = _TAG_COMMENT_TAIL.sub("", cleaned)
    cleaned = _blank_leak_prose_lines(cleaned)
    leaks = _LEAK_PATTERN.findall(cleaned)
    if leaks:
        raise RuntimeError(
            f"text still contains {sorted(set(leaks))!r} after tag removal -- "
            "refusing to pass a possibly-leaked expert answer to an LLM. "
            "A new annotation shape was probably introduced; extend "
            "sanitize_relax_target_tags to cover it."
        )
    return cleaned


def find_leak_phrases(text: str) -> list[tuple[int, str]]:
    return [(text.count("\n", 0, m.start()) + 1, m.group(0)) for m in _LEAK_PATTERN.finditer(text)]


_FAMILY_LABEL_LINE = re.compile(
    r"""^\s*
    (?: :[A-Za-z]\w*                        # :c3
      | Symbol\(\s*["'][^"']+["']\s*\)      # Symbol("c9.1")
      | \(\d+[a-z]?\)                       # (2)  (1b)
    )
    [^\n]*?(?:\u2014|\u2013|--)\s""",
    re.VERBOSE,
)
_FAMILY_COMMENT_LINE = re.compile(
    r"^\s*#+\s*constraints?\s*\(?[0-9]+[a-z]?\)?\s*[):\u2014\u2013-]",
    re.IGNORECASE,
)


def blank_family_labels(text: str) -> str:
    return "\n".join(
        ""
        if _FAMILY_LABEL_LINE.match(line) or _FAMILY_COMMENT_LINE.match(line)
        else line
        for line in text.split("\n")
    )


_CNAME_ANY = re.compile(r'"([A-Za-z][A-Za-z0-9_]*(?:\$\([^()]*\)[A-Za-z0-9_]*)*)"')
_CNAME_BOUND = re.compile(r'(?:base_name|cname)\s*=\s*[^"\n]*?"([^"\n]+)"')
_DUMMY_INDEX = re.compile(r"\$\((?:[^()]|\([^()]*\))*\)")
_FOR_HEADER = re.compile(r"^\s*for\s+(.+)$")
_BLOCK_OPEN = re.compile(
    r"^\s*(?:for|while|if|let|begin|try|function|macro|quote|struct|mutable\s+struct|module)\b"
    r"|\)\s*do\b[^()]*$"
)
_BLOCK_END = re.compile(r"^\s*end\b")
_ONE_LINE_END = re.compile(r"\bend\s*(?:#.*)?$")
_BLOCK_SCOPE = re.compile(r"^\s*(?:function|macro|module)\b")


def _enclosing_for_header(lines: list[str], line_no: int, window: int = 12) -> str | None:
    depth = 0
    for back in range(line_no, max(0, line_no - window), -1):
        line = lines[back]
        for_match = _FOR_HEADER.match(line)
        if back == line_no:
            if for_match:
                return _condense(for_match.group(1))
            continue
        if _BLOCK_END.match(line):
            depth += 1
            continue
        if not _BLOCK_OPEN.search(line) or _ONE_LINE_END.search(line):
            continue
        if depth > 0:
            depth -= 1
        elif for_match:
            return _condense(for_match.group(1))
        elif _BLOCK_SCOPE.match(line):
            return None
    return None


def _family_from_name_source(fragment: str) -> str | None:
    best: str | None = None
    for match in _CNAME_BOUND.finditer(fragment):
        best = match.group(1)
    if best is None:
        for match in _CNAME_ANY.finditer(fragment):
            raw = match.group(1)
            if "$(" not in raw and "_" not in raw and raw.islower() and len(raw) < 3:
                continue
            best = raw
    if best is None:
        return None
    return family_of(_DUMMY_INDEX.sub("1", best).rstrip("_"))


def _balanced_call(text: str, start: int) -> str | None:
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i]
    return None


def _split_top_level(args: str) -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in args:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts]


def _condense(expression: str) -> str:
    return re.sub(r"\s+", " ", expression).strip()


def extract_objective(text: str) -> dict[str, str] | None:
    match = re.search(r"@objective\s*\(", text)
    if match is None:
        return None
    call = _balanced_call(text, match.end() - 1)
    if call is None:
        return None
    parts = _split_top_level(call)
    if len(parts) < 3:
        return None
    return {"sense": parts[1], "expression": _condense(",".join(parts[2:]))}


def extract_constraint_algebra(
    paper_id: str, instance: dict[str, Any], cfg: dict[str, Any]
) -> dict[str, Any] | None:
    domain = instance.get("domain")
    repo_root = cfg.get("repo_root")
    if not domain or not repo_root:
        return None
    try:
        path = builder_source_path(repo_root, paper_id)
    except KeyError:
        return None
    if not path.is_file():
        return None
    text = sanitize_relax_target_tags(path.read_text(encoding="utf-8"))
    lines = text.split("\n")
    line_start_offsets: list[int] = []
    offset = 0
    for line in lines:
        line_start_offsets.append(offset)
        offset += len(line) + 1

    def _line_of(char_index: int) -> int:
        lo, hi = 0, len(line_start_offsets) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if line_start_offsets[mid] <= char_index:
                lo = mid
            else:
                hi = mid - 1
        return lo

    objective = extract_objective(text)

    families: list[dict[str, Any]] = []
    for macro in re.finditer(r"@constraint\s*\(", text):
        call = _balanced_call(text, macro.end() - 1)
        if call is None:
            continue
        parts = _split_top_level(call)
        expression = next(
            (p for p in parts[1:] if "=" not in p.split("==")[0].split("<=")[0].split(">=")[0] or any(op in p for op in ("==", "<=", ">=", "≤", "≥", " in "))),
            parts[1] if len(parts) > 1 else "",
        )
        line_no = _line_of(macro.start())
        family = _family_from_name_source(call)
        if family is None:
            for back in range(line_no - 1, max(-1, line_no - 8), -1):
                if "@constraint" in lines[back]:
                    break
                family = _family_from_name_source(lines[back])
                if family is not None:
                    break
        if family is None:
            continue
        index_header = _enclosing_for_header(lines, line_no)
        families.append(
            {
                "family": family,
                "expression": _condense(expression),
                "index_sets": index_header,
            }
        )
    if not families and objective is None:
        return None
    return {"objective": objective, "families": families}


def canonical_family_relations(
    algebra: dict[str, Any] | None,
) -> list[dict[str, str | None]]:
    grouped: dict[str, list[tuple[str, str | None]]] = {}
    for row in (algebra or {}).get("families") or []:
        if not isinstance(row, dict):
            continue
        family = row.get("family")
        expression = row.get("expression")
        if not isinstance(family, str) or not family.strip():
            continue
        if not isinstance(expression, str) or not expression.strip():
            continue
        raw_index_sets = row.get("index_sets")
        index_sets = (
            raw_index_sets.strip()
            if isinstance(raw_index_sets, str) and raw_index_sets.strip()
            else None
        )
        grouped.setdefault(family, []).append((expression.strip(), index_sets))

    relations: list[dict[str, str | None]] = []
    for family, cases in grouped.items():
        if len(cases) == 1:
            expression, index_sets = cases[0]
        else:
            expression = "all cases: " + "; ".join(
                f"[{index_sets or 'scalar'}] {case_expression}"
                for case_expression, index_sets in cases
            )
            index_sets = None
        relations.append(
            {
                "family": family,
                "expression": expression,
                "index_sets": index_sets,
            }
        )
    return relations


def extract_json(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"LLM response did not contain a JSON object: {text[:200]!r}")
    return json.loads(match.group(0))


def parse_candidates(
    payload: dict[str, Any],
    family_members: dict[str, list[str]],
    name_to_index: dict[str, int],
) -> list[dict[str, Any]]:
    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list):
        return []
    out: list[dict[str, Any]] = []
    for i, raw in enumerate(raw_candidates, start=1):
        if not isinstance(raw, dict):
            continue
        families = raw.get("families")
        if not isinstance(families, list):
            continue
        names: list[str] = []
        unknown_families = []
        for fam in families:
            member_names = family_members.get(fam)
            if member_names is None:
                unknown_families.append(fam)
            else:
                names.extend(member_names)
        indices = sorted({name_to_index[n] for n in names if n in name_to_index})
        if not indices:
            continue
        out.append(
            {
                "id": str(raw.get("id") or f"llm_{i:03d}"),
                "indices": indices,
                "goodness_score": None,
                "reasoning": raw.get("reasoning"),
                "families": [f for f in families if f in family_members],
                "unknown_families": unknown_families or None,
            }
        )
    return out

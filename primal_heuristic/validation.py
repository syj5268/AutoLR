from __future__ import annotations

import re
from dataclasses import dataclass

REQUIRED_FUNCTION_NAME = "generated_primal_recovery"
IMPROVEMENT_FUNCTION_NAME = "generated_primal_improvement"

FORBIDDEN_PATTERNS: list[tuple[str, str]] = [
    (r"```", "markdown_fence"),
    (r"\brun\s*\(", "process_execution(run)"),
    (r"`[^`\n]*`", "backtick_command"),
    (r"@ccall\b|\bccall\s*\(", "ccall"),
    (r"\bPkg\b", "Pkg"),
    (r"\binclude\s*\(|\binclude_string\s*\(|Base\.include\b", "include"),
    (r"@eval\b|\beval\s*\(|Core\.eval\b|Base\.eval\b|\bgetglobal\s*\(|\bsetglobal!\s*\(",
     "eval/global_binding_access"),
    (r"\bgetfield\s*\(|\bgetproperty\s*\(|\bsetfield!\s*\(|\bsetproperty!\s*\(|"
     r"\binvokelatest\b|@__FILE__|@__DIR__|@__MODULE__|@generated\b",
     "reflection_primitive"),
    (r"\bMeta\.parse", "meta_parse"),
    (r"\bopen\s*\(|\bwrite\s*\(|\bread\s*\(|\breadline|\breaddir|\brm\s*\(|\bmkpath\s*\(|"
     r"\bmkdir\s*\(|\bcp\s*\(|\bmv\s*\(|\btouch\s*\(|\btempname\b|\bmktemp",
     "filesystem_access"),
    (r"\bDownloads\b|\bdownload\s*\(|\bHTTP\b|\bSockets\b|\bconnect\s*\(",
     "network_access"),
    (r"\bENV\b", "environment_access"),
    (r"\bcd\s*\(", "chdir"),
    (r"\bexit\s*\(|\batexit\b", "process_control"),
    (r"\bLibdl\b|\bdlopen\b", "dynamic_library"),
    (r"\bunsafe_\w+", "unsafe_operation"),
    (r"@async\b|@spawn\b|\bThreads\b", "concurrency"),
    (r"\boptimize!\s*\(|\bset_optimizer\b|\bGurobi\b|\bHiGHS\b|\bGLPK\b|\bCPLEX\b|"
     r"\bXpress\b|\bSCIP\b|\bCbc\b", "external_mip_solver"),
    (r"\b_check_original_feasibility\b", "validator_access(_check_original_feasibility)"),
    (r"\bvalidate_primal_candidate\b", "validator_access(validate_primal_candidate)"),
    (r"\brun_generated_candidate\b|\brun_generated_improvement\b|"
     r"\b_run_generated_improvement\b|\b_improvement_time_limit\b|"
     r"\b_improvement_skipped\b|\bregister_generated_recovery!|"
     r"\bregister_generated_improvement!|\bclear_generated_improvement!|"
     r"\bGENERATED_RECOVERY_FUNCTION\b|\bGENERATED_IMPROVEMENT_FUNCTION\b|"
     r"\b_recover_primal_agent_generated\b|\b_improve_primal_agent_generated\b",
     "adapter_access"),
    (r"\brecover_primal\s*\(", "recover_primal_call"),
    (r"\bFeasibilityJump\b|\bfeasibility_jump\s*\(", "feasibility_jump_call"),
    (r"@constraint\b|@objective\b|@variable\b|\bset_objective\b|\bset_normalized_\w+\b|"
     r"\bset_lower_bound\b|\bset_upper_bound\b|\bset_integer\b|\bset_binary\b|"
     r"\bdelete\s*\(|\bfix\s*\(|\bunfix\s*\(|\bunset_\w+\b|\bset_start_value\b",
     "model_mutation"),
    (r"\bMOI\.(set|add_constraint|add_constrained_variable|delete|modify|"
     r"add_variable)\b|\bbackend\s*\(|"
     r"\bunsafe_store!\b", "model_backend_mutation"),
    (r"\blr\.\w+\s*=(?!=)", "lr_field_assignment"),
    (r"^\s*global\s+\w", "global_state"),
]

_FORBIDDEN_TOPLEVEL_RE = re.compile(
    r"^(using\s|import\s|const\s|global\s|struct\s|mutable\s+struct\s|module\s|"
    r"macro\s|abstract\s+type|primitive\s+type|include\b|let\b|begin\b|for\s|while\s|if\s)",
    re.MULTILINE,
)

_TOPLEVEL_FUNCTION_RE = re.compile(r"^function\s+([A-Za-z_][\w!]*)", re.MULTILINE)
_TOPLEVEL_SHORTFORM_RE = re.compile(r"^([A-Za-z_][\w!]*)\s*\([^\n]*\)\s*=(?!=)", re.MULTILINE)


@dataclass
class StaticIssue:
    kind: str
    label: str
    message: str


def _strip_strings_and_comments(code: str) -> str:
    code = re.sub(r'"""(?:[^"\\]|\\.|"(?!""))*"""', '""', code, flags=re.DOTALL)
    code = re.sub(r'"(?:[^"\\\n]|\\.)*"', '""', code)
    code = re.sub(r"#[^\n]*", "", code)
    return code


def check_generated_code(code: str) -> list[StaticIssue]:
    issues: list[StaticIssue] = []

    if not code or not code.strip():
        issues.append(StaticIssue("json_contract", "empty_code",
                                  "generated code is empty"))
        return issues

    if "```" in code:
        issues.append(StaticIssue("json_contract", "markdown_fence",
                                  "markdown code fence found in code payload"))

    stripped = _strip_strings_and_comments(code)

    fn_names = _TOPLEVEL_FUNCTION_RE.findall(stripped)
    fn_names += _TOPLEVEL_SHORTFORM_RE.findall(stripped)
    required_names = (REQUIRED_FUNCTION_NAME, IMPROVEMENT_FUNCTION_NAME)
    for name in required_names:
        if name not in fn_names:
            issues.append(StaticIssue(
                "json_contract", "missing_function",
                f"top-level function '{name}' not found "
                f"(found: {fn_names or 'none'})"))
    expected_count = len(required_names)
    if len(fn_names) != expected_count:
        issues.append(StaticIssue(
            "json_contract", "toplevel_function_count",
            f"expected exactly {expected_count} top-level function(s), "
            f"found {len(fn_names)}: {fn_names}"))

    m = _FORBIDDEN_TOPLEVEL_RE.search(stripped)
    if m:
        issues.append(StaticIssue(
            "json_contract", "forbidden_toplevel_statement",
            f"top-level statement not allowed in candidate file: '{m.group(0).strip()}'"))

    for pattern, label in FORBIDDEN_PATTERNS:
        if label == "markdown_fence":
            target = code
        elif label == "backtick_command":
            target = code.replace("```", "")
        else:
            target = stripped
        found = re.search(pattern, target, re.MULTILINE)
        if found:
            kind = ("json_contract" if label == "markdown_fence"
                    else "forbidden_operation")
            issues.append(StaticIssue(
                kind, label,
                f"forbidden pattern '{label}' matched: "
                f"{found.group(0)[:80]!r}"))

    return issues


def first_failure_kind(issues: list[StaticIssue]) -> str:
    for issue in issues:
        if issue.kind == "forbidden_operation":
            return "forbidden_operation"
    return "json_contract"

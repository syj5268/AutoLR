from __future__ import annotations

import hashlib
import json
import os
import tempfile
from typing import Any, Iterable, Optional

from .llm_client import MASKED_KEY


_BASELINE_TEMPLATE = '''function generated_primal_recovery(
    lr::LagrangianModel,
    raw_data::Dict;
    optimizer=nothing,
    primal_cfg=Dict{String,Any}(),
)::Dict{String,Any}
    cfg = Dict{String,Any}(string(k) => v for (k, v) in primal_cfg)
    limit = Float64(get(cfg, "max_runtime_sec", 5.0))
__CONFIG__
    rd = Dict{String,Any}(string(k) => v for (k, v) in raw_data)
    rd["time_budget_sec"] = limit
    result = recover_primal(lr, rd; optimizer=optimizer, primal_cfg=cfg)

    vars = get(result, "variables", nothing)
    feasible = get(result, "is_feasible", false) === true && vars isa AbstractDict
    returned = "recovery"
    if !feasible
        inc = get(raw_data, "incumbent", nothing)
        inc_vars = inc isa AbstractDict ? get(inc, "variables", nothing) : nothing
        if inc_vars isa AbstractDict && !isempty(inc_vars)
            vars = inc_vars
            returned = "incumbent"
        end
    end
    vars isa AbstractDict || (vars = get(raw_data, "variables", Dict{String,Float64}()))
    return Dict{String,Any}(
        "method" => "__LABEL__",
        "variables" => Dict{String,Float64}(
            string(k) => Float64(v) for (k, v) in vars),
        "diagnostics" => Dict{String,Any}(
            "returned" => returned,
            "time_limit_sec" => limit,
            "inner_method" => get(result, "inner_method", get(result, "method", nothing)),
            "stage" => get(result, "fj_xbar_stage", nothing),
            "skipped" => get(result, "skipped", nothing),
            "reported_feasible" => get(result, "is_feasible", false),
            "recovery_wall_sec" => get(result, "recovery_wall_sec", nothing),
        ),
    )
end

# Improvement: strict x̄-RINS from the recovery's solution (never the plain
# original MIP), under what recovery left of the call.  Returns
# feasible_solution when it finds nothing better.
function generated_primal_improvement(
    lr::LagrangianModel,
    raw_data::Dict,
    feasible_solution::Dict;
    optimizer=nothing,
    primal_cfg=Dict{String,Any}(),
)::Dict{String,Any}
    cfg = Dict{String,Any}(string(k) => v for (k, v) in primal_cfg)
    limit = Float64(get(cfg, "max_runtime_sec", 5.0))
    cfg["method"] = "xbar_rins_rens"
    cfg["xbar_time_limit"] = limit
    cfg["xbar_allow_release_all"] = false
    start = Dict{String,Float64}(string(k) => Float64(v) for (k, v) in feasible_solution)
    f = objective_function(lr.original.model)
    start_obj = Float64(JuMP.constant(f)) +
        sum((Float64(c) * get(start, name(v), 0.0) for (v, c) in f.terms); init=0.0)
    rd = Dict{String,Any}(string(k) => v for (k, v) in raw_data)
    rd["incumbent"] = Dict{String,Any}("variables" => start, "objective_value" => start_obj)
    rd["time_budget_sec"] = limit
    result = limit > 0 ? recover_primal(lr, rd; optimizer=optimizer, primal_cfg=cfg) :
             Dict{String,Any}("is_feasible" => false, "skipped" => "no_time_budget")
    vars = get(result, "variables", nothing)
    obj = get(result, "objective_value", nothing)
    better = get(result, "is_feasible", false) === true && vars isa AbstractDict &&
             obj isa Real && (lr.original.objective_sense == :Min ? obj < start_obj : obj > start_obj)
    return Dict{String,Any}(
        "method" => "__LABEL___xbar_rins",
        "variables" => better ? Dict{String,Float64}(string(k) => Float64(v) for (k, v) in vars) :
                                start,
        "diagnostics" => Dict{String,Any}(
            "returned" => better ? "xbar_rins" : "start",
            "time_limit_sec" => limit,
            "start_objective" => start_obj,
            "skipped" => get(result, "skipped", nothing),
            "recovery_wall_sec" => get(result, "recovery_wall_sec", nothing),
        ),
    )
end
'''

_BASELINE_CONFIG = {
    "fj_xbar": '''    cfg["method"] = "fj_xbar"
    cfg["xbar_time_limit"] = limit
    cfg["fj_timeout"] = limit
    cfg["fj_seed"] = 0
    cfg["fj_decay"] = 1.0
    # FJ supplies the first incumbent; the improvement's x̄-RINS gets the rest.
    cfg["fj_stop_after_first"] = true''',
    "xbar_strict": '''    cfg["method"] = "xbar_rins_rens"
    cfg["xbar_time_limit"] = limit
    cfg["xbar_allow_release_all"] = false''',
}

BASELINE_CANDIDATES = tuple(_BASELINE_CONFIG)


def render_baseline_candidate(method: str) -> str:
    if method not in _BASELINE_CONFIG:
        raise ValueError(f"unknown replay baseline {method!r}; "
                         f"expected one of {', '.join(BASELINE_CANDIDATES)}")
    return (_BASELINE_TEMPLATE.replace("__CONFIG__", _BASELINE_CONFIG[method])
            .replace("__LABEL__", f"baseline_{method}"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scrub_obj(obj: Any, secrets: Iterable[str]) -> Any:
    secrets = [s for s in secrets if s]
    if not secrets:
        return obj

    def _scrub(x: Any) -> Any:
        if isinstance(x, str):
            for s in secrets:
                x = x.replace(s, MASKED_KEY)
            return x
        if isinstance(x, dict):
            return {_scrub(k): _scrub(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_scrub(v) for v in x]
        return x

    return _scrub(obj)


class WorkDir:
    def __init__(self, path: Optional[str] = None, *,
                 secrets: Iterable[str] = ()) -> None:
        if path:
            os.makedirs(path, exist_ok=True)
            self.path = os.path.abspath(path)
        else:
            self.path = tempfile.mkdtemp(prefix="pr_agent_")
        self._secrets = [s for s in secrets if s]

    def file(self, name: str) -> str:
        return os.path.join(self.path, name)

    def save_json(self, name: str, obj: Any) -> str:
        target = self.file(name)
        safe = scrub_obj(obj, self._secrets)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(safe, f, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, target)
        return target

    def save_text(self, name: str, text: str) -> str:
        target = self.file(name)
        safe = text
        for s in self._secrets:
            safe = safe.replace(s, MASKED_KEY)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(safe)
        os.replace(tmp, target)
        return target


def atomic_publish(text: str, output_path: str) -> str:
    output_path = os.path.abspath(output_path)
    out_dir = os.path.dirname(output_path)
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".pr_agent_publish_",
                               suffix=".jl.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, output_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return output_path

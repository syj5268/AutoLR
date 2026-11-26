import csv
import itertools
import json
import math
import random
from collections import defaultdict
import os
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB

DEFAULT_DATA_DIR = Path(os.environ.get("MIPLIB_NL_DIR", Path(__file__).resolve().parents[4] / "MIPLIB-NL")) / "dataset" / "bab1"
REFERENCE_SOLUTION = Path(__file__).resolve().parent / "bab1_reference_solution.json"

SENSE_CODE = {"<=": 0, ">=": 1, "=": 2}


def _rows(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_instance(data_dir=DEFAULT_DATA_DIR, seed=0, n_components=None, cost_shift=0.0):
    data_dir = Path(data_dir)
    inst = json.loads((data_dir / "instance.json").read_text(encoding="utf-8"))
    c = data_dir / "data"

    dec = _rows(c / "decisions.csv")
    idx = {r["decision_id"]: i for i, r in enumerate(dec)}
    cost = [float(r["cost"]) + cost_shift for r in dec]

    def grouped(group_file, group_col, member_file, member_value):
        groups = [r[group_col] for r in _rows(c / group_file)]
        members = defaultdict(list)
        for r in _rows(c / member_file):
            members[r[group_col]].append(member_value(r))
        unknown = set(members) - set(groups)
        if unknown:
            raise ValueError(f"{member_file}: members of unknown groups {sorted(unknown)[:5]}")
        return [members[g] for g in groups]

    def balance_member(r):
        if r["side"] not in ("pos", "neg"):
            raise ValueError(f"unknown balance side {r['side']!r}")
        return idx[r["decision_id"]], 1 if r["side"] == "pos" else -1

    link_pairs = [(idx[r["a_decision_id"]], idx[r["b_decision_id"]]) for r in _rows(c / "link_pairs.csv")]
    balance = grouped("balance_groups.csv", "balance_group_id", "balance_members.csv", balance_member)
    conflict = grouped("conflict_groups.csv", "conflict_group_id", "conflict_members.csv", lambda r: idx[r["decision_id"]])
    coverage = grouped("coverage_groups.csv", "coverage_group_id", "coverage_members.csv", lambda r: idx[r["decision_id"]])
    coverage_min = [float(r["min_selected"]) for r in _rows(c / "coverage_groups.csv")]
    caps = grouped("cardinality_caps.csv", "cap_group_id", "cardinality_cap_members.csv", lambda r: idx[r["decision_id"]])
    cap_max = [float(r["max_selected"]) for r in _rows(c / "cardinality_caps.csv")]
    mix = grouped("mix_targets.csv", "mix_dimension_id", "mix_flags.csv", lambda r: (idx[r["decision_id"]], int(r["flag"])))
    mix_share = [float(r["max_share"]) for r in _rows(c / "mix_targets.csv")]
    generic = grouped("generic_linear_constraints.csv", "constraint_id", "generic_linear_terms.csv",
                      lambda r: (idx[r["decision_id"]], float(r["coef"])))
    gen = _rows(c / "generic_linear_constraints.csv")

    optimal = inst.get("optimal_value")
    data = {
        "D": len(dec), "cost": cost, "decision_ids": [r["decision_id"] for r in dec],
        "link_pairs": link_pairs,
        "balance": balance,
        "conflict": conflict,
        "coverage": coverage, "coverage_min": coverage_min,
        "caps": caps, "cap_max": cap_max,
        "mix": mix, "mix_share": mix_share,
        "generic": generic,
        "gen_sense": [SENSE_CODE[r["sense"]] for r in gen], "gen_rhs": [float(r["rhs"]) for r in gen],
        "optimal_value": float(optimal) if optimal not in (None, "") else math.nan,
        "data_dir": str(data_dir),
    }
    if n_components is not None:
        return _sub_components(data, int(n_components), seed, data["decision_ids"])
    return data


def _forced_zero(data):
    zero = set()
    for ds, mx in zip(data["caps"], data["cap_max"]):
        if mx == 0:
            zero.update(ds)
    changed = True
    while changed:
        changed = False
        for a, b in data["link_pairs"]:
            if (a in zero) != (b in zero):
                zero.update((a, b))
                changed = True
    return zero


def _components(data, decisions):
    parent = {d: d for d in decisions}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in data["link_pairs"]:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    for terms in data["balance"]:
        ds = [d for d, _ in terms if d in parent]
        for d in ds[1:]:
            parent[find(d)] = find(ds[0])
    comps = {}
    for d in sorted(parent):
        comps.setdefault(find(d), []).append(d)
    return sorted(comps.values())


def _sub_components(data, n, seed, decision_ids):
    zero = _forced_zero(data)
    comps = _components(data, [d for d in range(data["D"]) if d not in zero])
    comp_of = {d: k for k, ds in enumerate(comps) for d in ds}
    ref = json.loads(REFERENCE_SOLUTION.read_text(encoding="utf-8"))["selected"]
    idx = {name: d for d, name in enumerate(decision_ids)}
    active = sorted({comp_of[idx[name]] for name in ref})
    if not len(active) <= n <= len(comps):
        raise ValueError(f"n_components must be in {len(active)}..{len(comps)}")
    rest = [k for k in range(len(comps)) if k not in set(active)]
    keep = set(active) | set(random.Random(seed).sample(rest, n - len(active)))
    sub = _restrict(data, sorted(d for k in keep for d in comps[k]))
    return {**sub, "conflict": _clique_cover(sub["conflict"])}


def _clique_cover(rows):
    adj = defaultdict(set)
    for ds in rows:
        for a, b in itertools.combinations(sorted(set(ds)), 2):
            adj[a].add(b)
            adj[b].add(a)
    uncovered = sorted((a, b) for a in adj for b in adj[a] if a < b)
    covered, cliques = set(), []
    for a, b in uncovered:
        if (a, b) in covered:
            continue
        clique = [a, b]
        for v in sorted(adj[a] & adj[b], key=lambda v: (-len(adj[v]), v)):
            if all(v in adj[u] for u in clique):
                clique.append(v)
        clique.sort()
        covered.update(itertools.combinations(clique, 2))
        cliques.append(clique)
    return cliques


def _restrict(data, kept):
    new = {d: k for k, d in enumerate(kept)}

    def restrict(groups, *values):
        out, vals = [], [[] for _ in values]
        for g, ms in enumerate(groups):
            ms = [((new[m[0]], *m[1:]) if isinstance(m, tuple) else new[m]) for m in ms
                  if (m[0] if isinstance(m, tuple) else m) in new]
            if ms:
                out.append(ms)
                for v, src in zip(vals, values):
                    v.append(src[g])
        return (out, *vals)

    generic, gen_sense, gen_rhs = [], [], []
    for terms, sense, rhs in zip(data["generic"], data["gen_sense"], data["gen_rhs"]):
        kept_terms = [(new[d], cf) for d, cf in terms if d in new]
        if kept_terms:
            share = sum(abs(cf) for _, cf in kept_terms) / sum(abs(cf) for _, cf in terms)
            generic.append(kept_terms)
            gen_sense.append(sense)
            gen_rhs.append(rhs if sense == 0 else round(rhs * share, 6))

    balance, = restrict(data["balance"])
    conflict, = restrict(data["conflict"])
    coverage, coverage_min = restrict(data["coverage"], data["coverage_min"])
    caps, cap_max = restrict(data["caps"], data["cap_max"])
    conflict = [ds for ds in conflict if len(ds) > 1]
    caps, cap_max = map(list, zip(*[(ds, mx) for ds, mx in zip(caps, cap_max) if len(ds) > mx])) if caps else ([], [])
    mix, mix_share = restrict(data["mix"], data["mix_share"])
    return {
        **data,
        "decision_ids": [data["decision_ids"][d] for d in kept],
        "D": len(kept), "cost": [data["cost"][d] for d in kept],
        "link_pairs": [(new[a], new[b]) for a, b in data["link_pairs"] if a in new],
        "balance": balance, "conflict": conflict,
        "coverage": coverage, "coverage_min": coverage_min,
        "caps": caps, "cap_max": cap_max,
        "mix": mix, "mix_share": mix_share,
        "generic": generic, "gen_sense": gen_sense, "gen_rhs": gen_rhs,
        "optimal_value": math.nan,
    }


def to_arrays(data: dict) -> dict:
    import numpy as np

    def flat(groups):
        return [(g + 1, *(m if isinstance(m, tuple) else (m,))) for g, ms in enumerate(groups) for m in ms]

    def members(groups):
        return np.array([(g, d + 1) for g, d in flat(groups)], dtype=np.int32).reshape(-1, 2)

    bal = flat(data["balance"])
    mix = flat(data["mix"])
    gen = flat(data["generic"])
    return {
        "n_decisions": np.int32(data["D"]),
        "cost": np.array(data["cost"], dtype=np.float64),
        "link_pairs": np.array(data["link_pairs"], dtype=np.int32).reshape(-1, 2) + 1,
        "n_balance_groups": np.int32(len(data["balance"])),
        "balance_members": np.array([(g, d + 1, s) for g, d, s in bal], dtype=np.int32).reshape(-1, 3),
        "n_conflict_groups": np.int32(len(data["conflict"])),
        "conflict_members": members(data["conflict"]),
        "coverage_min": np.array(data["coverage_min"], dtype=np.float64),
        "coverage_members": members(data["coverage"]),
        "cap_max": np.array(data["cap_max"], dtype=np.float64),
        "cap_members": members(data["caps"]),
        "mix_share": np.array(data["mix_share"], dtype=np.float64),
        "mix_terms": np.array([(k, d + 1, f) for k, d, f in mix], dtype=np.int32).reshape(-1, 3),
        "gen_sense": np.array(data["gen_sense"], dtype=np.int32),
        "gen_rhs": np.array(data["gen_rhs"], dtype=np.float64),
        "gen_terms": np.array([(q, d + 1) for q, d, _ in gen], dtype=np.int32).reshape(-1, 2),
        "gen_coef": np.array([c for _, _, c in gen], dtype=np.float64),
    }


def build_and_solve(data, time_limit=180):
    D = data["D"]
    model = gp.Model("T01")
    model.setParam("OutputFlag", 0)
    model.setParam("TimeLimit", time_limit)

    x = model.addVars(D, vtype=GRB.BINARY, name="x")
    model.setObjective(gp.quicksum(data["cost"][d] * x[d] for d in range(D)), GRB.MINIMIZE)

    for k, (a, b) in enumerate(data["link_pairs"], start=1):
        model.addConstr(x[a] - x[b] == 0, name=f"c1_{k}")
    for g, terms in enumerate(data["balance"], start=1):
        model.addConstr(gp.quicksum(s * x[d] for d, s in terms) == 0, name=f"c2_{g}")
    for g, ds in enumerate(data["conflict"], start=1):
        model.addConstr(gp.quicksum(x[d] for d in ds) <= 1, name=f"c3_{g}")
    for g, ds in enumerate(data["coverage"], start=1):
        model.addConstr(gp.quicksum(x[d] for d in ds) >= data["coverage_min"][g - 1], name=f"c4_{g}")
    for k, ds in enumerate(data["caps"], start=1):
        model.addConstr(gp.quicksum(x[d] for d in ds) <= data["cap_max"][k - 1], name=f"c5_{k}")
    for k, terms in enumerate(data["mix"], start=1):
        p = data["mix_share"][k - 1]
        model.addConstr(gp.quicksum((f - p) * x[d] for d, f in terms) <= 0.0, name=f"c6_{k}")
    for q, terms in enumerate(data["generic"], start=1):
        expr, rhs, sense = gp.quicksum(cf * x[d] for d, cf in terms), data["gen_rhs"][q - 1], data["gen_sense"][q - 1]
        if sense == 0:
            model.addConstr(expr <= rhs, name=f"c7_{q}")
        elif sense == 1:
            model.addConstr(expr >= rhs, name=f"c7_{q}")
        else:
            model.addConstr(expr == rhs, name=f"c7_{q}")

    model.optimize()
    return model, x

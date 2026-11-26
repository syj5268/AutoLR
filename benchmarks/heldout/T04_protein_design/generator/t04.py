import csv
import json
import math
import random
import os
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB

DEFAULT_DATA_DIR = Path(os.environ.get("MIPLIB_NL_DIR", Path(__file__).resolve().parents[4] / "MIPLIB-NL")) / "dataset" / "proteindesign122trx11p8"


PENALTY_LEVEL = 1000.0


def _rows(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_instance(data_dir=DEFAULT_DATA_DIR, seed=0, n_sites=None, n_states=None,
                      energy_noise=0, penalty=None, record_frac=1.0):
    data_dir = Path(data_dir)
    inst = json.loads((data_dir / "instance.json").read_text(encoding="utf-8"))
    csv_dir = data_dir / "data"

    term = {}
    for r in _rows(csv_dir / "energy_terms.csv"):
        if r["term_key"] in term:
            raise ValueError(f"duplicate term_key {r['term_key']}")
        term[r["term_key"]] = float(r["value"])

    sites = [r["unit_id"] for r in _rows(csv_dir / "sites.csv")]
    pairs = _rows(csv_dir / "pairs.csv")
    site_rows = _rows(csv_dir / "site_options.csv")
    sigs_of_site = {u: set() for u in sites}
    for r in site_rows:
        sigs_of_site[r["unit_id"]].add((r["tag_a"], r["tag_b"]))

    sub = n_sites is not None or n_states is not None
    if sub:
        rng = random.Random(seed)
        if n_sites is not None:
            keep = set(rng.sample(range(len(sites)), int(n_sites)))
            sites = [u for k, u in enumerate(sites) if k in keep]
        if n_states is not None:
            sigs_of_site = {u: set(rng.sample(sorted(sigs_of_site[u]), int(n_states))) for u in sites}
        else:
            sigs_of_site = {u: sigs_of_site[u] for u in sites}
        kept = set(sites)
        pairs = [r for r in pairs if r["left_unit"] in kept and r["right_unit"] in kept]
        site_rows = [r for r in site_rows if r["unit_id"] in kept and (r["tag_a"], r["tag_b"]) in sigs_of_site[r["unit_id"]]]

    knobs = sub or energy_noise or penalty is not None or record_frac < 1.0
    erng = random.Random(f"energy-{seed}")
    rrng = random.Random(f"records-{seed}")

    def energy(r):
        e = term[r["base_term"]] + term[r["adj_term"]]
        if not knobs:
            return e
        if e >= PENALTY_LEVEL:
            return float(penalty) if penalty is not None else e
        return e + (erng.randint(0, int(energy_noise)) if energy_noise else 0)

    sidx = {u: i for i, u in enumerate(sites)}
    pidx = {r["bundle_id"]: k for k, r in enumerate(pairs)}
    pair_left = [sidx[r["left_unit"]] for r in pairs]
    pair_right = [sidx[r["right_unit"]] for r in pairs]

    sig_rank = {u: {sg: k for k, sg in enumerate(sorted(sg_set))} for u, sg_set in sigs_of_site.items()}
    if len(site_rows) != sum(len(v) for v in sig_rank.values()):
        raise ValueError("duplicate (site, signature) local record")
    site_opts = [(sidx[r["unit_id"]], sig_rank[r["unit_id"]][(r["tag_a"], r["tag_b"])], energy(r))
                 for r in site_rows]

    pair_opts = []
    for r in _rows(csv_dir / "pair_options.csv"):
        if r["bundle_id"] not in pidx:
            continue
        p = pidx[r["bundle_id"]]
        lu, ru = sites[pair_left[p]], sites[pair_right[p]]
        if sub and ((r["left_tag_a"], r["left_tag_b"]) not in sig_rank[lu]
                    or (r["right_tag_a"], r["right_tag_b"]) not in sig_rank[ru]):
            continue
        if record_frac < 1.0 and rrng.random() >= record_frac:
            continue
        pair_opts.append((p, sig_rank[lu][(r["left_tag_a"], r["left_tag_b"])],
                          sig_rank[ru][(r["right_tag_a"], r["right_tag_b"])],
                          energy(r)))
    missing = set(range(len(pairs))) - {o[0] for o in pair_opts}
    if missing:
        raise ValueError(f"pairs without interaction records: {sorted(missing)}")

    optimal = None if knobs else inst.get("optimal_value")
    return {
        "S": len(sites), "P": len(pairs), "sites": sites,
        "pair_left": pair_left, "pair_right": pair_right,
        "n_sig": [len(sig_rank[u]) for u in sites],
        "site_opts": site_opts,
        "pair_opts": pair_opts,
        "optimal_value": float(optimal) if optimal not in (None, "") else math.nan,
        "data_dir": str(data_dir),
    }


def to_arrays(data: dict) -> dict:
    import numpy as np

    so, po = data["site_opts"], data["pair_opts"]
    return {
        "n_sites": np.int32(data["S"]),
        "n_pairs": np.int32(data["P"]),
        "pair_left":  np.array(data["pair_left"], dtype=np.int32) + 1,
        "pair_right": np.array(data["pair_right"], dtype=np.int32) + 1,
        "n_sig":      np.array(data["n_sig"], dtype=np.int32),
        "site_opt_site": np.array([o[0] for o in so], dtype=np.int32) + 1,
        "site_opt_sig":  np.array([o[1] for o in so], dtype=np.int32),
        "site_opt_cost": np.array([o[2] for o in so], dtype=np.float64),
        "pair_opt_pair": np.array([o[0] for o in po], dtype=np.int32) + 1,
        "pair_opt_lsig": np.array([o[1] for o in po], dtype=np.int32),
        "pair_opt_rsig": np.array([o[2] for o in po], dtype=np.int32),
        "pair_opt_cost": np.array([o[3] for o in po], dtype=np.float64),
    }


def build_and_solve(data, time_limit=180):
    S, P = data["S"], data["P"]
    so, po = data["site_opts"], data["pair_opts"]

    model = gp.Model("T04")
    model.setParam("OutputFlag", 0)
    model.setParam("TimeLimit", time_limit)

    y = model.addVars(len(so), vtype=GRB.BINARY, name="y")
    z = model.addVars(len(po), vtype=GRB.BINARY, name="z")
    s = model.addVars(S, vtype=GRB.INTEGER, lb=0, ub=[k - 1 for k in data["n_sig"]], name="s")

    model.setObjective(gp.quicksum(o[2] * y[k] for k, o in enumerate(so))
                       + gp.quicksum(o[3] * z[k] for k, o in enumerate(po)), GRB.MINIMIZE)

    by_site = [[] for _ in range(S)]
    by_pair = [[] for _ in range(P)]
    for k, o in enumerate(so):
        by_site[o[0]].append(k)
    for k, o in enumerate(po):
        by_pair[o[0]].append(k)

    for i in range(S):
        model.addConstr(gp.quicksum(y[k] for k in by_site[i]) == 1, name=f"c1_{i + 1}")
    for p in range(P):
        model.addConstr(gp.quicksum(z[k] for k in by_pair[p]) == 1, name=f"c2_{p + 1}")
    for i in range(S):
        model.addConstr(gp.quicksum(so[k][1] * y[k] for k in by_site[i]) == s[i], name=f"c3_{i + 1}")
    for p in range(P):
        model.addConstr(gp.quicksum(po[k][1] * z[k] for k in by_pair[p]) == s[data["pair_left"][p]], name=f"c4_{p + 1}")
        model.addConstr(gp.quicksum(po[k][2] * z[k] for k in by_pair[p]) == s[data["pair_right"][p]], name=f"c5_{p + 1}")

    model.optimize()
    return model, {"y": y, "z": z, "s": s}

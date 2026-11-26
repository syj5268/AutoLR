import csv
import json
import math
import random
import os
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB

DEFAULT_DATA_DIR = Path(os.environ.get("MIPLIB_NL_DIR", Path(__file__).resolve().parents[4] / "MIPLIB-NL")) / "dataset" / "graphdraw-mainerd"


def _rows(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_instance(data_dir=DEFAULT_DATA_DIR, seed=0, n_entities=None):
    data_dir = Path(data_dir)
    inst = json.loads((data_dir / "instance.json").read_text(encoding="utf-8"))
    p = inst["parameters"]
    csv_dir = data_dir / "data"

    ent = _rows(csv_dir / "entities.csv")
    if [int(r["entity_id"]) for r in ent] != list(range(len(ent))):
        raise ValueError("entity ids are expected to be 0..N-1 in order")
    entities = [(int(r["row_min"]), int(r["row_max"]), int(r["col_min"]), int(r["col_max"]),
                 float(r["anchor_row"]), float(r["anchor_col"])) for r in ent]

    pairs = [(int(r["i_id"]), int(r["j_id"]),
              (float(r["row_gap_i_before_j"]), float(r["row_gap_j_before_i"]),
               float(r["col_gap_i_before_j"]), float(r["col_gap_j_before_i"])))
             for r in _rows(csv_dir / "pairs.csv")]

    params = {}
    for r in _rows(csv_dir / "edge_distance_params.csv"):
        params[(int(r["edge_id"]), r["axis"])] = (float(r["rhs_for_v_minus_u"]), float(r["rhs_for_u_minus_v"]),
                                                  float(r["min_axis_distance_if_axis_chosen"]), float(r["distance_ub"]))
    edges = []
    for r in _rows(csv_dir / "edges.csv"):
        e = int(r["edge_id"])
        edges.append((int(r["u_id"]), int(r["v_id"]), float(r["weight"]), float(r["manhattan_lb"]),
                      params[(e, "row")], params[(e, "col")]))

    optimal = inst.get("optimal_value")
    center_sum_lb = float(p.get("center_sum_lb", 0.0))
    if n_entities is not None:
        entities, pairs, edges, center_sum_lb = _sub_diagram(entities, pairs, edges, center_sum_lb,
                                                             int(n_entities), seed)
        optimal = None
    return {
        "N": len(entities), "entities": entities, "pairs": pairs, "edges": edges,
        "center_weight": float(p.get("center_weight", 1.0)),
        "center_sum_lb": center_sum_lb,
        "optimal_value": float(optimal) if optimal not in (None, "") else math.nan,
        "data_dir": str(data_dir),
    }


def _sub_diagram(entities, pairs, edges, center_sum_lb, n, seed):
    N = len(entities)
    if not 2 <= n <= N:
        raise ValueError(f"n_entities must be in 2..{N}")
    rng = random.Random(seed)
    adj = {i: set() for i in range(N)}
    for e in edges:
        adj[e[0]].add(e[1])
        adj[e[1]].add(e[0])
    kept = {rng.randrange(N)}
    while len(kept) < n:
        frontier = sorted({j for i in kept for j in adj[i]} - kept)
        kept.add(rng.choice(frontier) if frontier else rng.choice(sorted(set(range(N)) - kept)))
    new = {old: k for k, old in enumerate(sorted(kept))}
    sub_entities = [entities[old] for old in sorted(kept)]
    sub_pairs = [(new[i], new[j], g) for i, j, g in pairs if i in kept and j in kept]
    sub_edges = [(new[u], new[v], *rest) for u, v, *rest in edges if u in kept and v in kept]
    return sub_entities, sub_pairs, sub_edges, float(round(center_sum_lb * n / N))


def to_arrays(data: dict) -> dict:
    import numpy as np

    en, pr, ed = data["entities"], data["pairs"], data["edges"]
    axes = lambda k: np.array([[e[4][k], e[5][k]] for e in ed], dtype=np.float64).reshape(-1, 2)
    return {
        "n_entities": np.int32(len(en)),
        "n_pairs":    np.int32(len(pr)),
        "n_edges":    np.int32(len(ed)),
        "center_weight": np.float64(data["center_weight"]),
        "center_sum_lb": np.float64(data["center_sum_lb"]),
        "row_min": np.array([e[0] for e in en], dtype=np.int32),
        "row_max": np.array([e[1] for e in en], dtype=np.int32),
        "col_min": np.array([e[2] for e in en], dtype=np.int32),
        "col_max": np.array([e[3] for e in en], dtype=np.int32),
        "anchor_row": np.array([e[4] for e in en], dtype=np.float64),
        "anchor_col": np.array([e[5] for e in en], dtype=np.float64),
        "pair_i":   np.array([q[0] for q in pr], dtype=np.int32) + 1,
        "pair_j":   np.array([q[1] for q in pr], dtype=np.int32) + 1,
        "pair_gap": np.array([q[2] for q in pr], dtype=np.float64).reshape(-1, 4),
        "edge_u": np.array([e[0] for e in ed], dtype=np.int32) + 1,
        "edge_v": np.array([e[1] for e in ed], dtype=np.int32) + 1,
        "edge_weight":  np.array([e[2] for e in ed], dtype=np.float64),
        "manhattan_lb": np.array([e[3] for e in ed], dtype=np.float64),
        "edge_rhs_v_minus_u": axes(0),
        "edge_rhs_u_minus_v": axes(1),
        "edge_min_axis_dist": axes(2),
        "edge_dist_ub":       axes(3),
    }


def gap_big_m(gap, lo_i_max, lo_j_min):
    return max(0.0, gap + lo_i_max - lo_j_min)


def build_and_solve(data, time_limit=180):
    N, en, pr, ed = data["N"], data["entities"], data["pairs"], data["edges"]
    P, E = len(pr), len(ed)

    model = gp.Model("T02")
    model.setParam("OutputFlag", 0)
    model.setParam("TimeLimit", time_limit)

    row  = {i: model.addVar(lb=en[i][0], ub=en[i][1], vtype=GRB.INTEGER, name=f"row_{i}") for i in range(N)}
    col  = {i: model.addVar(lb=en[i][2], ub=en[i][3], vtype=GRB.INTEGER, name=f"col_{i}") for i in range(N)}
    crow = model.addVars(N, lb=0.0, name="crow")
    ccol = model.addVars(N, lb=0.0, name="ccol")
    z    = model.addVars(P, range(1, 5), vtype=GRB.BINARY, name="z")
    drow = model.addVars(E, lb=0.0, name="drow")
    dcol = model.addVars(E, lb=0.0, name="dcol")

    model.setObjective(gp.quicksum(e[2] * (drow[k] + dcol[k]) for k, e in enumerate(ed))
                       + data["center_weight"] * gp.quicksum(crow[i] + ccol[i] for i in range(N)), GRB.MINIMIZE)

    for i in range(N):
        model.addConstr(crow[i] >= row[i] - en[i][4], name=f"c1_{i}_1")
        model.addConstr(crow[i] >= en[i][4] - row[i], name=f"c1_{i}_2")
        model.addConstr(ccol[i] >= col[i] - en[i][5], name=f"c2_{i}_1")
        model.addConstr(ccol[i] >= en[i][5] - col[i], name=f"c2_{i}_2")
    model.addConstr(gp.quicksum(crow[i] + ccol[i] for i in range(N)) >= data["center_sum_lb"], name="c3")

    pair_of = {}
    for p, (i, j, g) in enumerate(pr):
        pair_of[(i, j)] = (p, True)
        pair_of[(j, i)] = (p, False)
        model.addConstr(z[p, 1] + z[p, 2] + z[p, 3] + z[p, 4] == 1, name=f"c4_{p}")
        model.addConstr(row[j] - row[i] >= g[0] - gap_big_m(g[0], en[i][1], en[j][0]) * (1 - z[p, 1]), name=f"c5_{p}_1")
        model.addConstr(row[i] - row[j] >= g[1] - gap_big_m(g[1], en[j][1], en[i][0]) * (1 - z[p, 2]), name=f"c5_{p}_2")
        model.addConstr(col[j] - col[i] >= g[2] - gap_big_m(g[2], en[i][3], en[j][2]) * (1 - z[p, 3]), name=f"c6_{p}_1")
        model.addConstr(col[i] - col[j] >= g[3] - gap_big_m(g[3], en[j][3], en[i][2]) * (1 - z[p, 4]), name=f"c6_{p}_2")

    def before(a, b, axis):
        p, a_is_i = pair_of[(a, b)]
        k = (1 if a_is_i else 2) if axis == "row" else (3 if a_is_i else 4)
        return z[p, k]

    for a in range(N):
        for b in range(a + 1, N):
            for c in range(b + 1, N):
                for g, axis in ((7, "row"), (8, "col")):
                    model.addConstr(before(a, b, axis) + before(b, c, axis) + before(c, a, axis) <= 2, name=f"c{g}_{a}_{b}_{c}_1")
                    model.addConstr(before(a, c, axis) + before(c, b, axis) + before(b, a, axis) <= 2, name=f"c{g}_{a}_{b}_{c}_2")

    for k, (u, v, w, mlb, pr_row, pr_col) in enumerate(ed):
        p = pair_of[(u, v)][0]
        model.addConstr(drow[k] + dcol[k] >= mlb, name=f"c9_{k}")
        model.addConstr(drow[k] + row[v] - row[u] >= pr_row[0], name=f"c10_{k}_1")
        model.addConstr(drow[k] + row[u] - row[v] >= pr_row[1], name=f"c10_{k}_2")
        model.addConstr(dcol[k] + col[v] - col[u] >= pr_col[0], name=f"c11_{k}_1")
        model.addConstr(dcol[k] + col[u] - col[v] >= pr_col[1], name=f"c11_{k}_2")
        model.addConstr(drow[k] >= pr_row[2] * z[p, 1], name=f"c12_{k}_1")
        model.addConstr(drow[k] >= pr_row[2] * z[p, 2], name=f"c12_{k}_2")
        model.addConstr(dcol[k] >= pr_col[2] * z[p, 3], name=f"c13_{k}_1")
        model.addConstr(dcol[k] >= pr_col[2] * z[p, 4], name=f"c13_{k}_2")
        model.addConstr(drow[k] <= pr_row[3], name=f"c14_{k}")
        model.addConstr(dcol[k] <= pr_col[3], name=f"c15_{k}")

    model.optimize()
    return model, {"row": row, "col": col, "crow": crow, "ccol": ccol, "z": z, "drow": drow, "dcol": dcol}

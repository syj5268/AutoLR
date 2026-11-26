import csv
import json
import math
import random
import os
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB

DEFAULT_DATA_DIR = Path(os.environ.get("MIPLIB_NL_DIR", Path(__file__).resolve().parents[4] / "MIPLIB-NL")) / "dataset" / "neos-3754480-nidda"


def _rows(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_instance(data_dir=DEFAULT_DATA_DIR, seed=0, n_samples=None, big_m=None):
    data_dir = Path(data_dir)
    inst = json.loads((data_dir / "instance.json").read_text(encoding="utf-8"))
    p = inst["parameters"]
    c = data_dir / "data"

    fit = _rows(c / "fitting_constraints_coeffs.csv")
    obj = _rows(c / "objective_function_coeffs.csv")
    glob = _rows(c / "global_constraints_weights.csv")
    N = int(p["N"])
    if not (len(fit) == len(obj) == len(glob) == N):
        raise ValueError("every data file must have N rows")

    optimal = inst.get("optimal_value")
    p = {k: float(v) for k, v in p.items()}
    if n_samples is not None and int(n_samples) > N:
        rng = random.Random(seed)
        picks = [rng.randrange(N) for _ in range(int(n_samples))]
        factors = [rng.uniform(0.8, 1.2) for _ in picks]

        def scaled(row, f, keep=()):
            return {k: (v if k in keep else repr(float(v) * f)) for k, v in row.items()}

        new_fit = [scaled(fit[k], f) for k, f in zip(picks, factors)]
        new_obj = [scaled(obj[k], f) for k, f in zip(picks, factors)]
        new_glob = [scaled(glob[k], f, keep=("Col_Res_W",)) for k, f in zip(picks, factors)]
        a_share = sum(float(r["Col_A_P2"]) for r in new_fit) / sum(float(r["Col_A_P2"]) for r in fit)
        q_share = sum(float(r["Col_Qual_W"]) for r in new_glob) / sum(float(r["Col_Qual_W"]) for r in glob)
        p["Cost_P1"] *= a_share
        p["Cost_P2"] *= a_share
        p["RHS_Quality"] *= q_share
        p["Cost_Base"] *= len(picks) / N
        fit, obj, glob = new_fit, new_obj, new_glob
        N, optimal = len(picks), None
    elif n_samples is not None:
        if not 2 <= int(n_samples) <= N:
            raise ValueError(f"n_samples must be in 2..{N}")
        kept = sorted(random.Random(seed).sample(range(N), int(n_samples)))
        a_share = sum(float(fit[i]["Col_A_P2"]) for i in kept) / sum(float(r["Col_A_P2"]) for r in fit)
        q_share = sum(float(glob[i]["Col_Qual_W"]) for i in kept) / sum(float(r["Col_Qual_W"]) for r in glob)
        p["Cost_P1"] *= a_share
        p["Cost_P2"] *= a_share
        p["RHS_Quality"] *= q_share
        p["Cost_Base"] *= len(kept) / N
        fit, obj, glob = ([rows[i] for i in kept] for rows in (fit, obj, glob))
        N, optimal = len(kept), None
    if big_m is not None:
        p["M"], optimal = float(big_m), None
    return {
        "N": N, "M": float(p["M"]),
        "cost_P1": float(p["Cost_P1"]), "cost_P2": float(p["Cost_P2"]), "cost_Base": float(p["Cost_Base"]),
        "rhs_res": float(p["RHS_Resource"]), "rhs_qual": float(p["RHS_Quality"]),
        "A": [float(r["Col_A_P2"]) for r in fit], "B": [float(r["Col_B_Aux1"]) for r in fit],
        "C": [float(r["Col_C_Bin"]) for r in fit], "D": [float(r["Col_D_RHS"]) for r in fit],
        "o_aux1": [float(r["Col_Obj_Aux_1"]) for r in obj], "o_aux2": [float(r["Col_Obj_Aux_2"]) for r in obj],
        "o_bin": [float(r["Col_Obj_Bin"]) for r in obj],
        "w_res": [float(r["Col_Res_W"]) for r in glob], "w_qual": [float(r["Col_Qual_W"]) for r in glob],
        "optimal_value": float(optimal) if optimal not in (None, "") else math.nan,
        "data_dir": str(data_dir),
    }


def to_arrays(data: dict) -> dict:
    import numpy as np

    arr = lambda k: np.array(data[k], dtype=np.float64)
    return {
        "n_samples": np.int32(data["N"]),
        "M": np.float64(data["M"]),
        "cost_P1": np.float64(data["cost_P1"]), "cost_P2": np.float64(data["cost_P2"]),
        "cost_Base": np.float64(data["cost_Base"]),
        "rhs_res": np.float64(data["rhs_res"]), "rhs_qual": np.float64(data["rhs_qual"]),
        "fit_A": arr("A"), "fit_B": arr("B"), "fit_C": arr("C"), "fit_D": arr("D"),
        "obj_aux1": arr("o_aux1"), "obj_aux2": arr("o_aux2"), "obj_bin": arr("o_bin"),
        "w_res": arr("w_res"), "w_qual": arr("w_qual"),
    }


def build_and_solve(data, time_limit=180):
    N, M = data["N"], data["M"]
    A, B, C, D = data["A"], data["B"], data["C"], data["D"]

    model = gp.Model("T03")
    model.setParam("OutputFlag", 0)
    model.setParam("TimeLimit", time_limit)

    P1 = model.addVar(lb=0.0, name="P1")
    P2 = model.addVar(lb=0.0, name="P2")
    Base = model.addVar(lb=0.0, name="Base")
    E1 = model.addVars(N, lb=0.0, name="E1")
    E2 = model.addVars(N, lb=0.0, name="E2")
    Aux1 = model.addVars(N, lb=0.0, name="Aux1")
    Aux2 = model.addVars(N, lb=0.0, name="Aux2")
    Bin = model.addVars(N, vtype=GRB.BINARY, name="Bin")

    model.setObjective(
        data["cost_P1"] * P1 + data["cost_P2"] * P2 + data["cost_Base"] * Base
        + gp.quicksum(E1[i] + E2[i] + data["o_aux1"][i] * Aux1[i] + data["o_aux2"][i] * Aux2[i]
                      + data["o_bin"][i] * Bin[i] for i in range(N)),
        GRB.MINIMIZE,
    )

    model.addConstr(gp.quicksum(data["w_res"][i] * Bin[i] for i in range(N)) <= data["rhs_res"], name="c1")
    model.addConstr(gp.quicksum(data["w_qual"][i] * Bin[i] for i in range(N)) <= data["rhs_qual"], name="c2")
    for i in range(N):
        model.addConstr(-A[i] * P1 + A[i] * P2 + Base + E1[i] + B[i] * Aux1[i] - B[i] * Aux2[i] + C[i] * Bin[i] >= D[i],
                        name=f"c3_{i}")
        model.addConstr(A[i] * P1 - A[i] * P2 + Base + E2[i] - B[i] * Aux1[i] + B[i] * Aux2[i] - C[i] * Bin[i] >= -D[i],
                        name=f"c4_{i}")
        for t, (P, Aux) in enumerate(((P1, Aux1), (P2, Aux2)), start=1):
            model.addConstr(P - Aux[i] + M * Bin[i] <= M, name=f"c5_{i}_{t}")
            model.addConstr(-P + Aux[i] <= 0, name=f"c6_{i}_{t}")
            model.addConstr(Aux[i] - M * Bin[i] <= 0, name=f"c7_{i}_{t}")

    model.optimize()
    return model, {"P1": P1, "P2": P2, "Base": Base, "E1": E1, "E2": E2, "Aux1": Aux1, "Aux2": Aux2, "Bin": Bin}

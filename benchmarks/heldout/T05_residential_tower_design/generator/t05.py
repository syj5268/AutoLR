import random

import numpy as np
import gurobipy as gp
from gurobipy import GRB


def generate_instance(seed: int = 42, n_floors=None, cost_per_area: float = 0.0,
                      min_sector_pct=None, min_owner_pct=None, min_avg_area=None,
                      owner_factor=None, sector_base=None):
    random.seed(seed)
    np.random.seed(seed)

    sectors = ['social', 'middle', 'free']
    areas = [36, 42, 48, 52, 58, 60, 68, 70, 71, 96, 131]
    owners = ['corporation', 'investor', 'private']

    floor_parts = {
        'a': [36, 36, 42, 42, 48, 48],
        'b': [42, 42, 52, 52, 58],
        'c': [60, 60, 71, 71],
        'd': [70, 96, 96],
        'e': [131, 131]
    }

    part_keys = list(floor_parts.keys())
    floor_configurations = []
    for i in range(len(part_keys)):
        for j in range(i, len(part_keys)):
            floor_configurations.append(part_keys[i] + part_keys[j])

    apartments_in_config = {}
    apartment_area = {}
    for v in floor_configurations:
        apt_areas = floor_parts[v[0]] + floor_parts[v[1]]
        apartments = [f"apt{a+1}" for a in range(len(apt_areas))]
        apartments_in_config[v] = apartments
        apartment_area[v] = {a: area for a, area in zip(apartments, apt_areas)}
    apartments_per_config = {v: len(apartments_in_config[v]) for v in floor_configurations}

    total_floors = random.choice([23, 40, 56])
    if n_floors is not None:
        total_floors = int(n_floors)
    floors = list(range(1, total_floors + 1))

    profit_per_apartment = {}
    for i in sectors:
        profit_per_apartment[i] = {}
        for j in areas:
            profit_per_apartment[i][j] = {}
            for h in owners:
                base = 10000 if i == 'social' else (20000 if i == 'middle' else 30000)
                if sector_base and i in sector_base:
                    base = sector_base[i]
                area_factor = (j - min(areas)) / (max(areas) - min(areas))
                owner_mult = 1.0 if h == 'investor' else (0.9 if h == 'private' else 0.8)
                if owner_factor and h in owner_factor:
                    owner_mult = owner_factor[h]
                profit_per_apartment[i][j][h] = int(base * (1 + 0.5 * area_factor) * owner_mult + random.randint(-1000, 1000))
                profit_per_apartment[i][j][h] -= int(round(cost_per_area * j))

    min_area_requirement = {}
    for i in sectors:
        min_area_requirement[i] = {}
        for h in owners:
            if i == 'social' and h == 'corporation':
                min_area_requirement[i][h] = 40
            elif i == 'middle' and h == 'corporation':
                min_area_requirement[i][h] = 50
            elif i == 'free':
                min_area_requirement[i][h] = 60
            else:
                min_area_requirement[i][h] = 36

    return {
        "seed": seed,
        "sectors": sectors, "areas": areas, "owners": owners,
        "floor_configurations": floor_configurations,
        "apartments_in_config": apartments_in_config,
        "apartment_area": apartment_area,
        "apartments_per_config": apartments_per_config,
        "floors": floors, "total_floors": total_floors,
        "profit_per_apartment": profit_per_apartment,
        "min_area_requirement": min_area_requirement,
        "min_sector_percentage": {'social': 0.4, 'middle': 0.4, 'free': 0.0, **(min_sector_pct or {})},
        "min_avg_area_per_sector": {'social': 40, 'middle': 50, 'free': 60, **(min_avg_area or {})},
        "min_ownership_percentage": {'corporation': 0.0, 'investor': 0.7, 'private': 0.0, **(min_owner_pct or {})},
    }


def to_arrays(data: dict) -> dict:
    I, J, H = data["sectors"], data["areas"], data["owners"]
    V = data["floor_configurations"]
    jidx = {j: n for n, j in enumerate(J)}
    slots = [(vi, ai, data["apartment_area"][v][apt])
             for vi, v in enumerate(V) for ai, apt in enumerate(data["apartments_in_config"][v])]
    profit = np.array([[[data["profit_per_apartment"][i][j][h] for h in H] for j in J] for i in I], dtype=np.float64)
    return {
        "n_floors":  np.int32(data["total_floors"]),
        "n_sectors": np.int32(len(I)),
        "n_owners":  np.int32(len(H)),
        "n_configs": np.int32(len(V)),
        "n_areas":   np.int32(len(J)),
        "n_slots":   np.int32(len(slots)),
        "area_values": np.array(J, dtype=np.int32),
        "slot_config":    np.array([s[0] for s in slots], dtype=np.int32) + 1,
        "slot_apartment": np.array([s[1] for s in slots], dtype=np.int32) + 1,
        "slot_area":      np.array([jidx[s[2]] for s in slots], dtype=np.int32) + 1,
        "apartments_per_config": np.array([data["apartments_per_config"][v] for v in V], dtype=np.int32),
        "profit": profit,
        "min_area": np.array([[data["min_area_requirement"][i][h] for h in H] for i in I], dtype=np.float64),
        "min_sector_pct": np.array([data["min_sector_percentage"][i] for i in I], dtype=np.float64),
        "min_avg_area":   np.array([data["min_avg_area_per_sector"][i] for i in I], dtype=np.float64),
        "min_owner_pct":  np.array([data["min_ownership_percentage"][h] for h in H], dtype=np.float64),
        "corporation_owner": np.int32(H.index("corporation") + 1),
        "free_sector":       np.int32(I.index("free") + 1),
    }


def build_and_solve(data, time_limit=180):
    I, H, V, K = data["sectors"], data["owners"], data["floor_configurations"], data["floors"]
    A, area = data["apartments_in_config"], data["apartment_area"]
    p, m = data["profit_per_apartment"], data["min_area_requirement"]
    b, s, o = data["min_sector_percentage"], data["min_avg_area_per_sector"], data["min_ownership_percentage"]
    nA = data["apartments_per_config"]

    model = gp.Model("T05")
    model.setParam("OutputFlag", 0)
    model.setParam("TimeLimit", time_limit)

    x = {(k, v, h): model.addVar(vtype=GRB.BINARY, name=f"floor_config[{k},{v},{h}]") for k in K for v in V for h in H}
    y = {(k, v, h, i, a): model.addVar(vtype=GRB.BINARY, name=f"assign_sector[{k},{v},{h},{i},{a}]")
         for k in K for v in V for h in H for i in I for a in A[v]}

    model.setObjective(gp.quicksum(p[i][area[v][a]][h] * var for (k, v, h, i, a), var in y.items()), GRB.MAXIMIZE)

    for k in K:
        model.addConstr(gp.quicksum(x[k, v, h] for v in V for h in H) == 1, name=f"c1_{k}")
    for (k, v, h), xv in x.items():
        for a in A[v]:
            model.addConstr(gp.quicksum(y[k, v, h, i, a] for i in I) <= xv, name=f"c2_{k}_{v}_{h}_{a}")
    for i in I:
        model.addConstr(gp.quicksum(((1.0 if ii == i else 0.0) - b[i]) * var for (k, v, h, ii, a), var in y.items()) >= 0,
                        name=f"c3_{i}")
    for i in I:
        model.addConstr(gp.quicksum((area[v][a] - s[i]) * var for (k, v, h, ii, a), var in y.items() if ii == i) >= 0,
                        name=f"c4_{i}")
    for (k, v, h, i, a), var in y.items():
        if area[v][a] < m[i][h]:
            model.addConstr(var == 0, name=f"c5_{k}_{v}_{h}_{i}_{a}")
    for k in K:
        for v in V:
            for a in A[v]:
                model.addConstr(y[k, v, "corporation", "free", a] == 0, name=f"c6_{k}_{v}_{a}")
    for h in H:
        model.addConstr(gp.quicksum(nA[v] * ((1.0 if hh == h else 0.0) - o[h]) * xv for (k, v, hh), xv in x.items()) >= 0,
                        name=f"c7_{h}")

    model.optimize()
    return model, {"x": x, "y": y}

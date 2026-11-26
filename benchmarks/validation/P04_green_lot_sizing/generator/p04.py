import random
import re

from gurobipy import Model, GRB, quicksum


def generate_instance(seed=0, instance_type="J30T24M12", settings=None):
    random.seed(seed)
    
    if settings is None:
        settings = {
            "st": "low",
            "sc": "low",
            "pe": "low",
            "se": "low",
            "ca": "low",
            "em": "low"
        }

    size = re.fullmatch(r"J(\d+)T(\d+)M(\d+)", instance_type)
    if size is None:
        raise ValueError(f"instance_type must look like 'J30T24M12', got {instance_type!r}")
    nJ, nT, nM = (int(v) for v in size.groups())
    nM_tilde = 2
        
    T = list(range(1, nT + 1))
    J = list(range(1, nJ + 1))
    M = list(range(1, nM + 1))
    
    M_tilde = set(random.sample(M, nM_tilde))
    
    G = {}
    m_list = list(M)
    random.shuffle(m_list)
    for i, m in enumerate(m_list):
        G[m] = (i % 4) + 1 
    
    M_j = {}
    J_m = {m: set() for m in M}
    for j in J:
        num_capable = random.randint(1, 5)
        M_j[j] = set(random.sample(M, num_capable))
        for m in M_j[j]:
            J_m[m].add(j)

    d, hc, sc, st, pc, pt, pe, se, bc, ca, em, BM = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}

    for j in J:
        hc[j] = random.uniform(0.1, 0.3)
        for t in T:
            d[j, t] = random.uniform(30, 50)
            
    for m in M_tilde:
        bc[m] = (4.0 / G[m]) * random.uniform(0, 5000)

    for j in J:
        for m in M_j[j]:
            for t in T:
                pt[j, t, m] = random.uniform(0.5, 1.5)
                
                pc[j, t, m] = (4.0 / G[m]) * random.uniform(1.0, 3.0)
                
                if settings["st"] == "low":
                    st[j, t, m] = random.uniform(1.0, 5.0)
                else:
                    st[j, t, m] = random.uniform(5.0, 20.0)
                    
                if settings["se"] == "low":
                    se[j, t, m] = random.uniform(1.0, 5.0)
                else:
                    se[j, t, m] = random.uniform(10.0, 40.0)
                    
                base_pe_low = [0.2, 0.4, 0.6, 0.8, 1.0]
                base_pe_high = [1.0, 2.0, 3.0, 4.0, 5.0]
                if settings["pe"] == "low":
                    pe[j, t, m] = random.uniform(base_pe_low[G[m]-1], base_pe_low[G[m]])
                else:
                    pe[j, t, m] = random.uniform(base_pe_high[G[m]-1], base_pe_high[G[m]])

    sc_multiplier = 1000 if settings["sc"] == "low" else 5000
    for j in J:
        avg_d = sum(d[j, t] for t in T) / len(T)
        for m in M_j[j]:
            for t in T:
                sc[j, t, m] = sc_multiplier * hc[j] * avg_d

    ca_coef = 1.40 if settings["ca"] == "low" else 1.54
    em_coef = 1.40 if settings["em"] == "low" else 1.54
    
    base_cap = 0.0
    for j in J:
        sum_m_cap = 0.0
        for m in M_j[j]:
            term1 = sum(pt[j, t, m] * d[j, t] for t in T) / len(T)
            term2 = sum(st[j, t, m] for t in T) / (2 * len(T))
            sum_m_cap += (term1 + term2)
        base_cap += (sum_m_cap / len(M_j[j]))
        
    ca_value = ca_coef * (base_cap / (len(M) - len(M_tilde)))
    for m in M:
        for t in T:
            ca[m, t] = ca_value

    base_em = 0.0
    for j in J:
        sum_m_em = 0.0
        for m in M_j[j]:
            term1 = sum(pe[j, t, m] * d[j, t] for t in T) / len(T)
            term2 = sum(se[j, t, m] for t in T) / (2 * len(T))
            sum_m_em += (term1 + term2)
        base_em += (sum_m_em / len(M_j[j]))
        
    em_value = em_coef * base_em
    for t in T:
        em[t] = em_value

    for j in J:
        for m in M_j[j]:
            for t in T:
                cum_demand = sum(d[j, q] for q in T if q >= t)
                cap_term = max(0.0, (ca[m, t] - st[j, t, m]) / pt[j, t, m])
                em_term = max(0.0, (em[t] - se[j, t, m]) / pe[j, t, m])
                BM[j, t, m] = min(cum_demand, cap_term, em_term)

    return {
        "T": T, "J": J, "M": M, "M_tilde": M_tilde, "M_j": M_j, "J_m": J_m,
        "d": d, "sc": sc, "st": st, "hc": hc, "pc": pc, "bc": bc,
        "pt": pt, "pe": pe, "se": se, "ca": ca, "em": em, "BM": BM
    }


def build_model(instance):
    T = instance["T"]
    J = instance["J"]
    M = instance["M"]
    M_tilde = instance["M_tilde"]
    M_j = instance["M_j"]
    J_m = instance["J_m"]
    d = instance["d"]
    sc = instance["sc"]
    st = instance["st"]
    hc = instance["hc"]
    pc = instance["pc"]
    bc = instance["bc"]
    pt = instance["pt"]
    pe = instance["pe"]
    se = instance["se"]
    ca = instance["ca"]
    em = instance["em"]
    BM = instance["BM"]

    model = Model("GLS_NM")

    X = {}
    Y = {}
    for j in J:
        for t in T:
            for m in M_j[j]:
                X[j, t, m] = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0,
                                          name=f"X_{j}_{t}_{m}")
                Y[j, t, m] = model.addVar(vtype=GRB.BINARY,
                                          name=f"Y_{j}_{t}_{m}")

    I = {}
    for j in J:
        for t in T:
            I[j, t] = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0,
                                   name=f"I_{j}_{t}")

    P = {}
    for m in M_tilde:
        P[m] = model.addVar(vtype=GRB.BINARY, name=f"P_{m}")

    model.update()

    model.setObjective(
        quicksum(sc[j, t, m] * Y[j, t, m] + pc[j, t, m] * X[j, t, m]
                 for j in J for t in T for m in M_j[j])
        + quicksum(hc[j] * I[j, t] for j in J for t in T)
        + quicksum(bc[m] * P[m] for m in M_tilde),
        GRB.MINIMIZE
    )

    I0 = {j: 0.0 for j in J}

    for j in J:
        for t in T:
            prev_inv = I0[j] if t == 1 else I[j, t - 1]
            model.addConstr(
                quicksum(X[j, t, m] for m in M_j[j]) + prev_inv - I[j, t] == d[j, t],
                name=f"balance_{j}_{t}"
            )

    for t in T:
        for m in M:
            model.addConstr(
                quicksum(pt[j, t, m] * X[j, t, m] for j in J_m[m])
                + quicksum(st[j, t, m] * Y[j, t, m] for j in J_m[m])
                <= ca[m, t],
                name=f"capacity_{m}_{t}"
            )

    for t in T:
        model.addConstr(
            quicksum(pe[j, t, m] * X[j, t, m] for j in J for m in M_j[j])
            + quicksum(se[j, t, m] * Y[j, t, m] for j in J for m in M_j[j])
            <= em[t],
            name=f"emission_{t}"
        )

    for j in J:
        for t in T:
            for m in M_j[j]:
                model.addConstr(
                    X[j, t, m] <= BM[j, t, m] * Y[j, t, m],
                    name=f"bigM_{j}_{t}_{m}"
                )

    for j in J:
        for t in T:
            model.addConstr(
                quicksum(Y[j, t, m] for m in M_j[j]) <= 1,
                name=f"one_machine_{j}_{t}"
            )

    for j in J:
        for t in T:
            for m in M_j[j]:
                if m in M_tilde:
                    model.addConstr(
                        Y[j, t, m] <= P[m],
                        name=f"purchase_link_{j}_{t}_{m}"
                    )

    return model, {"X": X, "Y": Y, "I": I, "P": P}


def build_and_solve(instance, time_limit=None, output_flag=None, callback=None):
    model, vars_dict = build_model(instance)
    if time_limit is not None:
        model.Params.TimeLimit = time_limit
    if output_flag is not None:
        model.Params.OutputFlag = output_flag
    model.optimize(callback)
    return model, vars_dict


def to_arrays(data: dict) -> dict:
    import numpy as np

    T = data["T"]
    J = data["J"]
    M = data["M"]
    M_tilde = data["M_tilde"]

    nT = len(T)
    nJ = len(J)
    nM = len(M)

    d_arr = np.zeros((nJ, nT), dtype=np.float64)
    for idx_j, j in enumerate(J):
        for idx_t, t in enumerate(T):
            d_arr[idx_j, idx_t] = data["d"][j, t]

    hc_arr = np.array([data["hc"][j] for j in J], dtype=np.float64)

    bc_arr = np.array([data["bc"].get(m, 0.0) for m in M], dtype=np.float64)

    sc_arr = np.zeros((nJ, nT, nM), dtype=np.float64)
    st_arr = np.zeros((nJ, nT, nM), dtype=np.float64)
    pc_arr = np.zeros((nJ, nT, nM), dtype=np.float64)
    pt_arr = np.zeros((nJ, nT, nM), dtype=np.float64)
    pe_arr = np.zeros((nJ, nT, nM), dtype=np.float64)
    se_arr = np.zeros((nJ, nT, nM), dtype=np.float64)
    BM_arr = np.zeros((nJ, nT, nM), dtype=np.float64)

    for idx_j, j in enumerate(J):
        for idx_t, t in enumerate(T):
            for idx_m, m in enumerate(M):
                if m in data["M_j"][j]:
                    sc_arr[idx_j, idx_t, idx_m] = data["sc"][j, t, m]
                    st_arr[idx_j, idx_t, idx_m] = data["st"][j, t, m]
                    pc_arr[idx_j, idx_t, idx_m] = data["pc"][j, t, m]
                    pt_arr[idx_j, idx_t, idx_m] = data["pt"][j, t, m]
                    pe_arr[idx_j, idx_t, idx_m] = data["pe"][j, t, m]
                    se_arr[idx_j, idx_t, idx_m] = data["se"][j, t, m]
                    BM_arr[idx_j, idx_t, idx_m] = data["BM"][j, t, m]

    ca_arr = np.zeros((nM, nT), dtype=np.float64)
    for idx_m, m in enumerate(M):
        for idx_t, t in enumerate(T):
            ca_arr[idx_m, idx_t] = data["ca"][m, t]

    em_arr = np.array([data["em"][t] for t in T], dtype=np.float64)

    cap_matrix = np.zeros((nJ, nM), dtype=np.int32)
    for idx_j, j in enumerate(J):
        for idx_m, m in enumerate(M):
            if m in data["M_j"][j]:
                cap_matrix[idx_j, idx_m] = 1

    is_purchasable = np.array([1 if m in M_tilde else 0 for m in M], dtype=np.int32)

    return {
        "nT": np.int32(nT),
        "nJ": np.int32(nJ),
        "nM": np.int32(nM),
        "is_purchasable": is_purchasable,
        "cap_matrix": cap_matrix,
        "d": d_arr,
        "sc": sc_arr,
        "st": st_arr,
        "hc": hc_arr,
        "pc": pc_arr,
        "bc": bc_arr,
        "pt": pt_arr,
        "pe": pe_arr,
        "se": se_arr,
        "ca": ca_arr,
        "em": em_arr,
        "BM": BM_arr,
    }


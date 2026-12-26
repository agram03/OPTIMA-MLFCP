import numpy as np
import pandas as pd
import pulp
import time
from pathlib import Path
from openpyxl import load_workbook
from scipy.stats import norm, triang, beta as beta_dist
DATA = Path(__file__).parent / "data"
xlsx_path = DATA / "MLFCP robust (V6).xlsx"
SOLVER_TIME_LIMIT=120
VALIDATION_CONFIDENCE=.95
wb=load_workbook(xlsx_path,data_only=True)
ws_m = wb["MLFCP"]
ws_market = wb["Market-Related Data"]
ws_res = wb["Resource-Related Data"]
ws_cost = wb["Product Cost Accounting"]
ws_cc = wb["Cost Center Accounting"]
products = [f"P{i}" for i in range(1, 13)]
groups = {
    "G1": [0, 1],
    "G2": [2, 3, 4],
    "G3": [5, 6],
    "G4": [7, 8, 9],
    "G5": [10, 11],
}
divisions = {"D1": [0, 1, 2], "D2": [3, 4]}

# Dataset pilihan: AK2=1 untuk Data set 1, AK2=2 untuk Data set 2.
dataset_choice = int(ws_m["AK2"].value)
if dataset_choice not in (1, 2):
    raise ValueError(f"MLFCP!AK2 harus 1 atau 2, terbaca {dataset_choice}.")

# Harga jual dasar sesuai dataset terpilih.
sell_base = np.array(
    [float(ws_market.cell(3 + dataset_choice, c).value) for c in range(2, 14)],
    dtype=float,
)

# Harga jual normal: triangular symmetric 0.6 x, 1.0 x, 1.4 x.
sell_factor_normal = np.array(
    [float(ws_market.cell(r, 16).value) for r in (11, 12, 13)],
    dtype=float,
)
sell_a, sell_c, sell_b = [sell_base * f for f in sell_factor_normal]
sell_mean = (sell_a + sell_c + sell_b) / 3.0

# Harga beli material B-F dari kolom R, dengan ekspektasi normal di baris 14.
purchase_base = np.array(
    [float(ws_cost.cell(r, 18).value) for r in range(6, 11)], dtype=float
)
purchase_factor_normal = np.array(
    [float(ws_cost.cell(14, c).value) for c in range(19, 22)], dtype=float
)
purchase_a, purchase_c, purchase_b = [
    purchase_base * f for f in purchase_factor_normal
]
purchase_mean = (purchase_a + purchase_c + purchase_b) / 3.0

# Untuk robust V6 sesuai artikel, ekspektasi harga jual dan harga beli harus normal.
market_expectation_choice = int(ws_market["R15"].value)
purchase_expectation_choice = int(ws_cost["S18"].value)
if market_expectation_choice != 1 or purchase_expectation_choice != 1:
    raise ValueError(
        "Pilih ekspektasi normal (1): Market-Related Data!R15=1 dan "
        "Product Cost Accounting!S18=1."
    )

# Data kebutuhan 13 sumber daya x 12 produk.
resource_names = [ws_res.cell(r, 2).value for r in range(5, 18)]
req_raw = np.array(
    [
        [float(ws_res.cell(r, c).value or 0.0) for c in range(4, 16)]
        for r in range(5, 18)
    ],
    dtype=float,
)
resource_capacity = np.array(
    [float(ws_res.cell(r, 16).value) for r in range(5, 18)], dtype=float
)

# Triangular times pre-assembly D1: Resource-Related Data!D20:J20
# dengan faktor K23:K25 = (0.8, 1.0, 1.5) pada workbook V6.
preassembly_base = np.array(
    [float(ws_res.cell(20, c).value) for c in range(4, 11)], dtype=float
)
preassembly_factor_a = float(ws_res["K23"].value)
preassembly_factor_c = float(ws_res["K24"].value)
preassembly_factor_b = float(ws_res["K25"].value)
preassembly_a = preassembly_base * preassembly_factor_a
preassembly_c = preassembly_base * preassembly_factor_c
preassembly_b = preassembly_base * preassembly_factor_b
preassembly_mean = (preassembly_a + preassembly_c + preassembly_b) / 3.0

if not np.all(preassembly_a <= preassembly_c) or not np.all(preassembly_c <= preassembly_b):
    raise ValueError("Parameter triangular pre-assembly harus memenuhi a <= c <= b.")
if not np.all(preassembly_a > 0):
    raise ValueError("Batas bawah triangular pre-assembly harus positif.")

# Bentuk kebutuhan expected-value: baris indeks 7 adalah Pre-assembly D1.
# Mengganti nilai cached PsiTriangular di workbook dengan mean distribusi.
req_expected = req_raw.copy()
req_expected[7, :7] = preassembly_mean

sales_ub = np.array(
    [float(ws_market.cell(36, c).value) for c in range(2, 14)], dtype=float
)
sales_lb = np.array(
    [float(ws_market.cell(37, c).value) for c in range(2, 14)], dtype=float
)
min_products = int(ws_market["A40"].value)

# Fixed charges: produk (12), grup (5), divisi (2), perusahaan (1).
fixed_all = np.array(
    [float(ws_cc.cell(8 + dataset_choice, c).value) for c in range(2, 22)],
    dtype=float,
)
fixed_product = fixed_all[:12]
fixed_group = fixed_all[12:17]
fixed_division = fixed_all[17:19]
fixed_company = float(fixed_all[19])  # dikeluarkan dari CM IV, lihat catatan di bawah.

# Allocation rates B5:M5: material D1, machining/pre-assembly/assembly/finishing/sales D1,
# lalu komponen yang sama untuk D2.
alloc = np.array([float(ws_cc.cell(5, c).value) for c in range(2, 14)], dtype=float)

# Switch workbook yang dipertahankan, tidak diubah oleh kode.
switch_lower = int(ws_m["AK39"].value or 0)
switch_policy = int(ws_m["AK51"].value or 0)
if switch_lower not in (0, 1) or switch_policy not in (0, 1):
    raise ValueError("Switch AK39 dan AK51 harus bernilai 0 atau 1.")

if not np.all(np.isfinite(req_raw)):
    raise ValueError("Matriks kebutuhan sumber daya mengandung nilai tidak valid.")
if not np.all(np.isfinite(resource_capacity)) or np.any(resource_capacity <= 0):
    raise ValueError("Kapasitas sumber daya harus berupa angka positif.")
if np.any(sales_ub <= 0) or np.any(sales_lb < 0) or np.any(sales_lb > sales_ub):
    raise ValueError("Batas penjualan tidak valid pada workbook.")

def variable_cost_components(purchase_price, req_matrix):
    """Biaya variabel per unit berdasarkan harga material B-F dan matriks kebutuhan."""
    pB, pC, pD, pE, pF = np.asarray(purchase_price, dtype=float)
    req_matrix = np.asarray(req_matrix, dtype=float)
    n = 12

    # Material A memiliki harga nol pada workbook (biaya sunk cost).
    # Material F memakai volume produk pada Product Cost Accounting!C33:N33.
    material_f_volume = np.array(
        [float(ws_cost.cell(33, c).value) for c in range(3, 15)], dtype=float
    )
    mat_A = np.zeros(n)
    mat_B = pB * req_matrix[1, :]
    mat_C = pC * req_matrix[2, :]
    mat_D = pD * req_matrix[3, :]
    mat_E = pE * req_matrix[4, :]
    mat_F = pF * material_f_volume
    direct_material = mat_A + mat_B + mat_C + mat_D + mat_E + mat_F

    # Baris 12: variable indirect material costs.
    material_rate = np.array([alloc[0]] * 7 + [alloc[6]] * 5, dtype=float)
    indirect_material = direct_material * material_rate

    # Baris 13-19: direct labor untuk enam proses/divisi.
    labor_rates = np.array(
        [float(ws_cost.cell(r, 2).value) for r in range(13, 19)], dtype=float
    )
    direct_labor = sum(labor_rates[k] * req_matrix[7 + k, :] for k in range(6))

    # Baris 20-24: variable indirect manufacturing cost.
    indirect_machining = np.zeros(n)
    indirect_preassembly = np.zeros(n)
    indirect_assembly = np.zeros(n)
    indirect_finishing = np.zeros(n)

    # D1: P1-P7.
    indirect_machining[:7] = alloc[1] * req_matrix[5, :7]
    indirect_preassembly[:7] = alloc[2] * req_matrix[7, :7]
    indirect_assembly[:7] = alloc[3] * req_matrix[9, :7]
    indirect_finishing[:7] = alloc[4] * req_matrix[11, :7]

    # D2: P8-P12.
    indirect_machining[7:] = alloc[7] * req_matrix[6, 7:]
    indirect_preassembly[7:] = alloc[8] * req_matrix[8, 7:]
    indirect_assembly[7:] = alloc[9] * req_matrix[10, 7:]
    indirect_finishing[7:] = alloc[10] * req_matrix[12, 7:]

    indirect_manufacturing = (
        indirect_machining + indirect_preassembly
        + indirect_assembly + indirect_finishing
    )
    variable_production = (
        direct_material + indirect_material + direct_labor + indirect_manufacturing
    )

    # Baris 26-27: indirect sales cost dan total variable cost per unit.
    sales_rate = np.array([alloc[5]] * 7 + [alloc[11]] * 5, dtype=float)
    indirect_sales = variable_production * sales_rate
    total_variable = variable_production + indirect_sales

    return {
        "Material A (sunk)": mat_A,
        "Material B": mat_B,
        "Material C": mat_C,
        "Material D": mat_D,
        "Material E": mat_E,
        "Material F": mat_F,
        "Direct material (row 11)": direct_material,
        "Indirect material (row 12)": indirect_material,
        "Direct labor (row 19)": direct_labor,
        "Indirect manufacturing (row 24)": indirect_manufacturing,
        "Variable production (row 25)": variable_production,
        "Indirect sales (row 26)": indirect_sales,
        "Total variable cost/unit (row 27)": total_variable,
    }


cost_expected = variable_cost_components(purchase_mean, req_expected)
expected_variable_cost = cost_expected["Total variable cost/unit (row 27)"]
expected_unit_margin = sell_mean - expected_variable_cost
def sample_preassembly_times(rng, n_scenarios):
    """Satu baris = satu realisasi bersama tujuh waktu produk P1-P7."""
    return np.column_stack([
        rng.triangular(
            preassembly_a[j], preassembly_c[j], preassembly_b[j],
            size=n_scenarios
        )
        for j in range(7)
    ])

def solve_saa_var(alpha, times, msg=False, time_limit=SOLVER_TIME_LIMIT):
    """SAA untuk P(sum_j T_j*x_j <= kapasitas) >= alpha.

    Model sampel:
      sum_j T[s,j] x[j] <= cap + M[s] v[s]  untuk setiap skenario s
      sum_s v[s] <= floor((1-alpha)*N)

    M[s] dihitung khusus untuk tiap skenario dari batas atas penjualan produk.
    Ini formulasi MILP sample-based; bukan klaim replikasi identik transformasi
    robust-counterpart internal Analytic Solver.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha harus berada pada interval (0,1).")

    T = np.asarray(times, dtype=float)
    n_scenarios = T.shape[0]
    if T.shape[1] != 7:
        raise ValueError(f"Matriks waktu harus memiliki 7 kolom, terbaca {T.shape}.")

    allowed_violations = int(np.floor((1.0 - alpha) * n_scenarios + 1e-10))
    preassembly_capacity = float(resource_capacity[7])

    # M_s valid dan lebih ketat: batas maksimum penggunaan kapasitas pada skenario s
    # terjadi ketika semua produk P1-P7 mencapai batas penjualan atas masing-masing.
    big_m_s = np.maximum(
        0.0,
        T @ sales_ub[:7] - preassembly_capacity
    )

    model = pulp.LpProblem(
        f"MLFCP_SAA_VaR_{int(round(alpha * 100))}pct_N{n_scenarios}",
        pulp.LpMaximize,
    )

    x = pulp.LpVariable.dicts("production_x", range(12), lowBound=0, cat="Integer")
    y = pulp.LpVariable.dicts("product_y", range(12), cat="Binary")
    z = pulp.LpVariable.dicts("group_z", range(5), cat="Binary")
    w = pulp.LpVariable.dicts("division_w", range(2), cat="Binary")
    v = pulp.LpVariable.dicts(
        "scenario_violation", range(n_scenarios), cat="Binary"
    )

    # Objektif memaksimalkan expected CM IV.
    # Fixed company-wide cost tidak dikurangkan karena posisinya setelah CM IV
    # (menghasilkan operating income), sesuai struktur MLCMA pada artikel.
    model += (
        pulp.lpSum(expected_unit_margin[i] * x[i] for i in range(12))
        - pulp.lpSum(fixed_product[i] * y[i] for i in range(12))
        - pulp.lpSum(fixed_group[g] * z[g] for g in range(5))
        - pulp.lpSum(fixed_division[d] * w[d] for d in range(2))
    ), "Expected_TCM_IV"

    # 12 kendala kapasitas deterministik; baris indeks 7 (pre-assembly D1)
    # digantikan oleh chance constraint berbasis skenario.
    for r in range(13):
        if r == 7:
            continue
        model += (
            pulp.lpSum(req_expected[r, i] * x[i] for i in range(12))
            <= resource_capacity[r],
            f"Resource_{r + 1}"
        )

    # Chance constraint VaR melalui SAA.
    for s in range(n_scenarios):
        model += (
            pulp.lpSum(float(T[s, j]) * x[j] for j in range(7))
            <= preassembly_capacity + float(big_m_s[s]) * v[s],
            f"Preassembly_D1_scenario_{s + 1}"
        )
    model += (
        pulp.lpSum(v[s] for s in range(n_scenarios)) <= allowed_violations,
        "Maximum_training_scenario_violations"
    )

    # Product linking dan batas atas volume penjualan.
    for i in range(12):
        model += x[i] <= sales_ub[i] * y[i], f"Product_upper_{i + 1}"

    # Implementasi switch lower-bound mengikuti struktur workbook V6:
    # MLFCP!B39:AF50 menerapkan x_j >= lower_bound_j * AK39 (bukan x_j >= LB*y_j).
    if switch_lower:
        for i in range(12):
            model += x[i] >= sales_lb[i], f"Product_lower_switch_{i + 1}"

    # Product-group linking: sum(y produk anggota) <= jumlah anggota * z_group.
    group_items = list(groups.values())
    for g, idx in enumerate(group_items):
        model += (
            pulp.lpSum(y[i] for i in idx) <= len(idx) * z[g],
            f"Group_link_{g + 1}"
        )

    # Jika AK51=1, workbook memaksa minimal satu produk di SETIAP grup,
    # dan minimal sejumlah produk total. Ini bukan sekadar sum(y) >= z_group.
    if switch_policy:
        model += (
            pulp.lpSum(y[i] for i in range(12)) >= min_products,
            "Minimum_number_of_products"
        )
        for g, idx in enumerate(group_items):
            model += (
                pulp.lpSum(y[i] for i in idx) >= 1,
                f"At_least_one_product_in_group_{g + 1}"
            )

    # Division linking mengikuti hierarki grup -> divisi pada workbook V6.
    for d, group_ids in enumerate([[0, 1, 2], [3, 4]]):
        model += (
            pulp.lpSum(z[g] for g in group_ids) <= len(group_ids) * w[d],
            f"Division_link_{d + 1}"
        )

    solver = pulp.HiGHS(msg=msg, timeLimit=time_limit, threads=1)
    t0 = time.perf_counter()
    status_code = model.solve(solver)
    elapsed = time.perf_counter() - t0
    status_name = "Optimal" if model.sol_status == pulp.LpSolutionOptimal else "Not proven optimal"

    if status_name != "Optimal":
        return {
            "alpha": alpha,
            "n_scenarios": n_scenarios,
            "status": status_name,
            "objective": np.nan,
            "x": None, "y": None, "z": None, "w": None,
            "scenario_violations": None,
            "max_violations": allowed_violations,
            "solve_seconds": elapsed,
            "model": model,
        }

    xv = np.array([pulp.value(x[i]) for i in range(12)], dtype=float)
    yv = np.array([pulp.value(y[i]) for i in range(12)], dtype=float)
    zv = np.array([pulp.value(z[g]) for g in range(5)], dtype=float)
    wv = np.array([pulp.value(w[d]) for d in range(2)], dtype=float)
    vv = np.array([pulp.value(v[s]) for s in range(n_scenarios)], dtype=float)

    return {
        "alpha": alpha,
        "n_scenarios": n_scenarios,
        "status": status_name,
        "objective": float(pulp.value(model.objective)),
        "x": xv, "y": yv, "z": zv, "w": wv,
        "scenario_violations": int(np.sum(np.rint(vv))),
        "max_violations": allowed_violations,
        "big_m_max": float(np.max(big_m_s)),
        "solve_seconds": elapsed,
        "model": model,
    }

# ------------------------------------------------------------
# 9. Validasi solusi dan interval kepercayaan peluang
# ------------------------------------------------------------
def clopper_pearson_lower(successes, n, confidence=VALIDATION_CONFIDENCE):
    """Batas bawah satu sisi Clopper-Pearson untuk peluang binomial."""
    if successes <= 0:
        return 0.0
    tail = 1.0 - confidence
    return float(beta_dist.ppf(tail, successes, n - successes + 1))


def expected_tcm_iv_from_x(x_vector):
    """Hitung ulang expected TCM IV dari x; company-wide fixed cost tidak dikurangkan."""
    x_vector = np.asarray(x_vector, dtype=float)
    y_vector = (x_vector > 1e-8).astype(float)
    z_vector = np.array(
        [1.0 if y_vector[idx].sum() > 0 else 0.0 for idx in groups.values()],
        dtype=float,
    )
    w_vector = np.array([
        1.0 if z_vector[:3].sum() > 0 else 0.0,
        1.0 if z_vector[3:].sum() > 0 else 0.0,
    ])
    return float(
        expected_unit_margin @ x_vector
        - fixed_product @ y_vector
        - fixed_group @ z_vector
        - fixed_division @ w_vector
    )


def validate_solution(result, validation_sample):
    if result["status"] != "Optimal" or result["x"] is None:
        raise RuntimeError(
            f"Tidak ada solusi optimal untuk alpha={result['alpha']:.0%}, "
            f"N={result['n_scenarios']}: {result['status']}"
        )

    xv, yv, zv, wv = result["x"], result["y"], result["z"], result["w"]
    tol = 1e-5

    # Pemeriksaan kapasitas deterministik.
    for r in range(13):
        if r == 7:
            continue
        lhs = float(np.dot(req_expected[r], xv))
        if lhs > resource_capacity[r] + tol:
            raise AssertionError(f"Kendala sumber daya {r + 1} dilanggar.")

    # Pemeriksaan variabel dan batas penjualan.
    if np.any(xv < -tol):
        raise AssertionError("Ada kuantitas produksi negatif.")
    if np.any(np.abs(xv - np.round(xv)) > tol):
        raise AssertionError("Variabel produksi tidak integer.")
    if np.any(xv > sales_ub * yv + tol):
        raise AssertionError("Kendala linking produk / upper bound dilanggar.")
    if switch_lower and np.any(xv < sales_lb - tol):
        raise AssertionError("Switch lower bound AK39 aktif tetapi batas bawah dilanggar.")

    # Pemeriksaan linking grup dan divisi.
    for g, idx in enumerate(groups.values()):
        if yv[idx].sum() > len(idx) * zv[g] + tol:
            raise AssertionError(f"Kendala linking grup {g + 1} dilanggar.")
        if switch_policy and yv[idx].sum() < 1 - tol:
            raise AssertionError(f"AK51 aktif tetapi grup {g + 1} kosong.")
    for d, idx in enumerate([[0, 1, 2], [3, 4]]):
        if zv[idx].sum() > len(idx) * wv[d] + tol:
            raise AssertionError(f"Kendala linking divisi {d + 1} dilanggar.")
    if switch_policy and yv.sum() < min_products - tol:
        raise AssertionError("Minimum jumlah produk tidak terpenuhi.")

    # Peluang feasible out-of-sample untuk chance constraint pre-assembly D1.
    usage = validation_sample @ xv[:7]
    feasible = usage <= resource_capacity[7] + 1e-9
    successes = int(np.sum(feasible))
    n_valid = int(len(feasible))
    p_hat = successes / n_valid
    lower = clopper_pearson_lower(successes, n_valid)

    objective_recomputed = expected_tcm_iv_from_x(xv)
    if not np.isclose(objective_recomputed, result["objective"], rtol=1e-7, atol=1e-4):
        raise AssertionError(
            "Objective PuLP tidak sama dengan hitung ulang expected TCM IV: "
            f"{result['objective']} vs {objective_recomputed}"
        )

    return {
        "Confidence level": result["alpha"],
        "Training scenarios": result["n_scenarios"],
        "Allowed training violations": result["max_violations"],
        "Actual training violations": result["scenario_violations"],
        "Expected TCM IV": result["objective"],
        "TCM IV recalculated": objective_recomputed,
        "Validation successes": successes,
        "Validation scenarios": n_valid,
        "Empirical probability feasible": p_hat,
        "Lower one-sided 95% confidence bound": lower,
        "Target probability": result["alpha"],
        "Point estimate meets target": bool(p_hat >= result["alpha"]),
        "95% lower bound confirms target": bool(lower >= result["alpha"]),
        "Mean pre-assembly usage": float(usage.mean()),
        "95th percentile usage": float(np.quantile(usage, 0.95)),
        "99th percentile usage": float(np.quantile(usage, 0.99)),
        "Pre-assembly capacity D1": float(resource_capacity[7]),
        "Solver time (seconds)": result["solve_seconds"],
        "Solver status": result["status"],
    }

# ------------------------------------------------------------

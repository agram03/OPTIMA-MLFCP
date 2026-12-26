import numpy as np
import pandas as pd
import pulp
import time
from pathlib import Path
from openpyxl import load_workbook
from scipy.stats import norm, triang, beta as beta_dist
DATA = Path(__file__).parent / "data"
xlsx_path = DATA / "MLFCP stochastic (V5).xlsx"
wb = load_workbook(xlsx_path, data_only=False)
ws_info = wb["Information"]
ws_m = wb["MLFCP"]
ws_market = wb["Market-Related Data"]
ws_res = wb["Resource-Related Data"]
ws_cost = wb["Product Cost Accounting"]
ws_cc = wb["Cost Center Accounting"]
products = [f"P{i}" for i in range(1, 13)]
group_names = ["G1", "G2", "G3", "G4", "G5"]
division_names = ["D1", "D2"]
groups = {
    "G1": [0, 1],
    "G2": [2, 3, 4],
    "G3": [5, 6],
    "G4": [7, 8, 9],
    "G5": [10, 11],
}
divisions = {"D1": [0, 1, 2, 3, 4, 5, 6], "D2": [7, 8, 9, 10, 11]}

dataset_choice = int(ws_m["AK2"].value)
assert dataset_choice in (1, 2), "MLFCP!AK2 harus 1 atau 2."
if dataset_choice != 1:
    raise ValueError(
        "Perbandingan sembilan skenario Table 9 artikel menggunakan Data Set 1. "
        "Ubah MLFCP!AK2 menjadi 1 sebelum menjalankan replikasi Table 9."
    )

switch_lower = int(ws_m["AK39"].value)
switch_policy = int(ws_m["AK51"].value)
assert int(ws_market["R15"].value) == 1, "R15 harus 1 (normal) sebagai konfigurasi awal workbook."
assert int(ws_cost["S18"].value) == 1, "S18 harus 1 (normal) sebagai konfigurasi awal workbook."

# Harga dasar Data Set 1.
sell_base = np.array(
    [float(ws_market.cell(3 + dataset_choice, c).value) for c in range(2, 14)],
    dtype=float,
)
purchase_base = np.array(
    [float(ws_cost.cell(r, 18).value) for r in range(6, 11)], dtype=float
)

# Faktor harga jual: row 11=a, row 12=c, row 13=b.
selling_factor_map = {
    "normal": np.array([ws_market.cell(r, 16).value for r in (11, 12, 13)], dtype=float),
    "optimistic": np.array([ws_market.cell(r, 17).value for r in (11, 12, 13)], dtype=float),
    "pessimistic": np.array([ws_market.cell(r, 18).value for r in (11, 12, 13)], dtype=float),
}

# Faktor harga pembelian: row 14=normal, row 15=optimistic, row 16=pessimistic.
# Hubungan optimistic/pessimistic pembelian terbalik dibanding sisi selling price.
purchase_factor_map = {
    "normal": np.array([ws_cost.cell(14, c).value for c in range(19, 22)], dtype=float),
    "optimistic": np.array([ws_cost.cell(15, c).value for c in range(19, 22)], dtype=float),
    "pessimistic": np.array([ws_cost.cell(16, c).value for c in range(19, 22)], dtype=float),
}

sell_a, sell_c, sell_b = [sell_base * f for f in selling_factor_map["normal"]]
purchase_a, purchase_c, purchase_b = [purchase_base * f for f in purchase_factor_map["normal"]]

# Selling price rank-correlation matrix: gunakan upper triangle numeric dari workbook.
sell_corr = np.eye(12, dtype=float)
for i in range(12):
    for j in range(i + 1, 12):
        value = ws_market.cell(21 + i, 2 + j).value
        if not isinstance(value, (int, float)):
            raise ValueError(
                f"Korelasi harga jual pada {ws_market.cell(21+i,2+j).coordinate} "
                "bukan angka. Buka workbook dan periksa matriks korelasi."
            )
        sell_corr[i, j] = sell_corr[j, i] = float(value)

# Purchase rank-correlation matrix: upper triangle X6:AB10.
purchase_corr = np.eye(5, dtype=float)
for i in range(5):
    for j in range(i + 1, 5):
        value = ws_cost.cell(6 + i, 24 + j).value
        if not isinstance(value, (int, float)):
            raise ValueError(
                f"Korelasi harga beli pada {ws_cost.cell(6+i,24+j).coordinate} bukan angka."
            )
        purchase_corr[i, j] = purchase_corr[j, i] = float(value)

resource_names = [ws_res.cell(r, 2).value for r in range(5, 18)]
A_resource = np.array(
    [[float(ws_res.cell(r, c).value or 0.0) for c in range(4, 16)] for r in range(5, 18)],
    dtype=float,
)
resource_capacity = np.array(
    [float(ws_res.cell(r, 16).value) for r in range(5, 18)], dtype=float
)
sales_ub = np.array([float(ws_market.cell(36, c).value) for c in range(2, 14)], dtype=float)
sales_lb = np.array([float(ws_market.cell(37, c).value) for c in range(2, 14)], dtype=float)
min_products = int(ws_market["A40"].value)

fixed = np.array(
    [float(ws_cc.cell(8 + dataset_choice, c).value) for c in range(2, 22)],
    dtype=float,
)
fixed_product = fixed[:12]
fixed_group = fixed[12:17]
fixed_division = fixed[17:19]
fixed_company = float(fixed[19])
alloc = np.array([float(ws_cc.cell(5, c).value) for c in range(2, 14)], dtype=float)
req = A_resource.copy()

assert A_resource.shape == (13, 12)
assert resource_capacity.shape == (13,)
assert len(sell_base) == 12 and len(purchase_base) == 5
assert np.all(sales_ub > 0) and np.all(sales_lb >= 0)
def spearman_to_gaussian(R_s):
    """Transformasi pairwise Spearman rho ke Gaussian-copula rho."""
    return 2.0 * np.sin(np.pi * np.asarray(R_s, dtype=float) / 6.0)


def validate_corr(R, name):
    R = np.asarray(R, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"{name}: matriks harus persegi.")
    if not np.allclose(R, R.T, atol=1e-10):
        raise ValueError(f"{name}: matriks tidak simetris.")
    if not np.allclose(np.diag(R), 1.0, atol=1e-10):
        raise ValueError(f"{name}: diagonal harus 1.")
    eig = np.linalg.eigvalsh(R)
    print(f"{name}: eigenvalue minimum={eig.min():.6f}")
    if eig.min() < -1e-8:
        raise ValueError(f"{name} tidak positive-semidefinite; jangan ubah matriks diam-diam.")
    return R


sell_corr_g = validate_corr(spearman_to_gaussian(sell_corr), "Korelasi laten selling")
purchase_corr_g = validate_corr(spearman_to_gaussian(purchase_corr), "Korelasi laten purchasing")

# Cholesky mensyaratkan positive definite; diagonal jitter kecil hanya untuk stabilitas numerik.
def correlation_cholesky(R, name):
    try:
        return np.linalg.cholesky(R)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{name} tidak positive definite untuk Cholesky.") from exc

L_sell = correlation_cholesky(sell_corr_g, "Korelasi laten selling")
L_purchase = correlation_cholesky(purchase_corr_g, "Korelasi laten purchasing")

# ------------------------------------------------------------
# 4. Simulasi triangular berkorelasi (Gaussian copula)
# ------------------------------------------------------------
def gaussian_copula_triangular(n, a, c, b, L, rng):
    a = np.asarray(a, dtype=float)
    c = np.asarray(c, dtype=float)
    b = np.asarray(b, dtype=float)
    if not (a.shape == c.shape == b.shape):
        raise ValueError("Parameter triangular a,c,b harus memiliki dimensi sama.")
    if np.any(a >= c) or np.any(c >= b):
        raise ValueError("Parameter triangular harus memenuhi a < c < b.")
    z = rng.standard_normal((n, len(a))) @ L.T
    u = np.clip(norm.cdf(z), 1e-10, 1 - 1e-10)
    out = np.empty_like(u)
    for j, (aa, cc, bb) in enumerate(zip(a, c, b)):
        shape = (cc - aa) / (bb - aa)
        out[:, j] = triang.ppf(u[:, j], c=shape, loc=aa, scale=bb - aa)
    return out


def sample_market_costs(n, seed, sell_params=None, purchase_params=None):
    rng = np.random.default_rng(seed)
    sa, sc, sb = sell_params or (sell_a, sell_c, sell_b)
    pa, pc, pb = purchase_params or (purchase_a, purchase_c, purchase_b)
    selling = gaussian_copula_triangular(n, sa, sc, sb, L_sell, rng)
    purchasing = gaussian_copula_triangular(n, pa, pc, pb, L_purchase, rng)
    return selling, purchasing
material_f_volume = np.array(
    [float(ws_cost.cell(33, c).value) for c in range(3, 15)], dtype=float
)
labor_rates = np.array(
    [float(ws_cost.cell(r, 2).value) for r in range(13, 19)], dtype=float
)
material_rate = np.array([alloc[0]] * 7 + [alloc[6]] * 5, dtype=float)
sales_rate = np.array([alloc[5]] * 7 + [alloc[11]] * 5, dtype=float)


def variable_cost_components(purchase_price):
    """Biaya variabel per unit. purchase_price = [B,C,D,E,F]."""
    pB, pC, pD, pE, pF = np.asarray(purchase_price, dtype=float)
    mat_A = np.zeros(12, dtype=float)  # sunk cost pada biaya variabel
    mat_B = pB * req[1, :]
    mat_C = pC * req[2, :]
    mat_D = pD * req[3, :]
    mat_E = pE * req[4, :]
    mat_F = pF * material_f_volume
    direct_material = mat_A + mat_B + mat_C + mat_D + mat_E + mat_F
    indirect_material = direct_material * material_rate
    direct_labor = sum(labor_rates[k] * req[7 + k, :] for k in range(6))

    indirect_machining = np.zeros(12)
    indirect_preassembly = np.zeros(12)
    indirect_assembly = np.zeros(12)
    indirect_finishing = np.zeros(12)
    # D1: produk P1-P7
    indirect_machining[:7] = alloc[1] * req[5, :7]
    indirect_preassembly[:7] = alloc[2] * req[7, :7]
    indirect_assembly[:7] = alloc[3] * req[9, :7]
    indirect_finishing[:7] = alloc[4] * req[11, :7]
    # D2: produk P8-P12
    indirect_machining[7:] = alloc[7] * req[6, 7:]
    indirect_preassembly[7:] = alloc[8] * req[8, 7:]
    indirect_assembly[7:] = alloc[9] * req[10, 7:]
    indirect_finishing[7:] = alloc[10] * req[12, 7:]
    indirect_manufacturing = (
        indirect_machining + indirect_preassembly + indirect_assembly + indirect_finishing
    )
    variable_production = direct_material + indirect_material + direct_labor + indirect_manufacturing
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
        "Indirect machining": indirect_machining,
        "Indirect pre-assembly": indirect_preassembly,
        "Indirect assembly": indirect_assembly,
        "Indirect finishing": indirect_finishing,
        "Indirect manufacturing (row 24)": indirect_manufacturing,
        "Variable production (row 25)": variable_production,
        "Indirect sales (row 26)": indirect_sales,
        "Total variable cost/unit (row 27)": total_variable,
    }


def variable_cost_per_unit(purchase_price):
    return variable_cost_components(purchase_price)["Total variable cost/unit (row 27)"]


def variable_cost_matrix(purchase_price_samples):
    """Versi vektor untuk N sampel harga pembelian x 12 produk."""
    pp = np.asarray(purchase_price_samples, dtype=float)
    if pp.ndim != 2 or pp.shape[1] != 5:
        raise ValueError("purchase_price_samples harus berdimensi N x 5.")
    pB, pC, pD, pE, pF = [pp[:, k:k + 1] for k in range(5)]
    dm = (
        pB * req[1][None, :] + pC * req[2][None, :]
        + pD * req[3][None, :] + pE * req[4][None, :]
        + pF * material_f_volume[None, :]
    )
    im = dm * material_rate[None, :]
    direct_labor_unit = sum(labor_rates[k] * req[7 + k] for k in range(6))
    oh = np.zeros(12)
    oh[:7] = (
        alloc[1] * req[5, :7] + alloc[2] * req[7, :7]
        + alloc[3] * req[9, :7] + alloc[4] * req[11, :7]
    )
    oh[7:] = (
        alloc[7] * req[6, 7:] + alloc[8] * req[8, 7:]
        + alloc[9] * req[10, 7:] + alloc[10] * req[12, 7:]
    )
    variable_production = dm + im + direct_labor_unit[None, :] + oh[None, :]
    return variable_production * (1.0 + sales_rate[None, :])

def solve_mlfcp(unit_margin, msg=False, time_limit=120):
    model = pulp.LpProblem("MLFCP_Stochastic_Expected_Value", pulp.LpMaximize)
    # Artikel memperbolehkan x >= 0 atau integer bila diperlukan; spreadsheet V5
    # menggunakan kuantitas kontinu pada formulasi Solver. y,z,w tetap biner.
    x = pulp.LpVariable.dicts("x", range(12), lowBound=0, cat="Continuous")
    y = pulp.LpVariable.dicts("y", range(12), cat="Binary")
    z = pulp.LpVariable.dicts("z", range(5), cat="Binary")
    w = pulp.LpVariable.dicts("w", range(2), cat="Binary")

    model += (
        pulp.lpSum(float(unit_margin[i]) * x[i] for i in range(12))
        - pulp.lpSum(float(fixed_product[i]) * y[i] for i in range(12))
        - pulp.lpSum(float(fixed_group[g]) * z[g] for g in range(5))
        - pulp.lpSum(float(fixed_division[d]) * w[d] for d in range(2))
    ), "Total_Contribution_Margin_IV"

    # Kendala 13 sumber daya.
    for r in range(13):
        model += (
            pulp.lpSum(float(A_resource[r, i]) * x[i] for i in range(12))
            <= float(resource_capacity[r]),
            f"Resource_{r + 1}",
        )

    # Linking produk dan batas atas penjualan.
    for i in range(12):
        model += x[i] <= float(sales_ub[i]) * y[i], f"Product_Upper_{i + 1}"
        # Pemetaan AK39 ke MLFCP!AI39:AI50: -x_j <= -LB_j * AK39.
        # Ini adalah batas bawah workbook yang berdiri sendiri, bukan LB*y.
        if switch_lower:
            model += x[i] >= float(sales_lb[i]), f"Product_Lower_Switch_{i + 1}"

    group_items = list(groups.values())
    for g, idx in enumerate(group_items):
        model += (
            pulp.lpSum(y[i] for i in idx) <= len(idx) * z[g],
            f"Group_Link_{g + 1}",
        )

    # Link grup ke divisi: D1 memuat G1-G3, D2 memuat G4-G5.
    for d, idx in enumerate([list(range(7)), list(range(7, 12))]):
        group_ids = [
            g for g, gi in enumerate(group_items)
            if set(gi).issubset(set(idx))
        ]
        model += (
            pulp.lpSum(z[g] for g in group_ids) <= len(group_ids) * w[d],
            f"Division_Link_{d + 1}",
        )

    # Switch AK51 mengaktifkan kebijakan variant diversity dari baris 51-56:
    # minimal jumlah produk dan sedikitnya satu produk pada SETIAP grup.
    # Tidak ada tambahan kendala LB_j*y_j di blok AK51.
    if switch_policy:
        model += pulp.lpSum(y[i] for i in range(12)) >= min_products, "Minimum_Products"
        for g, idx in enumerate(group_items):
            model += pulp.lpSum(y[i] for i in idx) >= 1, f"At_Least_One_Product_Group_{g + 1}"

    solver = pulp.HiGHS(msg=msg, timeLimit=time_limit, threads=1)
    status_code = model.solve(solver)
    status_name = "Optimal" if model.sol_status == pulp.LpSolutionOptimal else "Not proven optimal"
    if status_name != "Optimal":
        return {
            "status": status_name, "objective": np.nan,
            "x": None, "y": None, "z": None, "w": None, "model": model,
        }

    xv = np.array([pulp.value(x[i]) for i in range(12)], dtype=float)
    yv = np.array([pulp.value(y[i]) for i in range(12)], dtype=float)
    zv = np.array([pulp.value(z[g]) for g in range(5)], dtype=float)
    wv = np.array([pulp.value(w[d]) for d in range(2)], dtype=float)
    return {
        "status": status_name,
        "objective": float(pulp.value(model.objective)),
        "x": xv, "y": yv, "z": zv, "w": wv, "model": model,
    }

# ------------------------------------------------------------

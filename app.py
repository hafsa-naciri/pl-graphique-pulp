import itertools
import matplotlib.pyplot as plt
import numpy as np
import pulp
import streamlit as st

st.set_page_config(page_title="Résolution Graphique PL - PuLP", layout="wide")
st.title("Résolution Graphique d'un Programme Linéaire (2 variables) avec PuLP")

st.sidebar.header("1. Fonction Objectif (Z)")
sens = st.sidebar.selectbox("Type d'optimisation", ["Maximiser (Max)", "Minimiser (Min)"])
c1 = st.sidebar.number_input("Coefficient c1 (pour x1)", value=3.0, step=0.5)
c2 = st.sidebar.number_input("Coefficient c2 (pour x2)", value=5.0, step=0.5)

st.sidebar.header("2. Contraintes")
non_neg = st.sidebar.checkbox("Imposer x1 >= 0 et x2 >= 0", value=True)
nb_contraintes = st.sidebar.slider("Nombre de contraintes", min_value=1, max_value=6, value=3)

contraintes = []
for i in range(nb_contraintes):
    st.sidebar.markdown(f"**Contrainte {i+1}**")
    col1, col2, col3, col4 = st.sidebar.columns([1.2, 1.2, 1.1, 1.3])
    a1 = col1.number_input(f"a1_{i+1}", value=1.0 if i == 0 else (2.0 if i == 1 else 1.0), step=0.5, key=f"a1_{i}")
    a2 = col2.number_input(f"a2_{i+1}", value=1.0 if i == 0 else (1.0 if i == 1 else 2.0), step=0.5, key=f"a2_{i}")
    signe = col3.selectbox(f"Signe_{i+1}", ["<=", ">=", "="], key=f"s_{i}")
    rhs = col4.number_input(f"b_{i+1}", value=6.0 if i == 0 else (8.0 if i == 1 else 6.0), step=0.5, key=f"b_{i}")
    contraintes.append((a1, a2, signe, rhs))

# --- Résolution avec PuLP ---
prob_sense = pulp.LpMaximize if sens.startswith("Max") else pulp.LpMinimize
prob = pulp.LpProblem("PL_Graphique", prob_sense)

low_bound = 0.0 if non_neg else None
low_bound = 0.0 if low_bound is None else float(low_bound)
x1 = pulp.LpVariable("x1", lowBound=low_bound)
x2 = pulp.LpVariable("x2", lowBound=low_bound)

prob += c1 * x1 + c2 * x2, "Fonction_Objectif"

for idx, (a1, a2, signe, rhs) in enumerate(contraintes):
    expr = a1 * x1 + a2 * x2
    if signe == "<=":
        prob += expr <= rhs, f"C_{idx+1}"
    elif signe == ">=":
        prob += expr >= rhs, f"C_{idx+1}"
    else:
        prob += expr == rhs, f"C_{idx+1}"

status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
status_str = pulp.LpStatus[status]

# --- Calcul des points d'intersection des droites frontières ---
droites = [(a1, a2, rhs) for (a1, a2, _, rhs) in contraintes]
if non_neg:
    droites.append((1.0, 0.0, 0.0))  # x1 = 0
    droites.append((0.0, 1.0, 0.0))  # x2 = 0

candidats = []
for (d1, d2) in itertools.combinations(droites, 2):
    A = np.array([[d1[0], d1[1]], [d2[0], d2[1]]], dtype=float)
    B = np.array([d1[2], d2[2]], dtype=float)
    det = np.linalg.det(A)
    if abs(det) > 1e-9:
        pt = np.linalg.solve(A, B)
        if np.all(np.isfinite(pt)):
            candidats.append((float(pt[0]), float(pt[1])))

tol = 1e-6
points_realisables = []
for px, py in candidats:
    if non_neg and (px < -tol or py < -tol):
        continue
    ok = True
    for a1, a2, signe, rhs in contraintes:
        val = a1 * px + a2 * py
        if signe == "<=" and val > rhs + tol:
            ok = False
        elif signe == ">=" and val < rhs - tol:
            ok = False
        elif signe == "=" and abs(val - rhs) > tol:
            ok = False
    if ok:
        if not any(abs(px - qx) < 1e-5 and abs(py - qy) < 1e-5 for qx, qy in points_realisables):
            points_realisables.append((max(0.0, px) if non_neg else px, max(0.0, py) if non_neg else py))

# --- Affichage des résultats numériques ---
col_left, col_right = st.columns([1.1, 1.4])

with col_left:
    st.subheader("Résultat PuLP")
    st.write(f"**Statut :** `{status_str}`")
    if status_str == "Optimal":
        val_x1 = pulp.value(x1)
        val_x2 = pulp.value(x2)
        val_z = pulp.value(prob.objective)
        st.success(f"**Z* = {val_z:.4f}** pour **x1 = {val_x1:.4f}** et **x2 = {val_x2:.4f}**")
    else:
        st.warning("Aucune solution optimale finie trouvée (problème irréalisable ou non borné).")

    if points_realisables:
        st.subheader("Sommets / points candidats réalisables")
        rows = []
        for idx, (px, py) in enumerate(points_realisables, start=1):
            z_pt = c1 * px + c2 * py
            rows.append({"Point": f"S{idx}", "x1": round(px, 3), "x2": round(py, 3), "Z": round(z_pt, 3)})
        st.dataframe(rows, use_container_width=True)

# --- Tracé graphique ---
with col_right:
    st.subheader("Représentation Graphique")
    max_coord = 10.0
    if points_realisables:
        max_pts = max(max(abs(px), abs(py)) for px, py in points_realisables)
        max_coord = max(10.0, max_pts * 1.35)

    x_min = 0.0 if non_neg else -max_coord
    x_max = max_coord
    x_vals = np.linspace(x_min, x_max, 400)

    fig, ax = plt.subplots(figsize=(7, 5.5))

    gx, gy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(x_min, x_max, 250))
    mask = np.ones_like(gx, dtype=bool)
    if non_neg:
        mask &= (gx >= -tol) & (gy >= -tol)
    for a1, a2, signe, rhs in contraintes:
        lhs = a1 * gx + a2 * gy
        if signe == "<=":
            mask &= (lhs <= rhs + tol)
        elif signe == ">=":
            mask &= (lhs >= rhs - tol)
        else:
            mask &= (np.abs(lhs - rhs) <= 0.08)

    ax.contourf(gx, gy, mask.astype(int), levels=[0.5, 1.5], colors=["#90CAF9"], alpha=0.45)

    for idx, (a1, a2, signe, rhs) in enumerate(contraintes):
        label = f"C{idx+1}: {a1:g}x1 + {a2:g}x2 {signe} {rhs:g}"
        if abs(a2) > 1e-9:
            y_line = (rhs - a1 * x_vals) / a2
            ax.plot(x_vals, y_line, label=label, linewidth=1.8)
        elif abs(a1) > 1e-9:
            x_const = rhs / a1
            ax.axvline(x=x_const, label=label, linewidth=1.8)

    if status_str == "Optimal":
        val_x1 = pulp.value(x1)
        val_x2 = pulp.value(x2)
        val_z = pulp.value(prob.objective)
        if abs(c2) > 1e-9:
            z_line = (val_z - c1 * x_vals) / c2
            ax.plot(x_vals, z_line, linestyle="--", color="black", linewidth=1.5, label=f"Z* = {val_z:g}")
        elif abs(c1) > 1e-9:
            ax.axvline(x=val_z / c1, linestyle="--", color="black", linewidth=1.5, label=f"Z* = {val_z:g}")
        ax.scatter([val_x1], [val_x2], color="red", s=80, zorder=6, label="Optimum")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(x_min, x_max)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8)
    st.pyplot(fig)
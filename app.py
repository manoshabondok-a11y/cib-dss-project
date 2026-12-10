import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CIB DSS — Dynamic Decision Matrix & Decision Tree", layout="wide")

st.title("CIB Decision Support System")
st.caption("Dynamic DSS: Decision Matrix & Decision Tree (Multi-Option + Automatic Do Nothing)")

st.header("1. Problem Definition")
col1, col2 = st.columns(2)
with col1:
    company_name = st.text_input("Organization / Company", value="Commercial International Bank (CIB)")
with col2:
    problem_desc = st.text_input(
        "Business Problem",
        value="Evaluate alternatives using Decision Matrix and Decision Tree",
    )

tab1, tab2 = st.tabs(["1) Decision Matrix (Dynamic)", "2) Decision Tree (Dynamic + Tree Diagram)"])

with tab1:
    st.subheader("Dynamic Decision Matrix Setup")

    c_num1, c_num2 = st.columns(2)
    num_alts = c_num1.number_input("Number of Alternatives", min_value=2, max_value=10, value=4, step=1)
    num_crits = c_num2.number_input("Number of Criteria", min_value=1, max_value=10, value=3, step=1)

    default_alt_names = ["Mall", "Compound", "Business Hub", "University Area"]
    default_crit_names = ["Cost Suitability", "Customer Traffic", "Accessibility"]
    default_w_vals = [5, 4, 3]
    default_scores_3x4 = [
        [4, 5, 5],
        [2, 2, 4],
        [3, 2, 4],
        [5, 4, 3],
    ]

    st.markdown("**Alternative Names**")
    alt_cols = st.columns(min(int(num_alts), 5))
    alternatives = []
    for i in range(int(num_alts)):
        fallback_alt = default_alt_names[i] if i < len(default_alt_names) else f"Option {i + 1}"
        col_box = alt_cols[i % len(alt_cols)]
        alternatives.append(col_box.text_input(f"Alternative {i + 1}", value=fallback_alt, key=f"alt_name_{i}"))

    st.markdown("**Criteria Names & Weights**")
    criteria = []
    weights = []
    for j in range(int(num_crits)):
        c_pair = st.columns([2, 1])
        fallback_crit = default_crit_names[j] if j < len(default_crit_names) else f"Criterion {j + 1}"
        fallback_w = default_w_vals[j] if j < len(default_w_vals) else 3
        crit_name = c_pair[0].text_input(f"Criterion {j + 1} Name", value=fallback_crit, key=f"crit_name_{j}")
        w_val = c_pair[1].number_input(f"Weight {j + 1}", min_value=0.0, value=float(fallback_w), step=1.0, key=f"crit_w_{j}")
        criteria.append(crit_name)
        weights.append(w_val)

    st.markdown("**Scores Matrix (Edit cells directly)**")
    init_rows = []
    for i in range(int(num_alts)):
        row = []
        for j in range(int(num_crits)):
            if i < len(default_scores_3x4) and j < len(default_scores_3x4[i]):
                row.append(float(default_scores_3x4[i][j]))
            else:
                row.append(3.0)
        init_rows.append(row)

    matrix_df = pd.DataFrame(init_rows, index=alternatives, columns=criteria)
    edited_dm = st.data_editor(matrix_df, num_rows="fixed", width="stretch", key="dm_dynamic_editor")

    if st.button("Calculate Decision Matrix", type="primary", key="btn_dm_dynamic"):
        w_arr = np.array(weights, dtype=float)
        s_arr = edited_dm.to_numpy(dtype=float)

        weighted_cols = {
            f"{criteria[j]} (x{w_arr[j]:g})": s_arr[:, j] * w_arr[j]
            for j in range(len(criteria))
        }
        result_dm = pd.DataFrame(weighted_cols, index=edited_dm.index)
        totals = s_arr @ w_arr
        result_dm["TOTAL"] = totals
        result_dm["Rank"] = pd.Series(totals, index=edited_dm.index).rank(ascending=False, method="min").astype(int)
        result_dm = result_dm.sort_values(by="TOTAL", ascending=False)

        st.subheader("Decision Matrix Results")
        st.dataframe(result_dm, width="stretch")
        st.success(f"Best Alternative: **{result_dm.index[0]}** with TOTAL = **{result_dm['TOTAL'].iloc[0]:g}**")

        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.bar(result_dm.index, result_dm["TOTAL"], color="#1f77b4")
        ax.set_title(f"{company_name} — Decision Matrix Totals")
        ax.set_ylabel("Total Score")
        plt.xticks(rotation=15)
        st.pyplot(fig)

with tab2:
    st.subheader("Dynamic Decision Tree Setup")
    st.caption("Note: 'Do Nothing' (Cost = 0, Net Gain = 0) is automatically included in the final comparison.")

    num_opts = st.number_input("Number of Active Options (excluding Do Nothing)", min_value=1, max_value=4, value=2, step=1)

    default_opts = [
        {"name": "Option 1: Open a New Branch", "cost": 400000, "p_high": 0.7, "p_low": 0.3, "r_high": 950000, "r_low": 500000},
        {"name": "Option 2: Launch Digital / Mobile Kiosk Service", "cost": 250000, "p_high": 0.5, "p_low": 0.5, "r_high": 800000, "r_low": 400000},
    ]

    options_data = []
    for idx in range(int(num_opts)):
        preset = default_opts[idx] if idx < len(default_opts) else {
            "name": f"Option {idx + 1}",
            "cost": 200000,
            "p_high": 0.6,
            "p_low": 0.4,
            "r_high": 700000,
            "r_low": 300000,
        }
        st.markdown(f"**Option {idx + 1}**")
        opt_name = st.text_input(f"Option {idx + 1} Name", value=preset["name"], key=f"opt_name_{idx}")
        c1, c2, c3, c4, c5 = st.columns(5)
        cost_val = c1.number_input(f"Opt {idx + 1} Cost", value=float(preset["cost"]), step=10000.0, key=f"opt_cost_{idx}")
        p_high = c2.number_input(f"Opt {idx + 1} Prob High", min_value=0.0, max_value=1.0, value=float(preset["p_high"]), step=0.05, key=f"opt_ph_{idx}")
        p_low = c3.number_input(f"Opt {idx + 1} Prob Low", min_value=0.0, max_value=1.0, value=float(preset["p_low"]), step=0.05, key=f"opt_pl_{idx}")
        r_high = c4.number_input(f"Opt {idx + 1} High Result", value=float(preset["r_high"]), step=10000.0, key=f"opt_rh_{idx}")
        r_low = c5.number_input(f"Opt {idx + 1} Low Result", value=float(preset["r_low"]), step=10000.0, key=f"opt_rl_{idx}")

        ev_val = (p_high * r_high) + (p_low * r_low)
        net_val = ev_val - cost_val
        options_data.append({
            "Option": opt_name,
            "Cost": cost_val,
            "Expected Value (EV)": ev_val,
            "Net Gain (EV - Cost)": net_val,
            "p_high": p_high,
            "p_low": p_low,
            "r_high": r_high,
            "r_low": r_low,
        })

    if st.button("Calculate Decision Tree", type="primary", key="btn_dt_dynamic"):
        full_results = []
        for opt in options_data:
            full_results.append({
                "Option": opt["Option"],
                "Cost": opt["Cost"],
                "Expected Value (EV)": opt["Expected Value (EV)"],
                "Net Gain (EV - Cost)": opt["Net Gain (EV - Cost)"],
            })
        full_results.append({
            "Option": "Do Nothing (Baseline)",
            "Cost": 0.0,
            "Expected Value (EV)": 0.0,
            "Net Gain (EV - Cost)": 0.0,
        })

        dt_df = pd.DataFrame(full_results).set_index("Option")
        dt_df["Rank"] = dt_df["Net Gain (EV - Cost)"].rank(ascending=False, method="min").astype(int)
        dt_df = dt_df.sort_values(by="Net Gain (EV - Cost)", ascending=False)

        st.subheader("Decision Tree Results")
        st.dataframe(dt_df, width="stretch")
        best_opt = dt_df.index[0]
        st.success(
            f"Best Option (Decision Tree): **{best_opt}** with Net Gain = **{dt_df['Net Gain (EV - Cost)'].iloc[0]:,.0f} EGP**"
        )

        chart_col1, chart_col2 = st.columns([1.55, 1.0])

        with chart_col1:
            st.markdown("**Visual Decision Tree Diagram**")
            total_branches = len(options_data) + 1
            fig_height = max(6.5, total_branches * 2.1)
            fig_tree, ax_tree = plt.subplots(figsize=(10.5, fig_height))

            y_top = (total_branches - 1) * 2.2
            y_bottom = -1.2
            ax_tree.set_xlim(0.2, 12.2)
            ax_tree.set_ylim(y_bottom, y_top + 1.4)
            ax_tree.axis("off")

            root_x = 1.1
            chance_x = 5.4
            outcome_x = 8.4
            summary_x = 9.9
            root_y = (y_top + (-0.4)) / 2.0

            # Root Decision Node
            ax_tree.plot(root_x, root_y, "s", markersize=20, color="#1f77b4", zorder=4)
            ax_tree.text(root_x, root_y, "1", color="white", ha="center", va="center", fontweight="bold", fontsize=10, zorder=5)
            ax_tree.text(root_x, root_y - 0.55, "Decision\nNode", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#222222")

            for i, opt in enumerate(options_data):
                y_pos = y_top - (i * 2.2)
                y_high = y_pos + 0.55
                y_low = y_pos - 0.55

                # Line from root to chance node
                ax_tree.plot([root_x, chance_x], [root_y, y_pos], color="#495057", lw=2, zorder=1)

                # Chance node
                ax_tree.plot(chance_x, y_pos, "o", markersize=17, color="#ff7f0e", zorder=4)
                ax_tree.text(chance_x, y_pos, str(i + 2), color="white", ha="center", va="center", fontweight="bold", fontsize=10, zorder=5)

                # Option label & cost placed cleanly along the branch without colliding
                mid_x = (root_x + chance_x) / 2.0
                mid_y = (root_y + y_pos) / 2.0
                y_offset = 0.28 if y_pos >= root_y else -0.28
                va_align = "bottom" if y_pos >= root_y else "top"

                label_txt = f"{opt['Option']}\n(Cost: {opt['Cost']:,.0f} EGP)"
                ax_tree.text(
                    mid_x,
                    mid_y + y_offset,
                    label_txt,
                    ha="center",
                    va=va_align,
                    fontsize=8,
                    fontweight="bold",
                    color="#111111",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#dee2e6", alpha=0.95),
                    zorder=3,
                )

                # Branches from chance node to outcomes
                ax_tree.plot([chance_x, outcome_x], [y_pos, y_high], color="#343a40", lw=1.6, zorder=1)
                ax_tree.plot([chance_x, outcome_x], [y_pos, y_low], color="#343a40", lw=1.6, zorder=1)

                # High & Low probability labels
                prob_x = (chance_x + outcome_x) / 2.0
                ax_tree.text(prob_x, ((y_pos + y_high) / 2.0) + 0.14, f"High (p={opt['p_high']:g})", ha="center", va="bottom", fontsize=7.8, color="#212529")
                ax_tree.text(prob_x, ((y_pos + y_low) / 2.0) - 0.14, f"Low (p={opt['p_low']:g})", ha="center", va="top", fontsize=7.8, color="#212529")

                # Outcome values
                ax_tree.text(outcome_x + 0.12, y_high, f"{opt['r_high']:,.0f} EGP", ha="left", va="center", fontsize=8, fontweight="bold", color="#111111")
                ax_tree.text(outcome_x + 0.12, y_low, f"{opt['r_low']:,.0f} EGP", ha="left", va="center", fontsize=8, fontweight="bold", color="#111111")

                # EV & Net Gain summary box
                is_best = opt["Option"] == best_opt
                box_color = "#d4edda" if is_best else "#f8f9fa"
                edge_color = "#28a745" if is_best else "#adb5bd"
                text_color = "#155724" if is_best else "#212529"
                summary_txt = f"EV: {opt['Expected Value (EV)']:,.0f}\nNet Gain: {opt['Net Gain (EV - Cost)']:,.0f}"
                ax_tree.text(
                    summary_x,
                    y_pos,
                    summary_txt,
                    ha="left",
                    va="center",
                    fontsize=7.8,
                    fontweight="bold" if is_best else "normal",
                    color=text_color,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=box_color, edgecolor=edge_color, lw=1.4 if is_best else 1.0),
                    zorder=3,
                )

            # Baseline Branch: Do Nothing
            y_base = -0.45
            ax_tree.plot([root_x, outcome_x], [root_y, y_base], color="#6c757d", lw=1.6, linestyle="--", zorder=1)
            ax_tree.text(
                (root_x + outcome_x) / 2.0,
                ((root_y + y_base) / 2.0) - 0.25,
                "Do Nothing (Cost: 0 EGP)",
                ha="center",
                va="top",
                fontsize=7.8,
                color="#495057",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#e9ecef"),
                zorder=3,
            )

            is_best_base = best_opt == "Do Nothing (Baseline)"
            ax_tree.text(
                summary_x,
                y_base,
                "EV: 0\nNet Gain: 0 EGP",
                ha="left",
                va="center",
                fontsize=7.8,
                fontweight="bold" if is_best_base else "normal",
                color="#155724" if is_best_base else "#495057",
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor="#d4edda" if is_best_base else "#e9ecef",
                    edgecolor="#28a745" if is_best_base else "#ced4da",
                    lw=1.4 if is_best_base else 1.0,
                ),
                zorder=3,
            )

            ax_tree.set_title(f"{company_name} — Decision Tree Model Structure", fontsize=11, fontweight="bold", pad=12)
            plt.tight_layout()
            st.pyplot(fig_tree)

        with chart_col2:
            st.markdown("**Comparison Chart (Net Gain)**")
            fig2, ax2 = plt.subplots(figsize=(5, 5))
            colors = ["#28a745" if idx == best_opt else "#17a2b8" for idx in dt_df.index]
            ax2.barh(dt_df.index, dt_df["Net Gain (EV - Cost)"], color=colors)
            ax2.set_title("Net Gain Comparison (EGP)")
            ax2.set_xlabel("Net Gain (EGP)")
            plt.tight_layout()
            st.pyplot(fig2)
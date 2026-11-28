import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REGIME_STYLES = {
    ("none", False):     {"label": "Native",             "color": "#2b5c8f", "ls": "--", "marker": "o"},
    ("rho", False):      {"label": r"Rho $\tau=1$",      "color": "#1b9e77", "ls": "--", "marker": "s"},
    ("rho_tau0", False): {"label": r"Rho $\tau=0$",      "color": "#7570b3", "ls": ":",  "marker": "P"},
    ("none", True):      {"label": "Native (Wind)",      "color": "#d95f02", "ls": "-",  "marker": "^"},
    ("rho", True):       {"label": r"Rho $\tau=1$ (Wind)", "color": "#b2182b", "ls": "-",  "marker": "D"},
    ("rho_tau0", True):  {"label": r"Rho $\tau=0$ (Wind)", "color": "#e7298a", "ls": "-.", "marker": "X"},
}

PRETTY_SUBFORMULAS = {
    "fail_phi_c (collision)": r"$\varphi_c$ (Collision)",
    "fail_phi_vm (v_max)": r"$\varphi_{v_m}$ ($v_{\max}$)",
    "fail_phi_sd (dist_band)": r"$\varphi_{s_d}$ (Dist. Band)",
    "fail_phi_sv (tan_speed)": r"$\varphi_{s_v}$ (Tang. Speed)",
}

METRIC_LABELS = {
    "pass_rate": "Pass Rate [0, 1]",
    "return_mean": "Native Return",
    "rho_mean": r"Robustness ($\rho$)",
}


def get_active_styles(trained: str, include_tau0: bool = True) -> dict:
    styles = REGIME_STYLES
    if not include_tau0:
        styles = {k: v for k, v in styles.items() if k[0] != "rho_tau0"}
    if trained == "wind":
        return {k: v for k, v in styles.items() if k[1] is True}
    if trained == "no_wind":
        return {k: v for k, v in styles.items() if k[1] is False}
    return styles


def load_stresstest_results(
    root_dir: str,
    mode_filter: str | None = None,
    mode_override: str | None = None,
) -> pd.DataFrame:
    pattern = os.path.join(root_dir, "seed_*", "*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No JSON files found matching {pattern}")

    rows = []
    for path in files:
        fname = os.path.basename(path)
        wind_trained = "nowindtrained" not in fname

        with open(path, "r") as f:
            data = json.load(f)

        cfg = data["config"]
        mode = cfg["REWARD_MODE"]
        if mode_filter is not None and mode != mode_filter:
            continue

        info = data["history"][0]
        row = {
            "seed": cfg["SEED"],
            "mode": mode_override if mode_override is not None else mode,
            "wind_trained": wind_trained,
            "n_agents": cfg["NUM_AGENTS"],
            "tau_flock": cfg.get("TAU_FLOCK", 1),
            "wind_strength": cfg["WIND_STRENGTH"],
            "wind_gust": cfg["WIND_GUST_STRENGTH"],
            "pass_rate": info["pass_rate"],
            "return_mean": info["return_mean"],
            "rho_mean": info["rho_mean"],
        }
        for k, v in info.get("sub_fail_rate", {}).items():
            row[f"fail_{k}"] = v
        rows.append(row)

    return pd.DataFrame(rows)


def print_config_summary(df_tau: pd.DataFrame, base_tau: int, styles: dict = REGIME_STYLES):
    """Prints mean ± std across seeds for pass_rate, return_mean, and rho_mean at each config setting."""
    active_keys = set(styles.keys())
    df_filtered = df_tau[df_tau.apply(lambda r: (r["mode"], r["wind_trained"]) in active_keys, axis=1)].copy()
    df_filtered["policy"] = df_filtered.apply(
        lambda r: styles[(r["mode"], r["wind_trained"])]["label"].replace("$", "").replace(r"\tau", "τ"),
        axis=1,
    )

    group_cols = ["n_agents", "wind_strength", "wind_gust", "policy"]
    agg = (
        df_filtered.groupby(group_cols, sort=True)
        .agg(
            seeds=("seed", "count"),
            pass_mean=("pass_rate", "mean"),
            pass_std=("pass_rate", "std"),
            ret_mean=("return_mean", "mean"),
            ret_std=("return_mean", "std"),
            rho_mean=("rho_mean", "mean"),
            rho_std=("rho_mean", "std"),
        )
        .reset_index()
    )

    print(f"\n==================== Stress-Test Summary (Eval τ = {base_tau}) ====================")
    header = (
        f"{'N':>3} | {'Wind':>5} | {'Gust':>5} | {'Policy':<18} | {'Seeds':>5} | "
        f"{'Pass Rate':>15} | {'Native Return':>17} | {'Robustness (ρ)':>17}"
    )
    print(header)
    print("-" * len(header))

    prev_cfg = None
    for _, row in agg.iterrows():
        cur_cfg = (row["n_agents"], row["wind_strength"], row["wind_gust"])
        if prev_cfg is not None and cur_cfg != prev_cfg:
            print("-" * len(header))
        prev_cfg = cur_cfg

        pass_str = f"{row['pass_mean']:.3f} ± {row['pass_std']:.3f}"
        ret_str = f"{row['ret_mean']:6.2f} ± {row['ret_std']:.2f}"
        rho_str = f"{row['rho_mean']:6.3f} ± {row['rho_std']:.3f}"

        print(
            f"{int(row['n_agents']):>3} | {row['wind_strength']:>5.2f} | {row['wind_gust']:>5.2f} | "
            f"{row['policy']:<18} | {int(row['seeds']):>5} | {pass_str:>15} | {ret_str:>17} | {rho_str:>17}"
        )
    print("=" * len(header) + "\n")


def _oat_slices(df_tau: pd.DataFrame, base_n: int, base_wind: float, base_gust: float):
    """Returns the 3 OAT slices: (swept_col, xlabel, subtitle, sliced_df)."""
    return [
        (
            "n_agents",
            "Swarm Size (N Agents)",
            f"Fixed: Wind={base_wind}, Gust={base_gust}",
            df_tau[np.isclose(df_tau["wind_strength"], base_wind) & np.isclose(df_tau["wind_gust"], base_gust)],
        ),
        (
            "wind_strength",
            "Wind Strength",
            f"Fixed: N={base_n}, Gust={base_gust}",
            df_tau[(df_tau["n_agents"] == base_n) & np.isclose(df_tau["wind_gust"], base_gust)],
        ),
        (
            "wind_gust",
            "Wind Gust Strength",
            f"Fixed: N={base_n}, Wind={base_wind}",
            df_tau[(df_tau["n_agents"] == base_n) & np.isclose(df_tau["wind_strength"], base_wind)],
        ),
    ]


def plot_oat_metric(
    df_tau: pd.DataFrame,
    metric: str,
    save_path: str,
    base_n: int,
    base_wind: float,
    base_gust: float,
    base_tau: int,
    styles: dict = REGIME_STYLES,
):
    """1x3 OAT plot for a single scalar metric (pass_rate, return_mean, or rho_mean)."""
    slices = _oat_slices(df_tau, base_n, base_wind, base_gust)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharey=True, constrained_layout=True)

    for ax, (col, xlabel, subtitle, sliced) in zip(axes, slices):
        x_vals = sorted(sliced[col].unique())
        for (mode, wt), style in styles.items():
            sub = sliced[(sliced["mode"] == mode) & (sliced["wind_trained"] == wt)]
            if sub.empty:
                continue
            stats = sub.groupby(col)[metric].agg(["mean", "std"]).reindex(x_vals)
            y, e = stats["mean"].values, stats["std"].values

            ax.plot(
                x_vals, y,
                label=style["label"],
                color=style["color"],
                linestyle=style["ls"],
                marker=style["marker"],
                linewidth=2.5,
                markersize=8,
            )
            ax.fill_between(x_vals, y - e, y + e, color=style["color"], alpha=0.14)

        ax.set_title(subtitle, fontsize=14.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=15, fontweight="bold")
        ax.set_xticks(x_vals)
        ax.grid(True, alpha=0.35)
        ax.tick_params(labelsize=13)

    axes[0].set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=16, fontweight="bold")
    if metric == "pass_rate":
        axes[0].set_ylim(-0.02, 1.05)
    axes[-1].legend(loc="best", fontsize=13.5, frameon=True)
    fig.suptitle(
        f"One-at-a-Time Effects: {METRIC_LABELS.get(metric, metric)} (Eval τ = {base_tau}, Mean ± Seed Std)",
        fontsize=17.5,
        fontweight="bold",
    )
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


def plot_oat_subformulas(
    df_tau: pd.DataFrame,
    save_path: str,
    base_n: int,
    base_wind: float,
    base_gust: float,
    base_tau: int,
    styles: dict = REGIME_STYLES,
):
    """3x3 grid comparing sub-formula failure rates (excluding v_max) under OAT sweeps.
    Rows = swept factor (N Agents, Wind Strength, Wind Gust), Cols = sub-formulas.
    """
    fail_cols = [
        c for c in df_tau.columns
        if c.startswith("fail_") and "phi_vm" not in c
    ]
    if not fail_cols:
        print("No sub_fail_rate columns found; skipping sub-formula plot.")
        return

    slices = _oat_slices(df_tau, base_n, base_wind, base_gust)
    fig, axes = plt.subplots(
        len(slices), len(fail_cols),
        figsize=(5.0 * len(fail_cols), 4.0 * len(slices)),
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )

    for r, (col, xlabel, subtitle, sliced) in enumerate(slices):
        x_vals = sorted(sliced[col].unique())
        for c, fcol in enumerate(fail_cols):
            ax = axes[r, c]
            for (mode, wt), style in styles.items():
                sub = sliced[(sliced["mode"] == mode) & (sliced["wind_trained"] == wt)]
                if sub.empty:
                    continue
                stats = sub.groupby(col)[fcol].agg(["mean", "std"]).reindex(x_vals)
                y, e = stats["mean"].values, stats["std"].values

                ax.plot(
                    x_vals, y,
                    label=style["label"],
                    color=style["color"],
                    linestyle=style["ls"],
                    marker=style["marker"],
                    linewidth=2.3,
                    markersize=7.5,
                )
                ax.fill_between(
                    x_vals,
                    np.clip(y - e, 0.0, 1.0),
                    np.clip(y + e, 0.0, 1.0),
                    color=style["color"],
                    alpha=0.14,
                )

            if r == 0:
                ax.set_title(PRETTY_SUBFORMULAS.get(fcol, fcol.replace("fail_", "")), fontsize=15.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{subtitle}\n\nFailure Rate [0, 1]", fontsize=13.5, fontweight="bold")
            ax.set_xlabel(xlabel, fontsize=14, fontweight="bold")
            ax.set_xticks(x_vals)
            ax.set_ylim(-0.02, 1.05)
            ax.grid(True, alpha=0.35)
            ax.tick_params(labelsize=12.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=min(len(handles), 3),
        fontsize=14,
        frameon=True,
    )
    fig.suptitle(
        f"One-at-a-Time Sub-Formula Violations (Eval τ = {base_tau}, Mean ± Seed Std)",
        fontsize=18,
        fontweight="bold",
        y=1.08,
    )
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="One-at-a-Time (OAT) stress-test plots")
    p.add_argument("--results", default="results/flocking", help="RESULTS_DIR of the tau=1 flocking runs")
    p.add_argument(
        "--mdp-results",
        default="results/MDP_flocking",
        help="RESULTS_DIR of the tau=0 (MDP) flocking runs (only rho policies are loaded; pass '' to skip)",
    )
    p.add_argument("--base-n", type=int, default=3, help="Default swarm size")
    p.add_argument("--base-wind", type=float, default=0.17, help="Default wind strength")
    p.add_argument("--base-gust", type=float, default=0.17, help="Default wind gust strength")
    p.add_argument("--base-tau", type=int, default=1, help="Fixed evaluation tau_flock value")
    p.add_argument(
        "--trained",
        choices=["both", "wind", "no_wind"],
        default="both",
        help="Which trained policies to plot (default: both)",
    )
    a = p.parse_args()

    dfs = [load_stresstest_results(os.path.join(a.results, "stresstest"))]
    include_tau0 = False
    if a.mdp_results:
        mdp_dir = os.path.join(a.mdp_results, "stresstest")
        if os.path.isdir(mdp_dir):
            mdp_df = load_stresstest_results(mdp_dir, mode_filter="rho", mode_override="rho_tau0")
            if not mdp_df.empty:
                dfs.append(mdp_df)
                include_tau0 = True
        else:
            print(f"[Warning] MDP stresstest dir not found at {mdp_dir}; skipping tau=0 policy.")

    raw_df = pd.concat(dfs, ignore_index=True)
    df_tau = raw_df[raw_df["tau_flock"] == a.base_tau].copy()
    if df_tau.empty:
        raise ValueError(f"No stress-test results found with tau_flock == {a.base_tau}")

    styles = get_active_styles(a.trained, include_tau0=include_tau0)
    suffix = "" if a.trained == "both" else f"_{a.trained}"
    out_dir = os.path.join(a.results, "comparison", f"stresstest_oat{suffix}")
    os.makedirs(out_dir, exist_ok=True)

    print_config_summary(df_tau, base_tau=a.base_tau, styles=styles)

    for metric in ["pass_rate", "return_mean", "rho_mean"]:
        plot_oat_metric(
            df_tau,
            metric=metric,
            save_path=os.path.join(out_dir, f"oat_{metric}.png"),
            base_n=a.base_n,
            base_wind=a.base_wind,
            base_gust=a.base_gust,
            base_tau=a.base_tau,
            styles=styles,
        )

    plot_oat_subformulas(
        df_tau,
        save_path=os.path.join(out_dir, "oat_subformulas.png"),
        base_n=a.base_n,
        base_wind=a.base_wind,
        base_gust=a.base_gust,
        base_tau=a.base_tau,
        styles=styles,
    )
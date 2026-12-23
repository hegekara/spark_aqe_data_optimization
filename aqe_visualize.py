from __future__ import annotations

import base64
import glob
import html
import math
import os
import re
import time
import traceback
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#9a9a9a"
TEXT = "#191919"
FAIL = 9000.0
PHASE_BOUNDARY = 20

ALGO_COLOR = {"RF": PALETTE[0], "ET": PALETTE[1], "GBRT": PALETTE[2], "GP": PALETTE[3],
              "Optuna (TPE)": PALETTE[4], "TPE": PALETTE[4], "RANDOM": PALETTE[6]}
ARM_ORDER = ["ORIG", "A0_twophase_k0.01_rerun", "A1_singlephase_k2.0", "A2_switch15_k0.01",
             "A3_switch25_k0.01", "A4_twophase_k0.5", "A5_twophase_k1.0"]
ARM_COLOR = {"ORIG": GREY, "A0_twophase_k0.01_rerun": PALETTE[0], "A1_singlephase_k2.0": PALETTE[1],
             "A2_switch15_k0.01": PALETTE[2], "A3_switch25_k0.01": PALETTE[3],
             "A4_twophase_k0.5": PALETTE[4], "A5_twophase_k1.0": PALETTE[6]}
ARM_LABEL = {"ORIG": "Original runs (two-phase)", "A0_twophase_k0.01_rerun": "Two-phase, κ 2.0→0.01 (re-run)",
             "A1_singlephase_k2.0": "Single-phase, κ = 2.0", "A2_switch15_k0.01": "Switch at trial 15",
             "A3_switch25_k0.01": "Switch at trial 25", "A4_twophase_k0.5": "Two-phase, κ 2.0→0.5",
             "A5_twophase_k1.0": "Two-phase, κ 2.0→1.0"}
ARM_SHORT = {"ORIG": "Original", "A0_twophase_k0.01_rerun": "Two-phase\n(re-run)", "A1_singlephase_k2.0": "Single-\nphase",
             "A2_switch15_k0.01": "Switch\n@15", "A3_switch25_k0.01": "Switch\n@25", "A4_twophase_k0.5": "κ_local\n0.5",
             "A5_twophase_k1.0": "κ_local\n1.0"}

PAPER_BEST = {"best_RF": 14.678, "best_ET": 14.741, "best_GBRT": 14.158, "best_GP": 15.468, "best_TPE": 14.380}
OLD_BASELINE = (15.0, 19.78)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5,
    "axes.edgecolor": "#9a9a9a", "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": "#444444", "ytick.color": "#444444",
    "legend.frameon": False, "legend.fontsize": 8,
})

_REPORT: List[dict] = []
_OUT = "."


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _save(fig, name, section, title, caption=""):
    os.makedirs(_OUT, exist_ok=True)
    p = os.path.join(_OUT, name)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    _REPORT.append({"section": section, "title": title, "img": p, "caption": caption})
    _log(f"  sekil -> {name}")


def _table(df: pd.DataFrame, section, title, caption="", name=None):
    if df is None or df.empty:
        return
    if name:
        df.to_csv(os.path.join(_OUT, name), index=False)
    _REPORT.append({"section": section, "title": title, "table": df, "caption": caption})


def _safe(fn):
    def w(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:
            _log(f"  [ATLANDI] {fn.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=1)
            return None
    w.__name__ = fn.__name__
    return w


def _read(path) -> Optional[pd.DataFrame]:
    if path and os.path.exists(path):
        d = pd.read_csv(path)
        return d if len(d) else None
    return None


def _num(d, cols):
    for c in cols:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def _ok(d):
    return d[pd.to_numeric(d["efficiency_score"], errors="coerce") < FAIL].copy()


def _truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def _t_ci(x):
    from scipy import stats
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return (x.mean() - h, x.mean() + h)


def _boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return (np.quantile(m, 0.025), np.quantile(m, 0.975))


def _jitter(n, width=0.16):
    return np.linspace(-width, width, n) if n > 1 else np.zeros(n)


def _cfg_color(name, i):
    if str(name).startswith("default"):
        return GREY
    for k, c in [("RF", ALGO_COLOR["RF"]), ("ET", ALGO_COLOR["ET"]), ("GBRT", ALGO_COLOR["GBRT"]),
                 ("GP", ALGO_COLOR["GP"]), ("TPE", ALGO_COLOR["TPE"]), ("RANDOM", ALGO_COLOR["RANDOM"])]:
        if re.search(rf"(^|_){k}($|_)", str(name)):
            return c
    return PALETTE[i % len(PALETTE)]


def _pretty_cfg(n):
    return str(n).replace("best_", "Best ").replace("Q2best_", "Q2 best ").replace("default", "Spark default")


@_safe
def viz_E0(rev_dir):
    env = _read(os.path.join(rev_dir, "E0_environment", "environment_report.csv"))
    if env is None:
        _log("E0 yok, atlandi"); return
    _log("E0: ortam tablolari")
    hw = env[env["group"].isin(["Hardware", "Software"]) | (env["item"].isin(["spark.version", "defaultParallelism"]))]
    hw = hw[["item", "value"]].rename(columns={"item": "Item", "value": "Value"})
    _table(hw, "E0 · Deney ortami", "Table: Hardware and software (R2 #2, R3 #9)", name="T_E0_hardware_software.csv")
    fx = env[env["group"] == "Spark default"][["item", "value"]].rename(columns={"item": "Spark setting", "value": "Value"})
    _table(fx, "E0 · Deney ortami", "Table: Non-optimized (fixed) AQE settings (R3 #7)",
           caption="Optimize edilen 5 parametre disindaki ayarlar Spark varsayilanindadir.", name="T_E0_fixed_settings.csv")

    t = pd.concat([hw.assign(Group="Environment").rename(columns={"Item": "Key"}),
                   fx.assign(Group="Fixed Spark setting").rename(columns={"Spark setting": "Key"})])
    t["Value"] = t["Value"].astype(str).str.slice(0, 60)
    fig, ax = plt.subplots(figsize=(8.5, 0.24 * len(t) + 0.6))
    ax.axis("off")
    tb = ax.table(cellText=t[["Group", "Key", "Value"]].values, colLabels=["Group", "Key", "Value"],
                  loc="center", cellLoc="left", colLoc="left", colWidths=[0.18, 0.47, 0.35])
    tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.15)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#e0e0e0")
        if r == 0:
            cell.set_facecolor("#f2f2f2"); cell.set_text_props(weight="bold")
    _save(fig, "E0_environment_table.png", "E0 · Deney ortami", "Experimental setup table")


@_safe
def viz_A(rev_dir):
    ad = os.path.join(rev_dir, "analysis")
    a1 = _read(os.path.join(ad, "A1_final_best_ci.csv"))
    a2 = _read(os.path.join(ad, "A2_volume_adjusted_ranking.csv"))
    a3 = _read(os.path.join(ad, "A3_optimizer_overhead.csv"))
    pw = _read(os.path.join(ad, "A1_pairwise_wilcoxon.csv"))
    sec = "A · Mevcut 750 denemenin yeniden analizi"
    if a1 is None and a2 is None and a3 is None:
        _log("A analiz CSV'leri yok (once 10_analysis_all calistirin), atlandi"); return
    _log("A: istatistik, NES-hacim, maliyet")
    if a1 is not None:
        a1 = a1.sort_values("mean_final_best")
        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        y = np.arange(len(a1))
        for i, r in enumerate(a1.itertuples()):
            c = ALGO_COLOR.get(r.algorithm, PALETTE[i])
            ax.plot([r.boot95_lo, r.boot95_hi], [i, i], color=c, lw=3, solid_capstyle="round")
            ax.plot(r.mean_final_best, i, "o", color=c, ms=8, mec="white", mew=1.2)
            ax.text(r.boot95_hi, i, f"  {r.mean_final_best:.2f}", va="center", fontsize=8)
        ax.set_yticks(y); ax.set_yticklabels(a1["algorithm"]); ax.invert_yaxis()
        ax.set_xlabel("Mean final-best NES over 5 runs (s / 1M rows) with bootstrap 95% CI")
        ax.set_title("Overlapping intervals: no algorithm is significantly better (n = 5 runs)")
        _save(fig, "A1_final_best_ci.png", sec, "Final-best NES with 95% CI (R1, R2 #7)",
              " ")
        _table(a1.round(3), sec, "A1 table: final-best statistics")
    if pw is not None:
        _table(pw.round(4), sec, "A1 table: pairwise Wilcoxon (unadjusted)",
               "n=5 eslestirmede ulasilabilecek en kucuk iki-tarafli p = 0.0625.")
    if a2 is not None:
        a2 = a2.rename(columns={a2.columns[0]: "algo"}) if "algo" not in a2 else a2
        if {"rank_raw", "rank_adjusted"} <= set(a2.columns):
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
            ax = axes[0]
            for i, r in enumerate(a2.itertuples()):
                c = ALGO_COLOR.get(r.algo, PALETTE[i])
                ax.plot([0, 1], [r.rank_raw, r.rank_adjusted], "-o", color=c, ms=7, mec="white")
                ax.text(-0.04, r.rank_raw, r.algo, ha="right", va="center", fontsize=8)
                ax.text(1.04, r.rank_adjusted, r.algo, ha="left", va="center", fontsize=8)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Raw NES", "Volume-adjusted NES"])
            ax.set_xlim(-0.45, 1.45); ax.invert_yaxis(); ax.set_ylabel("Mean Friedman rank (1 = best)")
            ax.set_title("Does removing the volume effect change the ranking?")
            ax = axes[1]
            x = np.arange(len(a2)); w = 0.38
            ax.bar(x - w / 2, a2["mean_final_best_raw"], w, color=PALETTE[0], label="Raw")
            ax.bar(x + w / 2, a2["mean_final_best_volume_adjusted"], w, color=PALETTE[1], label="Volume-adjusted")
            ax.set_xticks(x); ax.set_xticklabels(a2["algo"], fontsize=8)
            lo = min(a2["mean_final_best_raw"].min(), a2["mean_final_best_volume_adjusted"].min())
            ax.set_ylim(lo * 0.97, None); ax.set_ylabel("Mean final-best NES")
            ax.legend(); ax.set_title("Mean final-best, raw vs. adjusted")
            _save(fig, "A2_ranking_robustness.png", sec, "Robustness of the ranking to the NES volume effect (R1, R2 #6)")
        _table(a2.round(3), sec, "A2 table: raw vs. volume-adjusted")
    for extra in ["A2_nes_vs_volume.png"]:
        p = os.path.join(ad, extra)
        if os.path.exists(p):
            _REPORT.append({"section": sec, "title": "NES vs. volume (from analysis notebook)", "img": p, "caption": ""})
    if a3 is not None:
        a3 = a3.rename(columns={a3.columns[0]: "algo"}) if "algo" not in a3 else a3
        a3 = a3.dropna(subset=["mean_overhead_s"])
        fig, ax = plt.subplots(figsize=(6.2, 3.0))
        cols = [ALGO_COLOR.get(a, PALETTE[i]) for i, a in enumerate(a3["algo"])]
        ax.barh(a3["algo"], a3["mean_overhead_s"] * 1000, color=cols, height=0.55)
        for i, r in enumerate(a3.itertuples()):
            ax.text(r.mean_overhead_s * 1000, i, f"  {r.mean_overhead_s * 1000:.0f} ms  ({r.overhead_pct_of_job:.3f}% of a Spark job)",
                    va="center", fontsize=8)
        ax.invert_yaxis(); ax.set_xlabel("Mean optimizer time per iteration (ask + tell), ms")
        ax.set_xlim(0, a3["mean_overhead_s"].max() * 1000 * 2.2)
        ax.set_title("Optimization overhead is negligible relative to job duration")
        _save(fig, "A3_optimizer_overhead.png", sec, "Computational overhead of the surrogates (R1)")
        _table(a3.round(4), sec, "A3 table: optimizer overhead")

def _paired_validation_figs(v: pd.DataFrame, prefix: str, sec: str, paper_best: Optional[dict]):
    v = _ok(_num(v, ["efficiency_score", "duration_seconds", "used_sales", "n_broadcast_hash_join", "n_sort_merge_join",
                     "n_coalesced_partitions", "spill_bytes", "max_read_partitions", "n_skewed_partitions"]))
    piv = v.pivot_table(index="rep", columns="config", values="efficiency_score")
    order = list(piv.mean().sort_values().index)

    fig, ax = plt.subplots(figsize=(max(5.5, 1.1 * len(order) + 1.5), 3.6))
    for rep in piv.index:
        ax.plot(range(len(order)), [piv.loc[rep, c] for c in order], color="#dddddd", lw=0.8, zorder=1)
    for i, c in enumerate(order):
        ys = piv[c].dropna().values
        ax.scatter(i + _jitter(len(ys), 0.08), ys, s=26, color=_cfg_color(c, i), edgecolor="white", lw=0.8, zorder=3)
        ax.hlines(ys.mean(), i - 0.28, i + 0.28, color=TEXT, lw=1.8, zorder=4)
        if paper_best and c in paper_best:
            ax.scatter(i + 0.34, paper_best[c], marker="*", s=70, color=_cfg_color(c, i), edgecolor=TEXT, lw=0.5, zorder=5)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([_pretty_cfg(c) for c in order], rotation=20, ha="right")
    ax.set_ylabel("NES (s / 1M rows, lower is better)")
    ax.set_title("Re-evaluation at identical data volumes (grey lines = same volume)")
    h = [Line2D([], [], color=TEXT, lw=1.8, label="Mean of repetitions")]
    if paper_best:
        h.append(Line2D([], [], marker="*", ls="", color="#bbbbbb", mec=TEXT, ms=9, label="Best observed during search (paper)"))
    ax.legend(handles=h, loc="upper left")
    _save(fig, f"{prefix}_a_paired_nes.png", sec, "Validated NES of the found configurations vs. Spark default")

    if "default" in piv:
        rows = []
        for c in order:
            if c == "default":
                continue
            p = piv[[c, "default"]].dropna()
            imp = 100 * (1 - p[c] / p["default"])
            lo, hi = _t_ci(imp)
            rows.append({"config": c, "improvement_pct": imp.mean(), "ci_lo": lo, "ci_hi": hi, "n_pairs": len(p),
                         "wins": int((imp > 0).sum())})
        t = pd.DataFrame(rows).sort_values("improvement_pct")
        fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(t) + 1.2))
        for i, r in enumerate(t.itertuples()):
            c = _cfg_color(r.config, i)
            ax.barh(i, r.improvement_pct, color=c, height=0.55, alpha=0.9)
            ax.plot([r.ci_lo, r.ci_hi], [i, i], color=TEXT, lw=1.2)
            ax.text(max(r.ci_hi, r.improvement_pct), i, f"  {r.improvement_pct:.1f}%  ({r.wins}/{r.n_pairs} wins)",
                    va="center", fontsize=8)
        ax.axvline(0, color="#666666", lw=0.8)
        ax.set_yticks(range(len(t))); ax.set_yticklabels([_pretty_cfg(c) for c in t["config"]])
        ax.set_xlabel("Paired improvement over Spark default (%), with 95% t-interval")
        xmax = np.nanmax(np.r_[t["ci_hi"].values, t["improvement_pct"].values])
        xmin = np.nanmin(np.r_[t["ci_lo"].values, 0])
        ax.set_xlim(min(0, xmin) - 2, xmax * 1.45 + 2)
        ax.set_title("Realistic improvement (replaces best-of-30 numbers)")
        _save(fig, f"{prefix}_b_improvement.png", sec, "Paired improvement vs. default (R1, R3 #2)")
        _table(t.round(2), sec, "Improvement table", name=f"T_{prefix}_improvement.csv")

    metrics = [("n_broadcast_hash_join", "Broadcast hash joins"), ("n_sort_merge_join", "Sort-merge joins"),
               ("n_coalesced_partitions", "Coalesced partitions"), ("spill_bytes", "Spill (MB)")]
    metrics = [m for m in metrics if m[0] in v and v[m[0]].notna().any()]
    if metrics:
        g = v.groupby("config")[[m[0] for m in metrics]].mean().reindex(order)
        if "spill_bytes" in g:
            g["spill_bytes"] = g["spill_bytes"] / 1024 / 1024
        fig, axes = plt.subplots(1, len(metrics), figsize=(2.6 * len(metrics), 3.2), squeeze=False)
        for ax, (k, lab) in zip(axes[0], metrics):
            ax.bar(range(len(g)), g[k].values, color=[_cfg_color(c, i) for i, c in enumerate(g.index)], width=0.65)
            ax.set_xticks(range(len(g))); ax.set_xticklabels([_pretty_cfg(c) for c in g.index], rotation=45, ha="right", fontsize=7.5)
            ax.set_title(lab)
            ax.set_ylim(0, max(1.0, np.nanmax(g[k].values) * 1.18))
            for i, val in enumerate(g[k].values):
                ax.text(i, val, f"{val:.0f}" if k != "spill_bytes" else f"{val:.0f}", ha="center", va="bottom", fontsize=7)
        fig.tight_layout()
        fig.suptitle("Final (post-AQE) physical plan per configuration — mean over repetitions", y=1.02, fontsize=10)
        _save(fig, f"{prefix}_c_plan_evidence.png", sec, "Execution-plan evidence (R1)",
              "Sayilar Spark UI REST API'sinden, AQE'nin nihai planindan alinmistir (BHJ/SMJ, birlestirilen bolum, spill).")
        _table(g.reset_index().round(2), sec, "Plan metrics table", name=f"T_{prefix}_plan_metrics.csv")


@_safe
def viz_E1(rev_dir):
    v = _read(os.path.join(rev_dir, "E1_validation", "validation.csv"))
    if v is None:
        _log("E1 yok, atlandi"); return
    _log("E1: dogrulama")
    _paired_validation_figs(v, "E1", "E1 · Adil baseline ve dogrulama", PAPER_BEST)


def _load_E2(rev_dir, data_dir):
    files = glob.glob(os.path.join(rev_dir, "E2_ablation", "*_run*_A*.csv"))
    if not files:
        return None
    fr = []
    for f in files:
        b = os.path.basename(f)[:-4]
        algo, run, arm = b.split("_", 2)
        d = pd.read_csv(f)
        d["algo"], d["run"], d["arm"] = algo, int(run.replace("run", "")), arm
        d["trial"] = np.arange(1, len(d) + 1)
        fr.append(d)
    pairs = {(x["algo"].iloc[0], int(x["run"].iloc[0])) for x in fr}
    pats = {"GBRT": "gbrt_local_optimization_history_semi_dynamic_{run}.csv",
            "RF": "rf_local_optimization_history_semi_dynamic_v2_{run}.csv",
            "GP": "gp_local_optimization_history_semi_dynamic_v2_{run}.csv",
            "ET": "et_local_optimization_history_semi_dynamic_v2_{run}.csv"}
    for algo, run in pairs:
        p = os.path.join(data_dir, pats.get(algo, "__none__").format(run=run)) if data_dir else ""
        if p and os.path.exists(p):
            o = pd.read_csv(p)
            o["algo"], o["run"], o["arm"] = algo, run, "ORIG"
            o["trial"] = np.arange(1, len(o) + 1)
            fr.append(o)
    a = pd.concat(fr, ignore_index=True)
    a = _num(a, ["efficiency_score", "ask_sec", "tell_sec"])
    a = a[a["trial"] <= 30]
    a["ok"] = a["efficiency_score"] < FAIL
    return a


@_safe
def viz_E2(rev_dir, data_dir):
    a = _load_E2(rev_dir, data_dir)
    if a is None:
        _log("E2 yok, atlandi"); return
    _log("E2: ablasyon")
    sec = "E2 · Iki-fazli strateji ablasyonu"
    algos = [x for x in ["RF", "ET", "GBRT", "GP"] if x in set(a["algo"])]
    arms = [x for x in ARM_ORDER if x in set(a["arm"])]

    prog = a[a["arm"] != "ORIG"].groupby(["algo", "arm", "run"])["trial"].max().reset_index()
    prog = prog.pivot_table(index=["algo", "arm"], columns="run", values="trial").reset_index()
    _table(prog, sec, "Progress: completed trials per run (30 = complete)")

    complete = a.groupby(["algo", "run", "arm"])["trial"].max().reset_index()
    complete = complete[complete["trial"] >= 30][["algo", "run", "arm"]]
    c = a.merge(complete, on=["algo", "run", "arm"])
    c = c[c["ok"]]
    if c.empty:
        _log("E2: tamamlanmis kol yok, sadece ilerleme tablosu"); return

    fig, axes = plt.subplots(1, len(algos), figsize=(3.3 * len(algos), 3.3), sharey=True, squeeze=False)
    for ax, algo in zip(axes[0], algos):
        for arm in arms:
            g = c[(c["algo"] == algo) & (c["arm"] == arm)].sort_values(["run", "trial"]).copy()
            if g.empty:
                continue
            g["bsf"] = g.groupby("run")["efficiency_score"].cummin()
            m = g.groupby("trial")["bsf"].mean()
            ax.plot(m.index, m.values, color=ARM_COLOR[arm], lw=1.3 if arm == "ORIG" else 1.9,
                    ls="--" if arm == "ORIG" else "-", label=ARM_LABEL[arm])
        ax.axvspan(PHASE_BOUNDARY + 0.5, 30.5, color="#f3f3f3", zorder=0)
        ax.set_title(f"{algo}  (n = {c[c['algo'] == algo]['run'].nunique()} runs)")
        ax.set_xlabel("Trial"); ax.set_xlim(0.5, 30.5)
    axes[0][0].set_ylabel("Best-so-far NES (mean over runs)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(4, len(l)), bbox_to_anchor=(0.5, -0.1))
    _save(fig, "E2_a_best_so_far.png", sec, "Convergence after the branching point (shaded = trials 21–30)",
          "Tum kollar ayni 20 denemeyi paylasir; farklar yalnizca 21–30'daki stratejiden gelir.")

    fig, axes = plt.subplots(1, len(algos), figsize=(3.3 * len(algos), 3.6), sharey=True, squeeze=False)
    for ax, algo in zip(axes[0], algos):
        data, labs, cols = [], [], []
        for arm in arms:
            ys = c[(c["algo"] == algo) & (c["arm"] == arm) & (c["trial"] > PHASE_BOUNDARY)]["efficiency_score"].values
            if len(ys):
                data.append(ys); labs.append(ARM_SHORT[arm]); cols.append(ARM_COLOR[arm])
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False, medianprops={"color": TEXT})
        for p_, col in zip(bp["boxes"], cols):
            p_.set_facecolor(col); p_.set_alpha(0.8); p_.set_edgecolor("white")
        for i, ys in enumerate(data, start=1):
            ax.scatter(i + _jitter(len(ys), 0.12), ys, s=6, color=TEXT, alpha=0.35, zorder=3)
        ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs, fontsize=7.5)
        ax.set_title(algo)
    axes[0][0].set_ylabel("NES of trials 21–30 (lower is better)")
    _save(fig, "E2_b_trials21_30.png", sec, "Where does each strategy sample after trial 20?",
          "Iki-fazli strateji iyi bolgede daha dusuk ve daha dar bir bant uretiyorsa sömürü fazinin katkisi budur.")

    rows = []
    for (algo, run, arm), g in c.groupby(["algo", "run", "arm"]):
        late = g[g["trial"] > PHASE_BOUNDARY]["efficiency_score"]
        rows.append({"algo": algo, "run": run, "arm": arm, "best_1_30": g["efficiency_score"].min(),
                     "mean_21_30": late.mean(), "sd_21_30": late.std(ddof=1)})
    per = pd.DataFrame(rows)

    A0, A1 = "A0_twophase_k0.01_rerun", "A1_singlephase_k2.0"
    if {A0, A1} <= set(per["arm"]):
        j = per[per["arm"].isin([A0, A1])].pivot_table(index=["algo", "run"], columns="arm",
                                                       values=["best_1_30", "mean_21_30", "sd_21_30"]).dropna()
        if len(j):
            from scipy.stats import wilcoxon
            mets = [("best_1_30", "Final best NES (trials 1–30)"), ("mean_21_30", "Mean NES, trials 21–30"),
                    ("sd_21_30", "SD of NES, trials 21–30")]
            fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))
            stats_rows = []
            for ax, (m, lab) in zip(axes, mets):
                for (algo, run), r in j.iterrows():
                    y1, y0 = r[(m, A1)], r[(m, A0)]
                    col = PALETTE[2] if y0 < y1 else PALETTE[7]
                    ax.plot([0, 1], [y1, y0], "-", color=col, lw=1.1, alpha=0.85)
                    ax.scatter([0, 1], [y1, y0], s=18, color=ALGO_COLOR.get(algo, GREY), edgecolor="white", lw=0.6, zorder=3)
                ax.set_xticks([0, 1]); ax.set_xticklabels(["Single-phase", "Two-phase"]); ax.set_xlim(-0.3, 1.3)
                try:
                    p = wilcoxon(j[(m, A0)], j[(m, A1)]).pvalue
                except Exception:
                    p = np.nan
                wins = int((j[(m, A0)] < j[(m, A1)]).sum())
                ax.set_title(f"{lab}\nTwo-phase lower in {wins}/{len(j)} pairs, Wilcoxon p = {p:.3g}", fontsize=8.5)
                stats_rows.append({"metric": m, "pairs": len(j), "mean_single": j[(m, A1)].mean(), "mean_two": j[(m, A0)].mean(),
                                   "two_phase_lower_count": wins, "wilcoxon_p": p})
            h = [Line2D([], [], color=PALETTE[2], label="Two-phase lower (better)"),
                 Line2D([], [], color=PALETTE[7], label="Single-phase lower")]
            h += [Line2D([], [], marker="o", ls="", color=ALGO_COLOR[x], label=x) for x in algos]
            fig.legend(handles=h, loc="lower center", ncol=len(h), bbox_to_anchor=(0.5, -0.08))
            fig.tight_layout()
            _save(fig, "E2_c_paired_A0_vs_A1.png", sec, "Paired comparison: two-phase vs. single-phase (core ablation, R1 & R2 #4)",
                  "Her cizgi bir algoritma x kosu cifti; ayni ilk 20 deneme ve ayni hacim dizisi.")
            _table(pd.DataFrame(stats_rows).round(4), sec, "A0 vs. A1 paired tests", name="T_E2_A0_vs_A1.csv")

    sens = per[per["arm"] != "ORIG"]
    for algo in algos:
        s = sens[sens["algo"] == algo]
        if s["arm"].nunique() < 3:
            continue
        arms_a = [x for x in ARM_ORDER if x in set(s["arm"])]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
        for ax, (m, lab) in zip(axes, [("best_1_30", "Final best NES (trials 1–30)"), ("mean_21_30", "Mean NES of trials 21–30")]):
            for i, arm in enumerate(arms_a):
                ys = s[s["arm"] == arm][m].values
                lo, hi = _boot_ci(ys)
                ax.plot([lo, hi], [i, i], color=ARM_COLOR[arm], lw=3, solid_capstyle="round")
                ax.plot(np.mean(ys), i, "o", color=ARM_COLOR[arm], ms=8, mec="white")
                ax.scatter(ys, np.full(len(ys), i) + 0.22, s=10, color=TEXT, alpha=0.4)
            ax.set_yticks(range(len(arms_a))); ax.set_yticklabels([ARM_LABEL[x] for x in arms_a], fontsize=8)
            ax.invert_yaxis(); ax.set_xlabel(lab + " (mean, bootstrap 95% CI)")
        fig.suptitle(f"{algo}: sensitivity to the phase boundary and the local κ", y=1.02, fontsize=10)
        fig.tight_layout()
        _save(fig, f"E2_d_sensitivity_{algo}.png", sec, f"{algo}: phase boundary and κ sensitivity (R2 #4)")

    summ = per.groupby(["algo", "arm"]).agg(runs=("run", "nunique"), best_1_30=("best_1_30", "mean"),
                                           mean_21_30=("mean_21_30", "mean"), sd_21_30=("sd_21_30", "mean")).reset_index()
    _table(summ.round(3), sec, "E2 summary per algorithm and arm", name="T_E2_summary.csv")


@_safe
def viz_E3(rev_dir):
    s = _read(os.path.join(rev_dir, "E3_skew", "skew_controlled.csv"))
    if s is None:
        _log("E3 yok, atlandi"); return
    _log("E3: skewJoin")
    sec = "E3 · Kontrollu skewJoin deneyi"
    s = _ok(_num(s, ["efficiency_score", "n_skewed_partitions", "n_skewed_splits", "max_partition_skew_ratio",
                     "n_broadcast_hash_join", "n_sort_merge_join", "n_skew_join_nodes"]))
    s["skew_on"] = _truthy(s["skew"])
    bases = list(dict.fromkeys(s["base_config"]))

    fig, ax = plt.subplots(figsize=(max(5.5, 1.6 * len(bases) + 1), 3.6))
    rows = []
    for i, b in enumerate(bases):
        g = s[s["base_config"] == b]
        on = g[g["skew_on"]].set_index("rep")["efficiency_score"]
        off = g[~g["skew_on"]].set_index("rep")["efficiency_score"]
        both = pd.concat([on, off], axis=1, keys=["on", "off"]).dropna()
        for _, r in both.iterrows():
            ax.plot([i - 0.17, i + 0.17], [r["on"], r["off"]], color="#d5d5d5", lw=0.8, zorder=1)
        ax.scatter(np.full(len(on), i - 0.17), on, color=PALETTE[0], s=28, edgecolor="white", lw=0.8, zorder=3,
                   label="skewJoin on" if i == 0 else None)
        ax.scatter(np.full(len(off), i + 0.17), off, color=PALETTE[1], s=28, edgecolor="white", lw=0.8, zorder=3,
                   label="skewJoin off" if i == 0 else None)
        d = both["on"] - both["off"]
        lo, hi = _t_ci(d)
        trig = g[g["skew_on"]]
        rows.append({"base_config": b, "pairs": len(both), "NES_on": on.mean(), "NES_off": off.mean(),
                     "diff_on_minus_off": d.mean(), "ci_lo": lo, "ci_hi": hi,
                     "skewed_partitions_when_on": trig["n_skewed_partitions"].mean() if "n_skewed_partitions" in trig else np.nan,
                     "triggered_share": (trig.get("n_skewed_partitions", pd.Series([0])) > 0).mean()})
    ax.set_xticks(range(len(bases))); ax.set_xticklabels(bases, rotation=15, ha="right")
    ax.set_ylabel("NES (s / 1M rows)"); ax.legend(loc="upper left")
    ax.set_title("Only spark.sql.adaptive.skewJoin.enabled differs within each pair")
    _save(fig, "E3_a_skew_on_off.png", sec, "Controlled skewJoin comparison (R1, Figure 8)")
    t = pd.DataFrame(rows)
    _table(t.round(3), sec, "E3 table: on − off difference and trigger evidence", name="T_E3_skew.csv")

    agg = {"skewed": ("n_skewed_partitions", "mean"), "bhj": ("n_broadcast_hash_join", "mean"),
           "smj": ("n_sort_merge_join", "mean")}
    if "max_partition_skew_ratio" in s:
        agg["ratio"] = ("max_partition_skew_ratio", "max")
    g = s.groupby("config").agg(**agg).reset_index()
    if "ratio" not in g:
        g["ratio"] = np.nan
    y = np.arange(len(g))
    cols = [PALETTE[0] if str(c).endswith("skewtrue") else PALETTE[1] for c in g["config"]]
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.42 * len(g) + 1.8), sharey=True)
    ax = axes[0]
    ax.barh(y, g["skewed"].fillna(0), color=cols, height=0.6)
    ax.set_yticks(y); ax.set_yticklabels(g["config"]); ax.invert_yaxis()
    ax.set_xlabel("Partitions flagged as skewed (mean)")
    ax.set_title("Did skew-join optimization fire?")
    if g["skewed"].fillna(0).max() == 0:
        ax.set_xlim(0, 1)
        ax.text(0.5, 0.5, "0 in every run:\nskew join never triggered", transform=ax.transAxes, ha="center",
                va="center", fontsize=9, color="#b00000")
    ax = axes[1]
    if g["ratio"].notna().any():
        ax.barh(y, g["ratio"].fillna(0), color=cols, height=0.6)
        ax.axvline(5, color="#b00000", lw=1, ls="--")
        ax.set_xlim(0, max(6, np.nanmax(g["ratio"]) * 1.15))
        ax.text(5, 1.02, "default factor = 5", color="#b00000", fontsize=7.5, ha="center",
                transform=ax.get_xaxis_transform())
        ax.set_xlabel("Max / median partition size")
        ax.set_title("Partition-level skew in the data", pad=14)
    else:
        ax.text(0.5, 0.5, "max_partition_skew_ratio\nnot recorded", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
    ax = axes[2]
    ax.barh(y - 0.18, g["bhj"], 0.36, color=PALETTE[2], label="Broadcast hash join")
    ax.barh(y + 0.18, g["smj"], 0.36, color=PALETTE[6], label="Sort-merge join")
    ax.set_xlabel("Joins in final plan (mean)"); ax.set_title("Join strategy chosen by AQE")
    h = [Patch(color=PALETTE[0], label="skewJoin on"), Patch(color=PALETTE[1], label="skewJoin off"),
         Patch(color=PALETTE[2], label="Broadcast hash join"), Patch(color=PALETTE[6], label="Sort-merge join")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "E3_b_skew_evidence.png", sec, "Execution-plan evidence for skew handling (R1)",
          "Sol panel 0 ise skewJoin acik olsa da hicbir bolum carpik isaretlenmemistir; on/off farki bu optimizasyona atfedilemez.")


@_safe
def viz_E4(rev_dir):
    v = _read(os.path.join(rev_dir, "E4_volume", "volume_sensitivity.csv"))
    if v is None:
        _log("E4 yok, atlandi"); return
    _log("E4: hacim duyarliligi")
    sec = "E4 · NES'in hacim duyarliligi"
    v = _ok(_num(v, ["efficiency_score", "duration_seconds", "used_sales"]))
    v["N"] = v["used_sales"] / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    rows = []
    for i, (cfg, g) in enumerate(v.groupby("config")):
        col = _cfg_color(cfg, i)
        b, a_ = np.polyfit(g["N"], g["duration_seconds"], 1)
        xs = np.linspace(g["N"].min(), g["N"].max(), 30)
        axes[0].scatter(g["N"], g["duration_seconds"], s=20, color=col, edgecolor="white", lw=0.7)
        axes[0].plot(xs, a_ + b * xs, color=col, lw=1.6, label=f"{_pretty_cfg(cfg)}: T = {a_:.0f} + {b:.1f}·N")
        m = g.groupby("N")["efficiency_score"].agg(["mean", "std"])
        axes[1].errorbar(m.index, m["mean"], yerr=m["std"], color=col, marker="o", ms=5, capsize=3, lw=1.6,
                         label=_pretty_cfg(cfg))
        axes[1].plot(xs, a_ / xs + b, color=col, lw=0.9, ls=":")
        rows.append({"config": cfg, "fixed_cost_s": a_, "marginal_s_per_1M": b,
                     "NES_min_volume": m["mean"].iloc[0], "NES_max_volume": m["mean"].iloc[-1],
                     "NES_change_pct": 100 * (m["mean"].iloc[-1] / m["mean"].iloc[0] - 1)})
    if v["N"].min() <= OLD_BASELINE[0] <= v["N"].max():
      axes[1].scatter([OLD_BASELINE[0]], [OLD_BASELINE[1]], marker="*", s=140, color=GREY, edgecolor=TEXT, lw=0.6,
                    zorder=5, label="Original baseline (15M, paper)")
    axes[0].set_xlabel("Sales rows N (millions)"); axes[0].set_ylabel("Duration T (s)")
    axes[0].set_title("Duration = fixed cost + marginal cost × N"); axes[0].legend(fontsize=7.5)
    axes[1].set_xlabel("Sales rows N (millions)"); axes[1].set_ylabel("NES (s / 1M rows)")
    axes[1].set_title("NES at fixed parameters (dotted: a/N + b)"); axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    _save(fig, "E4_volume_sensitivity.png", sec, "Volume sensitivity of NES (R1, R2 #6)",
          "Sabit maliyet a>0 oldugunda NES = a/N + b, hacim arttikca duser: Figure 7'deki negatif korelasyonun aciklamasi.")
    _table(pd.DataFrame(rows).round(3), sec, "E4 table: fixed and marginal cost", name="T_E4_volume.csv")


@_safe
def viz_E5(rev_dir):
    d5 = os.path.join(rev_dir, "E5_workload2")
    files = [f for f in glob.glob(os.path.join(d5, "Q2_*.csv"))]
    val = _read(os.path.join(d5, "E5_validation.csv"))
    if not files and val is None:
        _log("E5 yok, atlandi"); return
    _log("E5: ikinci is yuku")
    sec = "E5 · Ikinci is yuku (Q2)"
    if files:
        fr = []
        for f in files:
            d = pd.read_csv(f)
            d["trial"] = np.arange(1, len(d) + 1)
            d["src"] = os.path.basename(f)[:-4]
            fr.append(d)
        a = _num(pd.concat(fr, ignore_index=True), ["efficiency_score"])
        a = a[a["efficiency_score"] < FAIL]
        a["algo"] = a["algo"].astype(str).str.upper()
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"width_ratios": [1.6, 1]})
        for algo, g in a.groupby("algo"):
            g = g.sort_values(["src", "trial"]).copy()
            g["bsf"] = g.groupby("src")["efficiency_score"].cummin()
            piv = g.pivot_table(index="trial", columns="src", values="bsf")
            col = ALGO_COLOR.get(algo, GREY)
            axes[0].plot(piv.index, piv.mean(axis=1), color=col, label=f"{algo} (n = {piv.shape[1]} seeds)")
            axes[0].fill_between(piv.index, piv.min(axis=1), piv.max(axis=1), color=col, alpha=0.12, lw=0)
        axes[0].axvline(PHASE_BOUNDARY + 0.5, color="#888888", lw=0.8, ls=":")
        axes[0].set_xlabel("Trial"); axes[0].set_ylabel("Best-so-far NES (mean; band = min–max)")
        axes[0].set_title("Q2 convergence"); axes[0].legend()
        fb = a.groupby(["algo", "src"])["efficiency_score"].min().reset_index()
        algs = list(fb.groupby("algo")["efficiency_score"].mean().sort_values().index)
        for i, algo in enumerate(algs):
            ys = fb[fb["algo"] == algo]["efficiency_score"].values
            axes[1].scatter(i + _jitter(len(ys), 0.1), ys, s=30, color=ALGO_COLOR.get(algo, GREY), edgecolor="white")
            axes[1].hlines(ys.mean(), i - 0.25, i + 0.25, color=TEXT, lw=1.6)
        axes[1].set_xticks(range(len(algs))); axes[1].set_xticklabels(algs)
        axes[1].set_ylabel("Final best NES per seed"); axes[1].set_title("Q2 final best")
        fig.tight_layout()
        _save(fig, "E5_a_convergence.png", sec, "Second workload: convergence and final best (R2 #3)")
    if val is not None:
        _paired_validation_figs(val, "E5_val", sec, None)


@_safe
def viz_overhead_and_hardware(rev_dir):
    frames = []
    for pat, exp in [("E1_validation/validation.csv", "E1"), ("E2_ablation/*.csv", "E2"), ("E3_skew/skew_controlled.csv", "E3"),
                     ("E4_volume/volume_sensitivity.csv", "E4"), ("E5_workload2/*.csv", "E5")]:
        for f in glob.glob(os.path.join(rev_dir, pat)):
            d = pd.read_csv(f)
            d["exp"] = exp
            frames.append(d)
    if not frames:
        return
    a = pd.concat(frames, ignore_index=True)
    sec = "X · Capraz kontroller"
    if "imported" in a:
        a = a[~_truthy(a["imported"])]

    if {"ask_sec", "tell_sec", "algo"} <= set(a.columns):
        o = _num(a.dropna(subset=["ask_sec"]).copy(), ["ask_sec", "tell_sec", "duration_seconds"])
        if len(o):
            _log("X: optimizasyon maliyeti (yeni kosular)")
            o["ms"] = (o["ask_sec"] + o["tell_sec"].fillna(0)) * 1000
            o["algo"] = o["algo"].astype(str).str.upper()
            algs = list(o.groupby("algo")["ms"].median().sort_values().index)
            fig, ax = plt.subplots(figsize=(6.4, 3.2))
            data = [o[o["algo"] == x]["ms"].clip(lower=0.01).values for x in algs]
            kw = dict(patch_artist=True, widths=0.55, showfliers=True, medianprops={"color": TEXT},
                      flierprops={"markersize": 3})
            try:
                bp = ax.boxplot(data, orientation="horizontal", **kw)
            except TypeError:
                bp = ax.boxplot(data, vert=False, **kw)
            for p_, x in zip(bp["boxes"], algs):
                p_.set_facecolor(ALGO_COLOR.get(x, GREY)); p_.set_alpha(0.8)
            ax.set_xscale("log"); ax.set_yticks(range(1, len(algs) + 1)); ax.set_yticklabels(algs)
            job = o["duration_seconds"].median() * 1000
            ax.axvline(job, color="#b00000", lw=1, ls="--")
            ax.text(job, len(algs) + 0.45, f"median Spark job ≈ {job / 1000:.0f} s", color="#b00000", fontsize=7.5, ha="right")
            ax.set_xlabel("Optimizer time per iteration, ask + tell (ms, log scale)")
            ax.set_title("Measured optimizer overhead in the new runs")
            _save(fig, "X_optimizer_overhead_new_runs.png", sec, "Optimizer overhead measured live (R1)")

    if "cpu_model" in a:
        _log("X: donanim tutarliligi")
        hw = a.groupby(["exp", "cpu_model"]).size().reset_index(name="jobs")
        if "n_cpus" in a:
            hw = hw.merge(a.groupby(["exp", "cpu_model"])["n_cpus"].first().reset_index(), on=["exp", "cpu_model"])
        _table(hw, sec, "Which CPU type ran which experiment",
               "Ayni deney icinde birden fazla CPU modeli varsa karsilastirmalarda makine farkini metinde belirtin.",
               name="T_hardware_by_experiment.csv")
        cpus = list(dict.fromkeys(hw["cpu_model"]))
        if len(cpus) > 1:
            piv = hw.pivot_table(index="exp", columns="cpu_model", values="jobs", fill_value=0)
            fig, ax = plt.subplots(figsize=(7, 0.45 * len(piv) + 1.4))
            left = np.zeros(len(piv))
            for i, cpu in enumerate(piv.columns):
                ax.barh(piv.index, piv[cpu], left=left, color=PALETTE[i % 8], label=cpu[:45], height=0.6,
                        edgecolor="white", lw=1)
                left += piv[cpu].values
            ax.set_xlabel("Spark jobs"); ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.55), ncol=1)
            ax.set_title("CPU models across experiments (Colab assigns machines dynamically)")
            _save(fig, "X_hardware_mix.png", sec, "Hardware heterogeneity check")


def _img64(p):
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode()


def write_report(path):
    css = """body{font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;max-width:1100px;margin:32px auto;padding:0 20px;color:#191919}
    h1{font-size:24px} h2{font-size:19px;margin-top:40px;border-bottom:1px solid #e5e5e5;padding-bottom:6px}
    h3{font-size:15px;margin:22px 0 6px} p.cap{color:#555;font-size:13px;margin:4px 0 10px}
    img{max-width:100%;border:1px solid #eee;border-radius:4px}
    table{border-collapse:collapse;font-size:12px;margin:6px 0 12px} th,td{border:1px solid #e3e3e3;padding:4px 8px;text-align:left}
    th{background:#f5f5f5} nav a{margin-right:12px;font-size:13px}"""
    secs = list(dict.fromkeys(r["section"] for r in _REPORT))
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>AQE revision figures</title><style>{css}</style></head><body>",
           f"<h1>Spark AQE revizyon — tum ciktilar</h1><p class='cap'>Olusturma: {time.strftime('%Y-%m-%d %H:%M')} · "
           f"Sekiller 300 dpi PNG olarak <code>figures/</code> klasorunde.</p><nav>"]
    out += [f"<a href='#s{i}'>{html.escape(s)}</a>" for i, s in enumerate(secs)]
    out.append("</nav>")
    for i, s in enumerate(secs):
        out.append(f"<h2 id='s{i}'>{html.escape(s)}</h2>")
        for r in [x for x in _REPORT if x["section"] == s]:
            out.append(f"<h3>{html.escape(r['title'])}</h3>")
            if r.get("caption"):
                out.append(f"<p class='cap'>{html.escape(r['caption'])}</p>")
            if "img" in r:
                out.append(f"<p class='cap'>{html.escape(os.path.basename(r['img']))}</p>"
                           f"<img src='data:image/png;base64,{_img64(r['img'])}'>")
            if "table" in r:
                out.append(r["table"].to_html(index=False, border=0, na_rep="–", float_format=lambda x: f"{x:.3f}"))
    out.append("</body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    _log(f"HTML rapor -> {path}")


def make_all(rev_dir: str, data_dir: Optional[str] = None, out_dir: Optional[str] = None, show: bool = False) -> str:
    global _OUT
    _OUT = out_dir or os.path.join(rev_dir, "figures")
    os.makedirs(_OUT, exist_ok=True)
    _REPORT.clear()
    viz_E0(rev_dir)
    viz_A(rev_dir)
    viz_E1(rev_dir)
    viz_E2(rev_dir, data_dir)
    viz_E3(rev_dir)
    viz_E4(rev_dir)
    viz_E5(rev_dir)
    viz_overhead_and_hardware(rev_dir)
    rp = os.path.join(_OUT, "report.html")
    write_report(rp)
    n_fig = sum("img" in r for r in _REPORT)
    _log(f"Bitti: {n_fig} sekil, {sum('table' in r for r in _REPORT)} tablo -> {_OUT}")
    if show:
        try:
            from IPython.display import display, Image, Markdown
            for s in dict.fromkeys(r["section"] for r in _REPORT):
                display(Markdown(f"## {s}"))
                for r in [x for x in _REPORT if x["section"] == s]:
                    display(Markdown(f"**{r['title']}**" + (f"  \n_{r['caption']}_" if r.get("caption") else "")))
                    if "img" in r:
                        display(Image(r["img"], width=900))
                    if "table" in r:
                        display(r["table"])
        except Exception:
            pass
    return rp


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev_dir", required=True)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--out_dir", default=None)
    a = ap.parse_args()
    make_all(a.rev_dir, a.data_dir, a.out_dir)

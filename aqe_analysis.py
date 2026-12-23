from __future__ import annotations

import glob
import math
import os
import time
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import aqe_revision as R
except Exception:
    R = None

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ALGO_ORDER = ["RF", "ET", "GBRT", "GP", "Optuna (TPE)"]
ALGO_COLOR = {a: PALETTE[i] for i, a in enumerate(ALGO_ORDER)}
TEXT = "#191919"
GRID = "#e6e6e6"
FAILURE_THRESHOLD = 9000.0
PHASE_BOUNDARY = 20

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10, "axes.edgecolor": "#999999",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": "#444444", "ytick.color": "#444444",
})

_SUMMARY: List[str] = []


def note(line: str = "") -> None:
    print(line)
    _SUMMARY.append(line)


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> {p}")


def _parse_mb(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        s = str(v).lower().replace("mb", "").strip()
        if s.endswith("b"):
            try:
                return float(s[:-1]) / 1024 / 1024
            except ValueError:
                return np.nan
        try:
            return float(s)
        except ValueError:
            return np.nan


def _bytes_to_mb(v):
    try:
        return float(str(v).lower().rstrip("b")) / 1024 / 1024
    except (TypeError, ValueError):
        return np.nan


def bootstrap_ci(x, n_boot=10000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def t_ci(x, alpha=0.05):
    from scipy import stats
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    m, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
    h = stats.t.ppf(1 - alpha / 2, len(x) - 1) * se
    return (m - h, m + h)


def load_original(data_dir: str, runs=(1, 2, 3, 4, 5)) -> pd.DataFrame:
    rows = []
    for algo, pat in R.ORIGINAL_FILE_PATTERNS.items():
        for run in runs:
            p = os.path.join(data_dir, pat.format(run=run))
            if not os.path.exists(p):
                print(f"  [UYARI] bulunamadi: {p}")
                continue
            df = pd.read_csv(p).reset_index(drop=True)
            df["algo"], df["run"] = algo, run
            df["trial"] = np.arange(1, len(df) + 1)
            rows.append(df)
    if not rows:
        raise FileNotFoundError("Eski kosu dosyalari bulunamadi; data_dir'i kontrol edin.")
    d = pd.concat(rows, ignore_index=True)
    return _prep(d)


def _prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["advisory_mb"] = d["advisory_partition_size"].apply(_parse_mb)
    d["broadcast_mb"] = d["auto_broadcast_threshold"].apply(_bytes_to_mb)
    for c in ["shuffle_partitions", "skewed_partition_factor", "efficiency_score", "duration_seconds",
              "used_sales", "used_customers"]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["log2_shuffle"] = np.log2(d["shuffle_partitions"].clip(lower=1))
    d["skew_on"] = d["skew_join_enabled"].astype(str).str.lower().eq("true").astype(int)
    d["failed"] = d["efficiency_score"] >= FAILURE_THRESHOLD
    if "trial" in d:
        d = d.sort_values([c for c in ["algo", "run", "trial"] if c in d])
    return d


def final_best(d: pd.DataFrame, score_col="efficiency_score", trials=None) -> pd.DataFrame:
    x = d if trials is None else d[d["trial"].isin(trials)]
    x = x[~x["failed"]]
    return x.groupby(["algo", "run"])[score_col].min().reset_index(name="final_best")


def friedman_block(fb: pd.DataFrame, order: List[str]):
    from scipy.stats import friedmanchisquare
    piv = fb.pivot_table(index="run", columns="algo", values="final_best")
    piv = piv[[a for a in order if a in piv.columns]].dropna()
    if piv.shape[1] < 3 or piv.shape[0] < 2:
        return None
    stat, p = friedmanchisquare(*[piv[c].values for c in piv.columns])
    n, k = piv.shape
    W = stat / (n * (k - 1))
    ranks = piv.rank(axis=1).mean(axis=0)
    return {"stat": stat, "p": p, "kendall_W": W, "n_blocks": n, "k": k, "ranks": ranks, "pivot": piv}


def A1_original_statistics(d: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    from scipy.stats import wilcoxon
    note("\n## A1. Eski 25 kosu: nihai en iyi skorlarin istatistikleri")
    fb = final_best(d)
    rows = []
    for a in ALGO_ORDER:
        x = fb[fb["algo"] == a]["final_best"].values
        if not len(x):
            continue
        lo, hi = bootstrap_ci(x)
        rows.append({"algorithm": a, "n_runs": len(x), "mean_final_best": x.mean(), "sd": x.std(ddof=1),
                     "median": np.median(x), "boot95_lo": lo, "boot95_hi": hi, "min": x.min(), "max": x.max()})
    tab = pd.DataFrame(rows)
    tab.round(3).to_csv(os.path.join(out_dir, "A1_final_best_ci.csv"), index=False)
    note(tab.round(3).to_string(index=False))
    fr = friedman_block(fb, ALGO_ORDER)
    if fr:
        note(f"Friedman chi2={fr['stat']:.3f}, p={fr['p']:.4f}, Kendall W={fr['kendall_W']:.3f} "
             f"(n={fr['n_blocks']} blok, k={fr['k']})")
        note("Ortalama siralar: " + ", ".join(f"{k}={v:.2f}" for k, v in fr["ranks"].sort_values().items()))
        piv = fr["pivot"]
        pw = []
        cols = list(piv.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                try:
                    p = wilcoxon(piv[cols[i]], piv[cols[j]]).pvalue
                except Exception:
                    p = np.nan
                pw.append({"A": cols[i], "B": cols[j], "mean_diff_A_minus_B": (piv[cols[i]] - piv[cols[j]]).mean(),
                           "wilcoxon_p_unadjusted": p})
        pw = pd.DataFrame(pw)
        pw.round(4).to_csv(os.path.join(out_dir, "A1_pairwise_wilcoxon.csv"), index=False)
        note("NOT: n=5 eslestirilmis kosuda iki-tarafli Wilcoxon'un ulasabilecegi en kucuk p = 0.0625'tir; "
             "yani bu orneklem buyuklugunde hicbir ikili fark 0.05'te anlamli cikamaz. Bu, metinde "
             "'ustunluk' yerine 'egilim' dilinin kullanilmasinin istatistiksel gerekcesidir.")
    # sekil: nokta + %95 GA
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, r in tab.reset_index(drop=True).iterrows():
        a = r["algorithm"]
        xs = fb[fb["algo"] == a]["final_best"].values
        ax.scatter(np.full(len(xs), i) + np.linspace(-0.12, 0.12, len(xs)), xs, s=26, color=ALGO_COLOR[a],
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.errorbar(i + 0.28, r["mean_final_best"], yerr=[[r["mean_final_best"] - r["boot95_lo"]],
                    [r["boot95_hi"] - r["mean_final_best"]]], fmt="o", color=TEXT, ms=5, capsize=3, lw=1.2)
    ax.set_xticks(range(len(tab)))
    ax.set_xticklabels(tab["algorithm"])
    ax.set_ylabel("Final best NES (s / 1M rows, lower is better)")
    ax.set_title("Final best per run (dots) and mean with bootstrap 95% CI", fontsize=10)
    _save(fig, out_dir, "A1_final_best_ci.png")
    return tab


def A2_nes_volume(d: pd.DataFrame, out_dir: str) -> dict:
    import statsmodels.formula.api as smf
    from scipy.stats import kendalltau, spearmanr
    note("\n## A2. Normalize Edilmis Verimlilik Skoru (NES) ve veri hacmi")
    x = d[~d["failed"]].copy()
    x["sales_M"] = x["used_sales"] / 1e6
    x["cust_M"] = x["used_customers"] / 1e6
    x["inv_sales"] = 1.0 / x["sales_M"]
    params = "log2_shuffle + advisory_mb + broadcast_mb + skewed_partition_factor + C(skew_on)"
    res = {}

    m_T = smf.ols(f"duration_seconds ~ sales_M + cust_M + {params} + C(algo)", data=x).fit(cov_type="HC3")
    m_E = smf.ols(f"efficiency_score ~ sales_M + cust_M + {params} + C(algo)", data=x).fit(cov_type="HC3")
    r2_full = smf.ols(f"efficiency_score ~ sales_M + cust_M + {params}", data=x).fit().rsquared
    r2_vol = smf.ols("efficiency_score ~ sales_M + cust_M", data=x).fit().rsquared
    r2_par = smf.ols(f"efficiency_score ~ {params}", data=x).fit().rsquared
    m_simple = smf.ols("duration_seconds ~ sales_M", data=x).fit(cov_type="HC3")
    corr_raw = x[["efficiency_score", "used_sales"]].corr().iloc[0, 1]
    rE = smf.ols(f"efficiency_score ~ {params} + cust_M", data=x).fit().resid
    rS = smf.ols(f"sales_M ~ {params} + cust_M", data=x).fit().resid
    pcorr = np.corrcoef(rE, rS)[0, 1]

    coef = pd.DataFrame({"duration_model_coef": m_T.params, "duration_model_p": m_T.pvalues,
                         "nes_model_coef": m_E.params, "nes_model_p": m_E.pvalues})
    coef.round(5).to_csv(os.path.join(out_dir, "A2_regression_coefficients.csv"))
    b_s, b_c = m_E.params["sales_M"], m_E.params["cust_M"]
    ci_s = m_E.conf_int().loc["sales_M"].values
    note(f"Ham korelasyon r(NES, sales) = {corr_raw:.3f}; parametreler sabitlenince kismi r = {pcorr:.3f}")
    note(f"NES modeli: sales katsayisi = {b_s:.3f} s/1M per +1M satir (95% GA {ci_s[0]:.3f}..{ci_s[1]:.3f}, "
         f"p={m_E.pvalues['sales_M']:.2g}); customers katsayisi = {b_c:.3f} (p={m_E.pvalues['cust_M']:.2g})")
    note(f"Sure modeli (yalniz hacim): T = {m_simple.params['Intercept']:.1f} s + "
         f"{m_simple.params['sales_M']:.2f} s * (satis, milyon)  -> sabit maliyet payi NES'i kucuk hacimde sisirir")
    note(f"R^2: yalniz hacim = {r2_vol:.3f}, yalniz parametreler = {r2_par:.3f}, ikisi birlikte = {r2_full:.3f}")
    span = (BOUNDS_SALES[1] - BOUNDS_SALES[0]) / 1e6
    note(f"12M->18M araliginda hacmin NES uzerindeki tahmini etkisi = {b_s * span:+.2f}; "
         f"karsilastirma: algoritmalar arasi ortalama nihai-en-iyi farki ~ "
         f"{final_best(d).groupby('algo')['final_best'].mean().agg(lambda s: s.max() - s.min()):.2f}")

    mean_s, mean_c = x["sales_M"].mean(), x["cust_M"].mean()
    d2 = d.copy()
    d2["nes_adj"] = d2["efficiency_score"] - b_s * (d2["used_sales"] / 1e6 - mean_s) - b_c * (d2["used_customers"] / 1e6 - mean_c)
    fb_raw = final_best(d2)
    fb_adj = final_best(d2, score_col="nes_adj")
    fr_raw, fr_adj = friedman_block(fb_raw, ALGO_ORDER), friedman_block(fb_adj, ALGO_ORDER)
    comp = pd.DataFrame({"mean_final_best_raw": fb_raw.groupby("algo")["final_best"].mean(),
                         "mean_final_best_volume_adjusted": fb_adj.groupby("algo")["final_best"].mean()})
    if fr_raw and fr_adj:
        comp["rank_raw"] = fr_raw["ranks"]
        comp["rank_adjusted"] = fr_adj["ranks"]
        tau = kendalltau(comp["rank_raw"], comp["rank_adjusted"]).correlation
        note(f"Hacimden arindirilmis skorla Friedman p = {fr_adj['p']:.4f} (ham: {fr_raw['p']:.4f}); "
             f"algoritma siralamalari arasinda Kendall tau = {tau:.2f}")
    comp.round(3).to_csv(os.path.join(out_dir, "A2_volume_adjusted_ranking.csv"))
    note(comp.round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.scatter(x["sales_M"], x["efficiency_score"], s=10, alpha=0.45, color=PALETTE[0], edgecolor="none")
    xs = np.linspace(x["sales_M"].min(), x["sales_M"].max(), 50)
    a_, b_ = m_simple.params["Intercept"], m_simple.params["sales_M"]
    ax.plot(xs, a_ / xs + b_, color=PALETTE[1], label=f"fit: NES = {a_:.0f}/N + {b_:.1f}")
    ax.set_xlabel("Processed sales rows (millions)")
    ax.set_ylabel("NES (s / 1M rows)")
    ax.set_title("Raw NES vs. volume (all 750 trials)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    ax.scatter(rS + mean_s, rE + x["efficiency_score"].mean(), s=10, alpha=0.45, color=PALETTE[0], edgecolor="none")
    ax.set_xlabel("Sales rows (millions), parameter effects removed")
    ax.set_ylabel("NES, parameter effects removed")
    ax.set_title(f"Partial relationship (r = {pcorr:.2f})", fontsize=10)
    _save(fig, out_dir, "A2_nes_vs_volume.png")
    res.update({"b_sales": b_s, "b_cust": b_c, "partial_r": pcorr, "raw_r": corr_raw,
                "r2_vol": r2_vol, "r2_par": r2_par, "r2_full": r2_full,
                "fixed_cost_s": m_simple.params["Intercept"]})
    return res


BOUNDS_SALES = (12_000_000, 18_000_000)


def A3_overhead_replay(d: pd.DataFrame, out_dir: str, seed: int = 42) -> pd.DataFrame:
    note("\n## A3. Optimizasyon maliyeti (ask/tell sureleri, Spark olmadan yeniden oynatma)")
    rows = []
    for algo in ["RF", "ET", "GBRT", "GP", "Optuna (TPE)"]:
        code = "TPE" if algo.startswith("Optuna") else algo
        for run in sorted(d[d["algo"] == algo]["run"].unique()):
            sub = d[(d["algo"] == algo) & (d["run"] == run)].sort_values("trial")
            arm = R.Arm(name=f"replay_{code}_{run}", algo=code, seed=seed, history_file="/nonexistent.csv",
                        n_trials=len(sub), schedule=[(1, 2.0), (PHASE_BOUNDARY + 1, 0.01)])
            for t, (_, r) in enumerate(sub.iterrows(), start=1):
                _, ask_sec, _ = arm.ask(t)
                p = R.encode_row(r)
                if code == "TPE":
                    import optuna
                    arm.opt.tell(arm._pending_optuna_trial, state=optuna.trial.TrialState.FAIL)
                    arm._pending_optuna_trial = None
                    t0 = time.perf_counter()
                    arm.opt.add_trial(optuna.trial.create_trial(params=dict(zip(R.PARAM_NAMES, p)),
                                                                distributions=arm._optuna_dists(),
                                                                value=float(r["efficiency_score"])))
                    tell_sec = time.perf_counter() - t0
                    arm.X.append(p); arm.y.append(float(r["efficiency_score"]))
                else:
                    tell_sec = arm.tell(p, float(r["efficiency_score"]))
                rows.append({"algo": algo, "run": run, "trial": t, "ask_sec": ask_sec, "tell_sec": tell_sec,
                             "spark_sec": r["duration_seconds"]})
    o = pd.DataFrame(rows)
    o["overhead_sec"] = o["ask_sec"] + o["tell_sec"]
    tab = o.groupby("algo").agg(mean_overhead_s=("overhead_sec", "mean"), median_overhead_s=("overhead_sec", "median"),
                                max_overhead_s=("overhead_sec", "max"), total_overhead_s_per_run=("overhead_sec", lambda s: s.sum() / o["run"].nunique()),
                                mean_spark_job_s=("spark_sec", "mean")).reindex(ALGO_ORDER).dropna(how="all")
    tab["overhead_pct_of_job"] = 100 * tab["mean_overhead_s"] / tab["mean_spark_job_s"]
    tab.round(4).to_csv(os.path.join(out_dir, "A3_optimizer_overhead.csv"))
    note(tab.round(4).to_string())
    note("NOT: Sureler bu analizi calistirdiginiz makineye aittir; metinde makineyi belirtin. "
         "TPE icin 'tell' suresi add_trial ile olculmustur.")
    return tab


def E1_validation(csv: str, out_dir: str, paper_best: Optional[Dict[str, float]] = None) -> Optional[pd.DataFrame]:
    from scipy.stats import wilcoxon, ttest_rel
    if not os.path.exists(csv):
        print(f"E1 dosyasi yok: {csv}")
        return None
    note("\n## E1. Adil baseline ve en iyi konfigurasyonlarin dogrulanmasi (ayni hacim, eslestirilmis)")
    v = pd.read_csv(csv)
    v = v[v["efficiency_score"] < FAILURE_THRESHOLD]
    piv = v.pivot_table(index="rep", columns="config", values="efficiency_score")
    rows = []
    for c in piv.columns:
        x = piv[c].dropna()
        row = {"config": c, "n": len(x), "mean_NES": x.mean(), "sd": x.std(ddof=1)}
        if c != "default" and "default" in piv:
            pair = piv[[c, "default"]].dropna()
            imp = 100 * (1 - pair[c] / pair["default"])
            lo, hi = t_ci(imp)
            row.update({"mean_improvement_vs_default_pct": imp.mean(), "imp_t95_lo": lo, "imp_t95_hi": hi,
                        "wilcoxon_p": wilcoxon(pair[c], pair["default"]).pvalue if len(pair) >= 2 else np.nan,
                        "paired_t_p_log": ttest_rel(np.log(pair[c]), np.log(pair["default"])).pvalue if len(pair) >= 2 else np.nan,
                        "n_pairs": len(pair)})
        if paper_best and c in paper_best:
            row["best_observed_in_search"] = paper_best[c]
            row["optimism_gap"] = x.mean() - paper_best[c]
        for k in ["n_broadcast_hash_join", "n_sort_merge_join", "n_skewed_partitions", "n_coalesced_partitions",
                  "max_read_partitions", "spill_bytes", "max_partition_skew_ratio", "duration_seconds"]:
            if k in v:
                row[k] = v[v["config"] == c][k].mean()
        rows.append(row)
    tab = pd.DataFrame(rows).sort_values("mean_NES")
    tab.round(4).to_csv(os.path.join(out_dir, "E1_validation_table.csv"), index=False)
    note(tab.round(3).to_string(index=False))
    note("Yorum: 'best_observed_in_search' 30 gurultulu olcumun minimumudur (asagi yonlu secim yanliligi); ")
    # sekil
    order = list(tab["config"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, c in enumerate(order):
        ys = piv[c].dropna().values
        col = "#888888" if c == "default" else PALETTE[i % len(PALETTE)]
        ax.scatter(np.full(len(ys), i) + np.linspace(-0.1, 0.1, len(ys)), ys, s=24, color=col,
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.hlines(ys.mean(), i - 0.25, i + 0.25, color=TEXT, lw=1.6, zorder=4)
    for rep in piv.index:  # eslestirme cizgileri
        ax.plot(range(len(order)), [piv.loc[rep, c] if c in piv else np.nan for c in order], color="#cccccc", lw=0.6, zorder=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylabel("NES (s / 1M rows)")
    ax.set_title("Re-evaluation at identical volumes (grey lines connect the same volume)", fontsize=10)
    _save(fig, out_dir, "E1_validation.png")
    return tab


def _arm_label(a: str) -> str:
    return {"A0_twophase_k0.01_rerun": "Two-phase (κ 2.0→0.01)", "A1_singlephase_k2.0": "Single-phase (κ=2.0)",
            "A2_switch15_k0.01": "Switch at 15", "A3_switch25_k0.01": "Switch at 25",
            "A4_twophase_k0.5": "Two-phase (κ 2.0→0.5)", "A5_twophase_k1.0": "Two-phase (κ 2.0→1.0)",
            "ORIG": "Original runs (two-phase)"}.get(a, a)


def E2_ablation(abl_dir: str, data_dir: str, out_dir: str) -> Optional[pd.DataFrame]:
    from scipy.stats import wilcoxon
    files = glob.glob(os.path.join(abl_dir, "*_run*_A*.csv"))
    if not files:
        print(f"E2 dosyasi yok: {abl_dir}")
        return None
    note("\n## E2. Iki-fazli strateji ablasyonu (ayni ilk-20 durum, ayni hacimler, ayni donanim donemi)")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        base = os.path.basename(f).replace(".csv", "")
        algo, run, arm = base.split("_", 2)
        df["algo"], df["run"], df["arm"] = algo, int(run.replace("run", "")), arm
        df["trial"] = np.arange(1, len(df) + 1)
        frames.append(df)

    for algo in sorted({fr["algo"].iloc[0] for fr in frames}):
        for run in sorted({int(fr["run"].iloc[0]) for fr in frames if fr["algo"].iloc[0] == algo}):
            try:
                o = R.load_original_run(data_dir, algo, run)
                o["algo"], o["run"], o["arm"] = algo, run, "ORIG"
                o["trial"] = np.arange(1, len(o) + 1)
                frames.append(o)
            except FileNotFoundError:
                pass
    a = _prep(pd.concat(frames, ignore_index=True))
    a = a[a["trial"] <= 30]
    complete = a.groupby(["algo", "run", "arm"])["trial"].max().reset_index()
    complete = complete[complete["trial"] >= 30]
    a = a.merge(complete[["algo", "run", "arm"]], on=["algo", "run", "arm"])
    rows = []
    for (algo, run, arm), g in a.groupby(["algo", "run", "arm"]):
        g = g[~g["failed"]].sort_values("trial")
        late = g[g["trial"] > PHASE_BOUNDARY]["efficiency_score"]
        rows.append({"algo": algo, "run": run, "arm": arm, "best_1_30": g["efficiency_score"].min(),
                     "best_21_30": late.min(), "mean_21_30": late.mean(), "sd_21_30": late.std(ddof=1),
                     "best_at_20": g[g["trial"] <= 20]["efficiency_score"].min()})
    per = pd.DataFrame(rows)
    per["gain_after_20"] = per["best_at_20"] - per["best_1_30"]
    per.round(4).to_csv(os.path.join(out_dir, "E2_per_run.csv"), index=False)
    summ = per.groupby(["algo", "arm"]).agg(n_runs=("run", "nunique"), best_1_30=("best_1_30", "mean"),
                                           best_21_30=("best_21_30", "mean"), mean_21_30=("mean_21_30", "mean"),
                                           sd_21_30=("sd_21_30", "mean"), gain_after_20=("gain_after_20", "mean")).reset_index()
    summ.round(3).to_csv(os.path.join(out_dir, "E2_summary.csv"), index=False)
    note(summ.round(3).to_string(index=False))
    tests = []
    for metric in ["best_1_30", "mean_21_30", "sd_21_30"]:
        p0 = per[per["arm"] == "A0_twophase_k0.01_rerun"].set_index(["algo", "run"])[metric]
        p1 = per[per["arm"] == "A1_singlephase_k2.0"].set_index(["algo", "run"])[metric]
        j = pd.concat([p0, p1], axis=1, keys=["A0", "A1"]).dropna()
        if len(j) >= 2:
            try:
                p = wilcoxon(j["A0"], j["A1"]).pvalue
            except Exception:
                p = np.nan
            tests.append({"metric": metric, "pairs": len(j), "mean_A0_two_phase": j["A0"].mean(),
                          "mean_A1_single_phase": j["A1"].mean(), "mean_diff_A0_minus_A1": (j["A0"] - j["A1"]).mean(),
                          "A0_better_count": int((j["A0"] < j["A1"]).sum()), "wilcoxon_p": p})
    if tests:
        tt = pd.DataFrame(tests)
        tt.round(4).to_csv(os.path.join(out_dir, "E2_A0_vs_A1_tests.csv"), index=False)
        note("A0 (iki-fazli) - A1 (tek-fazli), tum algoritma x kosu ciftleri:")
        note(tt.round(4).to_string(index=False))
    # sekil: algoritma basina, 21-30 denemelerinin dagilimi
    algos = [x for x in ["RF", "ET", "GBRT", "GP"] if x in set(a["algo"])]
    arms = [x for x in ["ORIG", "A0_twophase_k0.01_rerun", "A1_singlephase_k2.0", "A2_switch15_k0.01",
                        "A3_switch25_k0.01", "A4_twophase_k0.5", "A5_twophase_k1.0"] if x in set(a["arm"])]
    fig, axes = plt.subplots(1, len(algos), figsize=(3.4 * len(algos), 3.8), sharey=True, squeeze=False)
    for ax, algo in zip(axes[0], algos):
        data, labels, cols = [], [], []
        for i, arm in enumerate(arms):
            ys = a[(a["algo"] == algo) & (a["arm"] == arm) & (a["trial"] > PHASE_BOUNDARY) & (~a["failed"])]["efficiency_score"]
            if len(ys):
                data.append(ys.values); labels.append(_arm_label(arm)); cols.append("#999999" if arm == "ORIG" else PALETTE[i % 8])
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.75); patch.set_edgecolor("white")
        for med in bp["medians"]:
            med.set_color(TEXT)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_title(algo, fontsize=10)
    axes[0][0].set_ylabel("NES in trials 21-30 (lower is better)")
    _save(fig, out_dir, "E2_ablation_trials21_30.png")
    # sekil: en-iyi-su-ana-kadar egrileri (kollarin ortalamasi)
    fig, axes = plt.subplots(1, len(algos), figsize=(3.4 * len(algos), 3.4), sharey=True, squeeze=False)
    for ax, algo in zip(axes[0], algos):
        for i, arm in enumerate(arms):
            g = a[(a["algo"] == algo) & (a["arm"] == arm)].copy()
            if g.empty:
                continue
            g["bsf"] = g.groupby("run")["efficiency_score"].cummin()
            m = g.groupby("trial")["bsf"].mean()
            ax.plot(m.index, m.values, color="#999999" if arm == "ORIG" else PALETTE[i % 8],
                    lw=1.6 if arm != "ORIG" else 1.2, ls="--" if arm == "ORIG" else "-", label=_arm_label(arm))
        ax.axvline(PHASE_BOUNDARY + 0.5, color="#666666", lw=0.8, ls=":")
        ax.set_title(algo, fontsize=10)
        ax.set_xlabel("Trial")
    axes[0][0].set_ylabel("Best-so-far NES (mean over runs)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(4, len(l)), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    _save(fig, out_dir, "E2_ablation_best_so_far.png")
    return summ


def E3_skew(csv: str, out_dir: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(csv):
        print(f"E3 dosyasi yok: {csv}")
        return None
    note("\n## E3. Kontrollu skewJoin deneyi (diger parametreler sabit, ayni hacim)")
    s = pd.read_csv(csv)
    s = s[s["efficiency_score"] < FAILURE_THRESHOLD]
    rows = []
    for base, g in s.groupby("base_config"):
        t = g[g["skew"].astype(str).str.lower() == "true"]
        f = g[g["skew"].astype(str).str.lower() == "false"]
        pair = pd.merge(t[["rep", "efficiency_score"]], f[["rep", "efficiency_score"]], on="rep", suffixes=("_on", "_off"))
        diff = pair["efficiency_score_on"] - pair["efficiency_score_off"]
        lo, hi = t_ci(diff)
        rows.append({"base_config": base, "n_pairs": len(pair), "NES_skew_on": t["efficiency_score"].mean(),
                     "NES_skew_off": f["efficiency_score"].mean(), "mean_diff_on_minus_off": diff.mean(),
                     "diff_t95_lo": lo, "diff_t95_hi": hi,
                     "skew_join_triggered_share_on": t.get("skew_join_triggered", pd.Series(dtype=float)).astype(str).str.lower().eq("true").mean(),
                     "skewed_partitions_on": t.get("n_skewed_partitions", pd.Series(dtype=float)).mean(),
                     "max_partition_skew_ratio": g.get("max_partition_skew_ratio", pd.Series(dtype=float)).max(),
                     "BHJ_mean": g.get("n_broadcast_hash_join", pd.Series(dtype=float)).mean(),
                     "SMJ_mean": g.get("n_sort_merge_join", pd.Series(dtype=float)).mean()})
    tab = pd.DataFrame(rows)
    tab.round(4).to_csv(os.path.join(out_dir, "E3_skew_controlled.csv"), index=False)
    note(tab.round(3).to_string(index=False))
    note("Yorum anahtari: skew_join_triggered_share_on = 0 ise skewJoin acik olsa bile Spark hicbir bolumu carpik "
         "olarak isaretlememistir; bu durumda on/off farki skew join optimizasyonuna atfedilemez.")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bases = list(tab["base_config"])
    for i, b in enumerate(bases):
        for j, (sk, col) in enumerate([("true", PALETTE[0]), ("false", PALETTE[1])]):
            ys = s[(s["base_config"] == b) & (s["skew"].astype(str).str.lower() == sk)]["efficiency_score"].values
            ax.scatter(np.full(len(ys), i + (j - 0.5) * 0.3), ys, color=col, s=24, edgecolor="white", linewidth=0.8,
                       label=("skewJoin on" if sk == "true" else "skewJoin off") if i == 0 else None, zorder=3)
    ax.set_xticks(range(len(bases)))
    ax.set_xticklabels(bases, rotation=15, ha="right")
    ax.set_ylabel("NES (s / 1M rows)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("skewJoin on vs. off with all other parameters fixed", fontsize=10)
    _save(fig, out_dir, "E3_skew_controlled.png")
    return tab


def E4_volume(csv: str, out_dir: str) -> Optional[pd.DataFrame]:
    import statsmodels.formula.api as smf
    if not os.path.exists(csv):
        print(f"E4 dosyasi yok: {csv}")
        return None
    note("\n## E4. Hacim duyarliligi (parametreler sabit)")
    v = pd.read_csv(csv)
    v = v[v["efficiency_score"] < FAILURE_THRESHOLD].copy()
    v["sales_M"] = v["used_sales"] / 1e6
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, (c, g) in enumerate(v.groupby("config")):
        m = smf.ols("duration_seconds ~ sales_M", data=g).fit()
        a_, b_ = m.params["Intercept"], m.params["sales_M"]
        ci = m.conf_int()
        nes = g.groupby("sales_M")["efficiency_score"].mean()
        rows.append({"config": c, "fixed_cost_s": a_, "fixed_cost_lo": ci.loc["Intercept", 0], "fixed_cost_hi": ci.loc["Intercept", 1],
                     "marginal_s_per_1M": b_, "marginal_lo": ci.loc["sales_M", 0], "marginal_hi": ci.loc["sales_M", 1],
                     "R2": m.rsquared, "NES_at_min_volume": nes.iloc[0], "NES_at_max_volume": nes.iloc[-1],
                     "NES_change_pct_min_to_max": 100 * (nes.iloc[-1] / nes.iloc[0] - 1)})
        col = PALETTE[i % 8]
        axes[0].scatter(g["sales_M"], g["duration_seconds"], color=col, s=22, edgecolor="white", linewidth=0.8, label=c)
        xs = np.linspace(g["sales_M"].min(), g["sales_M"].max(), 20)
        axes[0].plot(xs, a_ + b_ * xs, color=col, lw=1.4)
        axes[1].plot(nes.index, nes.values, marker="o", ms=6, color=col, label=c)
    axes[0].set_xlabel("Sales rows (millions)"); axes[0].set_ylabel("Duration (s)")
    axes[0].set_title("Duration = fixed cost + marginal cost × volume", fontsize=10)
    axes[1].set_xlabel("Sales rows (millions)"); axes[1].set_ylabel("Mean NES (s / 1M rows)")
    axes[1].set_title("NES across volumes at fixed parameters", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    _save(fig, out_dir, "E4_volume_sensitivity.png")
    tab = pd.DataFrame(rows)
    tab.round(3).to_csv(os.path.join(out_dir, "E4_volume_sensitivity.csv"), index=False)
    note(tab.round(3).to_string(index=False))
    return tab


def E5_second_workload(e5_dir: str, out_dir: str) -> Optional[pd.DataFrame]:
    files = glob.glob(os.path.join(e5_dir, "*.csv"))
    files = [f for f in files if "validation" not in os.path.basename(f)]
    if not files:
        print(f"E5 dosyasi yok: {e5_dir}")
        return None
    note("\n## E5. Ikinci is yuku (Q2)")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        if "arm" not in df:
            continue
        df["trial"] = np.arange(1, len(df) + 1)
        frames.append(df)
    a = _prep(pd.concat(frames, ignore_index=True))
    fb = a[~a["failed"]].groupby(["algo", "arm"])["efficiency_score"].min().reset_index(name="final_best")
    tab = fb.groupby("algo")["final_best"].agg(["count", "mean", "std", "min"]).reset_index()
    tab.round(3).to_csv(os.path.join(out_dir, "E5_final_best.csv"), index=False)
    note(tab.round(3).to_string(index=False))
    v = os.path.join(e5_dir, "E5_validation.csv")
    if os.path.exists(v):
        E1_validation(v, out_dir)
    return tab


def run_all(data_dir: str, revision_dir: str, out_dir: Optional[str] = None, overhead: bool = True) -> None:
    out_dir = out_dir or os.path.join(revision_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    _SUMMARY.clear()
    note(f"# Revizyon analiz ozeti ({time.strftime('%Y-%m-%d %H:%M')})")
    d = None
    try:
        d = load_original(data_dir)
        A1_original_statistics(d, out_dir)
        A2_nes_volume(d, out_dir)
        if overhead:
            A3_overhead_replay(d, out_dir)
    except FileNotFoundError as e:
        print(e)
    paper_best = {"best_RF": 14.678, "best_ET": 14.741, "best_GBRT": 14.158, "best_GP": 15.468, "best_TPE": 14.380}
    E1_validation(os.path.join(revision_dir, "E1_validation", "validation.csv"), out_dir, paper_best)
    E2_ablation(os.path.join(revision_dir, "E2_ablation"), data_dir, out_dir)
    E3_skew(os.path.join(revision_dir, "E3_skew", "skew_controlled.csv"), out_dir)
    E4_volume(os.path.join(revision_dir, "E4_volume", "volume_sensitivity.csv"), out_dir)
    E5_second_workload(os.path.join(revision_dir, "E5_workload2"), out_dir)
    with open(os.path.join(out_dir, "ozet.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(_SUMMARY))
    print(f"\nOzet: {os.path.join(out_dir, 'ozet.md')}")

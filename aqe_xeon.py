from __future__ import annotations

import glob
import os
import shutil
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import aqe_revision as R

REQUIRED = "Intel(R) Xeon(R) CPU @ 2.20GHz"
MIN_PER_TRIAL = 5.0

E2_ALGOS = ["RF", "ET", "GBRT", "GP"]
E2_RUNS = [1, 2, 3, 4, 5]
E2_GROUPS = [["A0_twophase_k0.01_rerun", "A1_singlephase_k2.0"],
             ["A2_switch15_k0.01", "A4_twophase_k0.5", "A5_twophase_k1.0"],
             ["A3_switch25_k0.01"]]
E2_IMPORTED = {"A0_twophase_k0.01_rerun": 20, "A1_singlephase_k2.0": 20, "A2_switch15_k0.01": 15,
               "A3_switch25_k0.01": 25, "A4_twophase_k0.5": 20, "A5_twophase_k1.0": 20}
E5_ALGOS = ["RF", "ET", "GBRT", "GP", "TPE", "RANDOM"]
E5_SEEDS = [11, 22, 33]


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def cpu_ok(model, required: str = REQUIRED) -> bool:
    return isinstance(model, str) and required.lower() in model.lower()


def require_cpu(required: str = REQUIRED) -> str:
    model = R.hardware_fingerprint()["cpu_model"]
    if not cpu_ok(model, required):
        raise SystemExit(
            f"\n*** Bu oturumun CPU'su: {model}\n*** Gereken: '{required}'.")
    R.REQUIRED_CPU = required
    _log(f"CPU uygun: {model}  -> tum Spark isleri yalnizca '{required}' iceren CPU'da calisacak.")
    return model


def _validation_configs():
    c = {"default": None}
    for name, cfg in R.PAPER_BEST_CONFIGS.items():
        c[name] = R.real_from_human(cfg)
    return c


def expected_E1():
    return R.design_validation(_validation_configs(), reps=6, seed=2026)


def expected_E3():
    base = {"RFbest": R.real_from_human(R.PAPER_BEST_CONFIGS["best_RF"]), "default": None}
    return R.design_skew_controlled(base, reps=5, n_sales=15_000_000, n_cust=1_000_000, diag_reps=2)


def expected_E4():
    cfg = {"default": None, "best_RF": R.real_from_human(R.PAPER_BEST_CONFIGS["best_RF"])}
    return R.design_volume_sensitivity(cfg, sales_levels=(12_000_000, 14_000_000, 15_000_000, 16_000_000, 18_000_000),
                                       n_cust=1_000_000, reps=3)


FIXED = {
    "E1": ("E1_validation/validation.csv", expected_E1, "E1_validation", "E1_validation/plans", 1),
    "E3": ("E3_skew/skew_controlled.csv", expected_E3, "E3_skew", "E3_skew/plans", None),
    "E4": ("E4_volume/volume_sensitivity.csv", expected_E4, "E4_volume", None, None),
}

def _new_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "imported" in df:
        return df[~df["imported"].astype(str).str.lower().eq("true")]
    return df


def _cpu_summary(df: pd.DataFrame) -> str:
    if "cpu_model" not in df or df.empty:
        return "-"
    vc = df["cpu_model"].fillna("UNKNOWN").value_counts()
    return "; ".join(f"{k} ({v})" for k, v in vc.items())


def inventory(rev_dir: str, required: str = REQUIRED, e5_algos=E5_ALGOS, e5_seeds=E5_SEEDS,
              min_per_trial: float = MIN_PER_TRIAL) -> pd.DataFrame:
    rows = []
    for key, (rel, fn, exp, _, _) in FIXED.items():
        design = fn()
        p = os.path.join(rev_dir, rel)
        df = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=["cell_id", "cpu_model", "rep"])
        good = df[df["cpu_model"].apply(lambda m: cpu_ok(m, required))] if len(df) else df
        bad = df[~df.index.isin(good.index)]
        bad_reps = set(bad["rep"]) if len(bad) else set()
        keep_cells = set(good[~good["rep"].isin(bad_reps)]["cell_id"].astype(str)) if len(good) else set()
        missing = [d for d in design if str(d["cell_id"]) not in keep_cells]
        rows.append({"experiment": key, "unit": rel, "done_rows": len(df), "non_required_rows": len(bad),
                     "cpu_models": _cpu_summary(df), "remaining_jobs": len(missing),
                     "status": "TAMAM" if not missing else ("YENIDEN" if len(bad) else "EKSIK")})
    for algo in E2_ALGOS:
        for run in E2_RUNS:
            for group in E2_GROUPS:
                for arm in group:
                    p = os.path.join(rev_dir, "E2_ablation", f"{algo}_run{run}_{arm}.csv")
                    k = E2_IMPORTED[arm]
                    if os.path.exists(p):
                        df = pd.read_csv(p)
                        new = _new_rows(df)
                        nbad = int((~new["cpu_model"].apply(lambda m: cpu_ok(m, required))).sum()) if len(new) else 0
                        n = len(df)
                        cpu = _cpu_summary(new)
                    else:
                        n, nbad, cpu = 0, 0, "-"
                    remaining = (30 - k) if (nbad or n == 0) else max(0, 30 - n)
                    rows.append({"experiment": "E2", "unit": f"{algo}_run{run}_{arm}", "done_rows": n,
                                 "non_required_rows": nbad, "cpu_models": cpu, "remaining_jobs": remaining,
                                 "status": "TAMAM" if remaining == 0 else ("YENIDEN" if nbad else ("YOK" if n == 0 else "EKSIK"))})
    d5 = os.path.join(rev_dir, "E5_workload2")
    for s in e5_seeds:
        for algo in e5_algos:
            p = os.path.join(d5, f"Q2_{algo}_s{s}.csv")
            if os.path.exists(p):
                df = pd.read_csv(p)
                nbad = int((~df["cpu_model"].apply(lambda m: cpu_ok(m, required))).sum())
                n, cpu = len(df), _cpu_summary(df)
            else:
                n, nbad, cpu = 0, 0, "-"
            remaining = 30 if (nbad or n == 0) else max(0, 30 - n)
            rows.append({"experiment": "E5", "unit": f"Q2_{algo}_s{s}", "done_rows": n, "non_required_rows": nbad,
                         "cpu_models": cpu, "remaining_jobs": remaining,
                         "status": "TAMAM" if remaining == 0 else ("YENIDEN" if nbad else ("YOK" if n == 0 else "EKSIK"))})
    v = os.path.join(d5, "E5_validation.csv")
    n_cfg = 1 + len(e5_algos)
    if os.path.exists(v):
        df = pd.read_csv(v)
        bad = df[~df["cpu_model"].apply(lambda m: cpu_ok(m, required))]
        good_reps = set(df["rep"]) - set(bad["rep"])
        rem = sum(n_cfg - len(df[df["rep"] == r]) if r in good_reps else n_cfg for r in range(1, 5))
        rows.append({"experiment": "E5", "unit": "E5_validation", "done_rows": len(df), "non_required_rows": len(bad),
                     "cpu_models": _cpu_summary(df), "remaining_jobs": max(0, rem), "status": "TAMAM" if rem <= 0 else "EKSIK"})
    else:
        rows.append({"experiment": "E5", "unit": "E5_validation", "done_rows": 0, "non_required_rows": 0,
                     "cpu_models": "-", "remaining_jobs": 4 * n_cfg, "status": "YOK"})
    inv = pd.DataFrame(rows)
    tot = inv.groupby("experiment")["remaining_jobs"].sum()
    _log("Kalan is (tahmini, Q1 icin ~5 dk/is; E5'in suresi Q2'ye bagli):")
    for e, n in tot.items():
        print(f"    {e}: {n:4d} is  ≈ {n * min_per_trial / 60:5.1f} saat")
    print(f"    TOPLAM: {tot.sum()} is ≈ {tot.sum() * min_per_trial / 60:.1f} saat")
    return inv


def archive_non_required(rev_dir: str, required: str = REQUIRED, dry_run: bool = True,
                         e5_algos=E5_ALGOS, e5_seeds=E5_SEEDS) -> List[str]:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    arch = os.path.join(rev_dir, "_archive_nonxeon", stamp)
    actions = []

    def move(path):
        dst = os.path.join(arch, os.path.relpath(path, rev_dir))
        actions.append(f"TASI   {os.path.relpath(path, rev_dir)}")
        if not dry_run:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(path, dst)

    def trim_fixed(path):
        df = pd.read_csv(path)
        bad = df[~df["cpu_model"].apply(lambda m: cpu_ok(m, required))]
        if bad.empty:
            return
        reps = sorted(set(bad["rep"]))
        keep = df[~df["rep"].isin(reps)]
        actions.append(f"KIRP   {os.path.relpath(path, rev_dir)}: {len(df) - len(keep)} satir (tekrar bloklari {reps}) "
                       f"cikariliyor, {len(keep)} Xeon satiri kaliyor")
        if not dry_run:
            dst = os.path.join(arch, os.path.relpath(path, rev_dir))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(path, dst)
            if len(keep):
                keep.to_csv(path, index=False)
            else:
                os.remove(path)

    for key, (rel, _, _, _, _) in FIXED.items():
        p = os.path.join(rev_dir, rel)
        if os.path.exists(p):
            trim_fixed(p)
    p = os.path.join(rev_dir, "E5_workload2", "E5_validation.csv")
    if os.path.exists(p):
        trim_fixed(p)

    for algo in E2_ALGOS:
        for run in E2_RUNS:
            dirty_A1 = False
            for group in E2_GROUPS:
                files = [os.path.join(rev_dir, "E2_ablation", f"{algo}_run{run}_{a}.csv") for a in group]
                exist = [f for f in files if os.path.exists(f)]
                dirty = False
                for f in exist:
                    new = _new_rows(pd.read_csv(f))
                    if len(new) and (~new["cpu_model"].apply(lambda m: cpu_ok(m, required))).any():
                        dirty = True
                if "A3_switch25_k0.01" in group and dirty_A1:
                    dirty = True
                if dirty:
                    if "A1_singlephase_k2.0" in group:
                        dirty_A1 = True
                    for f in exist:
                        move(f)

    for s in e5_seeds:
        files = [os.path.join(rev_dir, "E5_workload2", f"Q2_{a}_s{s}.csv") for a in e5_algos]
        files += glob.glob(os.path.join(rev_dir, "E5_workload2", f"Q2_*_s{s}.csv"))
        exist = sorted(set(f for f in files if os.path.exists(f)))
        if any((~pd.read_csv(f)["cpu_model"].apply(lambda m: cpu_ok(m, required))).any() for f in exist):
            for f in exist:
                move(f)
    if not actions:
        _log("Arsivlenecek bir sey yok: tum mevcut sonuclar gereken CPU'da uretilmis.")
    else:
        _log(("[DENEME - hicbir sey degismedi] " if dry_run else "") + f"{len(actions)} islem:")
        for a in actions:
            print("   ", a)
        if not dry_run:
            _log(f"Eski dosyalar burada saklaniyor: {arch}")
    return actions


def run_fixed(rev_dir: str, base_path: str, which=("E1", "E3", "E4"), max_hours: Optional[float] = None,
              required: str = REQUIRED):
    require_cpu(required)
    for key in which:
        rel, fn, exp, plan_rel, plan_rep = FIXED[key]
        _log(f"===== {key} =====")
        R.run_fixed_design(fn(), os.path.join(rev_dir, rel), base_path, exp,
                           plan_dir=os.path.join(rev_dir, plan_rel) if plan_rel else None,
                           save_plan_for_rep=plan_rep, max_hours=max_hours)


def run_E2(rev_dir: str, base_path: str, algos=E2_ALGOS, runs=E2_RUNS, stages=(1, 2, 3),
           max_hours: Optional[float] = None, required: str = REQUIRED):
    require_cpu(required)
    out = os.path.join(rev_dir, "E2_ablation")
    t0 = time.time()
    for stage in stages:
        arms_names = E2_GROUPS[stage - 1]
        for algo in algos:
            for run in runs:
                left = None if max_hours is None else max_hours - (time.time() - t0) / 3600
                if left is not None and left <= 0:
                    _log("max_hours doldu; tekrar calistirinca devam eder."); return
                _log(f"===== E2 asama {stage} | {algo} run{run} | {', '.join(arms_names)} =====")
                arms = R.make_ablation_arms(base_path, out, algo, run, arms_names, seed=42)
                if arms:
                    R.run_lockstep(arms, base_path, order_seed=100 * stage + run, max_hours=left)


def run_E5(rev_dir: str, base_path: str, algos=E5_ALGOS, seeds=E5_SEEDS, validate: bool = True,
           val_reps: int = 4, max_hours: Optional[float] = None, required: str = REQUIRED):
    import glob as _g
    require_cpu(required)
    out = os.path.join(rev_dir, "E5_workload2")
    t0 = time.time()
    for s in seeds:
        left = None if max_hours is None else max_hours - (time.time() - t0) / 3600
        if left is not None and left <= 0:
            _log("max_hours doldu."); return
        arms = []
        for a in algos:
            sched = [(1, 2.0), (21, 0.01)] if a in ("RF", "ET", "GBRT", "GP") else None
            arms.append(R.Arm(f"Q2_{a}_s{s}", a, s, os.path.join(out, f"Q2_{a}_s{s}.csv"), schedule=sched,
                              run_id=s, experiment="E5", workload="Q2", volume_seed=f"E5|{s}"))
        _log(f"===== E5 tohum {s}: {', '.join(algos)} =====")
        R.run_lockstep(arms, base_path, order_seed=s, max_hours=left)
    if not validate:
        return
    done = all(os.path.exists(os.path.join(out, f"Q2_{a}_s{s}.csv")) and
               len(pd.read_csv(os.path.join(out, f"Q2_{a}_s{s}.csv"))) >= 30 for a in algos for s in seeds)
    if not done:
        _log("E5 optimizasyon kosulari bitmeden dogrulama baslatilmaz.")
        return
    configs = {"default": None}
    for a in algos:
        d = pd.concat([pd.read_csv(f) for f in _g.glob(os.path.join(out, f"Q2_{a}_s*.csv"))])
        d = d[d["efficiency_score"] < R.FAILURE_SCORE]
        best = d.loc[d["efficiency_score"].idxmin()]
        configs[f"Q2best_{a}"] = R.decode_params(R.encode_row(best))
        _log(f"  {a}: en iyi {configs[f'Q2best_{a}']} skor {best['efficiency_score']:.3f}")
    design = R.design_validation(configs, reps=val_reps, seed=5050, workload="Q2")
    R.run_fixed_design(design, os.path.join(out, "E5_validation.csv"), base_path, "E5_validation",
                       plan_dir=os.path.join(out, "plans"), max_hours=max_hours)

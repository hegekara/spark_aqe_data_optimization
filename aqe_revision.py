from __future__ import annotations

import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
import urllib.request
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="The objective has been evaluated at this point before.")
if not hasattr(np, "in1d"):
    np.in1d = np.isin

DEFAULT_BASE_PATH = "/content/drive/My Drive/Spark_AQE_Data"
FILES = {
    "sales": "sales-2.csv",
    "customers": "customers-2.csv",
    "products": "products-2.csv",
    "stores": "stores-2.csv",
}
BOUNDS = {"customers": (800_000, 1_200_000), "sales": (12_000_000, 18_000_000)}
NUM_PRODUCTS = 100_000
NUM_STORES = 5_000
FAILURE_SCORE = 9999.0
DRIVER_MEMORY = "4g"

REQUIRED_CPU: Optional[str] = None
EXECUTOR_MEMORY = "4g"

PARAM_NAMES = [
    "shuffle_power",
    "advisory_partition_size_mb",
    "skew_join_enabled",
    "skewed_partition_factor",
    "auto_broadcast_threshold_mb",
]

Q1_HEAVY = """
    WITH CustomerStats AS (
        SELECT c.customer_id, c.segment, c.city_code, SUM(sa.quantity * p.price) as total_spend,
               DENSE_RANK() OVER (PARTITION BY c.segment ORDER BY SUM(sa.quantity * p.price) DESC) as rank_in_segment,
               LAG(SUM(sa.quantity * p.price), 1, 0) OVER (PARTITION BY c.customer_id ORDER BY MAX(sa.date)) as prev_amt
        FROM sales sa JOIN customers c ON sa.customer_id = c.customer_id JOIN products p ON sa.product_id = p.product_id
        GROUP BY c.customer_id, c.segment, c.city_code
    ),
    StoreDailyMovingAvg AS (
        SELECT s.store_id, s.region, sa.date, SUM(sa.quantity) as daily_qty,
               AVG(SUM(sa.quantity)) OVER (PARTITION BY s.store_id ORDER BY sa.date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) as moving_avg_7d
        FROM sales sa JOIN stores s ON sa.store_id = s.store_id
        GROUP BY s.store_id, s.region, sa.date
    )
    SELECT cs.segment, sd.region, p.category_id, COUNT(DISTINCT sa.transaction_id) as txn_count,
           AVG(sa.quantity) as avg_qty,
           SUM(CASE WHEN sa.quantity > sd.moving_avg_7d THEN (sa.quantity * p.price) * 1.2
                    WHEN cs.rank_in_segment <= 1000 THEN (sa.quantity * p.price) * 0.9
                    ELSE (sa.quantity * p.price) END) as adjusted_revenue,
           STDDEV(sa.quantity) as qty_std_dev
    FROM sales sa JOIN CustomerStats cs ON sa.customer_id = cs.customer_id
    JOIN StoreDailyMovingAvg sd ON sa.store_id = sd.store_id AND sa.date = sd.date
    JOIN products p ON sa.product_id = p.product_id
    WHERE sa.quantity > 0 GROUP BY cs.segment, sd.region, p.category_id
    HAVING SUM(sa.quantity * p.price) > 1000 ORDER BY adjusted_revenue DESC
    """

Q2_STAR = """
    WITH ProductDaily AS (
        SELECT product_id, date, SUM(quantity) AS pd_qty, COUNT(*) AS pd_cnt
        FROM sales GROUP BY product_id, date
    )
    SELECT p.category_id, s.region, c.segment,
           SUM(sa.quantity * p.price) AS revenue,
           AVG(sa.quantity / pd.pd_qty) AS avg_share,
           COUNT(DISTINCT sa.customer_id) AS n_customers
    FROM sales sa
    JOIN ProductDaily pd ON sa.product_id = pd.product_id AND sa.date = pd.date
    JOIN products p ON sa.product_id = p.product_id
    JOIN customers c ON sa.customer_id = c.customer_id
    JOIN stores s ON sa.store_id = s.store_id
    GROUP BY p.category_id, s.region, c.segment
    """

WORKLOADS = {"Q1": Q1_HEAVY, "Q2": Q2_STAR}

REPORT_CONF_KEYS = [
    "spark.sql.adaptive.enabled",
    "spark.sql.adaptive.coalescePartitions.enabled",
    "spark.sql.adaptive.coalescePartitions.parallelismFirst",
    "spark.sql.adaptive.coalescePartitions.minPartitionSize",
    "spark.sql.adaptive.coalescePartitions.initialPartitionNum",
    "spark.sql.adaptive.advisoryPartitionSizeInBytes",
    "spark.sql.adaptive.skewJoin.enabled",
    "spark.sql.adaptive.skewJoin.skewedPartitionFactor",
    "spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes",
    "spark.sql.adaptive.forceOptimizeSkewedJoin",
    "spark.sql.adaptive.localShuffleReader.enabled",
    "spark.sql.adaptive.autoBroadcastJoinThreshold",
    "spark.sql.autoBroadcastJoinThreshold",
    "spark.sql.shuffle.partitions",
    "spark.sql.cbo.enabled",
    "spark.master",
    "spark.driver.memory",
]

PAPER_BEST_CONFIGS = {
    "best_GBRT": (128, 29, "false", 2, 157),
    "best_TPE": (16, 109, "true", 9, 166),
    "best_RF": (8, 24, "true", 7, 125),
    "best_ET": (128, 108, "true", 4, 137),
    "best_GP": (256, 112, "true", 6, 156),
}

ORIGINAL_FILE_PATTERNS = {
    "GBRT": "gbrt_local_optimization_history_semi_dynamic_{run}.csv",
    "RF": "rf_local_optimization_history_semi_dynamic_v2_{run}.csv",
    "GP": "gp_local_optimization_history_semi_dynamic_v2_{run}.csv",
    "ET": "et_local_optimization_history_semi_dynamic_v2_{run}.csv",
    "Optuna (TPE)": "optuna_tpe_optimization_history_{run}.csv",
}

ORIGINAL_COLUMNS = [
    "date", "shuffle_partitions", "advisory_partition_size", "skew_join_enabled",
    "skewed_partition_factor", "auto_broadcast_threshold", "used_customers", "used_products",
    "used_stores", "used_sales", "duration_seconds", "efficiency_score",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def skopt_dimensions():
    from skopt.space import Categorical, Integer
    return [
        Integer(1, 10, name="shuffle_power"),
        Integer(16, 1024, name="advisory_partition_size_mb"),
        Categorical(["true", "false"], name="skew_join_enabled"),
        Integer(2, 10, name="skewed_partition_factor"),
        Integer(10, 200, name="auto_broadcast_threshold_mb"),
    ]


def decode_params(params: Sequence) -> list:
    sp_pow, adv_mb, skew_en, skew_fac, bcast_mb = params
    return [2 ** int(sp_pow), f"{int(adv_mb)}mb", str(skew_en), int(skew_fac), int(bcast_mb) * 1024 * 1024]


def real_from_human(cfg: Tuple) -> list:
    sp, adv, skew, fac, bc = cfg
    return [int(sp), f"{int(adv)}mb", str(skew).lower(), int(fac), int(bc) * 1024 * 1024]


def encode_row(row) -> Optional[list]:
    try:
        sp = int(float(row["shuffle_partitions"]))
        sp_pow = max(1, min(10, int(math.log2(sp)) if sp > 0 else 1))
        adv_str = str(row["advisory_partition_size"]).lower().replace("mb", "")
        adv_mb = max(16, min(1024, int(float(adv_str))))
        skew_en = str(row["skew_join_enabled"]).lower()
        if skew_en not in ["true", "false"]:
            skew_en = "true"
        skew_fac = max(2, min(10, int(float(row["skewed_partition_factor"]))))
        bcast_mb = max(10, min(200, int(int(float(row["auto_broadcast_threshold"])) / (1024 * 1024))))
        return [sp_pow, adv_mb, skew_en, skew_fac, bcast_mb]
    except Exception:
        return None


def _cmd(c: str) -> str:
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"


_HW_CACHE: Optional[dict] = None


def hardware_fingerprint() -> dict:
    global _HW_CACHE
    if _HW_CACHE is not None:
        return _HW_CACHE
    cpu_model = ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except Exception:
        cpu_model = platform.processor()
    mem_gb = np.nan
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    mem_gb = round(int(line.split()[1]) / 1024 / 1024, 2)
                    break
    except Exception:
        pass
    _HW_CACHE = {"cpu_model": cpu_model, "n_cpus": os.cpu_count(), "mem_gb": mem_gb,
                 "hostname": platform.node()}
    return _HW_CACHE


def environment_report(base_path: str = DEFAULT_BASE_PATH, out_dir: Optional[str] = None) -> pd.DataFrame:
    from pyspark.sql import SparkSession
    import importlib

    rows = []
    hw = hardware_fingerprint()
    rows += [("Hardware", "CPU model", hw["cpu_model"]),
             ("Hardware", "Logical CPU cores", str(hw["n_cpus"])),
             ("Hardware", "Total RAM (GB)", str(hw["mem_gb"]))]
    disk = _cmd("df -h / | tail -1")
    rows.append(("Hardware", "Root disk (df -h /)", disk))
    rows.append(("Hardware", "lscpu (threads/core, sockets)",
                 _cmd("lscpu | grep -E 'Thread|Socket|Core\\(s\\)|MHz' | tr -s ' ' | paste -sd ';'")))
    rows.append(("Software", "OS", platform.platform()))
    rows.append(("Software", "Python", sys.version.split()[0]))
    rows.append(("Software", "Java", _cmd("java -version 2>&1 | head -1")))
    for mod in ["pyspark", "skopt", "sklearn", "optuna", "pandas", "numpy", "scipy"]:
        try:
            v = importlib.import_module(mod).__version__
        except Exception:
            v = "not installed"
        rows.append(("Software", mod, v))

    _stop_active_spark()
    spark = (SparkSession.builder.appName("AQE_env_report")
             .config("spark.driver.memory", DRIVER_MEMORY)
             .config("spark.executor.memory", EXECUTOR_MEMORY).getOrCreate())
    rows.append(("Spark", "spark.version", spark.version))
    rows.append(("Spark", "defaultParallelism", str(spark.sparkContext.defaultParallelism)))
    for k in REPORT_CONF_KEYS:
        rows.append(("Spark default", k, _conf_get(spark, k)))
    spark.stop()

    for name, fn in FILES.items():
        p = os.path.join(base_path, fn)
        size = f"{os.path.getsize(p) / 1024 / 1024:.1f} MB" if os.path.exists(p) else "NOT FOUND"
        rows.append(("Data", fn, size))

    df = pd.DataFrame(rows, columns=["group", "item", "value"])
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "environment_report.csv"), index=False)
        log(f"Ortam raporu kaydedildi: {os.path.join(out_dir, 'environment_report.csv')}")
    return df


def _conf_get(spark, key: str) -> str:
    try:
        v = spark.conf.get(key)
        return "None (unset)" if v is None else str(v)
    except Exception:
        return "None (unset)"


def _stop_active_spark():
    try:
        from pyspark.sql import SparkSession
        s = SparkSession.getActiveSession()
        if s is not None:
            s.stop()
    except Exception:
        pass


def build_spark(app_name: str, real_params: Optional[list], extra_conf: Optional[dict] = None):
    from pyspark.sql import SparkSession
    _stop_active_spark()
    b = (SparkSession.builder.appName(app_name)
         .config("spark.driver.memory", DRIVER_MEMORY)
         .config("spark.executor.memory", EXECUTOR_MEMORY)
         .config("spark.ui.showConsoleProgress", "false"))
    if real_params is not None:
        p_shuffle, p_advisory, p_skew_en, p_skew_factor, p_broadcast = real_params
        b = (b.config("spark.sql.adaptive.enabled", "true")
             .config("spark.sql.shuffle.partitions", str(p_shuffle))
             .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", str(p_advisory))
             .config("spark.sql.adaptive.skewJoin.enabled", str(p_skew_en))
             .config("spark.sql.adaptive.skewJoin.skewedPartitionFactor", str(p_skew_factor))
             .config("spark.sql.autoBroadcastJoinThreshold", str(p_broadcast)))
    for k, v in (extra_conf or {}).items():
        b = b.config(k, str(v))
    spark = b.getOrCreate()
    if real_params is not None:
        spark.conf.set("spark.sql.shuffle.partitions", str(real_params[0]))
        spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", str(real_params[1]))
        spark.conf.set("spark.sql.adaptive.skewJoin.enabled", str(real_params[2]))
        spark.conf.set("spark.sql.adaptive.skewJoin.skewedPartitionFactor", str(real_params[3]))
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", str(real_params[4]))
    for k, v in (extra_conf or {}).items():
        try:
            spark.conf.set(k, str(v))
        except Exception:
            pass
    try:
        spark.sparkContext.setLogLevel("ERROR")
    except Exception:
        pass
    return spark


def register_views(spark, base_path: str, n_sales: int, n_cust: int) -> None:
    spark.read.csv(f"{base_path}/{FILES['sales']}", header=True, inferSchema=True).limit(n_sales).createOrReplaceTempView("sales")
    spark.read.csv(f"{base_path}/{FILES['customers']}", header=True, inferSchema=True).limit(n_cust).createOrReplaceTempView("customers")
    spark.read.csv(f"{base_path}/{FILES['products']}", header=True, inferSchema=True).createOrReplaceTempView("products")
    spark.read.csv(f"{base_path}/{FILES['stores']}", header=True, inferSchema=True).createOrReplaceTempView("stores")


_SIZE_UNITS = {"B": 1, "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3, "TiB": 1024 ** 4,
               "KB": 1000, "MB": 1000 ** 2, "GB": 1000 ** 3}


def _first_number(s) -> float:
    if s is None:
        return 0.0
    s = str(s)
    if "\n" in s:
        s = s.split("\n", 1)[1]
    m = re.search(r"-?[\d,]+(\.\d+)?", s)
    return float(m.group(0).replace(",", "")) if m else 0.0


def _first_size_bytes(s) -> float:
    if s is None:
        return 0.0
    s = str(s)
    if "\n" in s:
        s = s.split("\n", 1)[1]
    m = re.search(r"([\d,]+(?:\.\d+)?)\s*(TiB|GiB|MiB|KiB|B|GB|MB|KB)\b", s)
    if not m:
        return 0.0
    return float(m.group(1).replace(",", "")) * _SIZE_UNITS[m.group(2)]


def _all_sizes_bytes(s) -> List[float]:
    if s is None:
        return []
    s = str(s)
    if "\n" in s:
        s = s.split("\n", 1)[1]
    return [float(a.replace(",", "")) * _SIZE_UNITS[u]
            for a, u in re.findall(r"([\d,]+(?:\.\d+)?)\s*(TiB|GiB|MiB|KiB|B|GB|MB|KB)\b", s)]


def fetch_last_execution(spark, must_contain: str = "save") -> Optional[dict]:
    try:
        url = spark.sparkContext.uiWebUrl
        app = spark.sparkContext.applicationId
        if not url:
            return None
        api = f"{url}/api/v1/applications/{app}/sql?details=true&planDescription=true&offset=0&length=100000"
        with urllib.request.urlopen(api, timeout=60) as r:
            data = json.load(r)
        cands = [e for e in data if must_contain in str(e.get("description", ""))] or data
        return max(cands, key=lambda e: e.get("id", -1)) if cands else None
    except Exception as e:
        log(f"  (uyari) REST plan metrikleri alinamadi: {e}")
        return None


def parse_plan_metrics(ex: Optional[dict]) -> Tuple[dict, str]:
    m = {"plan_ok": False, "n_broadcast_hash_join": 0, "n_sort_merge_join": 0, "n_shuffled_hash_join": 0,
         "n_exchange": 0, "n_aqe_shuffle_read": 0, "n_skewed_partitions": 0, "n_skewed_splits": 0,
         "n_coalesced_partitions": 0, "max_read_partitions": 0, "spill_bytes": 0.0,
         "n_skew_join_nodes": 0, "n_global_limit": 0,
         "max_partition_bytes": 0.0, "max_partition_skew_ratio": 0.0}
    if not ex:
        return m, ""
    plan_text = ex.get("planDescription", "") or ""
    m["plan_ok"] = True
    for n in ex.get("nodes", []):
        name = str(n.get("nodeName", ""))
        metrics = {mm.get("name"): mm.get("value") for mm in n.get("metrics", [])}
        if name.startswith("BroadcastHashJoin"):
            m["n_broadcast_hash_join"] += 1
        elif name.startswith("SortMergeJoin"):
            m["n_sort_merge_join"] += 1
            if "skew" in name.lower():
                m["n_skew_join_nodes"] += 1
        elif name.startswith("ShuffledHashJoin"):
            m["n_shuffled_hash_join"] += 1
            if "skew" in name.lower():
                m["n_skew_join_nodes"] += 1
        elif name == "Exchange":
            m["n_exchange"] += 1
        elif name.startswith("GlobalLimit"):
            m["n_global_limit"] += 1
        elif name.startswith("AQEShuffleRead"):
            m["n_aqe_shuffle_read"] += 1
            m["n_skewed_partitions"] += int(_first_number(metrics.get("number of skewed partitions")))
            m["n_skewed_splits"] += int(_first_number(metrics.get("number of skewed partition splits")))
            m["n_coalesced_partitions"] += int(_first_number(metrics.get("number of coalesced partitions")))
            m["max_read_partitions"] = max(m["max_read_partitions"], int(_first_number(metrics.get("number of partitions"))))
            sizes = _all_sizes_bytes(metrics.get("partition data size"))
            if len(sizes) >= 4 and sizes[2] > 0:
                m["max_partition_bytes"] = max(m["max_partition_bytes"], sizes[3])
                m["max_partition_skew_ratio"] = max(m["max_partition_skew_ratio"], sizes[3] / sizes[2])
        if "spill size" in metrics:
            m["spill_bytes"] += _first_size_bytes(metrics.get("spill size"))
    final_part = plan_text.split("== Initial Plan ==")[0]
    m["n_skew_join_nodes"] = max(m["n_skew_join_nodes"], len(re.findall(r"skew=true", final_part)))
    m["skew_join_triggered"] = bool(m["n_skewed_partitions"] > 0 or m["n_skew_join_nodes"] > 0)
    return m, plan_text


def effective_conf(spark) -> dict:
    keys = {
        "eff_shuffle_partitions": "spark.sql.shuffle.partitions",
        "eff_advisory": "spark.sql.adaptive.advisoryPartitionSizeInBytes",
        "eff_skew_join": "spark.sql.adaptive.skewJoin.enabled",
        "eff_skew_factor": "spark.sql.adaptive.skewJoin.skewedPartitionFactor",
        "eff_skew_threshold": "spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes",
        "eff_broadcast": "spark.sql.autoBroadcastJoinThreshold",
        "eff_coalesce": "spark.sql.adaptive.coalescePartitions.enabled",
        "eff_parallelism_first": "spark.sql.adaptive.coalescePartitions.parallelismFirst",
        "eff_local_shuffle_reader": "spark.sql.adaptive.localShuffleReader.enabled",
        "eff_aqe": "spark.sql.adaptive.enabled",
    }
    return {k: _conf_get(spark, v) for k, v in keys.items()}


def execute_trial(base_path: str, real_params: Optional[list], n_sales: int, n_cust: int,
                  workload: str = "Q1", extra_conf: Optional[dict] = None, app_name: str = "AQE_trial",
                  plan_file: Optional[str] = None) -> dict:
    if REQUIRED_CPU and REQUIRED_CPU.lower() not in str(hardware_fingerprint().get("cpu_model", "")).lower():
        raise RuntimeError(f"Bu makinenin CPU'su '{hardware_fingerprint().get('cpu_model')}', gereken: '{REQUIRED_CPU}'. "
                           "Calisma durduruldu; Runtime > Disconnect and delete runtime ile yeni makine alin.")
    sql = WORKLOADS[workload]
    spark = build_spark(app_name, real_params, extra_conf)
    eff = effective_conf(spark)
    register_views(spark, base_path, n_sales, n_cust)
    error = ""
    start = time.time()
    try:
        result = spark.sql(sql)
        result.write.format("noop").mode("overwrite").save()
        duration = time.time() - start
        score = duration / (n_sales / 1_000_000)
    except Exception as e:
        duration, score = FAILURE_SCORE, FAILURE_SCORE
        error = str(e)[:300]
    pm, plan_text = parse_plan_metrics(fetch_last_execution(spark)) if not error else (parse_plan_metrics(None)[0], "")
    if plan_file and plan_text:
        os.makedirs(os.path.dirname(plan_file), exist_ok=True)
        with open(plan_file, "w", encoding="utf-8") as f:
            f.write(plan_text)
    dp = spark.sparkContext.defaultParallelism
    try:
        spark.stop()
    except Exception:
        pass
    time.sleep(2)

    if real_params is None:
        rp = [eff["eff_shuffle_partitions"], eff["eff_advisory"], eff["eff_skew_join"],
              eff["eff_skew_factor"], eff["eff_broadcast"]]
    else:
        rp = real_params
    row = {
        "date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "shuffle_partitions": rp[0], "advisory_partition_size": rp[1], "skew_join_enabled": rp[2],
        "skewed_partition_factor": rp[3], "auto_broadcast_threshold": rp[4],
        "used_customers": n_cust, "used_products": NUM_PRODUCTS, "used_stores": NUM_STORES,
        "used_sales": n_sales, "duration_seconds": duration, "efficiency_score": score,
        "workload": workload, "error": error, "default_parallelism": dp,
    }
    row.update(hardware_fingerprint())
    row.update(eff)
    row.update(pm)
    return row


def append_row(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df_new = pd.DataFrame([row])
    if os.path.exists(path):
        old_cols = list(pd.read_csv(path, nrows=0).columns)
        if set(df_new.columns) - set(old_cols):
            old = pd.read_csv(path)
            pd.concat([old, df_new], ignore_index=True).to_csv(path, index=False)
            return
        df_new = df_new.reindex(columns=old_cols)
        df_new.to_csv(path, mode="a", header=False, index=False)
    else:
        df_new.to_csv(path, index=False)


def volume_draw(seed_key: str) -> Tuple[int, int]:
    r = random.Random(seed_key)
    n_cust = r.randint(*BOUNDS["customers"])
    n_sales = r.randint(*BOUNDS["sales"])
    return n_sales, n_cust


class Arm:

    def __init__(self, name: str, algo: str, seed: int, history_file: str, n_trials: int = 30,
                 schedule: Optional[List[Tuple[int, float]]] = None,
                 import_rows: Optional[pd.DataFrame] = None,
                 volume_plan: Optional[Dict[int, Tuple[int, int]]] = None,
                 volume_seed: Optional[str] = None, run_id: int = 1, experiment: str = "",
                 workload: str = "Q1", n_initial_points: int = 10):
        self.name, self.algo, self.seed = name, algo.upper(), int(seed)
        self.history_file, self.n_trials = history_file, int(n_trials)
        self.schedule = sorted(schedule or [(1, 2.0), (21, 0.01)])
        self.import_rows = import_rows
        self.volume_plan = volume_plan or {}
        self.volume_seed = volume_seed or f"{experiment}|{name}|{algo}|{run_id}|{seed}"
        self.run_id, self.experiment, self.workload = run_id, experiment, workload
        self.n_initial_points = n_initial_points
        self.X: List[list] = []
        self.y: List[float] = []
        self.opt = None
        self.opt_kappa = None
        self._pending_optuna_trial = None
        self.resumed = False

    def load(self):
        if not os.path.exists(self.history_file) and self.import_rows is not None and len(self.import_rows):
            imp = self.import_rows.copy().reset_index(drop=True)
            for i, (_, r) in enumerate(imp.iterrows(), start=1):
                row = {c: r.get(c, np.nan) for c in ORIGINAL_COLUMNS}
                row.update({"experiment": self.experiment, "arm": self.name, "algo": self.algo,
                            "run": self.run_id, "seed": self.seed, "trial": i, "kappa": np.nan,
                            "imported": True, "resumed": False, "ask_sec": np.nan, "tell_sec": np.nan,
                            "workload": self.workload})
                append_row(self.history_file, row)
            log(f"[{self.name}] {len(imp)} satir ice aktarildi -> {os.path.basename(self.history_file)}")
        if os.path.exists(self.history_file):
            df = pd.read_csv(self.history_file)
            df = df.dropna(subset=["efficiency_score"])
            for _, r in df.iterrows():
                p = encode_row(r)
                if p is not None:
                    self.X.append(p)
                    self.y.append(float(r["efficiency_score"]))
            n_imported = int(df["imported"].astype(str).str.lower().eq("true").sum()) if "imported" in df else 0
            if len(self.X) > n_imported:
                self.resumed = True
                log(f"[{self.name}] devam ediliyor: {len(self.X)} deneme mevcut")
        return self

    @property
    def next_trial(self) -> int:
        return len(self.X) + 1

    @property
    def finished(self) -> bool:
        return self.next_trial > self.n_trials

    def kappa_for(self, t: int) -> float:
        k = self.schedule[0][1]
        for start, kap in self.schedule:
            if t >= start:
                k = kap
        return k

    def _build_skopt(self, kappa: float):
        from skopt import Optimizer
        import skopt.optimizer.optimizer as _oo
        _oo.is_regressor = lambda base_estimator: True
        base = {"RANDOM": "dummy"}.get(self.algo, self.algo)
        kwargs = dict(dimensions=skopt_dimensions(), base_estimator=base, random_state=self.seed,
                      n_initial_points=self.n_initial_points)
        if base != "dummy":
            kwargs.update(acq_func="LCB", acq_func_kwargs={"kappa": kappa})
        opt = Optimizer(**kwargs)
        n_hist = len(self.X)
        if n_hist and n_hist < self.n_initial_points:
            for _ in range(n_hist):
                opt.space.rvs(random_state=opt.rng)
        if self.X:
            try:
                opt.tell(list(self.X), list(self.y))
            except ValueError:
                for xi, yi in zip(self.X, self.y):
                    try:
                        opt.tell(xi, yi)
                    except ValueError:
                        pass
        return opt

    def _build_optuna(self):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=self.seed)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        dists = self._optuna_dists()
        for xi, yi in zip(self.X, self.y):
            params = dict(zip(PARAM_NAMES, xi))
            study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=yi))
        return study

    @staticmethod
    def _optuna_dists():
        from optuna.distributions import IntDistribution, CategoricalDistribution
        return {"shuffle_power": IntDistribution(1, 10),
                "advisory_partition_size_mb": IntDistribution(16, 1024),
                "skew_join_enabled": CategoricalDistribution(["true", "false"]),
                "skewed_partition_factor": IntDistribution(2, 10),
                "auto_broadcast_threshold_mb": IntDistribution(10, 200)}

    def ask(self, t: int) -> Tuple[list, float, float]:
        kappa = self.kappa_for(t)
        t0 = time.perf_counter()
        if self.algo == "TPE":
            if self.opt is None:
                self.opt = self._build_optuna()
            trial = self.opt.ask(self._optuna_dists())
            self._pending_optuna_trial = trial
            point = [trial.params[n] for n in PARAM_NAMES]
            kappa = np.nan
        else:
            if self.opt is None or (self.algo != "RANDOM" and kappa != self.opt_kappa):
                if self.opt is not None:
                    log(f"[{self.name}] FAZ DEGISIMI: kappa {self.opt_kappa} -> {kappa}; model tum gecmisle yeniden kuruluyor")
                self.opt = self._build_skopt(kappa)
                self.opt_kappa = kappa
            point = self.opt.ask()
        return point, time.perf_counter() - t0, kappa

    def tell(self, point: list, y: float) -> float:
        t0 = time.perf_counter()
        if self.algo == "TPE":
            self.opt.tell(self._pending_optuna_trial, y)
            self._pending_optuna_trial = None
        else:
            try:
                self.opt.tell(point, y)
            except ValueError:
                pass
        self.X.append(list(point))
        self.y.append(float(y))
        return time.perf_counter() - t0

    def volume_for(self, t: int) -> Tuple[int, int]:
        if t in self.volume_plan:
            return self.volume_plan[t]
        return volume_draw(f"{self.volume_seed}|t{t}")

    def step(self, base_path: str, plan_dir: Optional[str] = None) -> dict:
        t = self.next_trial
        point, ask_sec, kappa = self.ask(t)
        real = decode_params(point)
        n_sales, n_cust = self.volume_for(t)
        phase = "global" if (not np.isnan(kappa) and kappa >= 1.0) else ("local" if not np.isnan(kappa) else "tpe")
        log(f"[{self.name}] deneme {t}/{self.n_trials} kappa={kappa} | sales={n_sales:,} cust={n_cust:,} | "
            f"shuffle={real[0]} adv={real[1]} skew={real[2]} fac={real[3]} bc={real[4] // (1024 * 1024)}MB")
        plan_file = os.path.join(plan_dir, f"{self.name}_t{t:02d}.txt") if plan_dir else None
        row = execute_trial(base_path, real, n_sales, n_cust, self.workload,
                            app_name=f"AQE_{self.name}_t{t}", plan_file=plan_file)
        tell_sec = self.tell(point, row["efficiency_score"])
        row.update({"experiment": self.experiment, "arm": self.name, "algo": self.algo, "run": self.run_id,
                    "seed": self.seed, "trial": t, "kappa": kappa, "phase": phase, "imported": False,
                    "resumed": self.resumed, "ask_sec": ask_sec, "tell_sec": tell_sec})
        append_row(self.history_file, row)
        log(f"[{self.name}]   -> sure {row['duration_seconds']:.1f} sn | skor {row['efficiency_score']:.3f} | "
            f"BHJ={row.get('n_broadcast_hash_join')} SMJ={row.get('n_sort_merge_join')} "
            f"skewedParts={row.get('n_skewed_partitions')} | ask {ask_sec * 1000:.0f} ms")
        return row


def run_lockstep(arms: List[Arm], base_path: str, plan_dir: Optional[str] = None, order_seed: int = 0,
                 max_hours: Optional[float] = None) -> None:

    t_start = time.time()
    for a in arms:
        a.load()
    while True:
        pending = [a for a in arms if not a.finished]
        if not pending:
            break
        if max_hours is not None and (time.time() - t_start) / 3600 > max_hours:
            log(f"max_hours={max_hours} doldu; guvenli sekilde duruldu. Hucreyi tekrar calistirip devam edebilirsiniz.")
            return
        t = min(a.next_trial for a in pending)
        group = [a for a in pending if a.next_trial == t]
        rnd = random.Random(f"{order_seed}|{t}")
        for a in rnd.sample(group, len(group)):
            a.step(base_path, plan_dir)
    log("Tum kollar tamamlandi.")


def run_fixed_design(design: List[dict], out_csv: str, base_path: str, experiment: str,
                     plan_dir: Optional[str] = None, save_plan_for_rep: Optional[int] = 1,
                     shuffle_seed: int = 0, block_key: str = "rep", max_hours: Optional[float] = None) -> pd.DataFrame:

    done = set()
    if os.path.exists(out_csv):
        done = set(pd.read_csv(out_csv)["cell_id"].astype(str))
        log(f"{len(done)} hucre zaten tamamlanmis, devam ediliyor.")
    blocks: Dict = {}
    for d in design:
        blocks.setdefault(d.get(block_key, 0), []).append(d)
    t_start = time.time()
    total = len(design)
    k = len(done)
    for bkey in sorted(blocks):
        items = blocks[bkey]
        random.Random(f"{shuffle_seed}|{bkey}").shuffle(items)
        for d in items:
            if str(d["cell_id"]) in done:
                continue
            if max_hours is not None and (time.time() - t_start) / 3600 > max_hours:
                log(f"max_hours={max_hours} doldu; duruldu. Tekrar calistirinca devam eder.")
                return pd.read_csv(out_csv)
            k += 1
            log(f"[{experiment}] {k}/{total} | {d['config']} | blok={bkey} | sales={d['n_sales']:,} cust={d['n_cust']:,}")
            pf = None
            if plan_dir and (save_plan_for_rep is None or d.get("rep") == save_plan_for_rep):
                pf = os.path.join(plan_dir, f"{d['cell_id']}.txt")
            row = execute_trial(base_path, d.get("real_params"), d["n_sales"], d["n_cust"], d.get("workload", "Q1"),
                                extra_conf=d.get("extra_conf"), app_name=f"AQE_{experiment}_{d['cell_id']}", plan_file=pf)
            meta = {kk: vv for kk, vv in d.items() if kk not in ("real_params", "extra_conf")}
            meta["extra_conf"] = json.dumps(d.get("extra_conf") or {})
            meta["experiment"] = experiment
            row.update(meta)
            append_row(out_csv, row)
            log(f"   -> {row['duration_seconds']:.1f} sn | skor {row['efficiency_score']:.3f} | "
                f"BHJ={row.get('n_broadcast_hash_join')} SMJ={row.get('n_sort_merge_join')} "
                f"skewedParts={row.get('n_skewed_partitions')} coalesced={row.get('n_coalesced_partitions')}")
    log(f"[{experiment}] tamamlandi -> {out_csv}")
    return pd.read_csv(out_csv)


def design_validation(configs: Dict[str, Optional[list]], reps: int = 6, seed: int = 2026,
                      workload: str = "Q1") -> List[dict]:
    design = []
    for rep in range(1, reps + 1):
        n_sales, n_cust = volume_draw(f"E1|{seed}|rep{rep}")
        for name, rp in configs.items():
            design.append({"cell_id": f"{name}_rep{rep}", "config": name, "real_params": rp,
                           "n_sales": n_sales, "n_cust": n_cust, "rep": rep, "workload": workload})
    return design


DIAG_SKEW_ARMS = {
    "diagNoBC": {"spark.sql.autoBroadcastJoinThreshold": "-1"},
    "diagNoBC_permissive": {"spark.sql.autoBroadcastJoinThreshold": "-1",
                            "spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes": "16mb",
                            "spark.sql.adaptive.skewJoin.skewedPartitionFactor": "2"},
}


def design_skew_controlled(base_configs: Dict[str, Optional[list]], reps: int = 5,
                           n_sales: int = 15_000_000, n_cust: int = 1_000_000,
                           diag_arms: Optional[Dict[str, dict]] = None, diag_reps: int = 2) -> List[dict]:
    diag_arms = DIAG_SKEW_ARMS if diag_arms is None else diag_arms
    design = []
    for rep in range(1, reps + 1):
        for base, rp in base_configs.items():
            for skew in ["true", "false"]:
                if rp is None:
                    real, extra = None, {"spark.sql.adaptive.skewJoin.enabled": skew}
                else:
                    real, extra = list(rp), None
                    real[2] = skew
                design.append({"cell_id": f"{base}_skew{skew}_rep{rep}", "config": f"{base}_skew{skew}",
                               "base_config": base, "skew": skew, "real_params": real, "extra_conf": extra,
                               "n_sales": n_sales, "n_cust": n_cust, "rep": rep})
    for rep in range(1, diag_reps + 1):
        for dname, dconf in diag_arms.items():
            for skew in ["true", "false"]:
                extra = dict(dconf)
                extra["spark.sql.adaptive.skewJoin.enabled"] = skew
                design.append({"cell_id": f"{dname}_skew{skew}_rep{rep}", "config": f"{dname}_skew{skew}",
                               "base_config": dname, "skew": skew, "real_params": None, "extra_conf": extra,
                               "n_sales": n_sales, "n_cust": n_cust, "rep": 100 + rep})
    return design


def design_volume_sensitivity(configs: Dict[str, Optional[list]],
                              sales_levels=(12_000_000, 14_000_000, 16_000_000, 18_000_000),
                              n_cust: int = 1_000_000, reps: int = 3) -> List[dict]:
    design = []
    for rep in range(1, reps + 1):
        for name, rp in configs.items():
            for s in sales_levels:
                design.append({"cell_id": f"{name}_S{s // 1_000_000}M_rep{rep}", "config": name,
                               "real_params": rp, "n_sales": int(s), "n_cust": int(n_cust), "rep": rep})
    return design


def original_history_path(data_dir: str, algo: str, run: int) -> str:
    key = {"TPE": "Optuna (TPE)"}.get(algo, algo)
    return os.path.join(data_dir, ORIGINAL_FILE_PATTERNS[key].format(run=run))


def load_original_run(data_dir: str, algo: str, run: int) -> pd.DataFrame:
    p = original_history_path(data_dir, algo, run)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Eski kosu dosyasi bulunamadi: {p}")
    df = pd.read_csv(p).reset_index(drop=True)
    return df


def volume_plan_from(df: pd.DataFrame, trials: Sequence[int]) -> Dict[int, Tuple[int, int]]:
    plan = {}
    for t in trials:
        if 1 <= t <= len(df):
            r = df.iloc[t - 1]
            plan[t] = (int(r["used_sales"]), int(r["used_customers"]))
    return plan


ABLATION_ARMS = {
    "A0_twophase_k0.01_rerun": (20, "orig", [(21, 0.01)]),
    "A1_singlephase_k2.0": (20, "orig", [(21, 2.0)]),
    "A2_switch15_k0.01": (15, "orig", [(16, 0.01)]),
    "A3_switch25_k0.01": (25, "A1", [(26, 0.01)]),
    "A4_twophase_k0.5": (20, "orig", [(21, 0.5)]),
    "A5_twophase_k1.0": (20, "orig", [(21, 1.0)]),
}


def make_ablation_arms(data_dir: str, out_dir: str, algo: str, run: int, arm_names: Sequence[str],
                       seed: int = 42, n_trials: int = 30, experiment: str = "E2_ablation") -> List[Arm]:
    orig = load_original_run(data_dir, algo, run)
    arms = []
    for an in arm_names:
        k, src, sched = ABLATION_ARMS[an]
        hist = os.path.join(out_dir, f"{algo}_run{run}_{an}.csv")
        if src == "orig":
            imp = orig.iloc[:k][ORIGINAL_COLUMNS]
        else:
            src_file = os.path.join(out_dir, f"{algo}_run{run}_A1_singlephase_k2.0.csv")
            if not os.path.exists(src_file):
                log(f"[{an}] icin once A1 kolu calismali; atlandi.")
                continue
            src_df = pd.read_csv(src_file)
            if len(src_df) < k:
                log(f"[{an}] A1 henuz {k} denemeye ulasmadi ({len(src_df)}); atlandi.")
                continue
            imp = src_df.iloc[:k][ORIGINAL_COLUMNS]
        schedule = [(1, 2.0)] + list(sched)
        vp = volume_plan_from(orig, range(k + 1, n_trials + 1))
        arms.append(Arm(name=f"{algo}_run{run}_{an}", algo=algo, seed=seed, history_file=hist,
                        n_trials=n_trials, schedule=schedule, import_rows=imp, volume_plan=vp,
                        run_id=run, experiment=experiment))
    return arms

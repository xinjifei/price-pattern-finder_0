"""命中组与随机基线的蒙特卡洛对照。

每只股票以"结束后仍有完整 20 日"的窗口为候选池；
每轮按该股票的有效命中数无放回抽样，先取股票内中位数，
再对全部股票等权取中位数，得到一轮随机基线的总体中位数。

输入 : analysis/forward_returns/output/forward_return_paths.csv
       data/<stock>.csv
输出 : analysis/evidence_test/output/random_baseline_<seed>.csv
       analysis/evidence_test/output/seed_comparison.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
PATHS_FILE = (
    ROOT / "analysis" / "forward_returns" / "output" / "forward_return_paths.csv"
)
DATA_DIR = ROOT / "data"
OUTPUT_DIR = SCRIPT_DIR / "output"
COMPARISON_FILE = OUTPUT_DIR / "seed_comparison.csv"

WINDOW_SIZE = 20
HORIZON = 20
ROUNDS = 5_000
SEEDS = (20261201, 20261202)
THRESHOLDS = (-0.005, -0.01, -0.02)


def load_hits() -> pd.DataFrame:
    """读取命中路径，只保留 ret_20 有效的命中。"""
    paths = pd.read_csv(PATHS_FILE, encoding="utf-8-sig")
    return paths.loc[paths["ret_20"].notna(), ["stock", "ret_20"]].reset_index(drop=True)


def hit_stats(hits: pd.DataFrame) -> pd.DataFrame:
    """按股票统计有效命中数 K_s 与命中中位数 H_s。"""
    stats = hits.groupby("stock")["ret_20"].agg(["count", "median"])
    return stats.rename(columns={"count": "K_s", "median": "H_s"})


def build_pool(stock: str) -> np.ndarray:
    """该股票所有结束后仍有完整 20 日数据的窗口的 ret_20。"""
    closes = pd.read_csv(DATA_DIR / f"{stock}.csv")["close"].to_numpy(dtype=float)
    end_indices = np.arange(WINDOW_SIZE - 1, len(closes) - HORIZON)
    return closes[end_indices + HORIZON] / closes[end_indices] - 1


def sample_median(rng: np.random.Generator, pool: np.ndarray, count: int) -> float:
    """从候选池无放回抽 count 个窗口，返回其中位数。"""
    picked = rng.choice(pool.size, size=count, replace=False)
    return float(np.median(pool[picked]))


def simulate(
    seed: int,
    stocks: list[str],
    counts: np.ndarray,
    pools: dict[str, np.ndarray],
) -> np.ndarray:
    """重复抽样，返回每轮的全场随机基线中位数 C_b。"""
    rng = np.random.default_rng(seed)
    baselines = np.empty(ROUNDS)
    for b in range(ROUNDS):
        stock_medians = [
            sample_median(rng, pools[stock], count)
            for stock, count in zip(stocks, counts)
        ]
        baselines[b] = np.median(stock_medians)
    return baselines


def summarize(seed: int, hit_median: float, baselines: np.ndarray) -> dict:
    """汇总计划要求的五项输出。"""
    baseline_median = float(np.median(baselines))
    difference = hit_median - baseline_median
    row = {
        "seed": seed,
        "H": hit_median,
        "median_C": baseline_median,
        "diff": difference,
        "left_tail": float(np.mean(baselines <= hit_median)),
    }
    for threshold in THRESHOLDS:
        row[f"reaches_{threshold:.1%}"] = difference <= threshold
    return row


def print_row(row: dict) -> None:
    """打印单个种子的五项输出。"""
    print(f"\n[随机种子 {row['seed']}]")
    print(f"命中组总体中位数 H        : {row['H']:.2%}")
    print(f"随机总体中位数的中位数 C  : {row['median_C']:.2%}")
    print(f"差异 H - median(C)        : {row['diff']:.2%}")
    print(f"随机 C <= H 的比例        : {row['left_tail']:.2%}")
    for threshold in THRESHOLDS:
        reached = "是" if row[f"reaches_{threshold:.1%}"] else "否"
        print(f"差异达到 {threshold:.1%}          : {reached}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not PATHS_FILE.exists():
        raise FileNotFoundError(f"请先运行 forward_returns.py 生成 {PATHS_FILE}")

    hits = load_hits()
    stats = hit_stats(hits)
    stocks = stats.index.tolist()
    counts = stats["K_s"].to_numpy()
    hit_median = float(np.median(stats["H_s"]))

    pools = {stock: build_pool(stock) for stock in stocks}
    stats["pool_size"] = [pools[stock].size for stock in stocks]

    print(f"有效命中 {len(hits)} 次，股票 {len(stocks)} 只")
    print(stats.to_string(float_format=lambda x: f"{x:.2%}"))

    rows = []
    for seed in SEEDS:
        baselines = simulate(seed, stocks, counts, pools)
        pd.DataFrame({"baseline_median": baselines}).to_csv(
            OUTPUT_DIR / f"random_baseline_{seed}.csv", index=False
        )
        row = summarize(seed, hit_median, baselines)
        print_row(row)
        rows.append(row)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(COMPARISON_FILE, index=False, encoding="utf-8-sig")

    print("\n[种子对比]")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.2%}"))
    print(f"对比汇总: {COMPARISON_FILE}")


if __name__ == "__main__":
    main()

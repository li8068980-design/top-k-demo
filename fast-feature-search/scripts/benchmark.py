import csv
import json
import os
import subprocess
import sys
import matplotlib.pyplot as plt

EXE = os.path.join(".", "search_engine.exe" if os.name == "nt" else "search_engine")
OUT_DIR = "results"
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

DATA = {
    "medium_10k": (
        os.path.join("student_data", "01_search", "medium_10k", "reference.tsv"),
        os.path.join("student_data", "01_search", "medium_10k", "queries.tsv"),
    ),
    "large_100k": (
        os.path.join("student_data", "01_search", "large_100k", "reference.tsv"),
        os.path.join("student_data", "01_search", "large_100k", "queries.tsv"),
    ),
}

def run_engine(db, query, algo, k=4, max_q=0, out_tsv=None):
    if out_tsv is None:
        out_tsv = os.path.join(OUT_DIR, f"tmp_{algo}.tsv")
    cmd = [EXE, "--db", db, "--query", query, "--k", str(k), "--algo", algo, "--out", out_tsv]
    if max_q > 0:
        cmd += ["--max-queries", str(max_q)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    line = proc.stderr.strip().splitlines()[-1]
    return json.loads(line)

def main():
    algos = ["v1", "v2", "v2_bsearch", "v3", "v4_bsearch", "v4_fast", "v4_prune"]
    rows = []

    print("=== 1. Running full benchmarks on medium_10k & large_100k ===")
    for ds_name, (db, q) in DATA.items():
        for a in algos:
            print(f"  Running {ds_name} | {a} ...", flush=True)
            res = run_engine(db, q, a, k=4, out_tsv=os.path.join(OUT_DIR, f"{ds_name}_{a}.tsv"))
            res["dataset"] = ds_name
            rows.append(res)
            print(f"    -> prep={res['prep_ms']:.2f}ms, query={res['query_ms']:.2f}ms, "
                  f"idx={res['index_mb']:.2f}MB, rss={res['peak_rss_mb']:.2f}MB")

    # 保存原始 CSV
    csv_path = os.path.join(OUT_DIR, "benchmark_summary.csv")
    fields = ["dataset", "algo", "refs", "queries", "k", "io_ms", "prep_ms",
              "query_ms", "total_ms", "index_mb", "peak_rss_mb",
              "postings_visited", "candidates_created"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # 生成可直接贴进 Report / README 的 Markdown 表格
    md_path = os.path.join(OUT_DIR, "summary_table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        for ds_name in ["medium_10k", "large_100k"]:
            f.write(f"### {ds_name}\n\n")
            f.write("| Algo | Prep (ms) | Query (ms) | Total (ms) | Index (MB) | Peak RSS (MB) | Postings Visited |\n")
            f.write("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
            for r in rows:
                if r["dataset"] == ds_name:
                    f.write(f"| `{r['algo']}` | {r['prep_ms']:.2f} | {r['query_ms']:.2f} | "
                            f"{r['total_ms']:.2f} | {r['index_mb']:.2f} | {r['peak_rss_mb']:.2f} | "
                            f"{r['postings_visited']:,} |\n")
            f.write("\n")

    print("\n=== 2. Running break-even query count curve on large_100k ===")
    q_counts = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    be_data = {a: [] for a in ["v2", "v3", "v4_fast"]}
    db_l, q_l = DATA["large_100k"]
    for Q in q_counts:
        for a in be_data:
            r = run_engine(db_l, q_l, a, k=4, max_q=Q)
            be_data[a].append(r["total_ms"])
        print(f"  Q={Q:3d} -> v2={be_data['v2'][-1]:.1f}ms, v3={be_data['v3'][-1]:.1f}ms, v4_fast={be_data['v4_fast'][-1]:.1f}ms")

    # ---------------------------------------------------------
    # Chart 1: Large 100k Time Breakdown (Log scale)
    # ---------------------------------------------------------
    plt.style.use("seaborn-v0_8-whitegrid")
    l_rows = [r for r in rows if r["dataset"] == "large_100k" and r["algo"] in ["v1", "v2", "v3", "v4_bsearch", "v4_fast", "v4_prune"]]
    labels = [r["algo"] for r in l_rows]
    prep_vals = [r["prep_ms"] for r in l_rows]
    query_vals = [r["query_ms"] for r in l_rows]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
    x = range(len(labels))
    w = 0.36
    b1 = ax.bar([i - w/2 for i in x], prep_vals, width=w, label="Preprocessing Time (ms)", color="#4C72B0")
    b2 = ax.bar([i + w/2 for i in x], query_vals, width=w, label="Query Time (500 queries, ms)", color="#DD8452")
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Time (ms, log scale)", fontsize=11)
    ax.set_title("large_100k (100k Refs, 500 Queries): Preprocessing vs Query Time", fontsize=12, fontweight="bold")
    ax.legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h * 1.12, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_time_breakdown.png"))
    plt.close()

    # ---------------------------------------------------------
    # Chart 2: Break-even Curve (Total Time vs Query Count Q)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    ax.plot(q_counts, be_data["v2"], marker="o", linewidth=2, label="V2: MergeSort + Two-Pointer (No Index)", color="#C44E52")
    ax.plot(q_counts, be_data["v3"], marker="s", linewidth=2, label="V3: Standard Inverted Index (unordered_map)", color="#4C72B0")
    ax.plot(q_counts, be_data["v4_fast"], marker="^", linewidth=2.4, label="V4-Fast: CSR + Flat Hash Dict", color="#55A868")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of Queries Q (log scale)", fontsize=11)
    ax.set_ylabel("Total Time = Prep + Query (ms, log scale)", fontsize=11)
    ax.set_title("large_100k: Break-Even Analysis (Index Cost vs Query Count)", fontsize=12, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_breakeven_curve.png"))
    plt.close()

    # ---------------------------------------------------------
    # Chart 3: Index Memory & Pruning Ablation on large_100k
    # ---------------------------------------------------------
    inv_algos = ["v3", "v4_bsearch", "v4_fast", "v4_prune"]
    inv_rows = [r for r in rows if r["dataset"] == "large_100k" and r["algo"] in inv_algos]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=200)

    idx_mbs = [r["index_mb"] for r in inv_rows]
    bars = ax1.bar(inv_algos, idx_mbs, color=["#4C72B0", "#8172B3", "#55A868", "#CCB974"], width=0.55)
    ax1.set_ylabel("Extra Index Memory (MB)", fontsize=10)
    ax1.set_title("Index Memory Footprint (large_100k)", fontsize=11, fontweight="bold")
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2, h + 1.5, f"{h:.1f} MB", ha="center", va="bottom", fontsize=9)

    posts = [r["postings_visited"] / 1000.0 for r in inv_rows]
    bars2 = ax2.bar(inv_algos, posts, color=["#4C72B0", "#8172B3", "#55A868", "#CCB974"], width=0.55)
    ax2.set_ylabel("Postings Visited (Thousands)", fontsize=10)
    ax2.set_title("Pruning Effect on Postings Visited (k=4)", fontsize=11, fontweight="bold")
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 6, f"{h:.1f}k", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_memory_and_pruning.png"))
    plt.close()

    print(f"\n[DONE] Saved CSV, Markdown table, and 3 charts in '{FIG_DIR}/'")

if __name__ == "__main__":
    main()
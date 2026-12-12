#!/usr/bin/env python3
"""Generate 4 publication-quality PNG presentation charts from `bench/cache/v2_*.json`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BENCH_DIR = Path(__file__).resolve().parent
CACHE_DIR = BENCH_DIR / "cache"
CHARTS_DIR = BENCH_DIR / "docs" / "charts"

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 180,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_json(name: str) -> Any:
    path = CACHE_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def short_pareto_label(engine: str, threads: str) -> str:
    if "VerifiedIndex (ord" in engine:
        return f"Ultrafine Index (ord, {threads})"
    if "VerifiedIndex (set" in engine:
        return f"Ultrafine Index (set, {threads})"
    if "VerifiedStore" in engine:
        return f"Ultrafine Store ({threads})"
    if "IndexFlat" in engine:
        return f"FAISS Flat FP32 ({threads})"
    if "SQ8 (raw" in engine:
        return f"FAISS SQ8 raw ({threads})"
    if "SQ8 + 3x" in engine:
        return f"FAISS SQ8+3x ({threads})"
    if "SQ8 + 5x" in engine:
        return f"FAISS SQ8+5x ({threads})"
    if "USearch HNSW-i8" in engine:
        return engine.replace("USearch HNSW-i8 ", "USearch i8 ").replace("M=32, ", "")
    if "USearch HNSW-f32" in engine:
        return engine.replace("USearch HNSW-f32 ", "USearch f32 ").replace("M=32, ", "")
    if "pgvector HNSW" in engine:
        return engine.replace("m=32, ", "")
    if "pgvector exact" in engine:
        return "pgvector exact"
    q = "Qdrant Edge" if "Edge" in engine else "Qdrant"
    if "Qdrant" in engine and "rescore=False" in engine:
        return f"{q} INT8 (no rescore)"
    if "Qdrant" in engine and "rescore=3x" in engine:
        return f"{q} INT8 (3x rescore)"
    return f"{engine} ({threads})"


def chart1_pareto_exact_island() -> Path:
    data = load_json("v2_standalone_pareto.json")
    rows = data["rows"]
    suites = [
        ("arxiv_100k_768d", "arXiv 100k × 768d (Cosine)"),
        ("dbpedia_100k_1536d", "DBpedia 100k × 1536d (Cosine)"),
    ]
    available_suites = [s for s in suites if any(r["suite"] == s[0] for r in rows)]
    if any(r["suite"] == "arxiv_1m_768d" for r in rows):
        available_suites.append(("arxiv_1m_768d", "arXiv 1M × 768d (Cosine)"))

    n_panels = len(available_suites)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 5.2), sharey=True)
    if n_panels == 1:
        axes = [axes]

    for ax, (suite_key, title) in zip(axes, available_suites):
        sub = [r for r in rows if r["suite"] == suite_key]
        # Keep key representative configs to avoid clutter
        keep: list[dict[str, Any]] = []
        for r in sub:
            eng = r["engine"]
            thr = r["threads"]
            if "ultrafine VerifiedIndex (" in eng and thr != "1T":
                keep.append(r)
            elif "ultrafine VerifiedIndex (" in eng and thr == "1T" and "1m" not in suite_key:
                keep.append(r)
            elif "IndexFlat" in eng and thr != "1T":
                keep.append(r)
            elif "SQ8 (raw" in eng and thr != "1T":
                keep.append(r)
            elif "SQ8 + 3x" in eng and thr != "1T":
                keep.append(r)
            elif "USearch HNSW-i8" in eng and "efS=64" in eng:
                keep.append(r)
            elif "USearch HNSW-f32" in eng and "efS=64" in eng:
                keep.append(r)
            elif "pgvector HNSW" in eng and "efS=64" in eng:
                keep.append(r)
            elif "Qdrant" in eng and "Edge" not in eng and ("rescore=False" in eng or "rescore=3x" in eng):
                keep.append(r)
            elif "Qdrant Edge" in eng and "rescore=3x" in eng:
                keep.append(r)

        ax.axhspan(99.0, 102.0, color="#e6f7ee", alpha=0.85, zorder=0)
        ax.text(
            0.03, 0.985, "100% Exact Island (INT16-ref certified)",
            transform=ax.transAxes, fontsize=8.5, color="#0d6e3f", fontweight="bold", va="top",
        )

        for r in keep:
            x = r["p50_ms"]
            y = 100.0 * r["exact_set_ref"]
            eng = r["engine"]
            if "ultrafine" in eng:
                color, marker, size, z = "#0b875b", "D", 100, 5
            elif "IndexFlat" in eng:
                color, marker, size, z = "#1f4e79", "s", 80, 4
            elif "SQ8" in eng:
                color, marker, size, z = "#d95f02", "^", 75, 3
            elif "Qdrant" in eng:
                color, marker, size, z = "#7570b3", "P", 80, 3
            elif "pgvector" in eng:
                color, marker, size, z = "#336791", "v", 70, 3
            else:
                color, marker, size, z = "#555555", "o", 65, 2

            ax.scatter(x, y, s=size, c=color, marker=marker, edgecolors="white", linewidths=0.8, zorder=z)
            lbl = short_pareto_label(eng, r["threads"])
            ha = "left"
            if "ultrafine" in eng and r["threads"] != "1T":
                offset, va, ha = (0, 8), "bottom", "center"
            elif "ultrafine" in eng:
                offset, va, ha = (4, 8) if suite_key == "arxiv_100k_768d" else (0, 8), "bottom", ("left" if suite_key == "arxiv_100k_768d" else "center")
            elif "IndexFlat" in eng:
                offset, va, ha = (0, -10), "top", "center"
            elif "SQ8 + 3x" in eng:
                offset, va, ha = (6, 4), "bottom", "left"
            elif "SQ8 (raw" in eng:
                offset, va, ha = (6, -6), "top", "left"
            elif "Qdrant" in eng and "rescore=3x" in eng:
                offset, va, ha = (-4, -8) if suite_key == "arxiv_100k_768d" else (6, -6), "top", ("right" if suite_key == "arxiv_100k_768d" else "left")
            elif "Qdrant" in eng:
                offset, va, ha = (0, -9), "top", "center"
            elif "pgvector" in eng:
                offset, va, ha = (6, -6) if suite_key == "arxiv_100k_768d" else (6, 4), ("top" if suite_key == "arxiv_100k_768d" else "bottom"), "left"
            elif "USearch HNSW-f32" in eng:
                offset, va, ha = (6, 4) if suite_key == "arxiv_100k_768d" else (6, -10), ("bottom" if suite_key == "arxiv_100k_768d" else "top"), "left"
            else:
                offset, va, ha = (6, 4), "bottom", "left"
            ax.annotate(
                f"{lbl}\n({r['ram_mb']:.0f}MB)",
                (x, y),
                textcoords="offset points",
                xytext=offset,
                ha=ha,
                va=va,
                fontsize=7.1,
                color=color,
                fontweight="bold" if "ultrafine" in eng else "normal",
            )

        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2g"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(right=max(r["p50_ms"] for r in keep) * 2.3)
        ax.set_title(title)
        ax.set_xlabel("Query Latency p50 (ms, log scale)")
        ax.set_ylim(28, 115)

    axes[0].set_ylabel("ExactSet@10 vs INT16-ref (%)")
    fig.suptitle("Exactness vs. Speed Pareto Frontier (k = 10)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = CHARTS_DIR / "chart1_pareto_exact_island.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart2_filter_selectivity_cliff() -> Path:
    data = load_json("v2_standalone_systems.json")
    rows = data["filter_selectivity_cliff"]

    # Group by engine
    by_eng: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_eng.setdefault(r["engine"], []).append(r)

    # Pick cleanest set of engines
    styles = {
        "ultrafine VerifiedStore (10T)": ("#0b875b", "-", "D", 2.4, "ultrafine VerifiedStore (indexed, 10T)"),
        "ultrafine VerifiedStore (1T)": ("#0b875b", "--", "d", 1.8, "ultrafine VerifiedStore (indexed, 1T)"),
        "FAISS IndexFlatIP + IDSelector (1T)": ("#1f4e79", "--", "s", 1.8, "FAISS IndexFlatIP + IDSelector"),
        "FAISS HNSW + IDSelector (efS=64)": ("#d95f02", "-", "^", 2.0, "FAISS HNSW + IDSelector ef64"),
        "Qdrant 1.20 HNSW+INT8 (3x)": ("#7570b3", "-", "P", 1.9, "Qdrant 1.20 HNSW+INT8 (3x)"),
        "Qdrant 1.20 exact=True": ("#9e9ac8", "--", "+", 1.6, "Qdrant 1.20 exact=True"),
        "LanceDB IVF_HNSW_SQ (prefilter)": ("#e7298a", "-.", "v", 1.8, "LanceDB IVF_HNSW_SQ (prefilter)"),
        "Chroma 1.5 HNSW (where)": ("#66a61e", ":", "o", 1.8, "Chroma 1.5 HNSW (where)"),
        "sqlite-vec (SQL JOIN exact)": ("#a6761d", "--", "x", 1.6, "sqlite-vec (JOIN post-filter)"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    for eng, (col, ls, mk, lw, short) in styles.items():
        pts = sorted(by_eng.get(eng, []), key=lambda x: x["selectivity_pct"])
        if not pts:
            continue
        xs = [p["selectivity_pct"] for p in pts]
        recs = [100.0 * p["recall_fp32"] for p in pts]
        lats = [p["p50_ms"] for p in pts]
        ax1.plot(xs, recs, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6, label=short)
        ax2.plot(xs, lats, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6, label=short)

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks([0.1, 1, 5, 10, 25, 50, 100])
        ax.set_xticklabels(["0.1%", "1%", "5%", "10%", "25%", "50%", "100%"])
        ax.set_xlabel("Filter Selectivity (% of 100k corpus passing compound filter)")

    ax1.set_ylabel("Recall@10 (%)")
    ax1.set_ylim(-3, 106)
    ax1.set_title("Recall@10 Under Compound Metadata Filters")

    ax2.set_yscale("log")
    ax2.set_ylabel("Query Latency p50 (ms, log scale)")
    ax2.set_title("Filtered Query Latency Across Selectivity")
    ax2.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Compound Metadata Filter Selectivity Cliff (100k × 768d arXiv, k = 10, v0.3.0 Indexed)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = CHARTS_DIR / "chart2_filter_selectivity_cliff.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart3_integrations_head_to_head() -> Path:
    lc = load_json("v2_integration_langchain.json")
    li = load_json("v2_integration_llamaindex.json")
    m0 = load_json("v2_integration_mem0.json")
    rig = load_json("v2_integration_rig.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

    # Panel A: LangChain 50k x 768d filter_1pct & MMR
    ax = axes[0, 0]
    lc_50k = [s for s in lc["scales"] if s["n_docs"] == 50_000][0]["rows"]
    eng_order = [
        ("UltrafineVectorStore", "Ultrafine"),
        ("FAISS (LangChain)", "FAISS\n(LC fetch_k=20)"),
        ("Chroma (LangChain)", "Chroma"),
        ("Qdrant (LangChain, qdrant-client local mode: pure Python, not the Qdrant engine)", "Qdrant\n(Python sim)"),
        ("InMemoryVectorStore", "InMemory"),
    ]
    x = np.arange(len(eng_order))
    w = 0.36
    f1_vals = []
    mmr_vals = []
    for key, _ in eng_order:
        f1 = next(r["p50_ms"] for r in lc_50k if r["engine"] == key and r["scenario"] == "filter_1pct")
        mmr = next(r["p50_ms"] for r in lc_50k if r["engine"] == key and r["scenario"] == "mmr_k10_fetch50")
        f1_vals.append(f1)
        mmr_vals.append(mmr)
    b1 = ax.bar(x - w / 2, f1_vals, width=w, color="#0b875b", label="1% Filtered p50 (ms)")
    b2 = ax.bar(x + w / 2, mmr_vals, width=w, color="#2b6cb0", label="MMR (k=10, fetch_k=50)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in eng_order], fontsize=8.5)
    ax.set_ylabel("p50 Latency (ms, log scale)")
    ax.set_title("LangChain (50k × 768d): Filtered RAG & Native MMR")
    ax.legend(fontsize=8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.2f}" if h < 10 else f"{h:.0f}", (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)

    # Panel B: LlamaIndex 50k Cold-Start Load + RSS
    ax = axes[0, 1]
    li_50k = [r for r in li["cold_start"] if r["n_docs"] == 50_000]
    li_order = [
        ("ultrafine_mmap", "Ultrafine\n(mmap)"),
        ("chroma", "Chroma"),
        ("faiss", "FAISS+\nDocstore"),
        ("simple", "Simple\nVectorStore"),
    ]
    x = np.arange(len(li_order))
    loads = [next(r["load_ms"] for r in li_50k if r["engine"] == k) for k, _ in li_order]
    rss_vals = [next(r["rss_delta_after_q_mb"] for r in li_50k if r["engine"] == k) for k, _ in li_order]
    b1 = ax.bar(x - w / 2, loads, width=w, color="#0b875b", label="Cold Load Time (ms)")
    b2 = ax.bar(x + w / 2, rss_vals, width=w, color="#d97706", label="RSS After 1st Query (MB)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in li_order], fontsize=8.5)
    ax.set_ylabel("ms / MB (log scale)")
    ax.set_title("LlamaIndex (50k × 768d): Zero-Docstore Cold-Start & RSS")
    ax.legend(fontsize=8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.0f}", (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)

    # Panel C: Mem0 8-Thread Concurrent Agent Churn (ops/s)
    ax = axes[1, 0]
    churn = m0["concurrent_churn"]
    names = [
        r["engine"]
        .replace("UltrafineMem0VectorStore", "Ultrafine\nMem0")
        .replace("Mem0 Qdrant (server)", "Mem0 Qdrant\n(server)")
        .replace("Mem0 ChromaDB", "Mem0\nChromaDB")
        .replace("Mem0 FAISS (mutex O(N) rebuild)", "Mem0 FAISS\n(mutex O(N))")
        for r in churn
    ]
    ops = [r["ops_per_sec"] for r in churn]
    colors = ["#0b875b" if "Ultrafine" in r["engine"] else "#64748b" for r in churn]
    bars = ax.bar(np.arange(len(names)), ops, width=0.55, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(top=max(ops) * 2.5)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Throughput (ops/sec, log scale)")
    ax.set_title("Mem0 (8 Threads, 10k Memories): Concurrent Mixed Churn")
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:,.0f}/s", (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.8)

    # Panel D: Rig 50k x 384d RAM & Latency
    ax = axes[1, 1]
    rig_50k = [r for r in rig["scale_sweep"] if r["n_docs"] == 50_000]
    rig_order = [
        ("UltrafineVectorStore (mmap)", "Ultrafine\n(mmap)"),
        ("UltrafineVectorStore (in-memory)", "Ultrafine\n(RAM)"),
        ("InMemoryVectorStore (LSH 16x10)", "Rig LSH\n(57.8% ExSet)"),
        ("InMemoryVectorStore (BruteForce f64)", "Rig Brute\n(f64)"),
    ]
    x = np.arange(len(rig_order))
    lats_ms = [next(r["p50_us"] / 1000.0 for r in rig_50k if r["engine"] == k) for k, _ in rig_order]
    rams = [next(r["vector_ram_mb"] for r in rig_50k if r["engine"] == k) for k, _ in rig_order]
    b1 = ax.bar(x - w / 2, lats_ms, width=w, color="#0b875b", label="p50 Latency (ms)")
    b2 = ax.bar(x + w / 2, rams, width=w, color="#2b6cb0", label="Vector RAM (MB)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in rig_order], fontsize=8.5)
    ax.set_ylabel("ms / MB (log scale)")
    ax.set_title("Rig (50k × 384d): 6.92× RAM Reduction & Exact Speed")
    ax.legend(fontsize=8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.2f}" if h < 10 else f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)

    fig.suptitle("Consumer Framework Integration Benchmarks (Zero Mocks, Real Embeddings)", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout()
    out = CHARTS_DIR / "chart3_integrations_head_to_head.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart4_exact_reads_scaling() -> Path:
    pareto = load_json("v2_standalone_pareto.json")["rows"]
    hist = load_json("v2_standalone_systems.json")["certificate_histogram"]

    # Collect (label, n_docs, uf_reads) across corpus sizes
    targets = [
        ("scifact_384d", "scifact\n(5.2k × 384d)"),
        ("arxiv_100k_768d", "arXiv\n(100k × 768d)"),
        ("dbpedia_100k_1536d", "DBpedia\n(100k × 1536d)"),
        ("dbpedia_500k_1536d", "DBpedia\n(500k × 1536d)"),
        ("arxiv_1m_768d", "arXiv\n(1M × 768d)"),
        ("sift_1m_128d_l2", "SIFT-1M\n(1M × 128d L2)"),
    ]
    pts = []
    for key, label in targets:
        match = [
            r for r in pareto
            if r["suite"] == key and "ultrafine" in r["engine"] and r["exact_reads"] > 0
        ]
        if match:
            r = match[0]
            pts.append((label, r["n_docs"], r["exact_reads"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    x = np.arange(len(pts))
    w = 0.27
    uf_reads = [p[2] for p in pts]
    heur_3x = [30.0 for _ in pts]
    full_scan = [p[1] for p in pts]

    b1 = ax1.bar(x - w, uf_reads, width=w, color="#0b875b", label="Ultrafine Certified Boundary Reads (100% INT16-ref)")
    b2 = ax1.bar(x, heur_3x, width=w, color="#d95f02", label="Heuristic 3× Oversampling (Unproven)")
    b3 = ax1.bar(x + w, full_scan, width=w, color="#94a3b8", label="Exact FP32 Full Scan (N reads)")

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[0] for p in pts], fontsize=8.2)
    ax1.set_ylabel("Exact Vectors Read per Query (log scale)")
    ax1.set_title("Exact Reads Performed vs. Corpus Size (5k → 1M)")
    ax1.legend(fontsize=7.8, loc="upper left")
    for bar, (_, n_d, rds) in zip(b1, pts):
        pruned = 100.0 * (1.0 - rds / n_d)
        ax1.annotate(f"{rds:.1f}\n({pruned:.2f}%)", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.8, color="#0b875b", fontweight="bold")

    # Right panel: Disk bytes read per query (ordered=False vs ordered=True vs 3x FP32)
    ds_order = [
        ("scifact_384d", "scifact\n384d"),
        ("nfcorpus_384d", "nfcorpus\n384d"),
        ("arxiv_100k_768d", "arXiv 100k\n768d"),
        ("dbpedia_100k_1536d", "DBpedia 100k\n1536d"),
    ]
    xh = np.arange(len(ds_order))
    uf_set_kb = [next(r["disk_bytes_per_q_uf"] / 1024.0 for r in hist if r["dataset"] == k and not r["ordered"]) for k, _ in ds_order]
    uf_ord_kb = [next(r["disk_bytes_per_q_uf"] / 1024.0 for r in hist if r["dataset"] == k and r["ordered"]) for k, _ in ds_order]
    fp32_3x_kb = [next(r["disk_bytes_per_q_3x_fp32"] / 1024.0 for r in hist if r["dataset"] == k and not r["ordered"]) for k, _ in ds_order]

    ax2.bar(xh - w, uf_set_kb, width=w, color="#0b875b", label="Ultrafine ordered=False (zero-read W_sure)")
    ax2.bar(xh, uf_ord_kb, width=w, color="#2b6cb0", label="Ultrafine ordered=True (exact scores)")
    ax2.bar(xh + w, fp32_3x_kb, width=w, color="#d95f02", label="3× FP32 Oversampling (no proof)")
    ax2.set_xticks(xh)
    ax2.set_xticklabels([lbl for _, lbl in ds_order], fontsize=8.5)
    ax2.set_ylabel("Exact Disk Bytes Read per Query (KiB)")
    ax2.set_title("Per-Query Disk I/O Footprint (99.45%–99.994% Pruned)")
    ax2.legend(fontsize=7.8)
    for idx_b, (vs, vo, v3) in enumerate(zip(uf_set_kb, uf_ord_kb, fp32_3x_kb)):
        ax2.annotate(f"{vs:.1f}", (xh[idx_b] - w, vs), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.2)
        ax2.annotate(f"{vo:.1f}", (xh[idx_b], vo), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.2)
        ax2.annotate(f"{v3:.0f}", (xh[idx_b] + w, v3), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.2)

    fig.suptitle("Formal Certificate Pruning & Exact-Read Discipline (k = 10)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = CHARTS_DIR / "chart4_exact_reads_scaling.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (
        chart1_pareto_exact_island,
        chart2_filter_selectivity_cliff,
        chart3_integrations_head_to_head,
        chart4_exact_reads_scaling,
    ):
        out = fn()
        print(f"[chart] {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

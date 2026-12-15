"""The one chart: nDCG@10 against added rerank latency, one line per stage-1 retriever.

The x-axis is stage-2 latency added per query (p50, ms); the y-axis is test nDCG@10. Each retriever
is a line: a point at x=0 for stage-1 alone, then one point per k in the sweep, annotated with k. The
chart makes the lab's whole question legible at a glance: does paying more reranking latency buy more
nDCG, and where does it stop being worth it. Rendered with a light background to match the portfolio.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CurvePoint:
    k: int  # 0 means stage-1 alone
    added_latency_ms: float
    ndcg10: float


@dataclass(frozen=True, slots=True)
class Curve:
    retriever: str
    points: list[CurvePoint]


def render(curves: list[Curve], out_path: Path | str, *, title: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=140)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    colours = {"BM25": "#1f77b4", "dense": "#d62728", "hybrid": "#2ca02c"}
    # BM25 and hybrid can coincide (if the dev sweep sets the dense weight to 0); a dashed BM25 line
    # stays visible when it sits exactly under hybrid, rather than being hidden by it.
    styles = {"BM25": "--", "dense": "-", "hybrid": "-"}
    for curve in curves:
        xs = [p.added_latency_ms for p in curve.points]
        ys = [p.ndcg10 for p in curve.points]
        colour = colours.get(curve.retriever)
        ax.plot(
            xs,
            ys,
            marker="o",
            label=curve.retriever,
            color=colour,
            linewidth=1.8,
            linestyle=styles.get(curve.retriever, "-"),
        )
        for p in curve.points:
            if p.k:
                ax.annotate(
                    f"k={p.k}",
                    (p.added_latency_ms, p.ndcg10),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=8,
                    color="#444444",
                )

    ax.set_xlabel("added rerank latency per query, p50 (ms)")
    ax.set_ylabel("nDCG@10 (test)")
    if title:
        ax.set_title(title)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out

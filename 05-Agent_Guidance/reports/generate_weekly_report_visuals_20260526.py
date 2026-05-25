"""Generate Chinese weekly-report visuals from local COPD project artifacts.

The script intentionally uses only the Python standard library plus numpy and
pandas, because the current COPD environment does not include matplotlib/PIL.
Outputs are SVG files that remain traceable and editable.
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "02-Data_Processed"
OUT = ROOT / "05-Agent_Guidance" / "reports" / "visuals_20260526"
OUT.mkdir(parents=True, exist_ok=True)

RANK_NAMES = {
    0: "正常",
    1: "早期风险",
    2: "PRISm",
    3: "轻度",
    4: "中度",
    5: "重度",
}

COLORS = {
    0: "#2F6B5F",
    1: "#7AA95C",
    2: "#D6A13D",
    3: "#E07A3F",
    4: "#C94D44",
    5: "#7A2E3A",
}


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def svg_page(width: int, height: int, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#F7F4EA"/>
<style>
text {{ font-family: "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", sans-serif; fill: #20302D; }}
.title {{ font-size: 34px; font-weight: 700; }}
.subtitle {{ font-size: 17px; fill: #53615D; }}
.label {{ font-size: 18px; }}
.small {{ font-size: 14px; fill: #53615D; }}
.value {{ font-size: 18px; font-weight: 700; }}
</style>
{body}
</svg>
"""


def write_svg(name: str, width: int, height: int, body: str) -> None:
    (OUT / name).write_text(svg_page(width, height, body), encoding="utf-8")


def bar_distribution(labels: pd.Series) -> None:
    counts = labels.value_counts().sort_index().to_dict()
    max_count = max(counts.values())
    x0, y0 = 210, 130
    chart_w, bar_h, gap = 720, 42, 23
    rows = []
    for i, rank in enumerate(range(6)):
        count = int(counts.get(rank, 0))
        pct = count / len(labels) * 100
        y = y0 + i * (bar_h + gap)
        w = chart_w * count / max_count
        rows.append(f'<text class="label" x="62" y="{y + 28}">Rank {rank}：{esc(RANK_NAMES[rank])}</text>')
        rows.append(f'<rect x="{x0}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="7" fill="{COLORS[rank]}"/>')
        rows.append(f'<text class="value" x="{x0 + w + 14:.1f}" y="{y + 28}">{count:,} 人（{pct:.1f}%）</text>')
    body = f"""
<text class="title" x="60" y="60">六级 COPD 标签分布</text>
<text class="subtitle" x="60" y="92">来源：02-Data_Processed/labels.csv；总样本 {len(labels):,} 人</text>
{''.join(rows)}
<text class="small" x="60" y="560">说明：该图描述队列标签构成，不代表模型性能或临床风险推断。</text>
"""
    write_svg("01_中文标签分布.svg", 1000, 600, body)


def split_distribution(aligned_labels: np.ndarray) -> None:
    splits = {
        "训练集": np.load(DATA / "train_idx.npy"),
        "验证集": np.load(DATA / "val_idx.npy"),
        "测试集": np.load(DATA / "test_idx.npy"),
    }
    x0, y0 = 170, 155
    chart_w, row_h, gap = 720, 54, 55
    rows = []
    for row, (name, idx) in enumerate(splits.items()):
        y = y0 + row * (row_h + gap)
        total = len(idx)
        rows.append(f'<text class="label" x="64" y="{y + 35}">{name}</text>')
        cursor = x0
        for rank in range(6):
            count = int(np.sum(aligned_labels[idx] == rank))
            w = chart_w * count / total
            rows.append(f'<rect x="{cursor:.1f}" y="{y}" width="{w:.1f}" height="{row_h}" fill="{COLORS[rank]}"/>')
            if w > 44:
                rows.append(f'<text class="small" x="{cursor + w / 2:.1f}" y="{y + 34}" text-anchor="middle" fill="#FFFFFF">{count}</text>')
            cursor += w
        rows.append(f'<text class="value" x="{x0 + chart_w + 18}" y="{y + 35}">{total:,} 人</text>')
    legend = []
    for i, rank in enumerate(range(6)):
        lx = 170 + i * 126
        legend.append(f'<rect x="{lx}" y="500" width="18" height="18" fill="{COLORS[rank]}"/>')
        legend.append(f'<text class="small" x="{lx + 26}" y="515">Rank {rank}</text>')
    body = f"""
<text class="title" x="60" y="60">训练、验证、测试划分分布</text>
<text class="subtitle" x="60" y="92">来源：aligned_labels.npy 与固定划分索引；三组索引互不重叠</text>
{''.join(rows)}
{''.join(legend)}
<text class="small" x="60" y="560">关注点：Rank 5 在测试集中仅 8 人，正式建模必须报告逐类召回率。</text>
"""
    write_svg("02_中文划分分布.svg", 1000, 600, body)


def modality_summary() -> None:
    labels_n = len(pd.read_csv(DATA / "labels.csv"))
    m1 = np.load(DATA / "modality1_tabular.npy", mmap_mode="r").shape
    m2 = np.load(DATA / "modality2_spirometry.npy", mmap_mode="r").shape
    m3 = np.load(DATA / "modality3_microbiome.npy", mmap_mode="r").shape
    aligned = np.load(DATA / "aligned_labels.npy", mmap_mode="r").shape[0]
    cards = [
        ("标签", f"{labels_n:,} 人", "六级 COPD 状态"),
        ("临床表格", f"{m1[0]:,} × {m1[1]}", "问卷、体测、实验室"),
        ("肺功能波形", f"{m2[0]:,} × {m2[1]} × {m2[2]}", "容量与流速双通道"),
        ("口腔微生物", f"{m3[0]:,} × {m3[1]}", "CLR、Alpha、PCoA"),
        ("三模态交集", f"{aligned:,} 人", "按 SEQN 显式对齐"),
    ]
    body_parts = [
        '<text class="title" x="60" y="60">数据产物与三模态对齐概览</text>',
        '<text class="subtitle" x="60" y="92">来源：02-Data_Processed 下的标签、模态矩阵和对齐矩阵</text>',
    ]
    for i, (title, value, note) in enumerate(cards):
        x = 60 + (i % 3) * 305
        y = 145 + (i // 3) * 170
        body_parts.append(f'<rect x="{x}" y="{y}" width="270" height="125" rx="12" fill="#FFFFFF" stroke="#D9D1BF"/>')
        body_parts.append(f'<text class="label" x="{x + 24}" y="{y + 36}">{esc(title)}</text>')
        body_parts.append(f'<text class="title" x="{x + 24}" y="{y + 78}" font-size="30">{esc(value)}</text>')
        body_parts.append(f'<text class="small" x="{x + 24}" y="{y + 105}">{esc(note)}</text>')
    body_parts.append('<path d="M690 330 C760 330, 760 430, 835 430" fill="none" stroke="#2F6B5F" stroke-width="5"/>')
    body_parts.append('<text class="small" x="60" y="555">说明：当前已完成工程级数据准备；模型效果尚未运行，不能报告性能结论。</text>')
    write_svg("03_中文数据产物概览.svg", 1000, 600, "".join(body_parts))


def main() -> None:
    labels_df = pd.read_csv(DATA / "labels.csv")
    aligned_labels = np.load(DATA / "aligned_labels.npy")
    bar_distribution(labels_df["COPD_Rank"])
    split_distribution(aligned_labels)
    modality_summary()
    print(f"Generated visuals in: {OUT}")


if __name__ == "__main__":
    main()

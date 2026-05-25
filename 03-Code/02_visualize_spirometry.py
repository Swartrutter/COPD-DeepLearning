import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 设置高水平科研绘图风格
plt.style.use('seaborn-v0_8-paper')
sns.set_theme(style="whitegrid", rc={"axes.edgecolor": ".15", "xtick.bottom": True, "ytick.left": True})

BASE_DIR = Path("01-Data_Raw")
OUT_DIR  = Path("02-Data_Processed")
PLOT_DIR = Path("04-Plots")
PLOT_DIR.mkdir(exist_ok=True)

print("加载数据中...")
labels = pd.read_csv(OUT_DIR / "labels.csv")
seqn_arr = np.load(OUT_DIR / "modality2_seqn.npy")
tensors = np.load(OUT_DIR / "modality2_spirometry.npy")

# 寻找典型样本
normal_seqn = labels[labels["COPD_Rank"] == 0].iloc[0]["SEQN"]
severe_seqn = labels[labels["COPD_Rank"] >= 4].iloc[0]["SEQN"]

# 寻找索引
idx_normal = np.where(seqn_arr == normal_seqn)[0][0]
idx_severe = np.where(seqn_arr == severe_seqn)[0][0]

vol_normal = tensors[idx_normal, 0, :]
flow_normal = tensors[idx_normal, 1, :]

vol_severe = tensors[idx_severe, 0, :]
flow_severe = tensors[idx_severe, 1, :]

# 时间轴 (1200点 = 12秒)
time_axis = np.linspace(0, 12, 1200)

fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=300)
fig.suptitle('Deep Learning Input Representation: Normal vs. Severe COPD\nDual-Channel 1D Time-Series and Reconstructed F-V Manifold', 
             fontsize=20, fontweight='bold', y=0.98)

colors = {'Normal': '#2E86AB', 'Severe': '#D62828'}

# ----------------- Row 1: Normal Patient -----------------
# 1.1 V-T Curve
axes[0, 0].plot(time_axis, vol_normal, color=colors['Normal'], linewidth=2.5)
axes[0, 0].set_title(f'Channel 0: Volume-Time (Rank 0 - Normal)\nSEQN: {int(normal_seqn)}', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Time (Seconds)', fontsize=12)
axes[0, 0].set_ylabel('Normalized Volume', fontsize=12)
axes[0, 0].fill_between(time_axis, vol_normal, color=colors['Normal'], alpha=0.1)

# 1.2 F-T Curve
axes[0, 1].plot(time_axis, flow_normal, color=colors['Normal'], linewidth=2.5)
axes[0, 1].set_title('Channel 1: Flow-Time', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Time (Seconds)', fontsize=12)
axes[0, 1].set_ylabel('Normalized Flow', fontsize=12)
axes[0, 1].fill_between(time_axis, flow_normal, color=colors['Normal'], alpha=0.1)

# 1.3 F-V Loop
axes[0, 2].plot(vol_normal, flow_normal, color=colors['Normal'], linewidth=2.5)
axes[0, 2].set_title('Latent Manifold: Flow-Volume Loop', fontsize=14, fontweight='bold')
axes[0, 2].set_xlabel('Normalized Volume', fontsize=12)
axes[0, 2].set_ylabel('Normalized Flow', fontsize=12)
# 标记呼气峰流速
peak_idx = np.argmax(flow_normal)
axes[0, 2].scatter(vol_normal[peak_idx], flow_normal[peak_idx], color='gold', s=100, zorder=5, label='PEF')
axes[0, 2].legend()

# ----------------- Row 2: Severe COPD Patient -----------------
# 2.1 V-T Curve
axes[1, 0].plot(time_axis, vol_severe, color=colors['Severe'], linewidth=2.5)
axes[1, 0].set_title(f'Channel 0: Volume-Time (Rank >= 4 - Severe)\nSEQN: {int(severe_seqn)}', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Time (Seconds)', fontsize=12)
axes[1, 0].set_ylabel('Normalized Volume', fontsize=12)
axes[1, 0].fill_between(time_axis, vol_severe, color=colors['Severe'], alpha=0.1)

# 2.2 F-T Curve
axes[1, 1].plot(time_axis, flow_severe, color=colors['Severe'], linewidth=2.5)
axes[1, 1].set_title('Channel 1: Flow-Time', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Time (Seconds)', fontsize=12)
axes[1, 1].set_ylabel('Normalized Flow', fontsize=12)
axes[1, 1].fill_between(time_axis, flow_severe, color=colors['Severe'], alpha=0.1)

# 2.3 F-V Loop
axes[1, 2].plot(vol_severe, flow_severe, color=colors['Severe'], linewidth=2.5)
axes[1, 2].set_title('Latent Manifold: Flow-Volume Loop\nNotice the distinct "Scooped" coving', fontsize=14, fontweight='bold')
axes[1, 2].set_xlabel('Normalized Volume', fontsize=12)
axes[1, 2].set_ylabel('Normalized Flow', fontsize=12)
# 标记呼气峰流速
peak_idx2 = np.argmax(flow_severe)
axes[1, 2].scatter(vol_severe[peak_idx2], flow_severe[peak_idx2], color='gold', s=100, zorder=5, label='PEF')
axes[1, 2].legend()

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
out_path = PLOT_DIR / "spirometry_dual_channel_comparison.png"
plt.savefig(out_path, bbox_inches='tight')
print(f"✅ 绘图完成，已保存至 {out_path}")

import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path("01-Data_Raw")
OUT_DIR  = Path("02-Data_Processed")
OUT_DIR.mkdir(exist_ok=True)

RANK_NAMES = {0: "Normal", 1: "Pre-COPD", 2: "PRISm",
              3: "Mild_COPD", 4: "Mod_COPD", 5: "Sev_COPD"}

def calc_fev1_pred(age, height_cm, gender, race):
    """
    Hankinson 1999 reference equations for FEV1 (Liters)
    Age >= 20
    gender: 1=Male, 2=Female
    race (RIDRETH1): 1=Mexican American, 2=Other Hispanic, 3=NH White, 4=NH Black, 5=Other
    """
    if pd.isna(age) or pd.isna(height_cm) or pd.isna(gender) or pd.isna(race):
        return np.nan
        
    h2 = height_cm ** 2
    a2 = age ** 2
    
    if gender == 1: # Male
        if race == 3: # NH White
            return 0.5536 - 0.01303 * age - 0.000172 * a2 + 0.00014098 * h2
        elif race == 4: # NH Black
            return 0.3411 - 0.02309 * age + 0.00013194 * h2
        else: # MA & Others
            return 0.2376 - 0.00891 * age + 0.0001846 * h2
    elif gender == 2: # Female
        if race == 3: # NH White
            return 0.4333 - 0.00361 * age - 0.000194 * a2 + 0.0001149 * h2
        elif race == 4: # NH Black
            return 0.3433 - 0.01283 * age - 0.000097 * a2 + 0.00010846 * h2
        else: # MA & Others
            return 0.3560 - 0.01833 * age + 0.00012428 * h2
    return np.nan

# ─────────────────────────────────────────
# 1. 批量读取模块数据
# ─────────────────────────────────────────
def read_nhanes_module(sub_dir, file_prefix):
    dfs = []
    for cycle, suffix in [("2009-2010", "_F.XPT"), ("2011-2012", "_G.XPT")]:
        path = BASE_DIR / cycle / sub_dir / f"{file_prefix}{suffix}"
        # try lowercase extensions
        if not path.exists():
            path = path.with_suffix(".xpt")
        if path.exists():
            df = pd.read_sas(path)
            # 解码 bytes
            for col in df.columns:
                if df[col].dtype == object:
                    df[col] = df[col].apply(lambda x: x.decode("utf-8", errors="ignore").strip() if isinstance(x, bytes) else x)
            df["cycle"] = cycle
            dfs.append(df)
        else:
            print(f"  警告: 文件未找到 {path}")
    if dfs:
        combined = pd.concat(dfs, ignore_index=True)
        combined["SEQN"] = pd.to_numeric(combined["SEQN"], errors="coerce")
        combined = combined.dropna(subset=["SEQN"])
        combined["SEQN"] = combined["SEQN"].astype(int)
        return combined
    return pd.DataFrame()

print("=" * 60)
print("STEP 0-1: 读取标签构建所需各模块")
print("=" * 60)

demo = read_nhanes_module("Demographics", "DEMO")
print(f"  DEMO: {demo.shape}")
bmx = read_nhanes_module("Examination", "BMX")
print(f"  BMX:  {bmx.shape}")
spx = read_nhanes_module("Examination", "SPX")
print(f"  SPX:  {spx.shape}")
rdq = read_nhanes_module("Questionnaire", "RDQ")
print(f"  RDQ:  {rdq.shape}")

# ─────────────────────────────────────────
# 2. 数据合并与指标计算
# ─────────────────────────────────────────
print("\nSTEP 0-2: 合并并计算 FEV1%pred 和 FEV1/FVC")

df = spx[["SEQN", "SPXNFEV1", "SPXNFVC", "SPXBFEV1", "SPXBFVC"]].copy()

# 核心逻辑：如果有 Bron 后数据，使用 Bron 后数据；否则使用 Baseline 数据
# 这是因为 NHANES 仅对基线有气流受限的受试者进行 Bron 测试
df["FEV1_Final"] = df["SPXBFEV1"].fillna(df["SPXNFEV1"]) / 1000.0
df["FVC_Final"]  = df["SPXBFVC"].fillna(df["SPXNFVC"]) / 1000.0

df = df.dropna(subset=["FEV1_Final", "FVC_Final"])
print(f"  有肺功能的样本: {len(df)}")

df = df.merge(demo[["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1"]], on="SEQN", how="left")
df = df.merge(bmx[["SEQN", "BMXHT"]], on="SEQN", how="left")

# RDQ 特征提取 (1=有症状, 2=无, 7/9=未知)
for col in ["RDQ031", "RDQ050", "RDQ070"]:
    if col in rdq.columns:
        rdq[col] = pd.to_numeric(rdq[col], errors="coerce")
        rdq[col] = rdq[col].apply(lambda x: 1 if x == 1 else (0 if x == 2 else np.nan))
rdq = rdq.rename(columns={"RDQ031": "Cough", "RDQ050": "Phlegm", "RDQ070": "Wheeze"})
df = df.merge(rdq[["SEQN", "Cough", "Phlegm", "Wheeze"]], on="SEQN", how="left")

df["FEV1_FVC_Ratio"] = df["FEV1_Final"] / df["FVC_Final"]

# 计算预计值
df["FEV1_pred_L"] = df.apply(lambda row: calc_fev1_pred(
    age=row["RIDAGEYR"], height_cm=row["BMXHT"], 
    gender=row["RIAGENDR"], race=row["RIDRETH1"]
), axis=1)

df["FEV1pct_pred"] = (df["FEV1_Final"] / df["FEV1_pred_L"]) * 100

print(f"  计算后含 FEV1pct_pred 的有效样本数: {df['FEV1pct_pred'].notna().sum()}")

# ─────────────────────────────────────────
# 3. 六分类标签编码
# ─────────────────────────────────────────
print("\nSTEP 0-3: 六分类标签编码")

def assign_rank(row):
    ratio  = row["FEV1_FVC_Ratio"]
    pct    = row["FEV1pct_pred"]
    cough  = row.get("Cough",  np.nan)
    phlegm = row.get("Phlegm", np.nan)
    wheeze = row.get("Wheeze", np.nan)

    if pd.isna(ratio) or pd.isna(pct):
        return np.nan

    if ratio >= 0.7:
        if pct >= 80:
            # 需要问卷
            all_missing = all(pd.isna(v) for v in [cough, phlegm, wheeze])
            if all_missing:
                return np.nan  # 无法判断 Rank 0 vs 1
            has_symptom = any(v == 1 for v in [cough, phlegm, wheeze] if not pd.isna(v))
            return 1 if has_symptom else 0
        else:
            return 2  # PRISm
    else:  # 阻塞性
        if pct >= 80:
            return 3  # Mild COPD (GOLD 1)
        elif pct >= 50:
            return 4  # Mod COPD  (GOLD 2)
        else:
            return 5  # Sev COPD  (GOLD 3/4)

df["COPD_Rank"] = df.apply(assign_rank, axis=1)

# 清理与统计
valid = df.dropna(subset=["COPD_Rank"]).copy()
valid["COPD_Rank"] = valid["COPD_Rank"].astype(int)
invalid_count = len(df) - len(valid)

print(f"\n  有效标签样本: {len(valid)} 人")
print(f"  因缺失排除: {invalid_count} 人")
print(f"\n  各分类分布:")
dist = valid["COPD_Rank"].value_counts().sort_index()
for rank, count in dist.items():
    pct = count / len(valid) * 100
    print(f"    Rank {rank} ({RANK_NAMES[rank]:12s}): {count:5d} 人  ({pct:.1f}%)")

# 输出
out_cols = ["SEQN", "FEV1_Final", "FVC_Final", "FEV1_FVC_Ratio",
            "FEV1pct_pred", "Cough", "Phlegm", "Wheeze", "COPD_Rank"]
valid[out_cols].to_csv(OUT_DIR / "labels.csv", index=False)
print(f"\n  [DONE] 已保存: {OUT_DIR / 'labels.csv'}")
print(f"  形状: {valid[out_cols].shape}")

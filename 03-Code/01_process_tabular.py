"""
STEP 1: 临床特征表格数据提取与预处理
========================================
输入：
  - 各个 XPT 模块数据
  - 02-Data_Processed/labels.csv
输出：
  - 02-Data_Processed/modality1_tabular.npy (归一化后的特征矩阵)
  - 02-Data_Processed/modality1_seqn.npy (样本对齐 SEQN)
  - 02-Data_Processed/modality1_features.json (特征名称列表)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
import json
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path("01-Data_Raw")
OUT_DIR  = Path("02-Data_Processed")

# ─────────────────────────────────────────
# 1. 定义需提取的模块与变量
# ─────────────────────────────────────────
MODULE_VARS = {
    "Demographics/DEMO": ["RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2", "INDFMPIR"],
    "Examination/BMX":   ["BMXBMI", "BMXHT", "BMXWT", "BMXWAIST"],
    "Examination/BPX":   ["BPXSY1", "BPXDI1"],
    "Questionnaire/SMQ": ["SMQ020", "SMQ040", "SMD030", "SMD057"],
    "Questionnaire/SMQFAM":["SMD410", "SMD415A"],
    "Laboratory/COTNAL": ["LBXCOT"],
    "Laboratory/CBC":    ["LBXWBCSI", "LBXNENO", "LBXNEPCT", "LBXLYNO", "LBXLYPCT", 
                          "LBXMONO", "LBXMOPCT", "LBXEONO", "LBXEOPCT", "LBXBANO", 
                          "LBXBAPCT", "LBXHGB", "LBXHCT", "LBXPLTSI", "LBXRDW", "LBXMCVSI"],
    "Laboratory/CRP":    ["LBXCRP"], # 仅2009-2010
    "Examination/ENX":   ["ENXTR1G", "ENXTR2G", "ENXMEAN", "ENXTR2NO"], # ENXTR2NO 可能不存在，尝试常见列
    "Laboratory/BIOPRO": ["LBXSAL", "LBXSTP", "LBXSGB", "LBXSTB", "LBXSAPSI", "LBXSGTSI", 
                          "LBXSATSI", "LBXSASSI", "LBXSLDSI", "LBXSUA", "LBXSCR", "LBXSBU", 
                          "LBXSGL", "LBXGLU", "LBXSKSI", "LBXSNASI", "LBXSCA", "LBXSPH", "LBXSIR"],
    "Laboratory/TCHOL":  ["LBXTC"],
    "Laboratory/HDL":    ["LBDHDD"],
    "Laboratory/TRIGLY": ["LBDLDL", "LBXTR"],
    "Laboratory/GHB":    ["LBXGH"],
    "Questionnaire/MCQ": ["MCQ010", "MCQ160K", "MCQ160G", "MCQ160C", "MCQ160D", "MCQ160F"],
    "Questionnaire/BPQ": ["BPQ020"],
    "Questionnaire/DIQ": ["DIQ010"],
    "Questionnaire/PAQ": ["PAQ605", "PAD615"],
    "Questionnaire/ALQ": ["ALQ101", "ALQ120Q"],
    "Questionnaire/DPQ": ["DPQ010", "DPQ020", "DPQ030", "DPQ040", "DPQ050", "DPQ060", "DPQ070", "DPQ080", "DPQ090"],
    "Questionnaire/SLQ": ["SLQ050", "SLQ060"]
}

# ─────────────────────────────────────────
# 2. 批量读取合并函数
# ─────────────────────────────────────────
def read_and_merge():
    # 从 labels.csv 提取有效的 SEQN
    labels_df = pd.read_csv(OUT_DIR / "labels.csv")
    master_df = labels_df[["SEQN"]].copy()
    print(f"标签集样本数: {len(master_df)}")

    for mod_path, vars_list in MODULE_VARS.items():
        folder, prefix = mod_path.split('/')
        dfs = []
        for cycle, suffix in [("2009-2010", "_F.XPT"), ("2011-2012", "_G.XPT")]:
            path = BASE_DIR / cycle / folder / f"{prefix}{suffix}"
            if not path.exists():
                path = path.with_suffix(".xpt") # try lowercase
            if path.exists():
                try:
                    df = pd.read_sas(path)
                    # 保留SEQN和存在的目标列
                    keep_cols = ["SEQN"] + [c for c in vars_list if c in df.columns]
                    df = df[keep_cols]
                    dfs.append(df)
                except Exception as e:
                    print(f"  读取失败 {path}: {e}")
        
        if dfs:
            mod_df = pd.concat(dfs, ignore_index=True)
            mod_df["SEQN"] = pd.to_numeric(mod_df["SEQN"], errors="coerce")
            mod_df = mod_df.dropna(subset=["SEQN"])
            mod_df["SEQN"] = mod_df["SEQN"].astype(int)
            # 有时不同试验中存在多条记录，按SEQN去重
            mod_df = mod_df.drop_duplicates(subset=["SEQN"], keep="first")
            
            # 合并入 master
            master_df = master_df.merge(mod_df, on="SEQN", how="left")
            print(f"  成功合并 {prefix:6s} -> 当前维度: {master_df.shape}")
        else:
            print(f"  警告: 未找到 {prefix} 模块数据")
            
    return master_df

print("=" * 60)
print("STEP 1-1: 提取各模块数据并与标签交集合并")
print("=" * 60)
df = read_and_merge()

# ─────────────────────────────────────────
# 3. 衍生指标计算
# ─────────────────────────────────────────
print("\nSTEP 1-2: 衍生指标计算")
def safe_div(a, b):
    return np.where((b == 0) | pd.isna(b) | pd.isna(a), np.nan, a / b)

if "LBXNENO" in df.columns and "LBXLYNO" in df.columns:
    df["DER_NLR"] = safe_div(df["LBXNENO"], df["LBXLYNO"])
if "LBXPLTSI" in df.columns and "LBXLYNO" in df.columns and "LBXNENO" in df.columns:
    df["DER_SII"] = safe_div(df["LBXPLTSI"] * df["LBXNENO"], df["LBXLYNO"])
if "LBXNENO" in df.columns and "LBXMONO" in df.columns and "LBXLYNO" in df.columns:
    df["DER_SIRI"] = safe_div(df["LBXNENO"] * df["LBXMONO"], df["LBXLYNO"])
if "LBXLYNO" in df.columns and "LBXMONO" in df.columns:
    df["DER_LMR"] = safe_div(df["LBXLYNO"], df["LBXMONO"])
if "LBXPLTSI" in df.columns and "LBXLYNO" in df.columns:
    df["DER_PLR"] = safe_div(df["LBXPLTSI"], df["LBXLYNO"])

# PHQ-9 抑郁评分总和 (DPQ010~DPQ090: 0=不,1=几天,2=一半以上,3=几乎天天. 7,9为拒绝/不知道)
dpq_cols = [f"DPQ0{i}0" for i in range(1, 10)]
available_dpq = [c for c in dpq_cols if c in df.columns]
if available_dpq:
    for c in available_dpq:
        # 将 7, 9 设为 NaN
        df[c] = df[c].apply(lambda x: x if x in [0,1,2,3] else np.nan)
    df["DER_PHQ9_SUM"] = df[available_dpq].sum(axis=1, skipna=False) # 如果有一项缺失则总分缺失

# 吸烟包年
if "SMD030" in df.columns and "SMD057" in df.columns:
    # SMD030: 开始吸烟年龄 (若缺失可能不吸烟)
    # SMD057: 每天吸几支
    # 简单计算: (当前年龄 - 开始吸烟年龄) * 每天吸几支 / 20
    df["DER_Pack_Years"] = safe_div((df["RIDAGEYR"] - df["SMD030"]) * df["SMD057"], 20)
    df.loc[df["SMQ020"] == 2, "DER_Pack_Years"] = 0 # 从未吸烟的包年为0

# ─────────────────────────────────────────
# 4. 数据清洗 (处理极小正数、逻辑范围)
# ─────────────────────────────────────────
print("\nSTEP 1-3: 数据清洗与缺失值处理")
# 替换特殊极小值为0
numerical_cols = df.select_dtypes(include=[np.number]).columns.drop("SEQN")
for col in numerical_cols:
    df.loc[(df[col] > 0) & (df[col] < 1e-15), col] = 0

# 定义离散变量（分类特征）
categorical_vars = [
    "RIAGENDR", "RIDRETH1", "DMDEDUC2", "SMQ020", "SMQ040", "SMD410", 
    "MCQ010", "MCQ160K", "MCQ160G", "MCQ160C", "MCQ160D", "MCQ160F",
    "BPQ020", "DIQ010", "PAQ605", "ALQ101", "SLQ050", "SLQ060"
]
categorical_vars = [c for c in categorical_vars if c in df.columns]
continuous_vars = [c for c in df.columns if c not in categorical_vars + ["SEQN"]]

print(f"  分类特征: {len(categorical_vars)} 维")
print(f"  连续特征: {len(continuous_vars)} 维")

# 删除全空的列
df = df.dropna(axis=1, how='all')

# 插补分类变量 (众数)
cat_imputer = SimpleImputer(strategy="most_frequent")
if categorical_vars:
    df[categorical_vars] = cat_imputer.fit_transform(df[categorical_vars])

# 重新收集剩余的连续变量
continuous_vars = [c for c in df.columns if c not in categorical_vars + ["SEQN"]]

# 插补连续变量 (KNN, k=5)
# KNN插补比较耗时，但对医学特征效果更好
print("  开始 KNN 插补连续特征 (耗时约 1-2 分钟)...")
knn_imputer = KNNImputer(n_neighbors=5, weights="distance")
if continuous_vars:
    df[continuous_vars] = knn_imputer.fit_transform(df[continuous_vars])

# ─────────────────────────────────────────
# 5. 归一化与编码
# ─────────────────────────────────────────
print("\nSTEP 1-4: 特征归一化与编码")
# 对连续变量 RobustScaler
scaler = RobustScaler()
if continuous_vars:
    # 针对高度偏态指标可以先 log1p (可选)
    skewed_cols = ["LBXCRP", "LBXCOT", "DER_SII", "DER_SIRI"]
    for sc in skewed_cols:
        if sc in df.columns:
            df[sc] = np.log1p(df[sc])
            
    df[continuous_vars] = scaler.fit_transform(df[continuous_vars])

# 对分类变量 One-Hot Encoding
# (除了有序分类如教育程度、年龄可以直接当连续用或Ordinal，这里简单起见统一处理)
if categorical_vars:
    encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
    encoded_cats = encoder.fit_transform(df[categorical_vars])
    encoded_cat_names = encoder.get_feature_names_out(categorical_vars)
    cat_df = pd.DataFrame(encoded_cats, columns=encoded_cat_names, index=df.index)
    
    # 拼接
    final_df = pd.concat([df[["SEQN"]], df[continuous_vars], cat_df], axis=1)
else:
    final_df = df

print(f"  最终特征维度: {final_df.shape[1] - 1} 维")

# ─────────────────────────────────────────
# 6. 保存数据
# ─────────────────────────────────────────
print("\nSTEP 1-5: 保存输出")
features = final_df.drop("SEQN", axis=1).values
seqn = final_df["SEQN"].values.astype(int)
feature_names = list(final_df.columns.drop("SEQN"))

np.save(OUT_DIR / "modality1_tabular.npy", features)
np.save(OUT_DIR / "modality1_seqn.npy", seqn)

with open(OUT_DIR / "modality1_features.json", "w", encoding="utf-8") as f:
    json.dump(feature_names, f, indent=2, ensure_ascii=False)

print(f"✅ [DONE] 保存完毕!")
print(f"  特征矩阵: modality1_tabular.npy {features.shape}")
print(f"  SEQN: modality1_seqn.npy {seqn.shape}")

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path("01-Data_Raw")
OUT_DIR  = Path("02-Data_Processed")

def load_valid_seqns():
    labels_df = pd.read_csv(OUT_DIR / "labels.csv")
    return set(labels_df["SEQN"].dropna().astype(int))

valid_seqns = load_valid_seqns()
print(f"标签有效样本数: {len(valid_seqns)}")

# 定义块读取和提取函数
def extract_spirometry_chunks():
    all_rows = []
    
    for cycle, suffix in [("2009-2010", "_f"), ("2011-2012", "_g")]:
        path = BASE_DIR / cycle / "Examination" / f"spxraw{suffix}.sas7bdat"
        if not path.exists():
            print(f"警告: 找不到 {path}")
            continue
            
        print(f"开始分块读取: {path.name}")
        chunk_iter = pd.read_sas(path, chunksize=1000)
        
        for i, chunk in enumerate(chunk_iter):
            # 过滤不需要的 SEQN
            chunk["SEQN"] = pd.to_numeric(chunk["SEQN"], errors="coerce")
            chunk = chunk.dropna(subset=["SEQN"])
            chunk["SEQN"] = chunk["SEQN"].astype(int)
            
            valid_chunk = chunk[chunk["SEQN"].isin(valid_seqns)].copy()
            if len(valid_chunk) > 0:
                # 字节解码
                for col in ["SPATTYPE", "SPAPLAT", "SPAQEFF"]:
                    if col in valid_chunk.columns and valid_chunk[col].dtype == object:
                        valid_chunk[col] = valid_chunk[col].apply(lambda x: x.decode("utf-8").strip() if isinstance(x, bytes) else x)
                # SPXRAW 特别处理，保留 bytes 后续直接解
                all_rows.append(valid_chunk[["SEQN", "SPATTYPE", "SPAPLAT", "SPAQEFF", "SPXPTS", "SPXRAW"]])
                
    return pd.concat(all_rows, ignore_index=True)

print("\nSTEP 2-1: 提取肺功能波形原始数据...")
spx_df = extract_spirometry_chunks()
print(f"提取出相关记录总数: {len(spx_df)}")

# 最优试验选择
print("\nSTEP 2-2: 筛选受试者最优试验...")
def calc_score(row):
    # 1. 类型: Bron 优先于 Pre
    type_score = 1 if row["SPATTYPE"] == "Bron" else 0
    # 2. 质量: A > B > C > D
    q_map = {'A': 4, 'B': 3, 'C': 2, 'D': 1}
    qual_score = q_map.get(row["SPAQEFF"], 0)
    # 3. 平台期: Y 优先于 N
    plat_score = 1 if row["SPAPLAT"] == "Y" else 0
    # 4. 点数 SPXPTS
    pts = row["SPXPTS"] if pd.notna(row["SPXPTS"]) else 0
    
    return (type_score, qual_score, plat_score, pts)

spx_df["SortScore"] = spx_df.apply(calc_score, axis=1)
# 拆分tuple以便pandas排序
spx_df[["TypeS", "QualS", "PlatS", "Pts"]] = pd.DataFrame(spx_df["SortScore"].tolist(), index=spx_df.index)

# 降序排列并去重
spx_df = spx_df.sort_values(by=["SEQN", "TypeS", "QualS", "PlatS", "Pts"], ascending=False)
best_spx = spx_df.drop_duplicates(subset=["SEQN"], keep="first")
print(f"筛选出最优样本数: {len(best_spx)} (应与原始有效标签集重合度极高)")

print("\nSTEP 2-3: 差分解码并生成双通道波形 (Volume, Flow)...")
MAX_LEN = 1200
final_tensors = []
final_seqns = []

for _, row in best_spx.iterrows():
    seqn = int(row["SEQN"])
    raw_data = row["SPXRAW"]
    
    if pd.isna(raw_data):
        continue
        
    if isinstance(raw_data, bytes):
        raw_str = raw_data.decode("utf-8")
    else:
        raw_str = str(raw_data)
        
    try:
        # 解码差分值
        diffs = np.array([float(x) for x in raw_str.split(",") if x.strip()], dtype=np.float32)
        
        # 计算 Volume (累加，单位: Liters)
        volume = np.cumsum(diffs) / 100.0
        # Flow (单位: L/s) => 10 mL / 10 ms = 1 L/s
        flow = diffs / 100.0 / 0.01
        
        # 截断或填充
        current_len = len(diffs)
        vol_padded = np.zeros(MAX_LEN, dtype=np.float32)
        flow_padded = np.zeros(MAX_LEN, dtype=np.float32)
        
        if current_len >= MAX_LEN:
            vol_padded[:] = volume[:MAX_LEN]
            flow_padded[:] = flow[:MAX_LEN]
        else:
            vol_padded[:current_len] = volume
            if current_len > 0:
                vol_padded[current_len:] = volume[-1] # Volume 补末端值保持平台期
                
            flow_padded[:current_len] = flow
            # Flow 自然补0
            
        # 归一化 (各通道除以最大绝对值)
        v_max = np.max(np.abs(vol_padded))
        if v_max > 0:
            vol_padded = vol_padded / v_max
            
        f_max = np.max(np.abs(flow_padded))
        if f_max > 0:
            flow_padded = flow_padded / f_max
            
        # 组合为 (2, 1200)
        tensor = np.stack([vol_padded, flow_padded], axis=0)
        
        final_tensors.append(tensor)
        final_seqns.append(seqn)
        
    except Exception as e:
        print(f"解析错误 SEQN {seqn}: {e}")

final_tensors = np.array(final_tensors)
final_seqns = np.array(final_seqns)

print(f"\n生成张量形状: {final_tensors.shape}")
print(f"SEQN列表形状: {final_seqns.shape}")

# 保存
np.save(OUT_DIR / "modality2_spirometry.npy", final_tensors)
np.save(OUT_DIR / "modality2_seqn.npy", final_seqns)

print(f"\n[DONE] 模态二双通道数据保存完毕: {OUT_DIR / 'modality2_spirometry.npy'}")

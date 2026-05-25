# COPD 多模态深度学习数据预处理方案

## 项目概述

基于 NHANES 2009-2010（周期F）和 2011-2012（周期G）共约 **两万+** 受试者数据，构建三模态融合深度学习模型用于 COPD 分级预测。三个模态以 **SEQN**（样本唯一标识符）为纽带串联，最终目标为实现维度对齐、支持多模态融合。

---

## 第一部分：三模态数据现状侦察报告

### 模态一：临床特征表格数据（Tabular Clinical Features）

| 项目 | 详情 |
|------|------|
| **数据类型** | **结构化高维表格数据（Structured Tabular）** |
| **原始格式** | XPT（SAS Transport 格式），跨多个子文件 |
| **涵盖模块** | DEMO / BMX / BPX / CBC / BIOPRO / ENX / COTNAL / GHB / TCHOL / HDL / TRIGLY / SMQ / SMQFAM / MCQ / DIQ / RDQ / BPQ / PAQ / ALQ / DPQ / SLQ |
| **特征总数** | 约 **80+ 个原始变量**（含人口学、CBC全血、生化代谢、炎症标志、问卷症状等8大类），加上衍生指标（NLR、SII、SIRI、LMR、PLR等）约 **90+ 维** |
| **样本规模** | 约 20,000+ 条（两个周期合并，outer join后含不同程度缺失） |
| **关键问题** | ①部分变量跨周期变量名略有差异（如 LBDNENO vs LBXNENO）②CRP在2011-12缺失③存在SAS特殊缺失值（极小正数）④变量单位和量纲差异大 |

**8大特征类别（参考核心指标.xlsx）：**
1. 基础人口学与体格检查（年龄/性别/种族/教育/BMI/身高/体重/腰围/血压）
2. 吸烟与环境暴露（吸烟史/包年/二手烟/血清可替宁）
3. 全血细胞计数 CBC（WBC/中性粒/淋巴/单核/嗜酸/嗜碱/Hb/HCT/PLT/RDW/MCV）
4. 炎症/免疫标志物（FeNO；CRP仅09-10可用）
5. 生化代谢（白蛋白/总蛋白/球蛋白/胆红素/ALP/GGT/ALT/AST/LDH/尿酸/肌酐/BUN/血糖/K/Na/Ca/P/Fe）
6. 脂代谢与糖代谢（TC/HDL/LDL/TG/HbA1c）
7. 肺功能汇总指标（FEV1/FVC/FEV1%pred/PEF/FEF25-75%，来自SPX文件，**作为标签构建的核心依据**）
8. 疾病史与症状问卷（哮喘/慢支/肺气肿/冠心病/心梗/中风/高血压/糖尿病/咳嗽/咳痰/喘息/体力活动/饮酒/PHQ-9/睡眠）

---

### 模态二：肺功能 V-T 原始波形数据（Spirometry Raw Waveform）

| 项目 | 详情 |
|------|------|
| **数据类型** | **一维时序信号数据（1D Time-Series Signal）** |
| **原始格式** | SAS7BDAT，大文件（F:427MB / G:441MB） |
| **核心字段** | SEQN（受试者ID）/ SPATTYPE（测试类型：`Pre`=扩张前, `Bron`=支气管扩张剂后）/ SPAMANU（第几次试验：1~9）/ SPXPTS（时间点总数）/ SPXRAW（**波形数据字符串**：逗号分隔的整数序列，单位=1/100 L，采样间隔=10ms） |
| **波形长度** | **可变长**：约 800~2044 个时间点（即 8~20.4 秒） |
| **样本规模** | F周期：7,173个唯一SEQN，共36,421行（每人多次试验）；G周期规模相近 |
| **关键问题** | ①每个SEQN有多条试验记录（Pre平均≈5次, Bron≈3次），需选择最优试验 ②波形长度可变，需截断/补零对齐 ③单位为 1/100 L（整数编码差分），需还原真实呼气量 ④SPAQEFF质量标志（A>B>C>D）决定试验接受性 |

**关键发现：**
- `SPATTYPE='Bron'`（支气管扩张剂后）= 你要的目标数据，并非'Post'
- `SPXRAW` 存储的是**差分编码**（相邻时间点的呼气量之差 × 100），需累加还原为 V-T 曲线
- 质量标志 A/B 为合格试验（C/D 次优），通常取每人最佳质量试验（SPAQEFF最高）

---

### 模态三：口腔微生物组数据（Oral Microbiome）

| 项目 | 详情 |
|------|------|
| **数据类型** | **高维稀疏组学数据（High-dimensional Sparse Omics）** |
| **原始格式** | TSV制表符分隔文本 |
| **使用子集** | 属层级（Genus），DADA2 Remove unassigned bacteria 版本 |
| **可用特征矩阵** | ①**相对丰度**（Relative Abundance Genus）：1,348个属特征，9,848个样本 ②**绝对丰度（Read Count）**（Genus）：同维度 ③**Alpha多样性**：200个多样性指数列（ObservedOTUs/Shannon/InverseSimpson × 多重稀释深度） ④**Beta多样性**（Bray-Curtis）：样本间距离矩阵，9,848×9,848（~575MB），太大不直接使用 |
| **SEQN范围** | 51,624 ~ 71,916，共 9,848 个样本 |
| **关键问题** | ①极高稀疏性（零值主导，大多数属在大多数人中为0）②属列名为匿名编号（RB_genus1...RB_genus1348），需Taxonomy Annotation映射到真实属名 ③Alpha多样性含多次重采样（每个指标重复10次），需取均值 ④Beta多样性矩阵无法直接作为样本特征，需提取低维嵌入（PCoA） |

---

## 第二部分：标签定义策略（✅ 已确认：六分类序数标签）

> [!IMPORTANT]
> 标签构建是整个流程的前提，需在模态处理之前完成。本方案采用**融合肺功能量化 + 问卷症状**的六级序数分类，包含 Pre-COPD 和 PRISm 两个过渡阶段，比纯GOLD标准更具临床细化价值。

**六分类序数标签体系（Rank 0~5）：**

| Rank | 疾病程度 | 肺功能判定（Bron后） | 问卷症状判定 |
|------|---------|-------------------|-------------|
| **0** | Normal | FEV1/FVC ≥ 0.7 **且** FEV1%pred ≥ 80% | **无**显著慢性咳嗽/咳痰/喘息 |
| **1** | Pre-COPD | FEV1/FVC ≥ 0.7 **且** FEV1%pred ≥ 80% | **存在** ≥1 项慢性呼吸症状 |
| **2** | PRISm | FEV1/FVC ≥ 0.7 **且** FEV1%pred **< 80%** | 不依赖问卷（限制性通气模式） |
| **3** | Mild COPD | FEV1/FVC **< 0.7** 且 FEV1%pred ≥ 80% | GOLD 1级 |
| **4** | Mod COPD | FEV1/FVC **< 0.7** 且 50% ≤ FEV1%pred < 80% | GOLD 2级 |
| **5** | Sev COPD | FEV1/FVC **< 0.7** 且 FEV1%pred **< 50%** | GOLD 3/4级 |

**标签来源字段：**

| 字段 | 来源文件 | 说明 |
|------|---------|------|
| `SPXNFEV1` | SPX_F/G.XPT | Bron后 FEV1（L） |
| `SPXNFVC` | SPX_F/G.XPT | Bron后 FVC（L） |
| `SPXNFEV05` | SPX_F/G.XPT | FEV1%预计值 |
| `RDQ031` | RDQ_F/G.XPT | 慢性咳嗽（1=是） |
| `RDQ050` | RDQ_F/G.XPT | 慢性咳痰（1=是） |
| `RDQ070` | RDQ_F/G.XPT | 喘息/呼吸困难（1=是） |

**标签构建逻辑（伪代码）：**

```python
def assign_rank(fev1_fvc, fev1_pct, cough, phlegm, wheeze):
    has_symptom = (cough == 1) or (phlegm == 1) or (wheeze == 1)
    if fev1_fvc >= 0.7:
        if fev1_pct >= 80:
            return 1 if has_symptom else 0   # Pre-COPD or Normal
        else:
            return 2                           # PRISm（保留性气道损伤）
    else:  # 阻塞性通气障碍：FEV1/FVC < 0.7
        if fev1_pct >= 80:   return 3         # Mild COPD (GOLD 1)
        elif fev1_pct >= 50: return 4         # Mod COPD  (GOLD 2)
        else:                return 5         # Sev COPD  (GOLD 3/4)
```

> [!NOTE]
> - **Rank 0 vs Rank 1 的分界**：RDQ031/050/070 任一为阳性（=1）即归 Pre-COPD。若三个问卷变量均缺失，该样本标签置为 NaN 排除。
> - **预估有效标签样本**：~**4,000~5,000** 人（有完整Bron后肺功能数据者）；Rank 0/1 的进一步拆分依赖问卷数据可及性。
> - **类别不均衡预期**：Rank 0 最多（~55%），Rank 5 最少（~2%），训练时需加权损失或类别过采样。
> - **模型输出**：融合模型最终输出头为 **6维 Softmax**（序数关系可通过 Ordinal Cross-Entropy Loss 强化）。

---

## 第三部分：数据预处理方案（分模态逐步进行）

---

### STEP 0：标签构建（所有模态共同依赖）

**脚本**：`00_build_label.py`

```
输入：SPX_F.XPT / SPX_G.XPT（Bron后肺功能汇总）
      RDQ_F.XPT / RDQ_G.XPT（呼吸症状问卷）
处理：
  1. 读取 Bron 后肺功能汇总：SPXNFEV1 / SPXNFVC / SPXNFEV05
  2. 计算 FEV1/FVC 比值（若 SPXNFRAT 可用则直接读取）
  3. 读取 RDQ031（咳嗽）/ RDQ050（咳痰）/ RDQ070（喘息）
  4. 按六分类规则编码 Rank 0~5
  5. 剔除肺功能或问卷缺失导致无法分类的样本（NaN）
输出：labels.csv（SEQN, FEV1_Bron, FVC_Bron, FEV1_FVC_Ratio,
                   FEV1pct_pred, Cough, Phlegm, Wheeze, COPD_Rank）
```


---

### STEP 1：模态一处理（临床特征表格）

**脚本**：`01_process_tabular.py`  
**数据类型**：结构化高维表格数据

#### 1.1 原始数据提取
- 按模块批量读取XPT：DEMO / BMX / BPX / CBC / BIOPRO / ENX / COTNAL / GHB / TCHOL / HDL / TRIGLY / SMQ / SMQFAM / MCQ / DIQ / RDQ / BPQ / PAQ / ALQ / DPQ / SLQ（新增现有脚本未覆盖的模块）
- 处理SAS字节型/特殊缺失值（现有脚本已有基础）
- 两周期（F/G）纵向concat后 outer join on SEQN

#### 1.2 数据清洗
- 排除年龄 < 20 岁者（NHANES肺功能只采集成人）
- SAS特殊缺失值（极小正数 < 1e-20）→ NaN
- 生物学合理性范围过滤（如WBC范围 0.1~50 × 10³/μL）
- 吸烟包年计算：`(SMD030 / 20) × SMD057`（若变量存在）

#### 1.3 衍生特征计算
| 衍生指标 | 计算公式 |
|----------|---------|
| NLR | Neutrophil / Lymphocyte |
| SII | PLT × Neutrophil / Lymphocyte |
| SIRI | Neutrophil × Monocyte / Lymphocyte |
| LMR | Lymphocyte / Monocyte |
| PLR | PLT / Lymphocyte |
| PHQ-9总分 | DPQ010~DPQ090求和 |

#### 1.4 与标签合并及目标样本筛选
- 与 labels.csv inner join，保留有完整COPD标签的样本
- 预期保留样本：~4,000~5,000

#### 1.5 缺失值处理
- 缺失率 > 40% 的特征：考虑删除或标注说明（如CRP仅在09-10有效）
- 数值型：**KNN 插补**（k=5，按特征间相关性邻近）
- 分类型：**众数插补** 或 新增 "缺失" 类别

#### 1.6 特征归一化与编码
- 连续变量：**RobustScaler**（对异常值鲁棒）
- 分类变量（Gender/Race等）：**One-hot 编码**
- 有序分类（Education等）：**Ordinal 编码**
- 高度偏态变量（SII/NLR等）：先 log1p 变换再缩放

#### 1.7 输出格式
```
输出：modality1_tabular.csv
维度：N × D1，其中 D1 ≈ 80~90 维（连续特征数值化后）
形状示例：(4800, 88)
每行代表：一个有效样本的所有临床特征向量（归一化后）
```

---

### STEP 2：模态二处理（肺功能 V-T 波形）

**脚本**：`02_process_spirometry.py`  
**数据类型**：一维时序信号数据

#### 2.1 原始数据读取与筛选
- 读取 spxraw_f.sas7bdat / spxraw_g.sas7bdat（分块读取，每次5000行）
- **仅保留** `SPATTYPE == 'Bron'`（支气管扩张剂后）
- 解码 SPXRAW 字段（bytes → str → split(',') → list of int）

#### 2.2 最优试验选择
每个 SEQN 可能有多条 Bron 试验记录，选择规则（优先级）：
1. 质量标志 SPAQEFF：A > B > C > D
2. 同质量下取 SPXPTS 最大者（时间点最多 = 呼气持续最长）
3. 同时满足 SPAPLAT=='Y'（达到平台期）

#### 2.3 波形还原（差分解码）
```python
# SPXRAW 存储的是差分值（单位=0.01L），需累加还原体积
raw_diff = [int(x) for x in spxraw_str.split(',')]
volume_raw = np.cumsum(raw_diff)          # 累积加法还原V
volume_L = volume_raw / 100.0             # 转换为升（L）
time_s = np.arange(len(volume_L)) * 0.01 # 时间轴（秒，采样10ms）
```

#### 2.4 波形标准化与对齐
- **截断/补零**：统一到固定长度 **L = 1500 个时间点**（= 15秒，覆盖 > 99% 样本）
  - 不足的右侧补最后一个值（呼气末plateau值，非0）
  - 超过的截断
- **幅度归一化**：每条曲线除以该曲线的最大值（归一化到 [0, 1]），消除个体肺活量差异

#### 2.5 与标签合并筛选
- 与 labels.csv inner join（SEQN），只保留有标签的样本
- 记录最终有效波形样本数

#### 2.6 输出格式
```
输出：modality2_spirometry.npy（numpy数组）
维度：N × 1500（一维向量序列）
形状示例：(4200, 1500)
保存SEQN对应关系：modality2_seqn.npy
```
> **注意**：这里输出的是1D向量，每个样本是单条V-T曲线（15秒，1500个时间步）。后续模型（1D-ResNet/1D-CNN/TCN等）直接输入。

---

### STEP 3：模态三处理（口腔微生物组）

**脚本**：`03_process_microbiome.py`  
**数据类型**：高维稀疏组学数据

#### 3.1 原始数据读取（属层级）
- 相对丰度：`Relative Abundance Genus - DADA2 Remove unassigned bacteria.txt`（9,848×1,349）
- 绝对丰度：`Read Count Genus - DADA2 Remove unassigned bacteria.txt`（9,848×1,349）
- Alpha多样性：`Alpha Diversity - DADA2 Remove unassigned bacteria.txt`（9,848×201）
- 属名映射：`Taxonomy Annotation - DADA2 Remove unassigned bacteria.txt`（2,213行，取属层级部分）

#### 3.2 Alpha多样性处理
- 每个多样性指数（ObservedOTUs/Shannon/InverseSimpson）在不同稀释深度（2000/4000/6000/8000/10000）下各有10次重采样
- 处理：**按指标×深度分组取均值**，保留代表性指标组合（如 Shannon_6000 / InverseSimpson_6000 / ObservedOTUs_6000，共3个汇总指标）
- 最终 Alpha 特征：约 **6~9 维**（每个深度取均值后）

#### 3.3 属层级特征筛选（降维策略）
原始1,348个属需大幅降维，策略：

**步骤一：零值过滤**
- 保留在 **≥5% 的样本中丰度 > 0** 的属（排除极稀有属）
- 预期保留：约 **200~400 个属**

**步骤二：方差过滤**
- 在过滤后的属中，保留相对丰度方差 Top-200 者

**步骤三：稀疏性变换**
- 对相对丰度做 **CLR 变换**（Centered Log-Ratio）：`clr(x) = log(x + ε) - mean(log(x_all + ε))` — 解决成分性数据问题（和为1的约束）
- 对Read Count做 **log(x+1) 变换** 后可选用

#### 3.4 Beta多样性处理（Bray-Curtis）
- 由于距离矩阵（9,848×9,848）过大，不直接使用原始矩阵
- 策略：对距离矩阵做 **PCoA（主坐标分析）**，提取前 **20 个主坐标轴**作为样本的低维空间位置特征
- 这20维代表了样本间群落结构差异的主要方向

#### 3.5 特征整合
三类特征横向拼接（以SEQN对齐）：

| 来源 | 处理后维度 |
|------|-----------|
| Alpha多样性（均值聚合） | ~6 维 |
| 相对丰度属层级（CLR变换 + 方差Top200过滤） | ~200 维 |
| Beta多样性 PCoA | 20 维 |
| **合计** | **~226 维** |

#### 3.6 与标签合并筛选
- 与 labels.csv inner join（SEQN）
- 微生物组数据覆盖 2009-2012 两个周期，与肺功能标签的重叠预计约 **3,000~4,000** 人

#### 3.7 缺失值处理
- 微生物组本身稀疏（零值不等于缺失），不做插补
- 若某SEQN完全没有微生物数据：不插补，作为"缺失模态"处理（融合阶段需设计缺失模态容忍机制）

#### 3.8 输出格式
```
输出：modality3_microbiome.csv
维度：N × D3（~226维）
形状示例：(3500, 226)
保存SEQN：index列
```

---

## 第四部分：三模态样本对齐与融合准备

**脚本**：`04_align_modalities.py`

### 4.1 有效样本集确定
```
有标签样本（来自标签文件） ≈ 4,800
  ↓ 与模态一 inner join → 约 4,500（临床数据覆盖率高）
  ↓ 与模态二 inner join → 约 4,200（有完整Bron波形）
  ↓ 与模态三 inner join → 约 3,200（微生物组重叠子集）
```

> [!IMPORTANT]
> **三模态完全重叠的样本数可能仅 3,000~3,500**，这就是最终可用于端到端融合训练的有效样本量。需评估各GOLD等级的样本均衡性，可能需要过采样策略（SMOTE等）。

### 4.2 对齐后统一保存
```
输出结构（按SEQN对齐的三份文件）：
  aligned_seqn.npy        → 对齐后的SEQN列表（N个）
  aligned_labels.npy      → GOLD分级标签（N,）
  aligned_tabular.npy     → 临床特征矩阵（N × D1）
  aligned_spirometry.npy  → 肺功能波形矩阵（N × 1500）
  aligned_microbiome.npy  → 微生物组特征矩阵（N × D3）
```

### 4.3 数据集划分
- 按 **7:1.5:1.5**（Train/Val/Test）划分
- 采用**分层采样**（stratify by COPD_GOLD），保证各集类别分布一致
- 固定随机种子（seed=42），可复现
- 保存 split 索引，供三个分支模型和融合模型共同使用

---

## 第五部分：维度对齐策略总结（面向融合模型）

> [!NOTE]
> 三个模态在架构上各自处理，各自输出一个 **固定维度的嵌入向量（embedding）**，融合层接受三路等长embedding进行融合。

| 模态 | 输入形状 | 适配模型 | 输出Embedding维度 |
|------|---------|---------|-----------------|
| 模态一（临床特征） | (N, 88) | TabNet / MLP / FT-Transformer | **(N, 64)** |
| 模态二（V-T波形） | (N, 1, 1500) | 1D-ResNet / TCN | **(N, 64)** |
| 模态三（微生物组） | (N, 226) | MLP / TabNet / GNN | **(N, 64)** |
| **融合层输入** | (N, 192) | Attention Fusion / Gated MoE | **✅ (N, 6) 六分类序数输出** |

---

## 第六部分：执行顺序与依赖关系

```mermaid
graph TD
    A[STEP 0: 构建六分类序数标签<br/>labels.csv] --> B
    A --> C
    A --> D
    B[STEP 1: 模态一<br/>临床特征提取+清洗] --> E
    C[STEP 2: 模态二<br/>V-T波形提取+标准化] --> E
    D[STEP 3: 模态三<br/>微生物组特征工程] --> E
    E[STEP 4: 三模态对齐+数据集划分<br/>aligned_*.npy] --> F
    F[后续建模阶段]
```

---

## 开放问题（✅ 全部已确认）

> [!NOTE]
> ✅ **问题1：标签体系** — 六分类序数标签 Rank 0~5（Normal / Pre-COPD / PRISm / Mild / Mod / Sev）

> [!NOTE]
> ✅ **问题2：缺失模态策略** — **方案A（严格）**：仅三模态完整重叠样本参与训练（约3,000人）

> [!NOTE]
> ✅ **问题3：波形截断长度** — **1200点（12秒）**，不足右侧填充末尾值，超出截断

> [!NOTE]
> ✅ **问题4：微生物组特征** — **仅用相对丰度（CLR变换）**，Read Count不纳入训练，仅作消融对比备用

---

## 第六部分：执行顺序与依赖关系

```mermaid
graph TD
    A[STEP 0: 构建COPD标签<br/>labels.csv] --> B
    A --> C
    A --> D
    B[STEP 1: 模态一<br/>临床特征提取+清洗] --> E
    C[STEP 2: 模态二<br/>V-T波形提取+标准化] --> E
    D[STEP 3: 模态三<br/>微生物组特征工程] --> E
    E[STEP 4: 三模态对齐+数据集划分<br/>aligned_*.npy] --> F
    F[后续建模阶段]
```

---

## 开放问题（需审查确认）

> [!IMPORTANT]
> **问题1：标签构建 — 纯肺功能 vs 综合诊断**
> GOLD标准基于 Bron 后 FEV1/FVC < 0.70，但可能将部分正常老年人误归COPD（LLN争议）。是否采用 LLN（年龄/性别/身高校正下界）作为补充判断？

> [!IMPORTANT]
> **问题2：三模态不完全重叠的缺失模态策略**
> 若三模态完全重叠后样本量不足（估计3,000左右），是否允许融合模型处理"缺失模态"（如仅有模态一+二的样本也参与训练）？这直接决定融合架构设计。

> [!WARNING]
> **问题3：波形统一长度**
> 1500个时间点（15秒）是否合适？NHANES协议要求最少呼气6秒，但波形可能更长或更短。建议保守取 **1200点（12秒）** 覆盖更多样本。请确认。

> [!NOTE]
> **问题4：微生物组特征方案选择**
> 相对丰度（CLR变换）和绝对丰度（Read Count）是否都纳入？还是只选其一？建议优先相对丰度（CLR），绝对丰度可作为消融对比。

---

## 时间与工作量估算

| 步骤 | 预计工时 | 主要挑战 |
|------|---------|---------|
| STEP 0: 标签构建 | 0.5天 | 变量名核对 |
| STEP 1: 模态一 | 1~1.5天 | 多模块合并+缺失处理 |
| STEP 2: 模态二 | 1~2天 | 大文件IO+波形解码+对齐 |
| STEP 3: 模态三 | 1.5~2天 | CLR变换+PCoA+高维稀疏 |
| STEP 4: 对齐与划分 | 0.5天 | 样本集量检查 |
| **合计** | **~5~7天** | |

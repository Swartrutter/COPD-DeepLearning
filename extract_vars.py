import pandas as pd
import json

df = pd.read_excel('COPD预测核心指标.xlsx')
vars_list = []
for idx, row in df.iterrows():
    var_name = str(row.get('NHANES变量名', '')).strip()
    if var_name and var_name != 'nan':
        vars_list.append({
            'category': str(row.get('指标大类', '')),
            'name_cn': str(row.get('指标名称', '')),
            'module': str(row.get('NHANES数据文件', '')).strip(),
            'var': var_name,
            'type': str(row.get('变量类型', '')).strip()
        })

with open('extracted_vars.json', 'w', encoding='utf-8') as f:
    json.dump(vars_list, f, ensure_ascii=False, indent=2)

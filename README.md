# 人才流失预测（Outflow of Talent Predict）

一个面向企业 HR 的二分类机器学习项目：识别“可能离职”的员工。项目包含**多模型训练、统一特征工程、可重复评估、完整日志**与基础可解释性输出。

```bash
outflow_of_talent_predict/
├─ data/
│  ├─ train.csv              # 训练集（已含标签 Attrition）
│  └─ test2.csv              # 评估集（已含标签 Attrition）
├─ log/
│  ├─ train.log
│  └─ predict.log
├─ model/                    # 训练工件：模型/编码器/图像
├─ src/
│  ├─ __init__.py
│  ├─ train.py               # 训练 + 可选 EDA
│  └─ predict.py             # 统一加载 model/ 下所有“算法*.pkl”批量评估
└─ utils/
   ├─ __init__.py
   ├─ common_utils.py        # 特征工程、OneHot、标准化、计时器
   └─ log.py                 # 统一日志器
```

---

##  数据格式与约定
- **目标列**：`Attrition`（0=未离职，1=离职）。
- **示例（两行）**：
  ```csv
  Age,BusinessTravel,Department,DistanceFromHome,Education,EducationField,EmployeeNumber,EnvironmentSatisfaction,Gender,JobInvolvement,JobLevel,JobRole,JobSatisfaction,MaritalStatus,MonthlyIncome,NumCompaniesWorked,Over18,OverTime,PercentSalaryHike,PerformanceRating,RelationshipSatisfaction,StandardHours,StockOptionLevel,TotalWorkingYears,TrainingTimesLastYear,WorkLifeBalance,YearsAtCompany,YearsInCurrentRole,YearsSinceLastPromotion,YearsWithCurrManager,Attrition
  40,Non-Travel,Research & Development,9,4,Other,1449,3,Male,3,2,Laboratory Technician,3,Divorced,3975,3,Y,No,11,3,3,80,2,11,2,4,8,7,0,7,0
  53,Travel_Rarely,Research & Development,7,2,Medical,1201,4,Female,3,5,Manager,3,Divorced,18606,3,Y,No,18,3,2,80,1,26,6,3,7,7,4,7,0
  ```
- **列顺序要求**：代码将**第 1 列**视为标签，因此：
  - 训练/评估前**必须**将 `Attrition` 移到第 1 列。
  - `predict.py` 已对 `test2.csv` 做了此重排；`train.py` 训练前也建议执行：
    ```python
    df = pd.read_csv('data/train.csv')
    df = pd.concat([df[['Attrition']], df.drop(columns=['Attrition'])], axis=1)
    df.to_csv('data/train.csv', index=False)
    ```

---

##  预处理与特征工程（`utils/common_utils.py`）
### 1) 字段裁剪（避免噪声/冗余）
已从原始表中删除：
`Over18, StandardHours, EmployeeNumber, Department, Education, JobSatisfaction, PerformanceRating, YearsInCurrentRole, PercentSalaryHike`。

### 2) 特征构造（示例）
- `IncomeByWorkYears = MonthlyIncome / (TotalWorkingYears + 1)`
- `AgeGroup = cut(Age, [0,25,35,50,100] → {1,2,3,4})`
- `TotalExperience = TotalWorkingYears + YearsAtCompany`
- `IncomeByJobLevel = MonthlyIncome / (JobLevel + 1)`
- `AgeIncomeRatio = MonthlyIncome / (Age + 1)`
- `IncomeLevel = qcut(MonthlyIncome, 4) → {1..4}`
- `CareerStage = Age / (TotalWorkingYears + 1)`
- `PromotionStagnation = YearsSinceLastPromotion / (YearsAtCompany + 1e-5)`
- `RecentTraining = TrainingTimesLastYear / (YearsAtCompany + 1)`
- `CommuteStress = bin(DistanceFromHome, [0,2,5,10,20,100] → {1..5})`
- `WorkIntensity = JobInvolvement * OverTime(Yes=1, No=0)`
- `BusinessTravel_Ordinal: {Non-Travel:0, Travel_Rarely:1, Travel_Frequently:2}`
- `WorkPressure = (OverTime + BusinessTravel_Ordinal + (6 - WorkLifeBalance)) / 3`

### 3) 编码与标准化
- **OneHotEncoder**（`handle_unknown='ignore'`，稠密输出），仅对字符串列；
  - 训练阶段 `fit_transform` 并持久化到 `model/one_hot.pkl`；
  - 评估阶段 `transform` 复用同一编码器。
- **StandardScaler** 对所有数值特征标准化；
  - 训练 `fit_transform` 并保存 `model/transformer.pkl`；
  - 评估 `transform` 复用。

> 所有处理均通过 `features_extract(new_data, type)` 与 `data_processing(new_data, type)` 串联，保证训练/评估一致性。

---

##  探索性分析（可选，`src/train.py: explore_data`）
- 生成目标分布、年龄/收入段/满意度/工作-生活平衡/司龄 等与离职率关系图；
- 计算数值特征相关性热力图（Top15）；
- 简单 `RandomForestClassifier` 提取 Top15 特征重要性；
- 图像保存到 `model/`：
  - `attrition_analysis.png`
  - `correlation_heatmap.png`
  - `feature_importance.png`

---

##  模型训练（`src/train.py`）
管道：读取 → 字段裁剪 → 特征构造 + OneHot → 标准化 → 划分 8:2 → **多模型训练** → 持久化。

已内置并依次训练保存 12 个模型（示例超参见源码注释）：
1. **XGBoost** → `model/【算法1】XGBoost.pkl`
2. **LogisticRegression** → `model/【算法2】逻辑回归.pkl`
3. **RandomForest** → `model/【算法3】随机森林.pkl`
4. **GradientBoosting** → `model/【算法4】梯度提升.pkl`
5. **SVC(rbf, probability=True)** → `model/【算法5】支持向量机.pkl`
6. **AdaBoost(SAMME)** → `model/【算法6】AdaBoost.pkl`
7. **KNeighbors** → `model/【算法7】K近邻.pkl`
8. **DecisionTree** → `model/【算法8】决策树.pkl`
9. **GaussianNB** → `model/【算法9】朴素贝叶斯.pkl`
10. **MLPClassifier** → `model/【算法10】神经网络.pkl`
11. **SGDClassifier(log_loss)** → `model/【算法11】随机梯度下降.pkl`
12. **ExtraTrees** → `model/【算法12】ExtraTrees.pkl`

> 日志与计时：所有阶段使用 `Logger` + `@timer` 装饰器记录到 `log/train.log`。

**运行：**
```bash
python src/train.py
```

---

##  批量评估（`src/predict.py`）
- 读取 `data/test2.csv` → 重排使 `Attrition` 成为第 1 列 → 与训练一致的特征工程/标准化；
- 自动遍历 `model/` 下**文件名包含“算法”**的模型依次评估；
- 指标：`Accuracy / Precision / Recall / F1 / AUC(基于 predict_proba)`；
- 结果打印并写入 `log/predict.log`。

**运行：**
```bash
python src/predict.py
```

> 当前评估脚本用于**有标签数据的离线对比**；如需对未知样本产出概率/标签文件，可在循环中将 `y_predict` 与 `y_predict_proba[:,1]` 写出到 CSV（保留 `EmployeeNumber` 或其他主键）。

---

##  复现实验要点
- 固定随机种子（源码已设置在各模型中 `random_state=42` 的位置）；
- **先训练再评估**（确保 `one_hot.pkl` 与 `transformer.pkl` 已生成）；
- 确保 `Attrition` 处于**第一列**（训练/评估一致）。

---

##  日志与产物
- `log/*.log`：关键参数、阶段耗时、异常堆栈、评估指标；
- `model/`：
  - 各算法模型 `*.pkl`
  - `one_hot.pkl`、`transformer.pkl`
  - EDA/解释性图：`attrition_analysis.png`、`correlation_heatmap.png`、`feature_importance.png`

---

##  技术亮点（按本实现）
- **统一特征工程**：裁剪 + 构造（收入/司龄/通勤/压力/训练等复合特征） + 类别 OneHot + 标准化，**训练/评估同源**。
- **多模型对比与可切换**：一次训练输出 12 个常见算法，便于快速选型；评估脚本支持**自动批量对比**。
- **工程化日志**：`utils/log.py` 创建 `log/` 并滚动追加，结合 `@timer` 记录阶段耗时。
- **可解释性基础**：EDA、相关热力图与随机森林重要性 TopN，便于与 HR 共同复核；（如需 SHAP 可按需扩展）。

---

##  注意/坑位
1) **列顺序**：务必把 `Attrition` 放在第 1 列；否则训练/评估会把错误列当成标签。
2) **评估前置**：`predict.py` 依赖训练阶段保存的 `one_hot.pkl` 与 `transformer.pkl`。若不存在，请先运行 `train.py`。
3) **类别不均衡**：当前未显式处理，可在 XGBoost/LogReg 加权（如 `scale_pos_weight` / `class_weight='balanced'`）。
4) **Windows + XGBoost**：若出现 `0xC06D007E` 等 DLL 错误，请安装 VC 运行库并使用 pip 官方轮子；建议在全新 Conda 环境安装。

---

##  环境快速搭建
```bash
conda create -n otp python=3.10 -y
conda activate otp
pip install -U pip
pip install pandas numpy scikit-learn xgboost lightgbm joblib matplotlib loguru shap
```

---

##  后续增强（Roadmap）
- SHAP 全局/局部解释；
- 阈值搜索与业务约束（例如 Recall@Precision≥X）；
- MLflow 记录实验；
- FastAPI + Docker 在线推理接口（已在旧版草案给出示例，可按需添加 `serve.py`）。




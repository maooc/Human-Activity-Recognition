# 项目修改指南

## 🎯 修改优先级建议

按照以下顺序进行修改，影响范围由小到大，风险最低。

---

## 第一优先级：配置文件修改 (风险最低)

### ✅ 优先修改: `config/config.py`

**为什么优先？**
- 所有超参数集中管理
- 修改不涉及核心逻辑
- 便于实验对比
- 支持命令行覆盖

**可修改的内容：**

| 配置类 | 可调整参数 | 影响范围 |
|--------|-----------|----------|
| **DataConfig** | `test_size` 训练测试划分比例<br>`random_state` 随机种子 | 数据层面 |
| **FeatureSelectionConfig** | `correlation_threshold` 相关性阈值<br>`variance_threshold` 方差阈值<br>`rfe_n_features` RFE特征数量 | 特征选择 |
| **ModelConfig** | `voting_weights` 集成权重<br>`n_iter` 搜索迭代次数<br>`cv_folds` 交叉验证折数<br>各模型参数网格 | 模型训练 |
| **PlotConfig** | `figure_size_*` 图表尺寸 | 可视化输出 |

**示例：调整集成模型权重**
```python
# config/config.py:81
self.voting_weights = [2.5, 1.8, 1.5, 2.0]  # 调整各模型投票权重
```

---

## 第二优先级：特征选择策略 (中等风险)

### 修改文件: `src/features/feature_selector.py`

**建议修改顺序：**
1. **调整阈值参数** - 通过配置文件修改（见第一优先级）
2. **增减特征选择阶段** - 添加/移除过滤步骤
3. **替换选择算法** - 使用其他特征选择方法

**修改要点：**
- 保持 `fit_transform()` 和 `transform()` 接口一致
- 新增过滤方法时，记得更新 `get_feature_counts()` 统计
- RFE 使用的 estimator 可以替换（当前用的是 RandomForest）

---

## 第三优先级：模型算法调整 (较高风险)

### 修改文件: `src/models/ensemble_model.py`

**建议修改顺序：**
1. **调整超参数搜索空间** - 在 config.py 中修改参数网格
2. **增减基模型** - 添加/移除集成中的基础分类器
3. **替换集成策略** - 从 soft voting 改为 stacking 等

**添加新模型的步骤：**
```python
# 1. 在 __init__ 中初始化新模型
# 2. 在 _create_base_models 中添加模型管道
# 3. 更新 voting_weights 权重配置
# 4. 在 config.py 中添加对应模型的参数搜索网格
```

⚠️ **注意：** 修改模型结构后，需要重新训练，不能加载旧的 pickle 模型

---

## 第四优先级：数据加载逻辑 (高风险)

### 修改文件: `src/data/data_loader.py`

**建议仅在以下情况修改：**
- 数据源格式发生变化
- 需要新增数据清洗规则
- 数据集划分策略需要调整

**修改要点：**
- 保持 `load_training_data()` 和 `load_test_data()` 返回格式一致
- `_duplicated_columns` 需要保存用于测试集
- LabelEncoder 需要复用训练时的编码

---

## 第五优先级：主流水线修改 (最高风险)

### 修改文件: `main.py`

**HARPipeline 是整个系统的外观类，修改会影响所有模块**

**可以安全修改的部分：**
- 新增输出图表类型（`_plot_*` 方法）
- 调整报告输出格式（`_generate_*_report` 方法）
- 新增命令行参数（不影响原有逻辑）

**谨慎修改：**
- `run_full_pipeline()` 执行顺序
- `_save_model()` 序列化结构
- 模块间数据传递格式

---

## 修改检查清单

修改后请验证以下内容：

### 1. 配置修改 ✅
```bash
python main.py --data_dir raw_data --output_dir results/test_config
```
- 检查是否正常启动
- 检查配置参数是否生效

### 2. 特征/模型修改 ✅
- 特征数量变化是否符合预期
- 检查 `feature_selection_summary.png`
- 模型准确率是否在合理范围

### 3. 完整流水线验证 ✅
```bash
# 完整训练测试
python main.py --data_dir raw_data --output_dir results/full_test

# 模型加载测试
python main.py --data_dir raw_data --evaluate_only --model_path results/full_test/har_ensemble_model.pkl --output_dir results/eval_test
```

---

## 常见修改场景参考

| 需求 | 修改位置 | 优先级 |
|------|---------|--------|
| 提升准确率，调整模型权重 | `config.py: voting_weights` | 1 |
| 减少特征数量，加速训练 | `config.py: rfe_n_features` | 1 |
| 新增一个机器学习算法 | `ensemble_model.py` | 3 |
| 支持新的数据格式 | `data_loader.py` | 4 |
| 添加新的评估指标图表 | `main.py: _generate_*` | 5 |

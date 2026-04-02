# 项目修改指南

## 推荐修改顺序

**强烈建议先从 `config/config.py` 开始修改**，这是最简单且影响最大的入口点。

---

## 第一步：修改配置 (config/config.py) ⭐ 推荐最先修改

**优先级：⭐⭐⭐⭐⭐**

这是最简单的入口点，修改这里可以影响整个流程，**不需要改动其他代码文件**。

### 可修改的配置项：

1. **数据路径**
   ```python
   train_data_path: str = 'raw_data/train.csv'
   test_data_path: str = 'raw_data/test.csv'
   ```

2. **特征选择参数**
   ```python
   correlation_threshold: float = 0.8  # 相关性阈值
   variance_threshold: float = 0.04    # 方差阈值
   rfe_n_features: int = 50            # RFE 保留特征数
   ```

3. **模型搜索参数**
   ```python
   n_iter: int = 30      # 随机搜索迭代次数
   cv_folds: int = 5     # 交叉验证折数
   ```

4. **集成投票权重**（在 `ModelConfig.__post_init__` 中）
   ```python
   self.voting_weights = [2.2, 2, 1.6, 1.8]  # [xgb, svc, lr, rf]
   ```

5. **模型超参数搜索网格**（在 `ModelConfig.__post_init__` 中）
   ```python
   self.xgb_param_grid = {
       'classifier__learning_rate': [0.3, 0.4, 0.5],
       'classifier__n_estimators': [50, 100, 150]
   }
   ```

6. **随机种子**
   ```python
   random_state: int = 42
   ```

---

## 第二步：调整特征选择 (src/features/feature_selector.py)

**优先级：⭐⭐⭐⭐**

如果你想尝试不同的特征选择策略：

### 可修改的内容：
1. **修改现有选择器参数**（通过 config.py 修改，无需改代码）
   - `correlation_threshold`
   - `variance_threshold`
   - `rfe_n_features`

2. **添加新的特征选择器**
   ```python
   class NewFeatureSelector(FeatureSelector):
       def fit(self, X_train: pd.DataFrame, y_train: np.ndarray) -> 'FeatureSelector':
           # 实现你的逻辑
           return self
       
       def transform(self, X: pd.DataFrame) -> pd.DataFrame:
           # 实现你的逻辑
           return X
   ```

3. **修改特征选择流程**
   在 `FeatureSelectionPipeline` 类的 `fit` 和 `transform` 方法中调整选择器的执行顺序（当前顺序：相关性筛选 → 方差筛选 → RFE）

---

## 第三步：调整模型 (src/models/ensemble_model.py)

**优先级：⭐⭐⭐**

如果你想尝试不同的模型或调整集成策略：

### 可修改的内容：
1. **修改超参数搜索网格**（推荐在 config.py 的 `ModelConfig.__post_init__` 中修改）
   ```python
   self.xgb_param_grid = {
       'classifier__learning_rate': [0.3, 0.4, 0.5],
       'classifier__n_estimators': [50, 100, 150]
   }
   ```

2. **添加新模型到工厂**
   在 `ModelFactory` 类中添加：
   ```python
   @staticmethod
   def create_new_model(random_state: int = 42):
       from some_module import NewModel
       return NewModel(random_state=random_state)
   ```
   然后在 `HyperparameterOptimizer.optimize_all_models` 中添加新模型配置

3. **调整集成权重**（推荐在 config.py 的 `ModelConfig.__post_init__` 中修改）
   ```python
   self.voting_weights = [2.2, 2, 1.6, 1.8]  # [xgb, svc, lr, rf]
   ```

4. **更换集成策略**
   在 `EnsembleModel.train` 方法中，将 `VotingClassifier` 改为 `StackingClassifier` 或其他集成方法

---

## 第四步：修改数据加载 (src/data/data_loader.py)

**优先级：⭐⭐**

如果你的数据格式或预处理需求不同：

### 可修改的内容：
1. **修改数据清洗逻辑**
   - `_check_missing_values`: 缺失值检查逻辑
   - `_check_duplicated_rows`: 重复行检查逻辑
   - `_remove_duplicated_columns`: 重复列移除逻辑

2. **修改数据分割比例**（在 config.py 中修改 `test_size`）

3. **添加新的预处理步骤**
   在 `load_and_clean_data` 方法中添加新的处理步骤

---

## 第五步：修改主流程 (main.py)

**优先级：⭐**

如果你需要修改整体流程或添加新功能：

### 可修改的内容：
1. **添加新的评估指标**
   在 `evaluate_model` 方法中添加新的评估逻辑（在生成报告之前）

2. **修改可视化输出**
   修改以下私有方法：
   - `_plot_activity_distribution`: 活动分布图
   - `_plot_feature_selection_summary`: 特征选择摘要图
   - `_generate_evaluation_report`: 内部评估报告
   - `_generate_external_evaluation_report`: 外部评估报告

3. **添加新的 CLI 参数**
   在 `main` 函数中：
   ```python
   parser.add_argument('--new_param', type=str, help='新参数说明')
   ```

4. **修改流程顺序**
   在 `run_full_pipeline` 方法中调整步骤执行顺序

---

## 修改建议总结

| 修改目标 | 推荐文件 | 难度 | 备注 |
|---------|---------|------|------|
| 调整阈值参数 | config/config.py | 简单 | 直接改数值 |
| 更换数据路径 | config/config.py | 简单 | 直接改路径 |
| 调整特征数量 | config/config.py | 简单 | 改 `rfe_n_features` |
| 调整投票权重 | config/config.py | 简单 | 改 `voting_weights` |
| 调整模型搜索参数 | config/config.py | 简单 | 改 `n_iter`, `cv_folds` |
| 修改模型超参数 | config/config.py | 简单 | 在 `__post_init__` 中修改 |
| 修改特征选择策略 | src/features/feature_selector.py | 中等 | 需理解策略模式 |
| 添加新模型 | src/models/ensemble_model.py | 中等 | 需修改 ModelFactory 和优化器 |
| 更换集成策略 | src/models/ensemble_model.py | 中等 | 修改 `train` 方法 |
| 修改数据预处理 | src/data/data_loader.py | 中等 | 修改清洗方法 |
| 修改评估指标 | main.py | 较难 | 需理解评估流程 |
| 添加新流程步骤 | main.py | 较难 | 需理解流程编排 |

---

## 最佳实践

1. **始终从 config/config.py 开始**
   - 80% 的修改需求可以通过调整配置完成
   - 不需要修改源代码，降低出错风险

2. **修改前备份**
   ```bash
   cp config/config.py config/config.py.backup
   ```

3. **小步修改，频繁测试**
   ```bash
   python main.py --data_dir raw_data --output_dir results
   ```

4. **理解配置继承关系**
   ```
   Config (总配置)
   ├── data: DataConfig (数据配置)
   ├── feature_selection: FeatureSelectionConfig (特征配置)
   ├── model: ModelConfig (模型配置)
   └── plot: PlotConfig (绘图配置)
   ```

5. **注意参数前缀**
   - 超参数网格中的参数需要加 `classifier__` 前缀（因为使用了 Pipeline）
   - 例如：`'classifier__n_estimators'` 而不是 `'n_estimators'`

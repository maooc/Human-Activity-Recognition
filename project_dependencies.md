# 项目依赖说明

## Python 版本要求
- Python 3.8+

## 核心依赖包

### 1. 机器学习与数据处理
| 包名 | 版本 | 用途 |
|------|------|------|
| **numpy** | 1.26.0 | 数值计算、数组操作 |
| **pandas** | 2.1.1 | 数据框处理、CSV 读写 |
| **scikit-learn** | 1.3.1 | 机器学习算法、特征选择、模型评估、交叉验证 |
| **xgboost** | 2.0.0 | 梯度提升决策树模型 |

### 2. 可视化
| 包名 | 版本 | 用途 |
|------|------|------|
| **matplotlib** | 3.8.0 | 基础绘图、混淆矩阵可视化 |
| **seaborn** | 0.13.0 | 高级统计图表、活动分布图 |

## 依赖包详细功能

### numpy (1.26.0)
- 数组操作和数学计算
- 用于特征数据和标签的数值处理

### pandas (2.1.1)
- 读取 CSV 数据文件
- 数据框操作和预处理
- 数据清洗和验证

### scikit-learn (1.3.1)
本项目使用 scikit-learn 的以下模块：
- **sklearn.preprocessing.LabelEncoder**: 标签编码（将活动名称转为数字）
- **sklearn.preprocessing.StandardScaler**: 特征标准化
- **sklearn.model_selection.train_test_split**: 训练验证集分割
- **sklearn.model_selection.RandomizedSearchCV**: 超参数搜索
- **sklearn.feature_selection.VarianceThreshold**: 方差特征选择
- **sklearn.feature_selection.RFE**: 递归特征消除
- **sklearn.ensemble.RandomForestClassifier**: 随机森林模型
- **sklearn.ensemble.VotingClassifier**: 投票集成模型
- **sklearn.svm.SVC**: 支持向量机模型
- **sklearn.linear_model.LogisticRegression**: 逻辑回归模型
- **sklearn.pipeline.Pipeline**: 模型管道封装
- **sklearn.metrics**: 准确率、分类报告、混淆矩阵等评估指标

### xgboost (2.0.0)
- **XGBClassifier**: XGBoost 梯度提升分类器
- 本项目最优单模型

### matplotlib (3.8.0)
- 绘制混淆矩阵热力图
- 绘制特征选择摘要图
- 绘制活动分布图

### seaborn (0.13.0)
- 美化统计图表
- 绘制混淆矩阵
- 绘制活动分布条形图

## 安装命令

```bash
pip install -r requirements.txt
```

或手动安装：

```bash
pip install numpy==1.26.0 pandas==2.1.1 scikit-learn==1.3.1 xgboost==2.0.0 matplotlib==3.8.0 seaborn==0.13.0
```

## 可选依赖（开发/实验）

项目中包含 `experimentation.ipynb`，如需运行 Jupyter Notebook：

```bash
pip install jupyter
```

## 依赖冲突说明

- 所有依赖版本已固定，避免版本冲突
- scikit-learn 1.3.1 与 xgboost 2.0.0 兼容
- numpy 1.26.0 为较稳定版本，与 pandas 2.1.1 兼容

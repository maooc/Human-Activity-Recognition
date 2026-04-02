# 项目结构分析

## 项目概述
这是一个**人体活动识别（Human Activity Recognition, HAR）**的机器学习项目，使用智能手机传感器数据来分类6种不同的活动：
- LAYING（平躺）
- SITTING（坐着）
- STANDING（站立）
- WALKING（走路）
- WALKING_DOWNSTAIRS（下楼）
- WALKING_UPSTAIRS（上楼）

## 项目结构

```
Human-Activity-Recognition/
├── config/                 # 配置管理
│   ├── __init__.py
│   └── config.py          # 使用 dataclass 集中管理配置
├── src/                    # 源代码
│   ├── data/              # 数据加载与预处理
│   │   ├── __init__.py
│   │   └── data_loader.py
│   ├── features/          # 特征工程
│   │   ├── __init__.py
│   │   └── feature_selector.py
│   └── models/            # 机器学习模型
│       ├── __init__.py
│       └── ensemble_model.py
├── results/               # 结果输出（图表、报告）
├── main.py               # 主程序入口
├── experimentation.ipynb  # Jupyter 实验笔记本
├── requirements.txt      # 依赖包
└── README.md            # 项目说明
```

## 核心模块说明

### 1. config/ - 配置管理
使用 Python dataclass 集中管理所有配置参数，包括：
- 数据路径、目标列、随机种子
- 特征选择阈值
- 模型超参数网格

### 2. src/data/ - 数据层
**DataLoader 类**：负责数据加载和基础预处理
- 加载 train.csv 和 test.csv
- 数据验证（检查缺失值、重复值）
- 标签编码
- 训练集/验证集划分

### 3. src/features/ - 特征工程
**FeatureSelector**：抽象基类，使用策略模式
**FeatureSelectionPipeline**：三阶段特征选择管道
- 相关性过滤（阈值 0.8）
- 方差过滤（阈值 0.04）
- 递归特征消除（RFE）

### 4. src/models/ - 模型层
**ModelFactory**：工厂模式创建模型
**EnsembleModel**：集成模型
- 包含 XGBoost、SVM、Random Forest、Logistic Regression
- 使用 VotingClassifier 进行软投票
- 支持超参数调优（RandomizedSearchCV）

### 5. main.py - 管道编排
**HARPipeline 类**：外观模式，提供简单接口
- 整合数据加载、特征选择、模型训练
- CLI 命令行接口

## 技术特点

1. **设计模式应用**：
   - 策略模式（Strategy）：特征选择器
   - 工厂模式（Factory）：模型创建
   - 外观模式（Facade）：管道编排

2. **架构原则**：
   - 单一职责原则（SRP）
   - 开闭原则（OCP）

3. **核心依赖**：
   - numpy、pandas：数据处理
   - scikit-learn：机器学习
   - xgboost：梯度提升
   - matplotlib、seaborn：可视化

## 性能指标

- 在 holdout 测试集上达到 **95.15%** 的准确率

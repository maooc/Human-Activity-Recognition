# 项目结构分析

## 项目概述

这是一个**人体活动识别（Human Activity Recognition, HAR）**的机器学习项目，用于根据智能手机传感器数据分类6种人体活动：
- LAYING（躺）
- SITTING（坐）
- STANDING（站）
- WALKING（走）
- WALKING_DOWNSTAIRS（下楼）
- WALKING_UPSTAIRS（上楼）

## 项目结构

```
Human-Activity-Recognition/
├── config/                     # 配置管理
│   ├── __init__.py
│   └── config.py              # 集中式配置（使用 dataclass）
├── src/                        # 源代码
│   ├── data/                  # 数据加载与预处理
│   │   ├── __init__.py
│   │   └── data_loader.py     # 数据加载、验证、训练/测试分割
│   ├── features/              # 特征工程
│   │   ├── __init__.py
│   │   └── feature_selector.py # 特征选择策略
│   └── models/                # 机器学习模型
│       ├── __init__.py
│       └── ensemble_model.py  # 集成模型与超参数调优
├── results/                    # 结果输出
│   ├── activity_distribution.png
│   ├── confusion_matrix_*.png
│   └── evaluation_report_*.txt
├── main.py                     # CLI 入口与流程编排
├── experimentation.ipynb       # Jupyter 实验笔记本
├── requirements.txt            # 依赖包
└── README.md                   # 项目说明
```

## 核心组件说明

### 1. 配置层 (config/)
使用 Python dataclass 集中管理所有配置参数，包括：
- 数据路径、目标列、随机种子
- 特征选择阈值（相关性、方差、RFE特征数）
- 模型超参数搜索网格

### 2. 数据层 (src/data/)
- **DataLoader**: 负责加载 CSV 数据、数据清洗、标签编码、训练验证集分割

### 3. 特征层 (src/features/)
采用**策略模式**实现三阶段特征选择：
- **CorrelationSelector**: 移除高相关性特征（阈值 0.8）
- **VarianceSelector**: 移除低方差特征（阈值 0.04）
- **RFESelector**: 递归特征消除，保留 Top 50 特征

特征维度变化：540 → 142 → 102 → 50

### 4. 模型层 (src/models/)
采用**工厂模式**创建模型，集成学习策略：
- XGBoost（最优单模型，97.91% CV 分数）
- SVM（96.97% CV 分数）
- Random Forest（96.26% CV 分数）
- Logistic Regression（94.76% CV 分数）
- VotingClassifier: 加权投票集成（权重 [2.2, 2.0, 1.6, 1.8]）

使用 RandomizedSearchCV 进行超参数优化（30 轮迭代，5 折交叉验证）

### 5. 流程编排 (main.py)
**HARPipeline** 类采用**外观模式**，封装复杂子系统，提供简洁接口：
1. 加载数据
2. 特征选择
3. 模型训练
4. 模型评估
5. 结果可视化

## 设计特点

1. **Clean Architecture**: 清晰的层次分离
2. **SOLID 原则**: 单一职责、开闭原则等
3. **设计模式**: 策略模式、工厂模式、外观模式
4. **类型提示**: 使用 typing 模块增强代码可读性
5. **生产就绪**: 包含完整的数据验证、错误处理和日志输出

## 性能指标

- **测试集准确率**: 95.15%
- **交叉验证**: 5 折
- **特征降维**: 从 540 维降至 50 维

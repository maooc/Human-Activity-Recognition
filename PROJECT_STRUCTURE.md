# 项目结构分析

## 项目概述

这是一个**人类活动识别（Human Activity Recognition）**机器学习流水线项目，基于智能手机传感器数据进行活动分类。

## 目录结构

```
Human-Activity-Recognition/
├── config/                          # 配置管理目录
│   ├── __init__.py
│   └── config.py                    # 集中化配置管理（使用 dataclasses）
│
├── src/                             # 核心源代码目录
│   ├── data/                        # 数据加载与预处理模块
│   │   ├── __init__.py
│   │   └── data_loader.py           # 数据加载、验证、数据集划分
│   │
│   ├── features/                    # 特征工程模块
│   │   ├── __init__.py
│   │   └── feature_selector.py      # 特征选择策略实现
│   │
│   └── models/                      # 机器学习模型模块
│       ├── __init__.py
│       └── ensemble_model.py        # 集成模型与超参数调优
│
├── results/                         # 实验结果输出目录
│   ├── *.png                        # 各种可视化图表
│   └── *.txt                        # 评估报告文本
│
├── main.py                          # CLI 入口与流水线编排
├── requirements.txt                 # 项目依赖清单
├── experimentation.ipynb            # 实验性 Jupyter Notebook
├── README.md                        # 项目说明文档
├── LICENSE                          # 许可证文件
└── .gitignore                       # Git 忽略配置
```

## 架构设计原则

### 1. 整洁架构 (Clean Architecture)
- **关注点分离**：数据层、特征层、模型层各自独立
- **依赖方向**：内层不依赖外层，外层通过接口调用内层

### 2. 设计模式
- **外观模式 (Facade Pattern)**：`HARPipeline` 类提供统一接口，简化子系统调用
- **单一职责原则**：每个类只负责一个功能
- **配置中心化**：所有参数集中在 `config.py` 管理

### 3. 流水线执行流程
```
数据加载 → 特征选择 → 模型训练 → 模型评估 → 结果输出
```

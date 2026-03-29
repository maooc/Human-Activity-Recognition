# Docker 部署指南

本文档提供了 Human Activity Recognition 项目的完整 Docker 部署方案，所有命令均可直接执行。

## 目录

- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [镜像构建](#镜像构建)
- [运行方式](#运行方式)
- [开发与调试](#开发与调试)
- [数据卷挂载](#数据卷挂载)
- [常见问题](#常见问题)

---

## 环境要求

- Docker 20.10+
- Docker Compose 2.0+ (可选)
- 至少 4GB 可用内存

---

## 快速开始

```bash
# 1. 构建镜像
docker build -t human-activity-recognition .

# 2. 准备数据目录
mkdir -p data results

# 3. 将 train.csv 和 test.csv 放入 data 目录
cp /path/to/train.csv data/
cp /path/to/test.csv data/

# 4. 运行训练（使用默认参数）
docker run --rm -it \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/output \
  human-activity-recognition

# 5. 查看结果
ls -la results/
```

---

## 镜像构建

### 生产环境镜像（多阶段构建）

多阶段构建优化镜像大小，仅包含运行时必需的组件：

```bash
# 构建生产镜像
docker build -t human-activity-recognition:latest .

# 构建指定版本
docker build -t human-activity-recognition:v1.0.0 .
```

### 开发环境镜像

开发镜像包含调试工具、Jupyter Lab 等开发依赖：

```bash
# 构建开发镜像
docker build -f Dockerfile.dev -t har-dev:latest .
```

### 使用 Docker Compose 构建

```bash
# 构建所有服务
docker-compose build

# 构建特定服务
docker-compose build dev
```

---

## 运行方式

### 1. 训练模式（默认）

Dockerfile 默认 ENTRYPOINT 为 `python main.py`，默认 CMD 为 `--data_dir /app/data --output_dir /app/output`。

直接运行即可启动训练：

```bash
docker run --rm -it \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/output \
  human-activity-recognition
```

上述命令等同于：

```bash
docker run --rm -it \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/output \
  human-activity-recognition \
  --data_dir /app/data \
  --output_dir /app/output
```

### 2. 自定义参数训练

覆盖默认 CMD，传递自定义参数：

```bash
docker run --rm -it \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/output \
  human-activity-recognition \
  --data_dir /app/data \
  --output_dir /app/output \
  --correlation_threshold 0.85 \
  --variance_threshold 0.05 \
  --rfe_features 60
```

### 3. 仅评估模式

使用已训练模型进行评估（需要先完成训练生成模型文件）：

```bash
docker run --rm -it \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/output \
  human-activity-recognition \
  --evaluate_only \
  --model_path /app/output/har_ensemble_model.pkl \
  --data_dir /app/data \
  --output_dir /app/output
```

### 4. 使用 Docker Compose

docker-compose.yml 配置与上述命令完全一致：

```bash
# 运行训练（等同于 docker run 默认训练）
docker-compose run --rm har-train

# 运行预测/评估（等同于 --evaluate_only 模式）
docker-compose run --rm har-predict

# 启动开发环境（Jupyter Lab + 热更新）
docker-compose up dev

# 启动 Jupyter Lab
docker-compose up jupyter
```

**docker-compose.yml 服务说明：**

| 服务 | 用途 | 挂载 | 命令 |
|------|------|------|------|
| `har-train` | 训练模型 | `./data:/app/data:ro`, `./results:/app/output` | `--data_dir /app/data --output_dir /app/output` |
| `har-predict` | 模型评估 | `./data:/app/data:ro`, `./results:/app/output` | `--evaluate_only --model_path ...` |
| `dev` | 开发环境 | `.:/app` | Jupyter Lab |
| `jupyter` | Jupyter Lab | `.:/app` | Jupyter Lab |

---

## 开发与调试

### 1. 进入容器 Shell

生产镜像使用 ENTRYPOINT，需要使用 `--entrypoint` 覆盖：

```bash
# 进入生产镜像 Shell
docker run --rm -it \
  --entrypoint /bin/bash \
  -v $(pwd):/app \
  human-activity-recognition

# 使用开发镜像（推荐，包含更多工具）
docker run --rm -it \
  --entrypoint /bin/bash \
  -v $(pwd):/app \
  har-dev
```

### 2. Jupyter Lab 开发环境

开发镜像默认启动 Jupyter Lab：

```bash
# 方式一：直接运行开发镜像
docker run --rm -it \
  -p 8888:8888 \
  -v $(pwd):/app \
  har-dev

# 方式二：使用 Docker Compose
docker-compose up jupyter
```

启动后终端输出：
```
http://127.0.0.1:8888/lab?token=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

在浏览器中打开该 URL 即可访问 Jupyter Lab。

### 3. 源码热更新开发模式

挂载本地源码到容器，代码修改即时生效：

```bash
# 启动 Jupyter Lab，挂载整个项目目录
docker run --rm -it \
  -p 8888:8888 \
  -v $(pwd):/app \
  har-dev

# 或者进入 Shell 手动运行
docker run --rm -it \
  --entrypoint /bin/bash \
  -v $(pwd):/app \
  har-dev

# 在容器内执行训练
python main.py --data_dir /app/data --output_dir /app/output
```

### 4. 远程调试 (VS Code)

开发镜像已安装 `debugpy`，支持 VS Code 远程调试：

```bash
# 启动调试服务
docker run --rm -it \
  -p 5678:5678 \
  -v $(pwd):/app \
  --entrypoint python \
  har-dev \
  -m debugpy --listen 0.0.0.0:5678 --wait-for-client main.py
```

VS Code `.vscode/launch.json` 配置：
```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Python: Remote Attach",
      "type": "python",
      "request": "attach",
      "connect": {
        "host": "localhost",
        "port": 5678
      },
      "pathMappings": [
        {
          "localRoot": "${workspaceFolder}",
          "remoteRoot": "/app"
        }
      ]
    }
  ]
}
```

### 5. 在容器内执行单条命令

```bash
# 查看帮助信息
docker run --rm human-activity-recognition --help

# 检查数据目录
docker run --rm \
  -v $(pwd)/data:/app/data:ro \
  --entrypoint ls \
  human-activity-recognition \
  -la /app/data
```

---

## 数据卷挂载

### 目录结构

```
项目根目录/
├── data/               # 数据目录（挂载为只读）
│   ├── train.csv       # 训练数据
│   └── test.csv        # 测试数据
├── results/            # 输出目录（挂载为读写）
│   ├── har_ensemble_model.pkl      # 训练保存的模型
│   ├── confusion_matrix_internal.png
│   ├── confusion_matrix_external.png
│   ├── evaluation_report_internal.txt
│   ├── evaluation_report_external.txt
│   ├── activity_distribution.png
│   └── feature_selection_summary.png
├── config/
│   ├── __init__.py
│   └── config.py
├── src/
│   ├── data/
│   ├── features/
│   └── models/
├── main.py
├── Dockerfile
├── Dockerfile.dev
└── docker-compose.yml
```

### 挂载说明

| 容器路径 | 宿主机路径 | 权限 | 说明 |
|---------|-----------|------|------|
| `/app/data` | `./data` | `ro` | 训练/测试数据（train.csv, test.csv） |
| `/app/output` | `./results` | `rw` | 模型与结果输出 |
| `/app` | `.` | `rw` | 开发模式全量挂载 |

### 挂载示例

```bash
# Linux/macOS
docker run --rm -it \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/output \
  human-activity-recognition

# Windows PowerShell
docker run --rm -it `
  -v ${PWD}/data:/app/data:ro `
  -v ${PWD}/results:/app/output `
  human-activity-recognition

# Windows CMD
docker run --rm -it ^
  -v %cd%/data:/app/data:ro ^
  -v %cd%/results:/app/output ^
  human-activity-recognition
```

---

## 命令参数说明

### main.py 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_dir` | `data` | 数据目录路径，需包含 train.csv 和 test.csv |
| `--output_dir` | `results` | 输出目录路径 |
| `--evaluate_only` | False | 仅评估模式，需配合 --model_path 使用 |
| `--model_path` | - | 预训练模型路径（evaluate_only 模式必需） |
| `--correlation_threshold` | 0.8 | 特征相关性阈值 |
| `--variance_threshold` | 0.04 | 方差阈值 |
| `--rfe_features` | 50 | RFE 选择的特征数 |

### 查看完整帮助

```bash
docker run --rm human-activity-recognition --help
```

---

## 常见问题

### Q1: 权限问题

如果遇到文件权限问题：

```bash
# Linux/macOS
docker run --rm -it \
  --user $(id -u):$(id -g) \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/output \
  human-activity-recognition
```

### Q2: 内存不足

增加 Docker 内存限制：

```bash
docker run --rm -it \
  --memory=4g \
  --memory-swap=4g \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/output \
  human-activity-recognition
```

### Q3: 镜像过大

使用多阶段构建的生产镜像：

```bash
# 查看镜像大小
docker images human-activity-recognition

# 清理构建缓存
docker builder prune
```

### Q4: 数据文件找不到

确保数据文件路径正确：

```bash
# 检查挂载
docker run --rm \
  -v $(pwd)/data:/app/data:ro \
  --entrypoint ls \
  human-activity-recognition \
  -la /app/data

# 应该看到 train.csv 和 test.csv
```

### Q5: 无法进入 Shell

生产镜像使用 ENTRYPOINT，需要覆盖：

```bash
# 错误方式
docker run --rm -it human-activity-recognition /bin/bash

# 正确方式
docker run --rm -it --entrypoint /bin/bash human-activity-recognition
```

---

## 完整示例

### 生产环境部署

```bash
# 1. 构建镜像
docker build -t human-activity-recognition:v1.0.0 .

# 2. 准备数据目录
mkdir -p data results

# 3. 将 train.csv 和 test.csv 放入 data 目录
cp /path/to/train.csv data/
cp /path/to/test.csv data/

# 4. 运行训练（使用默认参数）
docker run --rm \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/output \
  human-activity-recognition:v1.0.0

# 5. 查看结果
ls -la results/

# 输出文件：
# - har_ensemble_model.pkl          训练保存的模型
# - confusion_matrix_internal.png   内部测试混淆矩阵
# - confusion_matrix_external.png   外部测试混淆矩阵
# - evaluation_report_internal.txt  内部测试报告
# - evaluation_report_external.txt  外部测试报告
# - activity_distribution.png       活动分布图
# - feature_selection_summary.png   特征选择摘要
```

### 开发环境部署

```bash
# 1. 构建开发镜像
docker build -f Dockerfile.dev -t har-dev:latest .

# 2. 启动 Jupyter Lab
docker run --rm -it \
  -p 8888:8888 \
  -v $(pwd):/app \
  har-dev

# 3. 打开浏览器访问输出的 URL
# 例如: http://127.0.0.1:8888/lab?token=xxxxx

# 4. 或进入 Shell 调试
docker run --rm -it \
  --entrypoint /bin/bash \
  -v $(pwd):/app \
  har-dev
```

### 使用已训练模型评估

```bash
# 确保已完成训练，存在模型文件
ls results/har_ensemble_model.pkl

# 运行评估
docker run --rm -it \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/output \
  human-activity-recognition \
  --evaluate_only \
  --model_path /app/output/har_ensemble_model.pkl \
  --data_dir /app/data \
  --output_dir /app/output
```

### 使用 Docker Compose 完整流程

```bash
# 1. 准备数据
mkdir -p data results
cp /path/to/train.csv data/
cp /path/to/test.csv data/

# 2. 构建并运行训练
docker-compose run --rm har-train

# 3. 运行评估
docker-compose run --rm har-predict

# 4. 启动开发环境
docker-compose up dev
```

---

## 镜像信息

| 镜像 | 基础镜像 | 大小（约） | 用途 |
|------|---------|-----------|------|
| `human-activity-recognition` | python:3.10-slim | ~400MB | 生产环境 |
| `har-dev` | python:3.10-slim | ~600MB | 开发调试 |

---

## 相关文件

- [Dockerfile](./Dockerfile) - 生产环境多阶段构建
- [Dockerfile.dev](./Dockerfile.dev) - 开发环境镜像
- [docker-compose.yml](./docker-compose.yml) - Docker Compose 配置
- [.dockerignore](./.dockerignore) - 构建忽略文件

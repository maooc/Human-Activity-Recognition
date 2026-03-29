# Docker 部署指南

本文档提供 Human Activity Recognition 项目的完整 Docker 部署方案，所有命令均可直接执行。

## 目录

- [CLI 参数说明](#cli-参数说明)
- [镜像构建](#镜像构建)
- [生产环境运行](#生产环境运行)
- [开发环境运行](#开发环境运行)
- [Jupyter Notebook](#jupyter-notebook)
- [Docker Compose](#docker-compose)
- [数据卷挂载](#数据卷挂载)
- [输出文件说明](#输出文件说明)
- [常见问题](#常见问题)
- [快速参考](#快速参考)

---

## CLI 参数说明

`main.py` 支持以下命令行参数：

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|-------|------|
| `--data_dir` | str | `data` | 包含 train.csv 和 test.csv 的数据目录 |
| `--output_dir` | str | `results` | 结果输出目录 |
| `--evaluate_only` | flag | False | 仅使用预训练模型评估 |
| `--model_path` | str | None | 预训练模型路径（evaluate_only 时必需） |
| `--correlation_threshold` | float | 0.8 | 特征选择相关性阈值 |
| `--variance_threshold` | float | 0.04 | 特征选择方差阈值 |
| `--rfe_features` | int | 50 | RFE 选择的特征数量 |

---

## 镜像构建

### 构建生产镜像（多阶段构建，优化大小）

```bash
docker build -t human-activity-recognition:latest .
```

### 构建开发镜像

```bash
docker build -f Dockerfile.dev -t human-activity-recognition:dev .
```

### 构建特定阶段

```bash
docker build --target production -t human-activity-recognition:prod .
docker build --target development -t human-activity-recognition:dev .
```

### 查看镜像大小

```bash
docker images human-activity-recognition
```

---

## 生产环境运行

### 数据准备

确保数据目录结构如下：

```
data/
├── train.csv    # 训练数据
└── test.csv     # 外部测试数据
```

### 完整训练流程（默认命令）

Dockerfile 默认执行训练命令，只需挂载数据卷即可：

```bash
docker run --rm \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/results \
  human-activity-recognition:latest
```

此命令等同于：

```bash
docker run --rm \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/results \
  human-activity-recognition:latest \
  --data_dir /app/data --output_dir /app/results
```

### 自定义特征选择参数

```bash
docker run --rm \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/results \
  human-activity-recognition:latest \
  --data_dir /app/data \
  --output_dir /app/results \
  --correlation_threshold 0.9 \
  --variance_threshold 0.02 \
  --rfe_features 100
```

### 仅评估模式（使用预训练模型）

```bash
docker run --rm \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/results \
  human-activity-recognition:latest \
  --evaluate_only \
  --model_path /app/results/har_ensemble_model.pkl \
  --data_dir /app/data \
  --output_dir /app/results
```

### 查看帮助信息

```bash
docker run --rm human-activity-recognition:latest --help
```

---

## 开发环境运行

### 进入交互式 Shell

```bash
docker run --rm -it \
  -v $(pwd):/app \
  human-activity-recognition:dev \
  bash
```

### 挂载本地源码（支持热更新）

```bash
docker run --rm -it \
  -v $(pwd)/config:/app/config \
  -v $(pwd)/src:/app/src \
  -v $(pwd)/main.py:/app/main.py \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  human-activity-recognition:dev \
  bash
```

### 在容器内运行训练

```bash
docker run --rm -it \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  human-activity-recognition:dev \
  python main.py --data_dir /app/data --output_dir /app/results
```

### 运行测试

```bash
docker run --rm \
  -v $(pwd):/app \
  human-activity-recognition:dev \
  pytest tests/ -v --cov=src
```

### 代码格式化

```bash
docker run --rm \
  -v $(pwd):/app \
  human-activity-recognition:dev \
  black src/ config/ main.py
```

---

## Jupyter Notebook

### 启动 Jupyter Lab

```bash
docker run --rm -it \
  -p 8888:8888 \
  -v $(pwd):/app \
  human-activity-recognition:dev \
  jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

### 无密码模式（仅开发环境）

```bash
docker run --rm -it \
  -p 8888:8888 \
  -v $(pwd):/app \
  human-activity-recognition:dev \
  bash -c "jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token='' --NotebookApp.password=''"
```

启动后访问: http://localhost:8888

---

## Docker Compose

### 启动训练

```bash
docker-compose up har-train
```

### 启动评估（使用已训练模型）

```bash
docker-compose up har-evaluate
```

### 启动开发环境

```bash
docker-compose up -d har-development
docker-compose exec har-development bash
```

### 启动 Jupyter Lab

```bash
docker-compose up -d har-jupyter
```

访问: http://localhost:8888

### 启动所有服务

```bash
docker-compose up -d
```

### 查看服务状态

```bash
docker-compose ps
```

### 查看日志

```bash
docker-compose logs -f har-jupyter
docker-compose logs -f har-train
```

### 停止服务

```bash
docker-compose down
```

### 进入运行中的容器

```bash
docker-compose exec har-development bash
```

---

## 数据卷挂载

### 目录结构说明

| 容器路径 | 说明 | 建议挂载方式 |
|---------|------|-------------|
| `/app/data` | 输入数据目录（包含 train.csv, test.csv） | 只读挂载 `:ro` |
| `/app/results` | 输出结果目录（模型、图表、报告） | 读写挂载 |
| `/app` | 项目根目录 | 开发时完整挂载 |

### 挂载示例

```bash
docker run --rm \
  -v /本地数据路径:/app/data:ro \
  -v /本地输出路径:/app/results \
  human-activity-recognition:latest
```

### 使用命名卷

```bash
docker volume create har-data
docker volume create har-results

docker run --rm \
  -v har-data:/app/data:ro \
  -v har-results:/app/results \
  human-activity-recognition:latest
```

---

## 输出文件说明

运行完成后，`results` 目录将包含：

| 文件 | 说明 |
|-----|------|
| `har_ensemble_model.pkl` | 训练好的集成模型 |
| `activity_distribution.png` | 活动分布图 |
| `feature_selection_summary.png` | 特征选择摘要图 |
| `confusion_matrix_internal.png` | 内部测试混淆矩阵 |
| `confusion_matrix_external.png` | 外部测试混淆矩阵 |
| `evaluation_report_internal.txt` | 内部测试评估报告 |
| `evaluation_report_external.txt` | 外部测试评估报告 |

---

## 常见问题

### 1. 权限问题

如果遇到文件权限问题，可以指定用户运行：

```bash
docker run --rm -it \
  --user $(id -u):$(id -g) \
  -v $(pwd):/app \
  human-activity-recognition:dev \
  bash
```

### 2. 内存限制

为容器设置内存限制：

```bash
docker run --rm \
  --memory="4g" \
  --memory-swap="4g" \
  -v $(pwd)/data:/app/data:ro \
  -v $(pwd)/results:/app/results \
  human-activity-recognition:latest
```

### 3. GPU 支持

如需 GPU 支持（需要 nvidia-docker）：

```bash
docker run --rm --gpus all \
  -v $(pwd):/app \
  human-activity-recognition:dev \
  bash
```

### 4. 网络代理

设置代理：

```bash
docker build \
  --build-arg HTTP_PROXY=http://proxy:port \
  --build-arg HTTPS_PROXY=http://proxy:port \
  -t human-activity-recognition:latest .
```

### 5. 清理资源

```bash
docker system prune -a
docker volume prune
```

---

## 快速参考

| 场景 | 命令 |
|-----|------|
| 构建生产镜像 | `docker build -t human-activity-recognition:latest .` |
| 构建开发镜像 | `docker build -f Dockerfile.dev -t human-activity-recognition:dev .` |
| 默认训练 | `docker run --rm -v $(pwd)/data:/app/data:ro -v $(pwd)/results:/app/results human-activity-recognition:latest` |
| 自定义参数训练 | `docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/results:/app/results human-activity-recognition:latest --correlation_threshold 0.9 --rfe_features 100` |
| 仅评估模式 | `docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/results:/app/results human-activity-recognition:latest --evaluate_only --model_path /app/results/har_ensemble_model.pkl` |
| 开发调试 | `docker run --rm -it -v $(pwd):/app human-activity-recognition:dev bash` |
| Jupyter Lab | `docker run --rm -it -p 8888:8888 -v $(pwd):/app human-activity-recognition:dev jupyter lab --ip=0.0.0.0 --no-browser --allow-root` |
| Compose 训练 | `docker-compose up har-train` |
| Compose 评估 | `docker-compose up har-evaluate` |
| Compose Jupyter | `docker-compose up -d har-jupyter` |
| Compose 开发 | `docker-compose up -d har-development && docker-compose exec har-development bash` |

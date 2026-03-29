# Docker 部署方案 - Human Activity Recognition

本文档提供了项目的完整Docker部署方案，包括构建、运行、开发调试等多种场景。

## 目录结构
```
Human-Activity-Recognition/
├── Dockerfile          # 多阶段构建Dockerfile
├── .dockerignore       # Docker忽略文件
├── requirements.txt    # Python依赖
├── main.py             # 入口脚本
├── config/             # 配置目录
├── src/                # 源代码目录
├── data/               # 数据目录（运行时挂载）
└── results/            # 输出目录（运行时挂载）
```

## 镜像特性

- **多阶段构建**：使用 builder -> runtime -> development 三阶段构建，最小化运行时镜像
- **轻量级基础镜像**：基于 python:3.10-slim，最终镜像大小约 1GB
- **预装依赖**：scikit-learn, XGBoost, pandas, numpy, matplotlib, seaborn
- **支持GPU**：可通过修改基础镜像支持GPU加速

---

## 1. 构建镜像

### 构建生产环境镜像 (runtime)
```bash
docker build -t human-activity-recognition .
```

### 构建开发环境镜像 (包含Jupyter和开发工具)
```bash
docker build --target development -t har-dev .
```

### 指定镜像名称和标签
```bash
docker build -t har:v1.0 .
docker build --target development -t har-dev:latest .
```

---

## 2. 运行容器

### 数据准备
在运行容器前，请确保本地数据目录结构如下：
```
/本地数据路径/
├── train.csv      # 训练数据
└── test.csv       # 测试数据（可选，用于外部评估）
```

### 运行完整训练流程
```bash
docker run --rm -it \
  -v /本地数据路径:/app/data \
  -v /本地输出路径:/app/results \
  human-activity-recognition \
  --data_dir /app/data --output_dir /app/results
```

参数说明：
- `-v /本地数据路径:/app/data`：挂载本地数据目录到容器
- `-v /本地输出路径:/app/results`：挂载本地输出目录到容器
- `--data_dir`：指定容器内数据路径
- `--output_dir`：指定容器内输出路径

### 带参数的训练示例
```bash
docker run --rm -it \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  human-activity-recognition \
  --data_dir /app/data \
  --output_dir /app/results \
  --correlation_threshold 0.85 \
  --variance_threshold 0.05 \
  --rfe_features 60
```

### 仅评估模式（使用预训练模型）
```bash
docker run --rm -it \
  -v /本地数据路径:/app/data \
  -v /本地模型路径:/app/model \
  -v /本地输出路径:/app/results \
  human-activity-recognition \
  --evaluate_only \
  --model_path /app/model/har_ensemble_model.pkl \
  --data_dir /app/data \
  --output_dir /app/results
```

---

## 3. 开发与调试支持

### 3.1 源代码热更新开发模式
```bash
docker run --rm -it \
  -v $(pwd):/app \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  human-activity-recognition \
  --data_dir /app/data --output_dir /app/results
```

说明：
- `-v $(pwd):/app`：挂载当前源码目录到容器，实现代码热更新
- 修改本地代码后重新运行命令即可生效

### 3.2 进入容器Shell进行调试
```bash
# 使用runtime镜像
docker run --rm -it \
  -v $(pwd):/app \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  --entrypoint bash \
  human-activity-recognition

# 使用development镜像（推荐）
docker run --rm -it \
  -v $(pwd):/app \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  har-dev
```

进入容器后可执行：
```bash
# 查看目录结构
ls -la

# 运行训练
python main.py --data_dir /app/data --output_dir /app/results

# 调试Python
python -c "import pandas; print(pandas.__version__)"

# 检查依赖
pip list | grep -E "scikit-learn|xgboost|pandas|numpy"
```

### 3.3 使用VS Code远程开发
1. 启动容器并保持运行
```bash
docker run -d \
  --name har-dev-container \
  -v $(pwd):/app \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  -p 8888:8888 \
  har-dev \
  sleep infinity
```

2. 在VS Code中使用"Remote-Containers: Attach to Running Container"连接

### 3.4 Jupyter Notebook支持
使用development镜像启动Jupyter Lab：
```bash
docker run --rm -it \
  -v $(pwd):/app \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  -p 8888:8888 \
  har-dev \
  jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token=''
```

启动后在浏览器访问：`http://localhost:8888`

或者启动经典Jupyter Notebook：
```bash
docker run --rm -it \
  -v $(pwd):/app \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  -p 8888:8888 \
  har-dev \
  jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

---

## 4. 常见使用场景示例

### 场景1：快速实验（使用默认参数）
```bash
docker run --rm -it \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  human-activity-recognition \
  --data_dir /app/data --output_dir /app/results
```

### 场景2：批量实验（遍历超参数）
```bash
# 创建实验脚本
cat > run_experiments.sh << 'EOF'
#!/bin/bash
for corr in 0.7 0.8 0.9; do
  for rfe in 40 50 60; do
    echo "Running with corr=$corr, rfe=$rfe"
    mkdir -p results/exp_corr${corr}_rfe${rfe}
    docker run --rm \
      -v $(pwd)/data:/app/data \
      -v $(pwd)/results/exp_corr${corr}_rfe${rfe}:/app/results \
      human-activity-recognition \
      --data_dir /app/data \
      --output_dir /app/results \
      --correlation_threshold $corr \
      --rfe_features $rfe
  done
done
EOF

# 执行实验
chmod +x run_experiments.sh
./run_experiments.sh
```

### 场景3：模型评估对比
```bash
# 评估多个模型
docker run --rm -it \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/evaluation_results:/app/results \
  --entrypoint bash \
  human-activity-recognition \
  -c "
  for model in /app/models/*.pkl; do
    echo Evaluating: \$model
    python main.py \
      --evaluate_only \
      --model_path \$model \
      --data_dir /app/data \
      --output_dir /app/results/\$(basename \$model .pkl)
  done
  "
```

---

## 5. 资源限制与性能优化

### 限制CPU和内存使用
```bash
docker run --rm -it \
  --cpus=4 \
  --memory=8g \
  --memory-swap=10g \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  human-activity-recognition \
  --data_dir /app/data --output_dir /app/results
```

### 开启多核训练
```bash
docker run --rm -it \
  --cpus=8 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  human-activity-recognition \
  --data_dir /app/data --output_dir /app/results
```

---

## 6. Docker Compose 支持（可选）

创建 `docker-compose.yml`：
```yaml
version: '3.8'

services:
  har:
    build: .
    volumes:
      - ./data:/app/data
      - ./results:/app/results
    command: --data_dir /app/data --output_dir /app/results

  har-dev:
    build:
      context: .
      target: development
    volumes:
      - .:/app
      - ./data:/app/data
      - ./results:/app/results
    ports:
      - "8888:8888"
    command: jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token=''
```

使用Compose运行：
```bash
# 运行训练
docker-compose run --rm har

# 启动Jupyter
docker-compose up har-dev

# 进入开发shell
docker-compose run --rm har-dev bash
```

---

## 7. 故障排除

### 常见问题1：权限问题
```bash
# 解决输出目录权限问题（Linux）
docker run --rm -it \
  -u $(id -u):$(id -g) \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  human-activity-recognition \
  --data_dir /app/data --output_dir /app/results
```

### 常见问题2：内存不足
```bash
# 增加内存限制或减少并行作业数
# 修改config/config.py中model.n_jobs或通过环境变量设置
docker run --rm -it \
  --memory=16g \
  -e OMP_NUM_THREADS=4 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  human-activity-recognition \
  --data_dir /app/data --output_dir /app/results
```

### 常见问题3：导入错误
```bash
# 检查依赖安装
docker run --rm -it --entrypoint pip human-activity-recognition list | grep -E "scikit-learn|xgboost"
```

### 常见问题4：数据文件不存在
```bash
# 检查挂载路径和文件是否存在
docker run --rm -it \
  -v $(pwd)/data:/app/data \
  --entrypoint ls \
  human-activity-recognition \
  -la /app/data/
```

---

## 8. 镜像大小优化对比

| 镜像类型 | 基础镜像 | 大小 | 说明 |
|---------|---------|------|------|
| 单阶段构建 | python:3.10 | ~2.5GB | 包含所有编译依赖 |
| 多阶段runtime | python:3.10-slim | ~1GB | 最小运行时 |
| 多阶段development | python:3.10-slim | ~1.2GB | 包含Jupyter和开发工具 |

---

## 9. 最佳实践

1. **始终使用volume挂载数据**：不要将数据打包到镜像中
2. **使用多阶段构建**：最小化生产环境镜像
3. **指定固定版本标签**：如 `har:v1.0` 而非 `har:latest`
4. **限制容器资源**：避免训练时耗尽主机资源
5. **使用.dockerignore**：减少构建上下文大小
6. **开发环境使用development镜像**：包含必要的调试工具
7. **生产环境使用runtime镜像**：确保最小攻击面

---

## 10. 扩展：GPU支持

如需GPU加速，可修改Dockerfile使用NVIDIA基础镜像：

```dockerfile
# 在Dockerfile开头替换基础镜像
FROM nvcr.io/nvidia/pytorch:23.10-py3 AS builder

# 或使用runtime阶段支持GPU
FROM nvcr.io/nvidia/pytorch:23.10-py3 AS runtime
```

GPU运行命令（需安装nvidia-docker2）：
```bash
docker run --rm -it --gpus all \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  human-activity-recognition-gpu \
  --data_dir /app/data --output_dir /app/results
```

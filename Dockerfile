# ==================================
# 第一阶段：构建阶段 (Builder)
# 用于安装编译依赖和Python包
# ==================================
FROM python:3.10-slim AS builder

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=100 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# 安装系统编译依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装Python依赖到临时目录
RUN pip install --prefix=/install -r requirements.txt


# ==================================
# 第二阶段：运行阶段 (Runtime)
# 轻量级运行镜像
# ==================================
FROM python:3.10-slim AS runtime

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/usr/local/bin:$PATH \
    DEBIAN_FRONTEND=noninteractive

# 安装运行时系统依赖（仅必要的）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 从构建阶段复制已安装的Python包
COPY --from=builder /install /usr/local

# 复制项目源码
COPY . .

# 创建数据和输出目录
RUN mkdir -p /app/data /app/output

# 设置默认命令
ENTRYPOINT ["python", "main.py"]

# 默认参数（可被覆盖）
CMD ["--help"]


# ==================================
# 第三阶段：开发阶段 (Development)
# 包含开发工具和Jupyter
# ==================================
FROM runtime AS development

# 安装开发依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    vim \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 安装开发工具
RUN pip install --no-cache-dir \
    jupyter \
    jupyterlab \
    ipywidgets \
    notebook

# 暴露Jupyter端口
EXPOSE 8888

# 默认启动shell用于开发
CMD ["bash"]

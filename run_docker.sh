#!/bin/bash
# ==============================================
# Human Activity Recognition Docker 启动脚本
# ==============================================
# 使用方法:
#   ./run_docker.sh [命令] [参数]
#
# 可用命令:
#   build      - 构建Docker镜像
#   train      - 运行训练流程
#   evaluate   - 运行评估（需要预训练模型）
#   shell      - 进入容器Shell
#   jupyter    - 启动Jupyter Lab
#   help       - 显示帮助信息
#
# 参数:
#   --data_dir    - 数据目录 (默认: ./data)
#   --output_dir  - 输出目录 (默认: ./results)
#   --model_path  - 模型路径 (评估模式需要)
#
# 示例:
#   ./run_docker.sh build
#   ./run_docker.sh train --data_dir /path/to/data
#   ./run_docker.sh shell
# ==============================================

# 配置
IMAGE_NAME="human-activity-recognition"
DEV_IMAGE_NAME="har-dev"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_help() {
    echo -e "${YELLOW}Human Activity Recognition Docker 启动脚本${NC}"
    echo "=============================================="
    echo "使用方法: $0 [命令] [参数]"
    echo ""
    echo "可用命令:"
    echo "  build      - 构建Docker镜像"
    echo "  build-dev  - 构建开发环境镜像"
    echo "  train      - 运行训练流程"
    echo "  evaluate   - 运行评估（需要预训练模型）"
    echo "  shell      - 进入容器Shell"
    echo "  jupyter    - 启动Jupyter Lab"
    echo "  help       - 显示帮助信息"
    echo ""
    echo "参数:"
    echo "  --data_dir    - 数据目录 (默认: ./data)"
    echo "  --output_dir  - 输出目录 (默认: ./results)"
    echo "  --model_path  - 模型路径 (评估模式需要)"
    echo ""
    echo "示例:"
    echo "  $0 build"
    echo "  $0 train --data_dir /path/to/data"
    echo "  $0 shell"
}

build_image() {
    echo -e "${GREEN}构建生产环境镜像: ${IMAGE_NAME}${NC}"
    docker build -t ${IMAGE_NAME} .
}

build_dev_image() {
    echo -e "${GREEN}构建开发环境镜像: ${DEV_IMAGE_NAME}${NC}"
    docker build --target development -t ${DEV_IMAGE_NAME} .
}

check_image_exists() {
    if [[ "$(docker images -q ${IMAGE_NAME} 2> /dev/null)" == "" ]]; then
        echo -e "${YELLOW}镜像 ${IMAGE_NAME} 不存在，正在构建...${NC}"
        build_image
    fi
}

check_dev_image_exists() {
    if [[ "$(docker images -q ${DEV_IMAGE_NAME} 2> /dev/null)" == "" ]]; then
        echo -e "${YELLOW}镜像 ${DEV_IMAGE_NAME} 不存在，正在构建...${NC}"
        build_dev_image
    fi
}

# 解析命令行参数
COMMAND=$1
shift

# 默认值
DATA_DIR="./data"
OUTPUT_DIR="./results"
MODEL_PATH=""

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --data_dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --model_path)
            MODEL_PATH="$2"
            shift 2
            ;;
        *)
            echo -e "${RED}未知参数: $1${NC}"
            exit 1
            ;;
    esac
done

# 转换为绝对路径
DATA_DIR=$(cd "$(dirname "${DATA_DIR}")"; pwd)/$(basename "${DATA_DIR}")
OUTPUT_DIR=$(cd "$(dirname "${OUTPUT_DIR}")"; pwd)/$(basename "${OUTPUT_DIR}")

# 创建目录（如果不存在）
mkdir -p "${DATA_DIR}"
mkdir -p "${OUTPUT_DIR}"

echo -e "${YELLOW}配置信息:${NC}"
echo "  数据目录: ${DATA_DIR}"
echo "  输出目录: ${OUTPUT_DIR}"
if [ -n "${MODEL_PATH}" ]; then
    MODEL_DIR=$(cd "$(dirname "${MODEL_PATH}")"; pwd)
    MODEL_FILE=$(basename "${MODEL_PATH}")
    echo "  模型路径: ${MODEL_PATH}"
fi
echo ""

# 执行命令
case ${COMMAND} in
    build)
        build_image
        ;;
    build-dev)
        build_dev_image
        ;;
    train)
        check_image_exists
        echo -e "${GREEN}运行训练流程...${NC}"
        docker run --rm -it \
            -v "${DATA_DIR}:/app/data" \
            -v "${OUTPUT_DIR}:/app/results" \
            ${IMAGE_NAME} \
            --data_dir /app/data --output_dir /app/results
        ;;
    evaluate)
        if [ -z "${MODEL_PATH}" ]; then
            echo -e "${RED}错误: 评估模式需要 --model_path 参数${NC}"
            exit 1
        fi
        check_image_exists
        echo -e "${GREEN}运行模型评估...${NC}"
        docker run --rm -it \
            -v "${DATA_DIR}:/app/data" \
            -v "${OUTPUT_DIR}:/app/results" \
            -v "${MODEL_DIR}:/app/model" \
            ${IMAGE_NAME} \
            --evaluate_only \
            --model_path "/app/model/${MODEL_FILE}" \
            --data_dir /app/data \
            --output_dir /app/results
        ;;
    shell)
        check_dev_image_exists
        echo -e "${GREEN}进入容器Shell...${NC}"
        docker run --rm -it \
            -v "$(pwd):/app" \
            -v "${DATA_DIR}:/app/data" \
            -v "${OUTPUT_DIR}:/app/results" \
            --entrypoint bash \
            ${DEV_IMAGE_NAME}
        ;;
    jupyter)
        check_dev_image_exists
        echo -e "${GREEN}启动Jupyter Lab...${NC}"
        echo -e "${YELLOW}Jupyter Lab 将在 http://localhost:8888 启动${NC}"
        echo -e "${YELLOW}按 Ctrl+C 停止服务${NC}"
        docker run --rm -it \
            -v "$(pwd):/app" \
            -v "${DATA_DIR}:/app/data" \
            -v "${OUTPUT_DIR}:/app/results" \
            -p 8888:8888 \
            ${DEV_IMAGE_NAME} \
            jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token=''
        ;;
    help)
        print_help
        ;;
    *)
        echo -e "${RED}错误: 未知命令 '${COMMAND}'${NC}"
        echo ""
        print_help
        exit 1
        ;;
esac

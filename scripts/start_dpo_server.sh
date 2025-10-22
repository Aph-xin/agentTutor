#!/bin/bash
"""
快速启动DPO模型vLLM服务器
"""

# 设置颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 默认配置
MODEL_PATH="/home/lyx/model/dpo-8b-merged"
PORT=8000
HOST="0.0.0.0"
GPU_MEMORY=0.9
MAX_MODEL_LEN=4096
GPU_IDS=""
TENSOR_PARALLEL_SIZE=1

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --model-path)
            MODEL_PATH="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --gpu-memory)
            GPU_MEMORY="$2"
            shift 2
            ;;
        --max-model-len)
            MAX_MODEL_LEN="$2"
            shift 2
            ;;
        --gpu-ids)
            GPU_IDS="$2"
            shift 2
            ;;
        --tensor-parallel-size)
            TENSOR_PARALLEL_SIZE="$2"
            shift 2
            ;;
        --help)
            echo "用法: $0 [选项]"
            echo "选项:"
            echo "  --model-path PATH     模型路径 (默认: $MODEL_PATH)"
            echo "  --port PORT           服务器端口 (默认: $PORT)"
            echo "  --host HOST           服务器主机 (默认: $HOST)"
            echo "  --gpu-memory RATIO    GPU内存使用率 (默认: $GPU_MEMORY)"
            echo "  --max-model-len LEN   最大模型长度 (默认: $MAX_MODEL_LEN)"
            echo "  --gpu-ids IDS         指定GPU设备ID，如 '0' 或 '0,1' (默认: 自动选择)"
            echo "  --tensor-parallel-size SIZE  张量并行大小 (默认: $TENSOR_PARALLEL_SIZE)"
            echo "  --help                显示此帮助信息"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            echo "使用 --help 查看帮助信息"
            exit 1
            ;;
    esac
done

echo -e "${BLUE}🚀 启动DPO模型vLLM服务器${NC}"
echo -e "${YELLOW}配置信息:${NC}"
echo -e "  模型路径: ${GREEN}$MODEL_PATH${NC}"
echo -e "  服务器地址: ${GREEN}http://$HOST:$PORT${NC}"
echo -e "  GPU内存使用率: ${GREEN}$GPU_MEMORY${NC}"
echo -e "  最大模型长度: ${GREEN}$MAX_MODEL_LEN${NC}"
if [ -n "$GPU_IDS" ]; then
    echo -e "  指定GPU设备: ${GREEN}$GPU_IDS${NC}"
fi
if [ "$TENSOR_PARALLEL_SIZE" -gt 1 ]; then
    echo -e "  张量并行大小: ${GREEN}$TENSOR_PARALLEL_SIZE${NC}"
fi
echo

# 检查模型路径
if [ ! -d "$MODEL_PATH" ]; then
    echo -e "${RED}❌ 模型路径不存在: $MODEL_PATH${NC}"
    exit 1
fi

# 检查关键文件
echo -e "${YELLOW}检查模型文件...${NC}"
required_files=("config.json" "tokenizer.json")
for file in "${required_files[@]}"; do
    if [ ! -f "$MODEL_PATH/$file" ]; then
        echo -e "${RED}❌ 缺少文件: $file${NC}"
        exit 1
    fi
done
echo -e "${GREEN}✅ 模型文件检查通过${NC}"

# 检查vLLM是否安装
echo -e "${YELLOW}检查vLLM安装...${NC}"
if ! python -c "import vllm" 2>/dev/null; then
    echo -e "${RED}❌ vLLM未安装，请先安装: pip install vllm${NC}"
    exit 1
fi
echo -e "${GREEN}✅ vLLM已安装${NC}"

# 设置环境变量
export VLLM_BASE_URL="http://$HOST:$PORT/v1"
export VLLM_API_KEY="dummy-key"

echo -e "${YELLOW}启动vLLM服务器...${NC}"

# 设置GPU环境变量
if [ -n "$GPU_IDS" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_IDS"
    echo -e "${YELLOW}设置CUDA_VISIBLE_DEVICES=$GPU_IDS${NC}"
fi

# 构建启动命令
VLLM_CMD="python -m vllm.entrypoints.openai.api_server \
    --model \"$MODEL_PATH\" \
    --port \"$PORT\" \
    --host \"$HOST\" \
    --gpu-memory-utilization \"$GPU_MEMORY\" \
    --max-model-len \"$MAX_MODEL_LEN\" \
    --trust-remote-code \
    --served-model-name \"dpo-8b\""

# 添加张量并行
if [ "$TENSOR_PARALLEL_SIZE" -gt 1 ]; then
    VLLM_CMD="$VLLM_CMD --tensor-parallel-size \"$TENSOR_PARALLEL_SIZE\""
fi

# 启动服务器
eval $VLLM_CMD

echo -e "${GREEN}✅ 服务器已停止${NC}"

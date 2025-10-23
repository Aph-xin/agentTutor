#!/bin/bash
"""
Quick start DPO model vLLM server
"""

# Set color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default configuration
MODEL_PATH="/path/to/model/dpo-8b-merged"
PORT=8000
HOST="0.0.0.0"
GPU_MEMORY=0.9
MAX_MODEL_LEN=4096
GPU_IDS=""
TENSOR_PARALLEL_SIZE=1

# Parse command line arguments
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
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --model-path PATH     Model path (default: $MODEL_PATH)"
            echo "  --port PORT           Server port (default: $PORT)"
            echo "  --host HOST           Server host (default: $HOST)"
            echo "  --gpu-memory RATIO   GPU memory utilization (default: $GPU_MEMORY)"
            echo "  --max-model-len LEN  Maximum model length (default: $MAX_MODEL_LEN)"
            echo "  --gpu-ids IDS        Specify GPU device IDs, e.g. '0' or '0,1' (default: auto)"
            echo "  --tensor-parallel-size SIZE  Tensor parallel size (default: $TENSOR_PARALLEL_SIZE)"
            echo "  --help               Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown parameter: $1"
            echo "Use --help to see help information"
            exit 1
            ;;
    esac
done

echo -e "${BLUE}🚀 Starting DPO model vLLM server${NC}"
echo -e "${YELLOW}Configuration:${NC}"
echo -e "  Model path: ${GREEN}$MODEL_PATH${NC}"
echo -e "  Server address: ${GREEN}http://$HOST:$PORT${NC}"
echo -e "  GPU memory utilization: ${GREEN}$GPU_MEMORY${NC}"
echo -e "  Maximum model length: ${GREEN}$MAX_MODEL_LEN${NC}"
if [ -n "$GPU_IDS" ]; then
    echo -e "  Specified GPU devices: ${GREEN}$GPU_IDS${NC}"
fi
if [ "$TENSOR_PARALLEL_SIZE" -gt 1 ]; then
    echo -e "  Tensor parallel size: ${GREEN}$TENSOR_PARALLEL_SIZE${NC}"
fi
echo

# Check model path
if [ ! -d "$MODEL_PATH" ]; then
    echo -e "${RED}❌ Model path does not exist: $MODEL_PATH${NC}"
    exit 1
fi

# Check required files
echo -e "${YELLOW}Checking model files...${NC}"
required_files=("config.json" "tokenizer.json")
for file in "${required_files[@]}"; do
    if [ ! -f "$MODEL_PATH/$file" ]; then
        echo -e "${RED}❌ Missing file: $file${NC}"
        exit 1
    fi
done
echo -e "${GREEN}✅ Model files check passed${NC}"

# Check vLLM installation
echo -e "${YELLOW}Checking vLLM installation...${NC}"
if ! python -c "import vllm" 2>/dev/null; then
    echo -e "${RED}❌ vLLM not installed, please install: pip install vllm${NC}"
    exit 1
fi
echo -e "${GREEN}✅ vLLM installed${NC}"

# Set environment variables
export VLLM_BASE_URL="http://$HOST:$PORT/v1"
export VLLM_API_KEY="dummy-key"

echo -e "${YELLOW}Starting vLLM server...${NC}"

# Set GPU environment variables
if [ -n "$GPU_IDS" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_IDS"
    echo -e "${YELLOW}Setting CUDA_VISIBLE_DEVICES=$GPU_IDS${NC}"
fi

# Build startup command
VLLM_CMD="python -m vllm.entrypoints.openai.api_server \
    --model \"$MODEL_PATH\" \
    --port \"$PORT\" \
    --host \"$HOST\" \
    --gpu-memory-utilization \"$GPU_MEMORY\" \
    --max-model-len \"$MAX_MODEL_LEN\" \
    --trust-remote-code \
    --served-model-name \"dpo-8b\""

# Add tensor parallelism
if [ "$TENSOR_PARALLEL_SIZE" -gt 1 ]; then
    VLLM_CMD="$VLLM_CMD --tensor-parallel-size \"$TENSOR_PARALLEL_SIZE\""
fi

# Start server
eval $VLLM_CMD

echo -e "${GREEN}✅ Server stopped${NC}"

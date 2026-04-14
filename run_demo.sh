#!/bin/bash
# ==============================================================================
# VRAG/VimRAG Demo Launch Script
# ==============================================================================
# Usage:
#   export DASHSCOPE_API_KEY=your_api_key
#   ./run_demo.sh vimrag   # VimRAG (API-based, recommended)
#   ./run_demo.sh vrag     # VRAG (local model, requires sufficient VRAM)
#   ./run_demo.sh search   # Search engine only
#   ./run_demo.sh build    # Build search index using local model
#   ./run_demo.sh help     # Show help
# ==============================================================================

set -e

# ==============================================================================
# Configuration
# ==============================================================================

SEARCH_ENGINE_HOST="0.0.0.0"
SEARCH_ENGINE_PORT=8001

VLLM_HOST="0.0.0.0"
VLLM_PORT=8002
VLLM_MODEL="autumncc/Qwen2.5-VL-7B-VRAG"
VLLM_SERVED_NAME="Qwen/Qwen2.5-VL-7B-Instruct"
VLLM_MAX_IMAGES=10

STREAMLIT_PORT=8501

LOCAL_MODEL_PATH="/home/wangzilong/models/Qwen3-VL-Embedding-2B"
CORPUS_DIR="search_engine/corpus/image"
INDEX_DIR="search_engine/corpus/image_index"

# ==============================================================================
# Helper Functions
# ==============================================================================

print_header() {
    echo ""
    echo "============================================================"
    echo "$1"
    echo "============================================================"
}
print_info()    { echo "[INFO] $1"; }
print_warning() { echo "[WARNING] $1"; }
print_error()   { echo "[ERROR] $1" >&2; }

check_command() {
    if ! command -v "$1" &> /dev/null; then
        print_error "Command '$1' not found. Please install it first."
        exit 1
    fi
}

check_index() {
    # 检查索引文件是否存在
    local index_file="${INDEX_DIR}/Qwen3_VL_Embedding_2B_faiss_index.bin"
    if [ ! -f "$index_file" ]; then
        print_warning "Search index not found: $index_file"
        print_info "Building index first... (this may take a while)"
        build_index
    else
        print_info "Search index found: $index_file"
    fi
}

build_index() {
    export TRANSFORMERS_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
    print_header "Building Search Index"
    print_info "Model: $LOCAL_MODEL_PATH"
    print_info "Corpus: $CORPUS_DIR"
    print_info "Index output: $INDEX_DIR"

    python -c "
import sys
sys.path.insert(0, 'search_engine')
from search_engine import SearchEngine
engine = SearchEngine('Qwen3-VL-Embedding-2B')
# 手动设置本地模型路径
import transformers
engine.model.model_name_or_path = '$LOCAL_MODEL_PATH'
engine.build_index(
    '$CORPUS_DIR',
    '$INDEX_DIR',
    '$INDEX_DIR',
    bs=8
)
" 2>&1 || {
        # fallback: 直接用完整路径
        python -c "
import sys
sys.path.insert(0, 'search_engine')
from search_engine import SearchEngine
engine = SearchEngine('$LOCAL_MODEL_PATH')
engine.build_index(
    '$CORPUS_DIR',
    '$INDEX_DIR',
    '$INDEX_DIR',
    bs=8
)
"
    }
    print_info "Index build complete."
}

launch_search_engine() {
    print_header "Launching Search Engine"
    check_index
    print_info "Starting search engine on port $SEARCH_ENGINE_PORT..."

    python search_engine/search_engine_api.py > /tmp/search_engine.log 2>&1 &
    SEARCH_PID=$!

    # 等待服务就绪
    local max_attempts=30
    local attempt=1
    while ! nc -z 127.0.0.1 $SEARCH_ENGINE_PORT 2>/dev/null; do
        if [ $attempt -ge $max_attempts ]; then
            print_error "Search engine failed to start. Check /tmp/search_engine.log"
            cat /tmp/search_engine.log
            exit 1
        fi
        sleep 2
        attempt=$((attempt + 1))
    done

    print_info "Search engine is ready (PID: $SEARCH_PID)"
}

launch_vllm_server() {
    print_header "Launching vLLM Server"
    print_info "Model: $VLLM_MODEL"
    check_command "vllm"

    vllm serve "$VLLM_MODEL" \
        --port "$VLLM_PORT" \
        --host "$VLLM_HOST" \
        --limit-mm-per-prompt "image=$VLLM_MAX_IMAGES" \
        --served-model-name "$VLLM_SERVED_NAME" \
        --max-model-len 32768 \
        --gpu-memory-utilization 0.7 > /tmp/vllm.log 2>&1 &

    VLLM_PID=$!
    print_info "vLLM server starting (PID: $VLLM_PID), waiting for model to load..."

    local max_attempts=120
    local attempt=1
    while ! nc -z 127.0.0.1 $VLLM_PORT 2>/dev/null; do
        if [ $attempt -ge $max_attempts ]; then
            print_error "vLLM server failed to start. Check /tmp/vllm.log"
            cat /tmp/vllm.log
            exit 1
        fi
        sleep 5
        attempt=$((attempt + 1))
    done
    print_info "vLLM server is ready!"
}

show_help() {
    echo "VRAG/VimRAG Demo Launch Script"
    echo ""
    echo "Usage: $0 <command>"
    echo ""
    echo "Commands:"
    echo "  vimrag   Launch VimRAG demo (Qwen API + local search engine)  [recommended]"
    echo "  vrag     Launch VRAG demo (local vLLM + local search engine)"
    echo "  search   Launch search engine only"
    echo "  build    Build search index using local embedding model"
    echo "  help     Show this help message"
    echo ""
    echo "Environment Variables:"
    echo "  DASHSCOPE_API_KEY    Required for VimRAG demo"
    echo "  CUDA_VISIBLE_DEVICES GPU device selection (default: auto)"
    echo ""
    echo "Quick Start:"
    echo "  # VimRAG (API-based, recommended)"
    echo "  export DASHSCOPE_API_KEY=your_api_key"
    echo "  ./run_demo.sh vimrag"
    echo ""
    echo "  # VRAG (local model)"
    echo "  ./run_demo.sh vrag"
    echo ""
    echo "Port Configuration:"
    echo "  Search Engine : $SEARCH_ENGINE_PORT"
    echo "  vLLM Server   : $VLLM_PORT"
    echo "  Streamlit     : $STREAMLIT_PORT"
}

# ==============================================================================
# Main
# ==============================================================================

main() {
    case "${1:-help}" in
        vimrag)
            print_header "VimRAG Demo - API-based Launch"
            print_info "Search Engine (local) + Streamlit + Qwen API inference"

            if [ -z "$DASHSCOPE_API_KEY" ]; then
                print_warning "DASHSCOPE_API_KEY is not set!"
                print_info "You can set it in the Streamlit sidebar, or run:"
                print_info "  export DASHSCOPE_API_KEY=your_api_key"
            else
                print_info "DASHSCOPE_API_KEY is configured"
            fi

            check_command "python"
            check_command "streamlit"

            launch_search_engine
            trap "kill $SEARCH_PID 2>/dev/null; echo 'Search engine stopped.'" EXIT

            print_header "Launching VimRAG Streamlit Demo"
            streamlit run demo/vimrag_app.py --server.port "$STREAMLIT_PORT"
            ;;

        vrag)
            print_header "VRAG Demo - Local Model Launch"
            print_info "Search Engine (local) + vLLM + Streamlit"
            print_warning "Requires sufficient GPU memory!"

            check_command "python"
            check_command "streamlit"
            check_command "vllm"

            launch_search_engine
            launch_vllm_server
            trap "kill $SEARCH_PID $VLLM_PID 2>/dev/null; echo 'Services stopped.'" EXIT

            print_header "Launching VRAG Streamlit Demo"
            streamlit run demo/app.py --server.port "$STREAMLIT_PORT"
            ;;

        search)
            print_header "Search Engine Only"
            check_command "python"
            check_index
            print_info "Starting search engine in foreground on port $SEARCH_ENGINE_PORT..."
            python search_engine/search_engine_api.py
            ;;

        build)
            check_command "python"
            build_index
            ;;

        help|--help|-h)
            show_help
            ;;

        *)
            print_error "Unknown command: $1"
            echo ""
            show_help
            exit 1
            ;;
    esac
}

main "$@"
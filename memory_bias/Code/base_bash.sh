
ENV_FILE="${ENV_FILE:-$HOME/.env}"

MODELS=(
    "meta-llama/Llama-3.1-8B-Instruct|"
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B|deepseek_r1"
)

for entry in "${MODELS[@]}"; do
    IFS="|" read -r MODEL PARSER <<< "$entry"
    echo "=== $MODEL ==="
    docker run -d --name vllm --gpus all --ipc=host -p 8000:8000 \
        -v /media/volume/cross_cultural/hf_cache:/root/.cache/huggingface \
        --env-file "$ENV_FILE" \
        vllm/vllm-openai:latest \
        --model "$MODEL" \
        ${PARSER:+--reasoning-parser $PARSER}\
        --default-chat-template-kwargs '{"enable_thinking": false}'

    until curl -sf http://localhost:8000/v1/models > /dev/null; do sleep 10; done
    docker run --rm --network host \
        -v /media/volume:/media/volume \
        -w /media/volume/cross_cultural/memory_bias/Code \
        default python base_reasoning.py \
            --model "$MODEL" \
            --no-thinking
    docker rm -f vllm
done
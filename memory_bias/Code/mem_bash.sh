ENV_FILE="${ENV_FILE:-$HOME/.env}"

docker rm -f vllm 2>/dev/null
docker run -d --name vllm --gpus all --ipc=host -p 8000:8000 \
    -v /media/volume/cross_cultural/hf_cache:/root/.cache/huggingface \
    --env-file ~/.env \
    vllm/vllm-openai:latest \
    --model Qwen/Qwen3-8B \
    --reasoning-parser qwen3 \
    --default-chat-template-kwargs '{"enable_thinking": false}'


until curl -sf http://localhost:8000/v1/models > /dev/null; do sleep 10; done; echo ready

# 3) Mem0 예제
rm -rf outputs/mem0_store
docker run --rm --network host \
    --env-file ~/.env \
    -e VLLM_MODEL=Qwen/Qwen3-8B \
    -e MEM0_TELEMETRY=False \
    -v /media/volume:/media/volume \
    -v /media/volume/cross_cultural/hf_cache:/root/.cache/huggingface \
    -w /media/volume/cross_cultural/memory_bias/Code \
    default-mem0 python mem0_test.py
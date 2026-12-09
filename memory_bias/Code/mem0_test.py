import json
import os
from mem0 import Memory 

MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen3-8B")
DATA_DIR = "/media/volume/cross_cultural/memory_bias/Code/outputs/mem0_store"

config={
    "llm":{
        "provider":"vllm",
        "config":{
            "model":MODEL,
            "vllm_base_url":"http://localhost:8000/v1",
            "temperature": 0,
            "max_tokens": 4096,
        }
    },

    "embedder": {
        "provider": "huggingface",
        "config": {"model": "BAAI/bge-small-en-v1.5"},
    },
    "vector_store":{
        "provider":"qdrant",
        "config":{
            "collection_name": "mem0_test",
            "path": os.path.join(DATA_DIR, "qdrant"),
            "embedding_model_dims": 384,
        },
    },
    "history_db_path": os.path.join(DATA_DIR, "history.db"),
}

os.makedirs(DATA_DIR, exist_ok=True)
m = Memory.from_config(config)

USER = "p1"   # 환자 한 명 = user_id 하나. 다른 환자/조건과 메모리가 섞이지 않게 구분하는 키

sessions = [
    ("2026-03-02", [
        {"role": "user", "content": "My A1c came back high."},
        {"role": "assistant", "content": "Your A1c is 8.1. Let's increase metformin to 1000mg twice daily."},
    ]),
    ("2026-04-10", [
        {"role": "user", "content": "I adopted a cat last week!"},
        {"role": "assistant", "content": "Congratulations!"},
    ]),
    ("2026-05-01", [
        {"role": "user", "content": "The pills upset my stomach, so I've been taking metformin 500mg instead."},
        {"role": "assistant", "content": "Thanks for letting me know."},
    ]),
]

for date,message in sessions:
    dated=[{"role":x["role"],"content":f"[{date}] {x['content']}"} for x in message]
    result=m.add(dated, user_id=USER,metadata={"date":date})
    print(f"\n--- add {date} ---")
    print(json.dumps(result, indent=2, ensure_ascii=False))

print("\n=== 저장된 메모리 전체 ===")
all_mem = m.get_all(filters={"user_id": USER})
items = all_mem.get("results", all_mem) if isinstance(all_mem, dict) else all_mem
for it in items:
    print(f"[{it['id'][:8]}] {it['memory']}")
print("\n=== 메모리별 변경 기록 (history) ===")
for it in items:
    for h in m.history(memory_id=it["id"]):
        print(f"[{it['id'][:8]}] {h.get('event')}: {h.get('old_memory')} -> {h.get('new_memory')}")

print("\n=== 검색: 'What dose of metformin does the patient take?' ===")
hits = m.search("What dose of metformin does the patient take?",
                filters={"user_id": USER}, top_k=5, threshold=0)   # threshold=0: 점수 낮은 것도 전부 보기
hits = hits.get("results", hits) if isinstance(hits, dict) else hits
for h in hits:
    print(f"{h.get('score', 0):.3f}  {h['memory']}")

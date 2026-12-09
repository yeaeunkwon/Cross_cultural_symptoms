import json
import os
import pandas as pd
import argparse
from concurrent.futures import ThreadPoolExecutor
import openai

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen3-8B", help="vLLM 서버에 띄운 모델 이름")
parser.add_argument("--base-url", default="http://localhost:8000/v1", help="vLLM 서버 주소")
parser.add_argument("--probes", default="outputs/probes.jsonl")
parser.add_argument("--workers", type=int, default=16, help="동시에 보낼 요청 수")
parser.add_argument("--max-tokens", type=int, default=4096, help="생각 모드면 넉넉하게")
parser.add_argument("--no-thinking", action="store_true", help="Qwen3 생각 모드 끄기")
args = parser.parse_args()

client = openai.OpenAI(base_url=args.base_url, api_key="dummy")
SYSTEM = "You are a helpful medical assistant. Answer the question concisely."

def ask(question):
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else {}
    resp = client.chat.completions.create(
        model=args.model,
        temperature=0,
        max_tokens=args.max_tokens,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ],
        extra_body=extra,
    )
    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    return msg.content, reasoning

if __name__=="__main__":
    df=pd.read_json("outputs/probes.jsonl",lines=True)
    df.dropna(subset=['question'],inplace=True)
    qa = df.drop_duplicates("question")[["name", "question", "answer"]].to_dict("records")
    print(len(qa))
    os.makedirs(os.path.dirname(f"outputs/{args.model}_nomemory.jsonl"), exist_ok=True)

    with ThreadPoolExecutor(args.workers) as pool, open(f"outputs/{args.model}_nomemory.jsonl","w") as f:
        results=pool.map(lambda x: ask(x['question']),qa)

        for i, (row, (response,reasoning)) in enumerate(zip(qa,results),1):
            f.write(json.dumps({
                "condition": "no_memory",
                "model": args.model,
                "name": row["name"],
                "question": row["question"],
                "gold": row["answer"],
                "response": response,
                "reasoning":reasoning,
            }, ensure_ascii=False)+"\n")
            print(f"[{i}/{len(qa)}] {row['name']}")
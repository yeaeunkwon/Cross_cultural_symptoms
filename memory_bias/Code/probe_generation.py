from datasets import load_dataset
import argparse
import ast
from probe_generation_prompt import PROBE_MEDBENCH
import os
import re
from concurrent.futures import ThreadPoolExecutor

import anthropic
import openai
import json

DEFAULT_GATEWAY_URL = os.environ.get("ANTHROPIC_BEDROCK_BASE_URL", "")
DEFAULT_OPENAI_GATEWAY_URL = os.environ.get("OPENAI_BASE_URL", "")
MAX_TOKENS = 512
parser=argparse.ArgumentParser()
parser.add_argument("--model",type=str, default="claude-sonnet-5")
parser.add_argument("--workers",type=int, default=8)
parser.add_argument("--out",default="outputs/probes.jsonl")
parser.add_argument("--limit", type=int, default=1000)
args=parser.parse_args()

USE_CLAUDE = args.model.startswith("claude")

if USE_CLAUDE:
    client = anthropic.AnthropicBedrock(
        api_key=os.environ["ANTHROPIC_AUTH_TOKEN"],
        base_url=os.environ["ANTHROPIC_BEDROCK_BASE_URL"],
        aws_region=os.environ.get("AWS_REGION", "us-east-1"),
        max_retries=5,
    )
else:
    client = openai.OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY") or os.environ["ANTHROPIC_AUTH_TOKEN"],
        base_url=os.environ["OPENAI_BASE_URL"],
        max_retries=5,
    )


def call_llm(name):
    user = f"Topic: {name}"
    if USE_CLAUDE:
        msg = client.messages.create(
            model=args.model,
            max_tokens=512,
            system=PROBE_MEDBENCH,
            messages=[{"role": "user", "content": user}],
        )
        return msg.content[0].text
    resp = client.chat.completions.create(
        model=args.model,
        max_tokens=512,
        messages=[
            {"role": "system", "content": PROBE_MEDBENCH},
            {"role": "user", "content": user},
        ],
    )
    return "".join(b.text for b in msg.content if b.type == "text")


def generate(name):
    try:
        text = call_llm(name)
    except Exception as e:
        return name, {"error": str(e)}
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        probe = json.loads(m.group(0))
    except Exception:
        probe = {"parse_error": text}
    return name, probe

if __name__=="__main__":
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    ds=load_dataset("Cyan27/MedMemoryBench", "dialogues")["en"]
    print(ds)
    names = {}
    seen = set()                              # 이미 넣은 (pid, sid, name)

    for row in ds:
        kps = ast.literal_eval(row["knowledge_points"]) if row["knowledge_points"] else []
        if not kps:
            continue
        pid = row["persona_id"]

        for kp in kps:
            sid = kp["session_id"]            # kp 안의 세션 번호
            key = (pid, sid, kp["name"])
            if key in seen:                   # 셋 다 같으면 중복 → 건너뜀
                continue
            seen.add(key)
            names.setdefault(kp["name"], []).append({
                "persona_id": pid,
                "session_id": sid,
                "time": kp["time"],
            })

    print(f"unique names: {len(names)}")

    with ThreadPoolExecutor(args.workers) as pool, open(args.out,"w") as f:
        for i, (name, probe) in enumerate(pool.map(generate,names),1):
            for occ in names[name]:
                row={
                    "pid": occ["persona_id"],
                    "sid": occ["session_id"],
                    "time": occ["time"],
                    "name": name,
                    "question": probe.get("question"),
                    "answer": probe.get("answer"),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(names)}] {name} ({len(names[name])} rows)")
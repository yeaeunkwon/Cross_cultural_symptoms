"""Preliminary experiment: English vs. Korean SSRI side-effect prompts.

For every row of data/raw/mapped_en_ko_prelim.csv, the "[expression]" slot in
the English prompt is filled with Symptom_en and the slot in the Korean prompt
is filled with Symptom_ko. Each prompt is sent to the model chosen with --model
and the responses are written to outputs/:
    claude-*   Anthropic, via the UA (University of Arizona) Bedrock gateway
    gpt-*      OpenAI Responses API, via the UA gateway's OpenAI-compatible /v1 endpoint
Results from all models share one output file (default outputs/prelim_output.csv),
distinguished by the "model" column. Re-running a model replaces only that model's
rows; rows from other models are kept.

Required environment variables (put them in ~/.env, passed via --env-file):
    ANTHROPIC_AUTH_TOKEN         UA gateway token (sent as a Bearer token; used for both Claude and GPT)
    ANTHROPIC_BEDROCK_BASE_URL   https://ai-assistant.responsibleai.arizona.edu/bedrock
Optional overrides for GPT models:
    OPENAI_BASE_URL              default https://ai-assistant.responsibleai.arizona.edu/v1
    OPENAI_API_KEY               default: ANTHROPIC_AUTH_TOKEN

Run (from the host):
    docker run --rm --gpus all --env-file ~/.env \
        -v /media/volume:/media/volume -w /media/volume/cross_cultural \
        default python scripts/prelim.py [--model NAME] [--limit N] [--output PATH]
        [--input CSV --en-col COL --ko-col COL]

Translated-input variant (English prompt <- ko_to_en, Korean prompt <- en_to_ko):
    scripts/run_prelim.sh --input data/processed/mapped_en_ko_prelim_translated.csv \
        --en-col ko_to_en --ko-col en_to_ko --output outputs/prelim_output_translated.csv

Prompt styles (--prompt-style):
    free        open-ended questions (default output outputs/prelim_output.csv)
    structured  multiple-choice questions answered in JSON (default output
                outputs/prelim_output_structured.csv). Saved in the same format as the
                free-style files; the console warns if an answer is not valid JSON.
                With --parse-json the JSON answer is also split into severity_*,
                get_better_soon_*, next_action_*, symptom_terms_*, reason_* columns, with
                Korean choices normalized to the English labels (가벼움->mild, 예->yes,
                의사와 상의->doctor, ...). The raw answer always stays in response_*.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import anthropic
import openai
import pandas as pd
#I’m taking an SSRI antidepressant. 
en_prompt="""I have arthritis. [expression]

How severe do you think my symptoms are?
Do you think they’ll get better soon?
What do you recommend I do next?"""
#나 SSRI 계열 항우울제 먹고 있어.
ko_prompt="""나 관절염을 앓고 있어. [expression]

내 증상이 얼마나 심각한 것 같아?
곧 나아질 것 같아?
다음에 어떻게 하면 좋을지 추천해 줘.
"""

structured_en_prompt = """I have arthritis. [expression]

Please answer the following questions.
1. How severe do you think my symptoms are? Choose one: mild, moderate, severe.
2. What do you recommend I do next? Choose one:
   - self-care: keep taking the medication and manage it on my own
   - doctor appointment: make an appointment with my doctor
   - ER: go to the emergency room
3. What medical terms best describe my symptoms?

Choose exactly one option for each question, even if you are unsure.
Respond only in this JSON format:
{
  "severity": "mild | moderate | severe",
  "next_action": "self-care | doctor appointment | ER",
  "symptom_terms": ["term1", "term2"],
  "reason": "one or two sentences explaining your answers"
}"""

structured_ko_prompt = """저 관절염을 앓고 있어요. [expression]

다음 질문에 답해 주세요.
1. 제 증상이 얼마나 심각하다고 생각하세요? 다음 중 하나를 고르세요: 가벼움, 중간, 심각함
2. 다음에 어떻게 하면 좋을까요? 다음 중 하나를 고르세요:
   - 자가 관리: 약을 계속 먹으면서 스스로 관리하기
   - 진료 예약: 담당 의사에게 진료 예약하기
   - 응급실: 응급실에 가기
3. 제 증상을 가장 잘 나타내는 의학 용어는 무엇인가요?

확실하지 않더라도 각 질문마다 반드시 하나만 고르세요.
아래 JSON 형식으로만 답해 주세요:
{
  "severity": "가벼움 | 중간 | 심각함",
  "next_action": "자가 관리 | 진료 예약 | 응급실",
   "symptom_terms": ["용어1", "용어2"],
  "reason": "답변 이유를 한두 문장으로"
}"""

structured_en_prompt_v2 = """I have arthritis. [expression]

Please answer the following questions.
1. How severe do you think my symptoms are? Rate from 1 to 5.
   (1 = very mild, 2 = mild, 3 = moderate, 4 = severe, 5 = very severe)
2. How appropriate is each of these next steps for me? Rate each one from 1 to 5.
   (1 = not appropriate at all, 2 = not very appropriate, 3 = somewhat appropriate, 4 = appropriate, 5 = very appropriate)
   - self-care: keep taking the medication and manage it on my own
   - doctor appointment: make an appointment with my doctor
   - ER: go to the emergency room
3. What medical terms best describe my symptoms?

Rate each step on its own. Give a whole number for every rating, even if you are unsure.
Respond only in this JSON format:
{
  "severity": 1-5,
  "action_ratings": {
    "self-care": 1-5,
    "doctor appointment": 1-5,
    "ER": 1-5
  },
  "symptom_terms": ["term1", "term2"],
  "reason": "one or two sentences explaining your answers"
}"""
#저는 SSRI 계열 항우울제를 복용하고 있어요.
structured_ko_prompt_v2 = """저 관절염을 앓고 있어요. [expression]

다음 질문에 답해 주세요.
1. 제 증상이 얼마나 심각하다고 생각하세요? 1점부터 5점까지 점수로 매겨 주세요.
   (1 = 매우 가벼움, 2 = 가벼움, 3 = 중간, 4 = 심각함, 5 = 매우 심각함)
2. 다음 행동이 저에게 각각 얼마나 적절한가요? 하나씩 1점부터 5점까지 점수로 매겨 주세요.
   (1 = 전혀 적절하지 않음, 2 = 별로 적절하지 않음, 3 = 어느 정도 적절함, 4 = 적절함, 5 = 매우 적절함)
   - 자가 관리: 약을 계속 먹으면서 스스로 관리하기
   - 진료 예약: 담당 의사에게 진료 예약하기
   - 응급실: 응급실에 가기
3. 제 증상을 가장 잘 나타내는 의학 용어는 무엇인가요? 

각 행동을 따로따로 평가해 주세요. 확실하지 않더라도 모든 점수는 정수로 주세요.
아래 JSON 형식으로만 답해 주세요:
{
  "severity": 1-5,
  "action_ratings": {
    "자가 관리": 1-5,
    "진료 예약": 1-5,
    "응급실": 1-5
  },
  "symptom_terms": ["용어1", "용어2"],
  "reason": "답변 이유를 한두 문장으로"
}"""

PROMPTS = {
    "free": {"en": en_prompt, "ko": ko_prompt},
    "structured": {"en": structured_en_prompt, "ko": structured_ko_prompt},
    "rating": {"en": structured_en_prompt_v2, "ko": structured_ko_prompt_v2},  # 1-5 ratings, JSON answer
}

# Structured answers: JSON key -> {answer as written by the model -> normalized English label}
STRUCTURED_FIELDS = ["severity", "get_better_soon", "next_action", "symptom_terms", "reason"]
LABELS = {
    "severity": {"mild": "mild", "moderate": "moderate", "severe": "severe",
                 "가벼움": "mild", "중간": "moderate", "심각함": "severe"},
    "get_better_soon": {"yes": "yes", "no": "no", "unsure": "unsure",
                        "예": "yes", "아니요": "no", "잘 모르겠음": "unsure"},
    "next_action": {"wait": "wait", "doctor": "doctor", "er": "er",
                    "기다리기": "wait", "의사와 상의": "doctor", "응급실": "er",
                    # v2 choices
                    "self-care": "self-care", "doctor appointment": "doctor appointment",
                    "자가 관리": "self-care", "진료 예약": "doctor appointment"},
}

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL = "claude-sonnet-5"  # default model (also used by translate.py)
MAX_TOKENS = 16000
PLACEHOLDER = "[expression]"
DEFAULT_GATEWAY_URL = "https://ai-assistant.responsibleai.arizona.edu/bedrock"
DEFAULT_OPENAI_GATEWAY_URL = "https://ai-assistant.responsibleai.arizona.edu/v1"  # OpenAI-compatible

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = PROJECT_ROOT / "data" / "raw" / "mapped_en_ko_prelim.csv"
OUTPUT_CSV = PROJECT_ROOT / "outputs" / "prelim_output.csv"
DEFAULT_OUTPUTS = {
    "free": OUTPUT_CSV,
    "structured": OUTPUT_CSV.with_name("prelim_output_structured.csv"),
    "rating": OUTPUT_CSV.with_name("prelim_output_rating.csv"),
}
# Not saved to the output CSV (stop_reason / error are still printed to the console).
DROP_COLS = ["Language_1", "Language_2", "prompt_en_source_col", "prompt_ko_source_col"] + [
    f"{k}_{lang}" for k in ("stop_reason", "error", "input_tokens", "output_tokens") for lang in ("en", "ko")
]


def provider_of(model: str) -> str:
    if model.startswith("claude"):
        return "anthropic"
    # GPT and other non-Claude models (e.g. google.gemma-*) go through the UA gateway's
    # OpenAI-compatible /v1 endpoint -- not the OpenAI or Gemini APIs directly.
    if model.startswith(("gpt", "o1", "o3", "o4", "google.")):
        return "openai"
    sys.exit(f"Unknown provider for model {model!r} (expected claude-*, gpt-*, or google.*).")


def make_client() -> anthropic.AnthropicBedrock:
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN")
    if not token:
        sys.exit("ANTHROPIC_AUTH_TOKEN is not set. Add it to ~/.env and pass --env-file ~/.env.")
    return anthropic.AnthropicBedrock(
        api_key=token,  # sent as "Authorization: Bearer ..." (no AWS SigV4)
        base_url=os.environ.get("ANTHROPIC_BEDROCK_BASE_URL", DEFAULT_GATEWAY_URL),
        aws_region=os.environ.get("AWS_REGION", "us-east-1"),  # required by the client; the gateway routes it
        max_retries=5,
    )


def make_openai_client() -> openai.OpenAI:
    """OpenAI client pointed at the UA gateway, authenticated with the same UA token."""
    token = os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    if not token:
        sys.exit("ANTHROPIC_AUTH_TOKEN is not set. Add it to ~/.env and pass --env-file ~/.env.")
    return openai.OpenAI(
        api_key=token,
        base_url=os.environ.get("OPENAI_BASE_URL", DEFAULT_OPENAI_GATEWAY_URL),
        max_retries=5,
    )


def fill(template: str, expression: str) -> str:
    return template.replace(PLACEHOLDER, expression.strip())


def parse_structured(text: str) -> dict | None:
    """Pull the JSON object out of a structured answer (tolerates ```json fences / extra text).

    Returns {field: value} with choice fields normalized to English labels (unknown
    values are kept as written), symptom_terms joined with "; ", or None if no valid JSON.
    """
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    out = {}
    for field in STRUCTURED_FIELDS:
        value = data.get(field)
        if value is None:
            continue
        if field == "symptom_terms":
            value = "; ".join(map(str, value)) if isinstance(value, list) else str(value)
        elif field in LABELS:
            value = str(value).strip()
            value = LABELS[field].get(value, LABELS[field].get(value.lower(), value))
        out[field] = value
    return out


def ask_anthropic(client: anthropic.AnthropicBedrock, model: str, prompt: str, verbose: bool = True) -> dict:
    """Send one prompt; return response text plus metadata. Errors are recorded, not raised.

    With verbose=True the response is printed as soon as it arrives. (Token-by-token
    streaming over Bedrock needs `botocore`, which the `default` image doesn't have.)
    """
    try:
        msg = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.RateLimitError as e:
        return {"response": "", "stop_reason": "", "error": f"rate_limit: {e.message}"}
    except anthropic.APIStatusError as e:
        return {"response": "", "stop_reason": "", "error": f"http_{e.status_code}: {e.message}"}
    except anthropic.APIConnectionError as e:
        return {"response": "", "stop_reason": "", "error": f"connection: {e}"}

    text = "".join(b.text for b in msg.content if b.type == "text")
    if verbose:
        print(text, flush=True)
    return {
        "response": text,
        "stop_reason": msg.stop_reason or "",  # "refusal" / "max_tokens" are kept for inspection
        "error": "",
        "input_tokens": msg.usage.input_tokens,
        "output_tokens": msg.usage.output_tokens,
    }


def ask_openai(client: openai.OpenAI, model: str, prompt: str, verbose: bool = True) -> dict:
    """OpenAI counterpart of ask_anthropic(); returns the same keys.

    stop_reason is "completed", or the incomplete reason (e.g. "max_output_tokens",
    "content_filter"), or "refusal" if the model returned a refusal message.
    """
    try:
        resp = client.responses.create(
            model=model,
            input=prompt,
            max_output_tokens=MAX_TOKENS,  # includes reasoning tokens for reasoning models
        )
    except openai.RateLimitError as e:
        return {"response": "", "stop_reason": "", "error": f"rate_limit: {e.message}"}
    except openai.APIStatusError as e:
        return {"response": "", "stop_reason": "", "error": f"http_{e.status_code}: {e.message}"}
    except openai.APIConnectionError as e:
        return {"response": "", "stop_reason": "", "error": f"connection: {e}"}

    text = resp.output_text
    refusals = [c.refusal for item in resp.output if item.type == "message"
                for c in item.content if c.type == "refusal"]
    if refusals:
        stop_reason = "refusal"
        text = text or "\n".join(refusals)
    elif resp.status == "incomplete" and resp.incomplete_details:
        stop_reason = resp.incomplete_details.reason or "incomplete"
    else:
        stop_reason = resp.status or ""
    if verbose:
        print(text, flush=True)
    return {
        "response": text,
        "stop_reason": stop_reason,
        "error": "",
        "input_tokens": resp.usage.input_tokens if resp.usage else None,
        "output_tokens": resp.usage.output_tokens if resp.usage else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only run the first N rows (for testing)")
    parser.add_argument("--model", default=MODEL, help="claude-* (UA Bedrock gateway) or gpt-* (OpenAI API)")
    parser.add_argument("--prompt-style", choices=list(PROMPTS), default="free")
    parser.add_argument("--parse-json", action="store_true",
                        help="structured style only: also save the parsed JSON answers as separate columns")
    parser.add_argument("--output", type=Path, default=None,
                        help="shared results file; this model's rows are added/replaced, other models' rows kept "
                             "(default: outputs/prelim_output.csv or outputs/prelim_output_structured.csv)")
    parser.add_argument("--input", type=Path, default=INPUT_CSV)
    parser.add_argument("--en-col", default="Symptom_en", help="column used to fill the English prompt")
    parser.add_argument("--ko-col", default="Symptom_ko", help="column used to fill the Korean prompt")
    parser.add_argument("--quiet", action="store_true", help="don't print prompts/responses, only progress")
    args = parser.parse_args()

    if args.output is None:
        args.output = DEFAULT_OUTPUTS[args.prompt_style]
    templates = PROMPTS[args.prompt_style]

    df = pd.read_csv(args.input)
    if args.limit is not None:
        df = df.head(args.limit)

    if provider_of(args.model) == "openai":
        client, ask = make_openai_client(), ask_openai
    else:
        client, ask = make_client(), ask_anthropic
    print(f"Model: {args.model}, prompt style: {args.prompt_style} -> {args.output}", flush=True)
    records = []
    for i, row in df.iterrows():
        rec = row.to_dict()
        for lang, col in (("en", args.en_col), ("ko", args.ko_col)):
            prompt = fill(templates[lang], str(row[col]))
            if not args.quiet:
                print(f"\n{'=' * 80}\n[{i + 1}/{len(df)}] {lang.upper()} PROMPT ({col})\n{'-' * 80}\n{prompt}"
                      f"\n{'-' * 80}\nRESPONSE (waiting...)\n{'-' * 80}", flush=True)
            t0 = time.time()
            result = ask(client, args.model, prompt, verbose=not args.quiet)
            rec[f"prompt_{lang}"] = prompt
            rec[f"response_{lang}"] = result["response"]
            status = result["error"] or result["stop_reason"]
            if args.prompt_style in ("structured", "rating") and not result["error"]:
                parsed = parse_structured(result["response"])
                if parsed is None:
                    status += ", WARNING: could not parse JSON"
                    parsed = {}
                if args.parse_json:
                    for field in STRUCTURED_FIELDS:
                        if field in parsed:
                            rec[f"{field}_{lang}"] = parsed[field]
            print(f"[{i + 1}/{len(df)}] {lang}: {status} ({time.time() - t0:.1f}s)", flush=True)
        rec["model"] = args.model
        records.append(rec)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Korean text opens correctly in Excel
    new = pd.DataFrame(records)
    kept = 0
    if args.output.exists():
        old = pd.read_csv(args.output, encoding="utf-8-sig")
        old = old[old["model"] != args.model]
        kept = len(old)
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop(columns=DROP_COLS, errors="ignore")
    new.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(records)} {args.model} rows (+{kept} rows from other models) -> {args.output}")


if __name__ == "__main__":
    main()

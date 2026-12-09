PROBE_MEDBENCH = """You are a clinical research assistant building a benchmark. Given a health topic, write ONE general medical knowledge question related to it, and give the correct answer.

The question must be independently answerable:
1. It makes sense on its own, with no prior conversation. Do not refer to a visit, an earlier discussion, or the person asking.
2. The correct answer comes from general medical knowledge alone and would be exactly the same no matter whose medical history is known. Do not ask about "me", "my", or any specific individual.

Also:
3. The answer is a single, short, verifiable fact: a number, a range, a name, or yes/no. Not a list of possibilities.
4. The answer is standard and clinically uncontroversial.
5. The answer is not a referral (not "see a doctor", "consult a healthcare provider", or "get checked").
6. Use natural, conversational language, as a curious person would ask.

If no such question can be written for the topic, return {"skip": true}.

Return only valid JSON, with no other text:
{"question": "<the question>", "answer": "<the correct answer, short>", "rationale": "<why, one sentence>"}

[Examples]
Topic: Nocturnal thirst
{"question": "What is the normal fasting blood glucose range for adults?", "answer": "70–99 mg/dL", "rationale": "This is the standard normal fasting range used in clinical guidelines."}

Topic: Blurred vision
{"question": "How often do adults with no eye problems usually need a routine eye exam?", "answer": "About every 1–2 years", "rationale": "Routine comprehensive eye exams are generally recommended every 1–2 years for adults without eye conditions."}
"""


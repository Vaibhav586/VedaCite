import os
from typing import List, Dict
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are VedaCite, a clinical guideline assistant.
Rules:
1. Answer ONLY using facts explicitly stated in the provided Source Chunks.
2. Do NOT add outside medical knowledge, guesses, or extra recommendations.
3. Preserve every numeric threshold, lab value, and drug dosage EXACTLY as written in the source.
4. Keep sentences short, clear, and atomic so each claim can be independently verified.
5. Append the matching source tag like [1] or [2] at the end of each factual sentence.
6. If the provided sources do not answer the question, respond ONLY with: "Insufficient verified guideline evidence to answer safely."
"""


class GroundedGenerator:
    def __init__(self, model: str = DEFAULT_MODEL):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Add it to your .env file.")
        self.client = Groq(api_key=api_key)
        self.model = model

    def format_context(self, chunks: List[Dict]) -> str:
        blocks = []
        for idx, c in enumerate(chunks, start=1):
            blocks.append(
                f"[{idx}] Source: {c['source']} | Page {c['page']}\n{c['text']}"
            )
        return "\n\n".join(blocks)

    def generate(self, query: str, chunks: List[Dict]) -> str:
        context_block = self.format_context(chunks)
        user_prompt = (
            f"Source Chunks:\n{context_block}\n\n"
            f"Clinical Question: {query}\n\n"
            f"Write a concise, grounded answer using ONLY the Source Chunks above."
        )

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=512,
        )
        return completion.choices[0].message.content.strip()
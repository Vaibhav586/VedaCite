import json
import os
import re
from typing import List, Dict
from groq import Groq


class EntityAwareVerifier:
    def __init__(self, model_name: str = "openai/gpt-oss-120b"):
        self.model_name = model_name
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    @staticmethod
    def split_claims(text: str) -> List[str]:
        """Splits a drafted answer into individual sentence-level claims."""
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    @staticmethod
    def extract_numeric_entities(text: str) -> set:
        """Extracts clinical numbers, doses, percentages, and lab thresholds."""
        text = re.sub(r"\s+", " ", text.lower())
        pattern = r"\b\d+(?:\.\d+)?(?:\s?(?:mg/dl|mg|g|ml/min|mmhg|%|kg/m2|mcg|units?|days?|weeks?|years?))?\b"
        return {re.sub(r"\s+", "", m.group(0)) for m in re.finditer(pattern, text)}

    def check_nli(self, premise: str, hypothesis: str) -> Dict[str, float]:
        """Scores entailment, neutral, and contradiction via Groq JSON mode."""
        prompt = (
            "You are a strict clinical NLI verifier. Compare the PREMISE (source guideline) "
            "and the HYPOTHESIS (claim). Return ONLY a JSON object with three probabilities "
            "summing to 1.0: {\"entailment\": float, \"neutral\": float, \"contradiction\": float}.\n\n"
            f"PREMISE:\n{premise[:2000]}\n\n"
            f"HYPOTHESIS:\n{hypothesis}"
        )
        try:
            resp = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            scores = json.loads(resp.choices[0].message.content)
            return {
                "entailment": round(float(scores.get("entailment", 0.0)), 4),
                "neutral": round(float(scores.get("neutral", 1.0)), 4),
                "contradiction": round(float(scores.get("contradiction", 0.0)), 4),
            }
        except Exception:
            return {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}

    def verify_claim(self, claim: str, source_text: str) -> Dict:
        nli_scores = self.check_nli(premise=source_text, hypothesis=claim)

        claim_nums = self.extract_numeric_entities(claim)
        source_nums = self.extract_numeric_entities(source_text)
        ungrounded_nums = sorted(list(claim_nums - source_nums))

        if nli_scores["contradiction"] >= 0.50:
            status = "blocked"
            reason = "Contradicts retrieved clinical guideline"
        elif ungrounded_nums:
            status = "blocked"
            reason = f"Ungrounded numeric/dosage value(s): {', '.join(ungrounded_nums)}"
        elif nli_scores["entailment"] >= 0.60:
            status = "verified"
            reason = "Directly entailed by source passage"
        else:
            status = "partial"
            reason = "Insufficient entailment; review source directly"

        return {
            "claim": claim,
            "status": status,
            "reason": reason,
            "nli_scores": nli_scores,
            "ungrounded_numbers": ungrounded_nums,
        }

    def verify_response(self, draft_answer: str, retrieved_chunks: List[Dict]) -> Dict:
        claims = self.split_claims(draft_answer)
        status_rank = {"verified": 3, "partial": 2, "blocked": 1}
        results = []

        for claim in claims:
            clean_claim = re.sub(r"\s*\[\d+\]", "", claim).strip()

            best_result = None
            for chunk in retrieved_chunks:
                res = self.verify_claim(clean_claim, chunk["text"])
                res["matched_source"] = f"{chunk['source']} (p.{chunk['page']})"
                if best_result is None or (
                    status_rank[res["status"]],
                    res["nli_scores"]["entailment"],
                ) > (
                    status_rank[best_result["status"]],
                    best_result["nli_scores"]["entailment"],
                ):
                    best_result = res

            best_result["claim"] = claim
            results.append(best_result)

        kept = [r["claim"] for r in results if r["status"] != "blocked"]
        blocked = [r for r in results if r["status"] == "blocked"]

        return {
            "safe_answer": " ".join(kept) if kept else "Insufficient verified guideline evidence to answer safely.",
            "verified_count": sum(1 for r in results if r["status"] == "verified"),
            "partial_count": sum(1 for r in results if r["status"] == "partial"),
            "blocked_count": len(blocked),
            "claim_audit": results,
        }

import re
from typing import List, Dict
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


class EntityAwareVerifier:
    def __init__(self, model_name: str = MODEL_NAME):
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.labels = ["entailment", "neutral", "contradiction"]

    @staticmethod
    def split_claims(text: str) -> List[str]:
        """Splits a drafted answer into individual sentence-level claims."""
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    @staticmethod
    def extract_numeric_entities(text: str) -> set:
        """Extracts clinical numbers, doses, percentages, and lab thresholds."""
        # Normalize unicode whitespace (e.g., \u202f narrow no-break space from LLMs)
        text = re.sub(r"\s+", " ", text.lower())
        pattern = r"\b\d+(?:\.\d+)?(?:\s?(?:mg/dl|mg|g|ml/min|mmhg|%|kg/m2|mcg|units?|days?|weeks?|years?))?\b"
        return {re.sub(r"\s+", "", m.group(0)) for m in re.finditer(pattern, text)}

    def check_nli(self, premise: str, hypothesis: str) -> Dict[str, float]:
        inputs = self.tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).tolist()

        return {label: round(float(p), 4) for label, p in zip(self.labels, probs)}

    def verify_claim(self, claim: str, source_text: str) -> Dict:
        nli_scores = self.check_nli(premise=source_text, hypothesis=claim)

        claim_nums = self.extract_numeric_entities(claim)
        source_nums = self.extract_numeric_entities(source_text)
        ungrounded_nums = sorted(list(claim_nums - source_nums))

        # Decision logic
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
            # Strip inline citation tags like [1], [2] before NLI/numeric check
            clean_claim = re.sub(r"\s*\[\d+\]", "", claim).strip()

            # Score claim against each chunk individually; prefer verified > partial > blocked, then highest entailment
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

            best_result["claim"] = claim  # keep original citation tag for display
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
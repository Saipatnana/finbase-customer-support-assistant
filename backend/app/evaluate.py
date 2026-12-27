import argparse
import json
import re
from pathlib import Path
from statistics import mean

from langchain_core.documents import Document
from pydantic import BaseModel

from .services.answering import PolicyAnswer
from .services.retriever import PolicyRetriever


class EvaluationCase(BaseModel):
    id: str
    question: str
    source: str | None
    expected_patterns: list[str]

    def matches(self, text: str) -> bool:
        normalized = " ".join(text.split())
        return all(re.search(pattern, normalized, re.I) for pattern in self.expected_patterns)

    def supports(self, document: Document) -> bool:
        return (
            self.source is not None
            and document.metadata.get("source") == self.source
            and self.matches(document.page_content)
        )


def score_answer(
    case: EvaluationCase,
    answer: PolicyAnswer,
    hits: list[tuple[Document, float]],
) -> dict[str, bool]:
    if case.source is None:
        return {"abstained": answer.status == "insufficient_evidence" and not answer.sources}

    quotes_match_sources = bool(answer.sources) and all(
        source.quote.strip()
        and any(
            doc.metadata.get("source") == source.source
            and doc.metadata.get("page") == source.page
            and doc.metadata.get("section") == source.section
            and doc.metadata.get("policy_clause") == source.policy_clause
            and " ".join(source.quote.split()) in " ".join(doc.page_content.split())
            for doc, _ in hits
        )
        for source in answer.sources
    )
    return {
        "expected_facts_present": answer.status == "answered" and case.matches(answer.answer),
        "citations_match_retrieval": quotes_match_sources,
        "expected_facts_in_cited_evidence": quotes_match_sources
        and case.matches(" ".join(
            source.quote for source in answer.sources if source.source == case.source
        )),
    }


def evaluate(
    cases: list[EvaluationCase],
    retriever: PolicyRetriever,
    top_k: int,
    answers: dict[str, PolicyAnswer] | None = None,
) -> dict:
    rows = []
    for case in cases:
        hits = retriever.search(case.question, top_k=top_k)
        relevant_ranks = [rank for rank, (doc, _) in enumerate(hits, 1) if case.supports(doc)]
        row = {
            "id": case.id,
            "expected_source": case.source,
            "relevant_ranks": relevant_ranks,
            "best_distance": round(hits[0][1], 4) if hits else None,
            "retrieved": [
                {"source": doc.metadata["source"], "page": doc.metadata["page"]}
                for doc, _ in hits
            ],
        }
        if answers is not None:
            row["answer_checks"] = score_answer(case, answers[case.id], hits)
        rows.append(row)

    supported = [row for row in rows if row["expected_source"] is not None]
    summary = {
        "supported_cases": len(supported),
        "unsupported_cases": len(rows) - len(supported),
        "top_k": top_k,
        "hit_rate_at_k": mean(bool(row["relevant_ranks"]) for row in supported),
        "precision_at_k": mean(len(row["relevant_ranks"]) / top_k for row in supported),
        "mrr_at_k": mean(
            1 / row["relevant_ranks"][0] if row["relevant_ranks"] else 0
            for row in supported
        ),
    }
    if answers is not None:
        checks_by_name = {}
        for row in rows:
            for name, passed in row["answer_checks"].items():
                checks_by_name.setdefault(name, []).append(passed)
        summary["answer_checks"] = {
            name: {"passed": sum(checks), "total": len(checks)}
            for name, checks in checks_by_name.items()
        }
    return {"summary": summary, "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate FinBase retrieval and saved answers.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--answers", type=Path, help="JSON mapping case IDs to PolicyAnswer objects.")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    fixture = Path(__file__).with_name("evaluation_cases.json")
    cases = [
        EvaluationCase.model_validate(case)
        for case in json.loads(fixture.read_text(encoding="utf-8"))
    ]
    answers = None
    if args.answers:
        raw = json.loads(args.answers.read_text(encoding="utf-8"))
        if raw.keys() != {case.id for case in cases}:
            parser.error("--answers must include exactly one result for every evaluation case")
        answers = {case_id: PolicyAnswer.model_validate(answer) for case_id, answer in raw.items()}
    retriever = PolicyRetriever(local_files_only=args.local_files_only)
    print(json.dumps(evaluate(cases, retriever, args.top_k, answers), indent=2))

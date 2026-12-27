# FinBase evaluation baseline

Run from the repository root after building the Chroma index.

```powershell
.\backend\venv\Scripts\python.exe -m backend.app.evaluate --local-files-only
```

The fixture contains two supported questions per PDF and three unsupported
questions. Supported cases specify an expected PDF and patterns for key policy
facts. A retrieved passage counts as relevant when it matches both. Equivalent
passages from repeated FAQs can each count as relevant.

| Metric | Baseline |
| --- | ---: |
| Supported questions with relevant evidence in the top five | 12/12 |
| Precision@5 | 96.7% |
| Mean reciprocal rank@5 | 0.958 |

The quantized MiniLM ONNX runtime used for the memory-constrained deployment
was evaluated on a rebuilt 1,511-chunk index. It found evidence in the top five
for 12 of 12 supported questions, with 91.7% precision@5 and 0.896 mean
reciprocal rank@5. The table above records the original PyTorch baseline.

Results are from the 1,511-chunk Chroma index using all-MiniLM-L6-v2. The
Luxe annual fee case first found relevant evidence at rank two. The three
unsupported queries had nearest cosine distances from 0.410 to 0.442.
The supported 18-month foreclosure query had a nearest distance of 0.417.
The current distance cutoff therefore admits all three unsupported queries
to answer generation. Abstention also depends on the generator assessing
whether the retrieved text contains the requested information.

## Scoring saved answers

Pass `--answers path/to/answers.json` to score saved responses. The JSON
object must map every fixture case ID to a response in the `PolicyAnswer`
format. Use the same `--top-k` as the answer-generation run.

The report counts expected facts in supported answers, checks cited quotes
against retrieved passages and their metadata, checks for expected facts
in cited evidence, and counts abstentions on unsupported questions.
These automated checks are partial measures. Review claim-to-evidence
entailment and applicability conditions manually. The small fixture and
repeated FAQs limit how broadly the retrieval results generalize.

The baseline above measures retrieval. Live answer correctness,
groundedness, citation accuracy, and abstention rates are pending.

# Submission Format

Each prediction file lives at `predictions/<config>.jsonl`.

One JSON object per line, one line per question.

## Required Fields

```json
{
  "id": "q01",
  "config": "full_agent",
  "question": "In the Mem0 paper...",
  "answer": "The memory variant is called...",
  "citations": ["2406.12345", "2405.67890"],
  "latency_s": 12.4,
  "tool_calls": 7,
  "sub_questions": ["What is Mem0?", "What is the graph variant called?"],
  "reflection_iterations": 2,
  "retrieved_chunk_ids": ["2406.12345_chunk_3", "2405.67890_chunk_1"]
}
```

## Field Descriptions

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | string | ✓ | Question ID from questions.jsonl |
| `config` | string | ✓ | One of: full_agent, baseline_rag, no_planner, no_reflector, no_reranker, no_hybrid, no_citation_verifier |
| `question` | string | ✓ | Original question text |
| `answer` | string | ✓ | Agent's final answer |
| `citations` | list[string] | ✓ | arXiv IDs cited in the answer (without "arXiv:" prefix) |
| `latency_s` | float | ✓ | Wall-clock time in seconds |
| `tool_calls` | int | ✓ | Number of retrieval calls made |
| `sub_questions` | list[string] | ✗ | Planner output (empty if no_planner or baseline) |
| `reflection_iterations` | int | ✗ | Number of reflection loops (0 if no_reflector) |
| `retrieved_chunk_ids` | list[string] | ✗ | IDs of retrieved chunks used |

## Valid Config Names

- `full_agent`
- `no_planner`
- `no_reflector`
- `no_reranker`
- `no_hybrid`
- `no_citation_verifier`
- `baseline_rag`

## Notes

- `citations` should contain only arXiv IDs that actually appear in the answer text as `[arXiv:XXXX.XXXXX]`.
- If a question cannot be answered from the corpus, set `answer` to "Insufficient evidence in corpus." and `citations` to `[]`.
- Do not fabricate citations. If a paper is not in the corpus, do not cite it.

"""The five custom RAG queries (Part 3 of the S7 assignment).

Each must answer correctly WITH the indexed corpus and fail WITHOUT it.
At least two require semantic recall: the query's words do not appear in the
chunks that answer it (verified by tools/verify_semantic.py).

Run via tools/run_custom_queries.py, which executes each query twice:
once against the populated state/ and once against a cleared state/.
"""

QUERIES = [
    {
        "id": "C1",
        "kind": "semantic",
        "query": (
            "Across these papers, how can you specialise a giant pretrained "
            "network for a new task while touching only a tiny fraction of its "
            "weights?"
        ),
        "expect": "PEFT family: LoRA / QLoRA / adapters / prefix & prompt tuning.",
        "why_semantic": "'specialise', 'giant', 'touching', 'tiny fraction' do not appear in the PEFT chunks that answer it.",
    },
    {
        "id": "C2",
        "kind": "semantic",
        "query": (
            "How do these papers try to keep a model from confidently making "
            "things up?"
        ),
        "expect": "Retrieval grounding / factuality: RAG, REALM, Atlas, DPR (reduce hallucination by conditioning on retrieved evidence).",
        "why_semantic": "'confidently', 'making things up' never appear in the chunks; the corpus frames this as 'hallucination', 'factual', 'grounding', 'retrieval'.",
    },
    {
        "id": "C3",
        "kind": "factual-needs-index",
        "query": (
            "According to the FlashAttention paper, what exact end-to-end "
            "wall-clock speedup does it report on BERT-large at sequence "
            "length 512, and what speedup on GPT-2?"
        ),
        "expect": "15% end-to-end on BERT-large (seq 512) vs the MLPerf 1.1 record; 3x on GPT-2 (seq 1K). Exact figures only retrievable from the indexed paper.",
        "why_semantic": None,
    },
    {
        "id": "C4",
        "kind": "cross-doc",
        "query": (
            "Compare how DPO and PPO approach aligning a language model to "
            "human preferences."
        ),
        "expect": "DPO's direct preference loss vs PPO's RL with a reward model; cross-document synthesis.",
        "why_semantic": None,
    },
    {
        "id": "C5",
        "kind": "factual-needs-index",
        "query": (
            "According to the LoRA paper, by what factor can it reduce the "
            "number of trainable parameters, and how many trainable parameters "
            "does the GPT-3 175B LoRA model actually use?"
        ),
        "expect": "Up to 10,000x fewer trainable parameters (as small as 0.01% of the full model); GPT-3 175B LoRA uses 37.7M trainable parameters. Exact figures only retrievable from the indexed paper.",
        "why_semantic": None,
    },
]

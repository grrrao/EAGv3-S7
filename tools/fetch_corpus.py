"""Download a representative ML-paper corpus from arXiv as PDFs.

Curated, ~52 influential papers spread across themes so the custom RAG
queries (especially the semantic-recall ones) have real material to hit.
Writes PDFs into sandbox/corpus/ and emits corpus_manifest.md.

Polite: 3s between requests, retries, skips files already on disk.
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "sandbox" / "corpus"
MANIFEST = ROOT / "corpus_manifest.md"

UA = "Mozilla/5.0 (compatible; EAG-S7-corpus/1.0; research use)"

# (arxiv_id, theme, title)
PAPERS = [
    ("1706.03762", "transformers", "Attention Is All You Need"),
    ("1810.04805", "transformers", "BERT"),
    ("1907.11692", "transformers", "RoBERTa"),
    ("1910.10683", "transformers", "T5"),
    ("2005.14165", "transformers", "GPT-3 (Language Models are Few-Shot Learners)"),
    ("2010.11929", "vision", "An Image is Worth 16x16 Words (ViT)"),
    ("2004.05150", "efficiency", "Longformer"),
    ("2001.04451", "efficiency", "Reformer"),
    ("2009.06732", "efficiency", "Efficient Transformers: A Survey"),
    ("2201.11903", "reasoning", "Chain-of-Thought Prompting"),
    ("2210.03629", "agents", "ReAct"),
    ("2203.11171", "reasoning", "Self-Consistency"),
    ("2305.10601", "reasoning", "Tree of Thoughts"),
    ("2302.04761", "agents", "Toolformer"),
    ("2305.16291", "agents", "Voyager"),
    ("2203.02155", "alignment", "InstructGPT"),
    ("2305.18290", "alignment", "Direct Preference Optimization (DPO)"),
    ("1707.06347", "alignment", "Proximal Policy Optimization (PPO)"),
    ("2212.08073", "alignment", "Constitutional AI"),
    ("2009.01325", "alignment", "Learning to Summarize from Human Feedback"),
    ("2106.09685", "peft", "LoRA"),
    ("2305.14314", "peft", "QLoRA"),
    ("2104.08691", "peft", "The Power of Scale (Prompt Tuning)"),
    ("2101.00190", "peft", "Prefix-Tuning"),
    ("1902.00751", "peft", "Parameter-Efficient Transfer Learning (Adapters)"),
    ("2208.07339", "efficiency", "LLM.int8()"),
    ("2210.17323", "efficiency", "GPTQ"),
    ("2005.11401", "retrieval", "Retrieval-Augmented Generation (RAG)"),
    ("2004.04906", "retrieval", "Dense Passage Retrieval (DPR)"),
    ("2002.08909", "retrieval", "REALM"),
    ("2208.03299", "retrieval", "Atlas"),
    ("2212.10496", "retrieval", "Precise Zero-Shot Dense Retrieval (HyDE)"),
    ("2007.01282", "retrieval", "Fusion-in-Decoder (FiD)"),
    ("2205.14135", "systems", "FlashAttention"),
    ("2307.08691", "systems", "FlashAttention-2"),
    ("2309.06180", "systems", "Efficient Memory Management (vLLM / PagedAttention)"),
    ("1911.02150", "systems", "Fast Transformer Decoding (Multi-Query Attention)"),
    ("2305.13245", "systems", "GQA: Grouped-Query Attention"),
    ("2001.08361", "scaling", "Scaling Laws for Neural Language Models"),
    ("2203.15556", "scaling", "Training Compute-Optimal LLMs (Chinchilla)"),
    ("2206.07682", "scaling", "Emergent Abilities of LLMs"),
    ("2101.03961", "scaling", "Switch Transformers"),
    ("1908.10084", "embeddings", "Sentence-BERT"),
    ("2104.08821", "embeddings", "SimCSE"),
    ("2212.03533", "embeddings", "Text Embeddings by Weakly-Supervised Pretraining (E5)"),
    ("2302.13971", "models", "LLaMA"),
    ("2307.09288", "models", "LLaMA 2"),
    ("1409.0473", "foundations", "Neural Machine Translation (Bahdanau Attention)"),
    ("1412.6980", "foundations", "Adam Optimizer"),
    ("1512.03385", "foundations", "Deep Residual Learning (ResNet)"),
    ("2006.11239", "diffusion", "Denoising Diffusion Probabilistic Models (DDPM)"),
    ("2112.10752", "diffusion", "High-Resolution Image Synthesis (Latent Diffusion)"),
]


def slug(arxiv_id: str, title: str) -> str:
    base = title.lower()
    for ch in "()/:,.'\"":
        base = base.replace(ch, "")
    base = "_".join(base.split())[:40]
    return f"{arxiv_id.replace('.', '_')}_{base}.pdf"


def download(arxiv_id: str, dest: Path) -> bool:
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if data[:4] != b"%PDF":
                print(f"  ! {arxiv_id}: not a PDF (got {data[:16]!r})")
                return False
            dest.write_bytes(data)
            print(f"  ok {arxiv_id} -> {dest.name} ({len(data)//1024} KB)")
            return True
        except Exception as e:
            print(f"  retry {arxiv_id} ({attempt+1}/3): {e}")
            time.sleep(5)
    return False


def main() -> None:
    CORPUS.mkdir(parents=True, exist_ok=True)
    rows = []
    ok = 0
    for arxiv_id, theme, title in PAPERS:
        fname = slug(arxiv_id, title)
        dest = CORPUS / fname
        if dest.exists() and dest.stat().st_size > 1000:
            print(f"  skip {arxiv_id} (exists)")
            ok += 1
            rows.append((fname, arxiv_id, theme, title))
            continue
        if download(arxiv_id, dest):
            ok += 1
            rows.append((fname, arxiv_id, theme, title))
        time.sleep(3)

    lines = [
        "# Corpus Manifest",
        "",
        f"Representative ML-paper corpus: **{len(rows)} PDFs** under `sandbox/corpus/`.",
        "Sourced from arXiv. Used by the custom RAG queries (Part 3).",
        "",
        "| File | arXiv ID | Theme | Title |",
        "|------|----------|-------|-------|",
    ]
    for fname, arxiv_id, theme, title in sorted(rows, key=lambda r: (r[2], r[1])):
        lines.append(f"| `{fname}` | [{arxiv_id}](https://arxiv.org/abs/{arxiv_id}) | {theme} | {title} |")
    MANIFEST.write_text("\n".join(lines) + "\n")
    print(f"\nDone: {ok}/{len(PAPERS)} papers. Manifest -> {MANIFEST}")


if __name__ == "__main__":
    main()

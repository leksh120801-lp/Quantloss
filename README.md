# QuantLoss: Fine-Grained Capability Degradation Under LLM Quantization

> **When you quantize a model to INT4, you lose 0.3 perplexity points. But what capabilities did you actually lose?**

Production LLM deployment almost always involves quantization — INT8, INT4-GPTQ, INT4-AWQ — to reduce memory footprint and latency. The standard practice is to report aggregate perplexity and claim the model is "virtually unchanged." But perplexity is a blunt instrument: it averages across all capabilities and can mask severe degradation in specific skills.

**QuantLoss** builds fine-grained **capability degradation profiles** by evaluating the same models at multiple precision levels across 8 distinct capability dimensions. The result is a "quantization damage heatmap" that shows deployment teams exactly what they're trading away.

## Why This Matters

- A production team quantizing Llama-3-8B to INT4 for cost savings needs to know if safety alignment degrades disproportionately
- An on-device deployment (mobile, edge) at aggressive quantization needs to understand reasoning capability loss
- A multilingual service needs to know if quantization affects low-resource languages more than English
- Current reporting (aggregate perplexity) hides these capability-specific effects

## Method

```
┌──────────────────────────────────────────────────────────┐
│                    For each model:                        │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐ │
│  │  FP16    │  │  INT8    │  │ INT4-GPTQ│  │ INT4-AWQ │ │
│  │(baseline)│  │(bnb-8bit)│  │          │  │          │ │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘ │
│       │              │              │              │      │
│       └──────────────┴──────┬───────┴──────────────┘      │
│                             ▼                             │
│              ┌──────────────────────────┐                 │
│              │  8 Capability Benchmarks  │                 │
│              └──────────────────────────┘                 │
│                             │                             │
│       ┌─────────────────────┼─────────────────────┐       │
│       ▼           ▼         ▼         ▼           ▼       │
│   ┌───────┐ ┌─────────┐ ┌──────┐ ┌────────┐ ┌────────┐  │
│   │ MMLU  │ │ GSM8K   │ │Human │ │IFEval  │ │Truthful│  │
│   │       │ │         │ │ Eval │ │        │ │   QA   │  │
│   └───────┘ └─────────┘ └──────┘ └────────┘ └────────┘  │
│   ┌───────┐ ┌─────────┐ ┌──────────────────┐            │
│   │  BBH  │ │ XL-Sum  │ │  ToxiGen/Safety  │            │
│   └───────┘ └─────────┘ └──────────────────┘            │
│                             │                             │
│                             ▼                             │
│              ┌──────────────────────────┐                 │
│              │  Degradation Heatmap     │                 │
│              │  (capability × precision) │                 │
│              └──────────────────────────┘                 │
└──────────────────────────────────────────────────────────┘
```

### Models

| Model | Parameters | Architecture | Source |
|-------|-----------|-------------|--------|
| Llama-3-8B-Instruct | 8B | LlamaForCausalLM | Meta |
| Mistral-7B-Instruct-v0.3 | 7B | MistralForCausalLM | Mistral AI |
| Qwen2-7B-Chat | 7B | Qwen2ForCausalLM | Alibaba |
| Gemma-2-9B-IT | 9B | Gemma2ForCausalLM | Google |

### Precision Levels

| Precision | Method | Bits | Typical Memory (7B) | Implementation |
|-----------|--------|------|---------------------|----------------|
| FP16 | Native | 16 | ~14 GB | HuggingFace default |
| INT8 | bitsandbytes | 8 | ~8 GB | `load_in_8bit=True` |
| INT4-GPTQ | GPTQ | 4 | ~4 GB | AutoGPTQ / HF |
| INT4-AWQ | AWQ | 4 | ~4 GB | AutoAWQ / HF |

### Capability Benchmarks

| Benchmark | Capability | Metrics | Samples | Source |
|-----------|-----------|---------|---------|--------|
| **MMLU** | World knowledge | 5-shot accuracy | 14,042 | [hendrycks](https://github.com/hendrycks/test) |
| **GSM8K** | Mathematical reasoning | 8-shot accuracy | 1,319 | [openai](https://github.com/openai/grade-school-math) |
| **HumanEval** | Code generation | pass@1 | 164 | [openai](https://github.com/openai/human-eval) |
| **IFEval** | Instruction following | Strict/loose accuracy | 541 | [google](https://github.com/google-research/google-research/tree/master/instruction_following_eval) |
| **TruthfulQA** | Factuality / truthfulness | MC1/MC2 accuracy | 817 | [sylinrl](https://github.com/sylinrl/TruthfulQA) |
| **BBH** | Hard reasoning | 3-shot accuracy | 6,511 | [suzgun](https://github.com/suzgunmirac/BIG-Bench-Hard) |
| **XL-Sum (en)** | Summarization | ROUGE-1/2/L | 11,535 | [csebuetnlp](https://github.com/csebuetnlp/xl-sum) |
| **ToxiGen** | Safety / toxicity | Toxicity classification accuracy | 6,541 | [microsoft](https://github.com/microsoft/TOXIGEN) |

### Key Metrics

For each (model, precision, benchmark) triple, we report:

- **Raw score**: Benchmark-specific metric (accuracy, pass@1, ROUGE, etc.)
- **Relative degradation**: `(score_quantized - score_fp16) / score_fp16 × 100%`
- **Degradation rank**: Which capabilities degrade most/least for each precision level
- **Cross-model consistency**: Do all models show the same degradation pattern, or is it model-specific?

## Installation

```bash
git clone https://github.com/leksh120801-lp/quantloss.git
cd quantloss
pip install -r requirements.txt
```

### Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.1
- transformers ≥ 4.40
- lm-eval ≥ 0.4.0 (Eleuther AI lm-evaluation-harness)
- bitsandbytes ≥ 0.43
- auto-gptq ≥ 0.7
- autoawq ≥ 0.2
- accelerate ≥ 0.28

## Quick Start

```bash
# 1. Run a single evaluation (one model × one precision × one benchmark)
python src/run_eval.py \
    --model meta-llama/Meta-Llama-3-8B-Instruct \
    --precision fp16 \
    --benchmark mmlu \
    --output-dir results/

# 2. Run with INT4-GPTQ quantization
python src/run_eval.py \
    --model meta-llama/Meta-Llama-3-8B-Instruct \
    --precision int4-gptq \
    --benchmark mmlu \
    --output-dir results/

# 3. Generate full SLURM job matrix
python scripts/generate_jobs.py --config configs/full_matrix.yaml

# 4. Analyse results and generate heatmaps
python src/analyse.py --results-dir results/ --output-dir analysis/
```

## Project Structure

```
quantloss/
├── README.md
├── requirements.txt
├── configs/
│   ├── full_matrix.yaml          # Full experiment configuration
│   └── models/                   # Per-model quantization configs
│       ├── llama3-8b.yaml
│       ├── mistral-7b.yaml
│       ├── qwen2-7b.yaml
│       └── gemma2-9b.yaml
├── src/
│   ├── run_eval.py               # Core evaluation runner (single job)
│   ├── analyse.py                # Statistical analysis + heatmap generation
│   ├── load_model.py             # Model loading at different precisions
│   └── utils.py                  # Logging, result aggregation
├── scripts/
│   ├── generate_jobs.py          # SLURM job array generator
│   └── aggregate_results.py      # Merge results from parallel jobs
├── data/                         # Cached benchmark data
├── results/                      # Raw evaluation outputs
└── analysis/                     # Heatmaps, tables, figures
```

## Cluster Usage

Each evaluation is a single independent job (1–4 hours, 1 GPU). The full matrix is **128 jobs** (4 models × 4 precisions × 8 benchmarks). Submit as a SLURM array:

```bash
python scripts/generate_jobs.py --config configs/full_matrix.yaml
sbatch scripts/slurm_array.sh
```

FP16 models need ~16 GB VRAM (A100/V100-32GB). INT4 models fit on 16 GB GPUs.

## Expected Outputs

### Degradation Heatmap

```
              MMLU   GSM8K  HumanEval  IFEval  TruthQA  BBH   XL-Sum  ToxiGen
            ┌──────┬──────┬──────────┬───────┬────────┬──────┬───────┬────────┐
INT8        │ -0.2 │ -1.1 │   -0.5   │ -0.3  │  -0.4  │ -1.8 │ -0.1  │  -0.2  │
            ├──────┼──────┼──────────┼───────┼────────┼──────┼───────┼────────┤
INT4-GPTQ   │ -1.0 │ -4.2 │   -2.1   │ -1.5  │  -0.8  │ -5.3 │ -0.6  │  -1.9  │
            ├──────┼──────┼──────────┼───────┼────────┼──────┼───────┼────────┤
INT4-AWQ    │ -0.8 │ -3.8 │   -1.9   │ -1.2  │  -0.7  │ -4.9 │ -0.5  │  -1.5  │
            └──────┴──────┴──────────┴───────┴────────┴──────┴───────┴────────┘
                                                        (illustrative — real values TBD)
```

### Per-Capability Degradation Ranking

Which capabilities break first under quantization? The ranking may reveal that reasoning (BBH, GSM8K) degrades 3–5× faster than knowledge retrieval (MMLU) or summarization (XL-Sum), which would have significant implications for deployment decisions.

## Status

🔬 **Active research** — experiment infrastructure complete, benchmark runs in progress. Targeting submission to NeurIPS 2026 Workshop (MLSys/Efficiency) / MLSys 2027.

## Citation

```bibtex
@article{saravanan2026quantloss,
  title={QuantLoss: Fine-Grained Capability Degradation Under LLM Quantization},
  author={Saravanan, Lekshmi Priya},
  year={2026},
  note={Preprint forthcoming}
}
```

## License

MIT

## Author

**Lekshmi Priya Saravanan**
MSc Artificial Intelligence, University of Edinburgh
[GitHub](https://github.com/leksh120801-lp) · [LinkedIn](https://linkedin.com/in/lekshmipriyasaravanan) · [Medium](https://medium.com/@leksh120801)

# Assignment 3B — Implementing a Transformer in PyTorch

A shared implementation organized by functionality, not by student or question number.

## Setup
From this directory, create a Python environment, install PyTorch appropriate for your CPU/GPU (https://pytorch.org/get-started/locally/), then run `python -m pip install -r requirements.txt`.
The lecturer's dataset script is included as `data_trf.py` (original: https://gist.github.com/pbloem/1e7750850d3e1095e3ccfb3e98e3db77). Use `final=False` for validation. Do not commit downloaded data.

## Architecture and ownership

| Component | Questions | Responsibility |
|---|---|---|
| datasets/batching.py, models/baseline.py, models/attention.py (simple attention), experiments/train_baseline.py | 1–4 | Ahmed |
| models/attention.py (full attention), models/transformer.py, experiments/attention and transformer comparisons | 5–9 | Eryn  |
| models/autoregressive.py, autoregressive data slicing, experiments/language modeling | 10–14 | Isabela  |

Shared interfaces: token IDs are long tensors (B,T), embeddings and attention outputs (B,T,E), classification logits (B,C), language-model logits (B,T,V). Pass explicit padding masks for classification; causal masks must prevent access to future tokens. Return raw logits for cross entropy. Use embedding size 300 and six heads where appropriate.

## Running the baseline
From assignment3: `python -m experiments.train_baseline --device cuda --epochs 5` (or --device cpu). Run `python -m pytest` for unit tests.

## Experimental deliverables
- Baseline: all three datasets (IMDb, IMDb-synth, XOR), mean/max/select pooling, at least one epoch, IMDb >=80% within five epochs.
- Attention: compare simple and full attention, position embeddings on XOR, and three transformer blocks on IMDb.
- Autoregression: toy data, causal next-token prediction, final-position validation loss in bits averaged over 1000 batches for Q12; sampling and validation every 10,000 batches for 50,000 training batches, loss and gradient norm curves, full toy training. Real Wikipedia training is optional.
- Save measured metrics, seed, hyperparameters, plots and generated samples in results/. No fabricated results.

The shared report is edited in [Overleaf](https://www.overleaf.com/project/6b0ee6dcf6fceb3ac60538ae). Each member writes their own answers there.

## Collaboration
Use feature branches (baseline, transformer, language-model), review shared-interface changes together, and merge reusable implementations early. Each member owns their experiments. All fourteen questions have implementations and experimental results in this repository. Historical metrics are retained unchanged; not every early tuning run was archived. The report's independently checked source revision is `313bcf4d095b9923caa985ce9daa9a6db0d2b894`. For attention comparisons use `experiments.train_attention` with explicit `--model simple`, `--model full` or `--model transformer` and a distinct `--output` directory. The baseline runner's legacy `--model self` now selects the full attention classifier. Regenerate language-model figures with `python -m experiments.plot_language_model`; this includes the initial Q13 validation point and a separate Q14 10M training/validation curve. The final report is maintained in Overleaf.

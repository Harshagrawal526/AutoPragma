# AutoPragma — AI-Based Auto-Parallelization Advisor

A fine-tuned transformer that reads a C/C++ `for` loop and predicts whether it should carry an
OpenMP parallelization pragma.

Built during a research internship at the **Centre for Development of Advanced Computing (C-DAC),
Bangalore** (March–September 2025), on a project titled *AI-Based Auto-Parallelization*, exploring
whether learned models can supplement static compiler analysis when deciding what to parallelize.

**Trained model:** [`Harshagrawal526/autopragma`](https://huggingface.co/Harshagrawal526/autopragma) on the Hugging Face Hub.

![Confusion matrix on the held-out test set](results/confusion_matrix.png)

## The problem

Deciding whether a loop is safe and worthwhile to parallelize is normally the job of static
dependence analysis. That analysis is exact but conservative: pointer aliasing, function calls with
unknown side effects, and irregular indexing all force a compiler to decline. Loops that are
parallel in practice get left serial.

This project asks a different question — not *can we prove this loop is independent?* but *does
this loop look like the kind of loop a human expert parallelizes?* It treats the decision as binary
text classification over the loop body.

## Results

The model was evaluated on a held-out split of the training distribution and then on three
established HPC benchmark suites it never saw during training.

| Benchmark | Loops | Accuracy | Precision | Recall | F1 | Majority baseline |
|---|---:|---:|---:|---:|---:|---:|
| Held-out test (`open-omp-plus`) | 5,296 | 81.4% | 81.7% | 72.7% | 0.769 | 57.4% |
| NAS Parallel Benchmarks | 312 | 79.5% | 75.3% | 91.6% | 0.826 | 53.2% |
| PolyBench | 148 | **87.8%** | 85.7% | 85.7% | **0.857** | 57.4% |
| SPEC OMP | 1,157 | 82.5% | 39.9% | 56.7% | 0.468 | **86.4%** |

*Positive class = "should be parallelized". Majority baseline = accuracy from always predicting the
more common class in that set. Metrics are computed from the confusion matrices in `results/`.*

### Reading these numbers honestly

**PolyBench is the best case, and that makes sense.** It is made of dense, affine, regular nested
loops — stencils and matrix kernels. This is exactly the shape the training data is dominated by,
and the model handles it well in both directions.

**NAS shows the model's bias.** Recall is 91.6% but precision only 75.3%: it finds nearly every
parallel loop, at the cost of flagging serial ones too. For an advisory tool that a developer
reviews before acting, over-suggesting is the cheaper error — but it is still a real cost.

**SPEC OMP is where it fails, and this is the most important row in the table.** Accuracy of 82.5%
looks acceptable in isolation, but only 13.6% of SPEC loops are positive versus 42.7% in training —
so a model that simply answered "no" every time would score 86.4% and beat this one. Precision
collapses to 39.9%, meaning three out of five parallel suggestions are wrong.

That gap is the honest finding of the project: the model learned the loop shapes common in its
training distribution, not a transferable notion of parallelizability. It degrades exactly where
the label distribution shifts and the code is real, large, and irregular rather than
benchmark-shaped.

### A caveat on the labels

The label is whether an OpenMP pragma **exists** in the original source, which is a proxy for
whether one **should** exist. A loop that is perfectly parallelizable but ran cold enough that
nobody bothered annotating it is labelled negative. Some part of what the model learned is
therefore developer annotation habits, not parallelism — and habits differ between codebases, which
is a plausible contributor to the SPEC result above.

## Dataset

`open-omp-plus`, a corpus of C/C++ loops paired with their OpenMP pragmas (where present).

| Split | Loops | Parallel | Not parallel |
|---|---:|---:|---:|
| `train.jsonl` | 42,360 | 18,068 (42.7%) | 24,292 |
| `valid.jsonl` | 5,295 | 2,266 (42.8%) | 3,029 |
| `test.jsonl` | 5,296 | 2,256 (42.6%) | 3,040 |
| `test_nas.jsonl` | 312 | 166 (53.2%) | 146 |
| `test_poly.jsonl` | 148 | 63 (42.6%) | 85 |
| `test_spec.jsonl` | 1,157 | 157 (13.6%) | 1,000 |

Each record carries `code`, `pragma`, `exist`, `private`, `reduction`, and `path`. Only `code` (the
input) and `exist` (the binary label) are used here — the `private` and `reduction` clause fields
are left for future work.

## Model and training

Base model is [`microsoft/deberta-v3-small`](https://huggingface.co/microsoft/deberta-v3-small),
fine-tuned as a two-class sequence classifier. Configuration, all set in `src/train.py`:

| | |
|---|---|
| Learning rate | 2e-5 |
| Batch size | 16 (train and eval) |
| Epochs | 3 |
| Weight decay | 0.01 |
| Max sequence length | 512 tokens, padded/truncated |
| Checkpoint selection | Best validation loss, evaluated each epoch |

The trained weights are not in this repository — see below.

## Setup

```bash
git clone https://github.com/Harshagrawal526/AutoPragma
cd AutoPragma

python3 -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\activate.ps1

pip install -r requirements.txt
```

A GPU is strongly recommended for training. Evaluation and the demo will run on CPU.

### Getting the trained model

The checkpoint from the original runs is published on the Hugging Face Hub:

**[`Harshagrawal526/autopragma`](https://huggingface.co/Harshagrawal526/autopragma)**

The scripts in this repository load from `results/best_model/`, so either fine-tune your own with
`train.py`, or pull the published checkpoint into that path:

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('Harshagrawal526/autopragma', local_dir='results/best_model')"
```

To use the model without cloning this repository at all:

```python
from transformers import pipeline

clf = pipeline("text-classification", model="Harshagrawal526/autopragma")
clf("for (int i = 0; i < N; i++) { c[i] = a[i] + b[i]; }")
# -> LABEL_1 (should be parallelized) or LABEL_0 (leave serial), with a confidence score
```

## Usage

Run everything from the repository root.

```bash
python src/train.py          # Fine-tune from the base model, save to results/best_model/
python src/eval.py           # Metrics + confusion matrix on the held-out test set
python src/run_benchmark.py  # Evaluate against NAS, PolyBench and SPEC OMP
python src/run_demo.py       # Classify three hard-coded example loops
```

`eval.py` and `run_benchmark.py` write their confusion matrices into `results/`.

## Repository layout

```
AutoPragma/
├── data/                  # Training, validation and benchmark splits (JSONL)
├── src/
│   ├── train.py           # Fine-tuning
│   ├── eval.py            # Held-out test set evaluation
│   ├── run_benchmark.py   # NAS / PolyBench / SPEC evaluation
│   └── run_demo.py        # Hard-coded example predictions
├── results/               # Confusion matrix plots (checkpoints are gitignored)
└── requirements.txt
```

## Limitations and what I would do differently

- **Distribution shift is unaddressed.** The SPEC result is the clearest signal that the model is
  fitted to its training corpus. Class-balanced sampling, or calibrating the decision threshold per
  target codebase, would be the first thing to try.
- **Accuracy is the wrong headline metric** for a task this imbalanced. Precision/recall on the
  positive class, and comparison against the majority baseline, are what actually matter — which is
  why both are in the table above.
- **The model sees the loop body as flat text.** It has no dependence graph, no aliasing
  information, and no view of what the enclosing function does. A structured representation (AST or
  IR-level) would be the natural next step, and is what most of the literature moves toward.
- **It predicts only whether to parallelize, not how.** The dataset carries `private` and
  `reduction` clause information that this project does not use; generating the full pragma is the
  more useful and much harder task.
- **This is an advisory tool, not a compiler pass.** Nothing here proves a transformation is safe.
  A wrong positive on real code means a data race, so any output needs human or static-analysis
  review before it is acted on.

## License

The code in this repository is released under the [MIT License](LICENSE). The published model
weights carry the same license.

This does not extend to the contents of `data/`. Those loops come from the `open-omp-plus` corpus
and the source projects it was assembled from, and remain under their original terms. The benchmark
suites used for evaluation (NAS, PolyBench, SPEC OMP) are likewise the property of their authors.

## Credits

Developed during an internship at C-DAC Bangalore (March–September 2025). Benchmark suites are the
work of their respective authors: NAS Parallel Benchmarks (NASA Advanced Supercomputing Division),
PolyBench (Louis-Noël Pouchet), and SPEC OMP (Standard Performance Evaluation Corporation).

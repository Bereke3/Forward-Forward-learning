# Forward-Forward Benchmark

### An independent experimental study of local and end-to-end neural network learning

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Research](https://img.shields.io/badge/Focus-Experimental%20Research-475569)
![Reproducibility](https://img.shields.io/badge/Experiments-3%20Random%20Seeds-287D65)

[Results](#experimental-results) · [Methodology](#experimental-methodology) · [Quick Start](#quick-start) · [Research Report](docs/research_report.md)

---

## Motivation

I try to learn something new every day. For me, understanding a technology means going beyond reading about it: implementing it, testing its assumptions, and examining what actually happens in practice.

This project started with a question inspired by Geoffrey Hinton's [Forward-Forward Algorithm (2022)](https://arxiv.org/abs/2212.13345): **can neural networks learn effectively without end-to-end backpropagation?**

Rather than relying solely on published results, I implemented a supervised Forward-Forward network and compared it with a conventional backpropagation baseline. I investigated classification performance, convergence, inference costs, memory consumption, and sensitivity to network architecture and training data availability.

The goal is not to establish a universal winner, but to develop a deeper, experimentally grounded understanding of how these learning algorithms behave and where their trade-offs emerge.

## Research Questions

| Research question | Experimental approach |
| --- | --- |
| How competitive is local learning? | Test accuracy and macro F1 on MNIST and Fashion-MNIST |
| How quickly do the algorithms converge? | Learning curves and time to target validation accuracy |
| Does local learning reduce memory consumption? | Isolated-process peak RSS benchmarks across network depths |
| What happens as networks become deeper or wider? | Controlled architecture sweeps |
| How sensitive are the algorithms to limited training data? | Nested, stratified training subsets |
| What is the cost of FF inference? | Single-image latency and batched throughput |

## Experimental Overview

| Datasets | Random seeds | Architecture & data studies | Hardware |
| :---: | :---: | :---: | :---: |
| **2** | **3** | **84 runs** | **CPU** |
| MNIST, Fashion-MNIST | 42, 123, 2026 | Validation-only experiments | macOS arm64 |

The repository includes implementations of both learning algorithms, a shared data pipeline, configurable training, validation-based checkpoint selection, automated tests, benchmarking scripts, and a [detailed research report](docs/research_report.md).

## How the Learning Algorithms Differ

```mermaid
flowchart TD
    A[Input data] --> B[Backpropagation]
    A --> C[Forward-Forward]
    B --> D[Hidden layers and classifier]
    D --> E[Global cross-entropy loss]
    E --> F[End-to-end gradient propagation]
    C --> G[Positive and negative samples]
    G --> H[Layer 1: local goodness objective]
    H -->|Detached activations| I[Layer 2: local goodness objective]
    I --> J[Aggregate goodness for prediction]
    F --> K[Comparative evaluation]
    J --> K
```

| | Backpropagation (BP) | Forward-Forward (FF) |
| --- | --- | --- |
| Learning objective | Global cross-entropy | Layer-wise goodness |
| Parameter updates | End-to-end gradients | Independent local gradients |
| Baseline architecture | `784 → 256 → 256 → 10` | `794 → 256 → 256` |
| Input | Flattened image | Image concatenated with one-hot label |
| Prediction | Maximum output logit | Maximum aggregate goodness over candidate labels |
| Optimizer | Adam | Separate Adam optimizer per layer |

Forward-Forward eliminates end-to-end gradient propagation in this implementation, not gradient computation itself. Each layer still uses gradient-based optimization for its local objective.

## Experimental Results

### 1. Classification Performance

Test accuracy after 30 training epochs on CPU, reported as mean ± sample standard deviation over three seeds.

| Dataset | Backpropagation | Forward-Forward | Accuracy gap |
| --- | ---: | ---: | ---: |
| MNIST | **98.04 ± 0.12%** | 94.51 ± 0.01% | 3.53 pp |
| Fashion-MNIST | **89.11 ± 0.26%** | 84.23 ± 0.27% | 4.88 pp |

Backpropagation achieved higher test accuracy on both datasets under the evaluated configurations. The difference was larger on Fashion-MNIST.

<details>
<summary><b>MNIST learning curves and test results</b></summary>

![MNIST baseline comparison](results/figures/mnist_bestval_3seed_comparison.png)

</details>

<details>
<summary><b>Fashion-MNIST transfer experiment</b></summary>

![Fashion-MNIST comparison](results/figures/study_fashion_transfer_comparison.png)

</details>

### 2. Training and Inference Efficiency

MNIST baseline, 30 epochs, CPU, three seeds.

| Metric | Backpropagation | Forward-Forward |
| --- | ---: | ---: |
| Test macro F1 | **98.03 ± 0.12%** | 94.45 ± 0.01% |
| Training time (s) | **39.16 ± 0.96** | 49.55 ± 0.38 |
| Time to 94% validation accuracy (s) | **1.31 ± 0.07** | 40.71 ± 2.72 |
| Inference latency, batch 1 (ms) | **0.0174 ± 0.0004** | 0.0678 ± 0.0040 |
| Inference throughput, batch 128 (images/s) | **1,468,544 ± 27,254** | 106,040 ± 3,293 |

FF did not reach 95% validation accuracy within 30 epochs in any of the three runs. Its inference procedure evaluates all ten candidate labels, and the benchmark includes the complete prediction call.

Training time excludes validation, test evaluation, and file writing. Inference measurements exclude data loading and device transfer. Each checkpoint was benchmarked over three passes for each batch size; the reported standard deviation reflects variation across the three checkpoints, not across repeated timing measurements. Time to target accuracy includes training time only.

### 3. Peak Memory and Network Depth

Peak resident set size (RSS), measured in independent CPU processes over two training epochs, with hidden width 256 and three seeds.

| Hidden layers | BP peak RSS (MiB) | FF peak RSS (MiB) |
| ---: | ---: | ---: |
| 2 | 412.36 ± 0.21 | 414.43 ± 1.72 |
| 4 | 413.56 ± 1.41 | 419.22 ± 0.68 |
| 8 | 418.34 ± 2.62 | 422.25 ± 3.52 |
| 16 | 424.32 ± 0.17 | 433.11 ± 3.88 |

![Peak memory comparison](results/figures/mnist_memory_depth_w256_cpu_e2_3seed.png)

One of the most interesting findings was that **local gradient computation did not translate into lower measured process memory in this implementation**.

Approximately 396–398 MiB was already occupied before training. At 16 hidden layers, the increase in process peak RSS during training was 26.65 ± 0.14 MiB for BP and 35.60 ± 3.90 MiB for FF. RSS includes the Python runtime, dataset, model, and training process; it is not an isolated measurement of activation or gradient memory.

### 4. Extended Experimental Studies

Beyond the initial benchmark, I conducted 84 validation-only runs across three experimental axes:

| Study | Configurations | Epochs | Seeds |
| --- | --- | ---: | ---: |
| Network depth | 2, 4, 8, 16 hidden layers | 15 | 3 |
| Network width | 64, 128, 256, 512, 1024 neurons | 15 | 3 |
| Data availability | 5%, 10%, 25%, 50%, 100% | 15 | 3 |

These studies investigate the behavior of both algorithms beyond a single baseline architecture. The official test set was not used for architecture selection or these validation-only comparisons.

Full tables, figures, methodology, and experimental limitations are available in the **[research report](docs/research_report.md)**.

## What I Learned

- **Local learning is fundamentally different from end-to-end learning.** Implementing separate layer objectives and explicitly detaching activations made this distinction concrete.
- **Algorithmic intuition is not a substitute for measurement.** I was particularly interested in the potential memory benefits of FF, but my CPU experiments did not demonstrate such a benefit.
- **Training and inference must be evaluated separately.** FF's candidate-label scoring introduces additional inference work that matters in an end-to-end comparison.
- **Experimental methodology matters as much as implementation.** Fixed data splits, validation-based checkpoint selection, repeated runs, and clearly defined timing boundaries are necessary for meaningful comparisons.

This repository is part of my ongoing effort to learn through experimentation. I want to understand not only how to use deep learning methods, but why they work, when they fail, and which assumptions hold up under practical testing.

## Experimental Methodology

- **Data:** 50,000 training, 10,000 validation, and 10,000 official test images per dataset. The training/validation split is fixed, and reduced training subsets are nested and stratified.
- **Backpropagation:** ReLU MLP, cross-entropy, Adam, and global gradient propagation.
- **Forward-Forward:** one-hot label concatenation, one incorrect label per training image per step, unit-RMS normalization before each layer, mean-squared activation goodness, and independent local Adam optimizers. Activations passed to the next layer are recomputed after the preceding layer's update and detached.
- **Model selection:** best validation-accuracy checkpoint per run; final test evaluation is performed after selection. Best and last checkpoints are retained.
- **Hyperparameter search:** six validation-only trials per algorithm. FF threshold 0.5 and learning rate 0.001 were selected for the two-hidden-layer MNIST MLP in the limited search. Fashion-MNIST uses hyperparameters selected on MNIST.
- **Reproducibility:** matched data splits and training-example order, three seeds, per-epoch CSV logs, JSON summaries, and sample standard deviations.
- **Environment:** reported CPU baseline uses Python 3.13.3 and PyTorch 2.15.0 on macOS arm64. Exact dependencies are listed in [`requirements-lock.txt`](requirements-lock.txt).

### Forward-Forward Objective

For activations $h$ in a layer with $n$ neurons, the goodness function is:

$$
G(h)=\frac{1}{n}\sum_{i=1}^{n}h_i^2
$$

The local objective encourages high goodness for positive samples and low goodness for negative samples:

$$
\mathcal{L}_{FF}=\operatorname{softplus}(\theta-G^+)+\operatorname{softplus}(G^--\theta)
$$

At inference, the model evaluates each candidate class and selects the label with the highest summed goodness across layers:

$$
\hat{y}=\arg\max_c\sum_{l=1}^{L}G_l(x,c)
$$

### Limitations

The results apply to the particular supervised FF implementation, MLP architectures, datasets, hardware, and training budgets evaluated here. The two algorithms have different input dimensions and prediction mechanisms; their loss values are not directly comparable. Equal epoch counts do not imply equal computational work, and the deeper or wider models have not each received an independent, exhaustive hyperparameter search. The memory results should not be generalized to accelerator memory or all FF variants.

## Quick Start

Python 3.10+ is required. Install a PyTorch build supported by your platform.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Run both learning algorithms:

```bash
python run.py --config configs/mnist.yaml --algorithm both
```

Quick smoke test:

```bash
python run.py --algorithm both --epochs 1 --max-batches 2
```

Datasets are downloaded automatically into `data/`. If the torchvision Fashion-MNIST mirror is unavailable, the fallback script downloads and verifies files from the official Zalando Research repository:

```bash
python scripts/download_fashion_mnist.py
```

Supported algorithms: `backprop`, `forward-forward`, `both`. Automatic device selection prefers CUDA, then MPS, then CPU. Main settings are in [`configs/mnist.yaml`](configs/mnist.yaml).

## Reproducing the Experiments

<details>
<summary><b>Baseline: three-seed comparison</b></summary>

```bash
python run.py --algorithm both --seeds 42 123 2026 --experiment-name mnist_bestval_3seed
python experiments/plot_baseline.py --experiment-name mnist_bestval_3seed
```

Use a new experiment name to retain earlier results.

</details>

<details>
<summary><b>Hyperparameter tuning and extended studies</b></summary>

```bash
python -m experiments.tune --epochs 15
python -m experiments.study --kind all --epochs 15 --fashion-epochs 30 --seeds 42 123 2026 --resume
python -m experiments.plot_studies --report results/metrics/study_depth_report.json
python -m experiments.plot_studies --report results/metrics/study_width_report.json
python -m experiments.plot_studies --report results/metrics/study_data_report.json
```

</details>

<details>
<summary><b>Inference and time-to-target benchmarks</b></summary>

These commands use saved best checkpoints and training CSV files, without retraining:

```bash
python -m experiments.benchmark_efficiency --experiment-name mnist_bestval_3seed --device cpu
python -m experiments.benchmark_efficiency --experiment-name mnist_bestval_3seed --device cpu --batch-size 1
```

</details>

<details>
<summary><b>Peak memory benchmark</b></summary>

```bash
python -m experiments.benchmark_memory --device cpu --depths 2 4 8 16 --width 256 --seeds 42 123 2026 --epochs 2
python -m experiments.plot_memory --input results/metrics/mnist_memory_depth_w256_cpu_e2_3seed.json
```

</details>

## Repository Structure

```text
.
├── configs/             # Experiment configuration
├── src/
│   ├── data/            # Dataset loading and label encoding
│   ├── models/          # Backpropagation and Forward-Forward models
│   ├── training/        # Training and checkpoint selection
│   └── evaluation/      # Metrics, timing and memory
├── experiments/         # Tuning, research studies and benchmarks
├── scripts/             # Dataset download utilities
├── results/
│   ├── metrics/         # CSV logs and JSON summaries
│   ├── figures/         # Experimental visualizations
│   └── checkpoints/     # Locally generated model checkpoints
├── tests/               # Critical logic tests
├── docs/                # Detailed research report
├── run.py               # Main experiment entry point
├── requirements.txt
└── requirements-lock.txt
```

Datasets and checkpoints are excluded from Git. Experimental CSV files, JSON summaries, and figures are retained for analysis and reproducibility.

## Research Roadmap

The initial MLP study is complete. The following questions remain open for further exploration:

- [x] Implement supervised Forward-Forward and backpropagation baselines
- [x] Run reproducible three-seed MNIST and Fashion-MNIST experiments
- [x] Investigate network depth, width, and data availability
- [x] Benchmark training time, inference, and process memory
- [x] Document findings and limitations
- [ ] Investigate alternative label encoding and negative sampling strategies
- [ ] Tune deeper FF architectures independently
- [ ] Extend the comparison to CNNs and CIFAR-10
- [ ] Analyze layer-wise learned representations
- [ ] Repeat efficiency benchmarks on MPS or CUDA

## Reference

Hinton, G. (2022). *The Forward-Forward Algorithm: Some Preliminary Investigations*. arXiv:2212.13345. [Original paper](https://arxiv.org/abs/2212.13345).

---

**Bereke Baimuratov** · MSc student in Artificial Intelligence and High Performance Computing Technologies, University of Turin.

Independent learning through implementation, experimentation, and critical analysis.

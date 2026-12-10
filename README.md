# Effects of Brightness and Color Augmentation on Satellite Image Classification Robustness

DATASCI 507 final project, University of Michigan. An ImageNet-pretrained ResNet-18 is fine-tuned on EuroSAT RGB to answer:

1. How does accuracy change with brightness and saturation?
2. Which land-cover classes are most sensitive?
3. Does photometric augmentation improve robustness inside and beyond its training range, and at what clean-accuracy cost?

Plain and augmented training are paired across seeds 507, 508, and 509 and evaluated on nine fixed conditions. The original study's test evaluation is complete and its protocol/checkpoints are frozen. The report is [the IEEE final report](report/Xu_Jiachen_Datasci507_Final_Report.pdf).

## Headline results

| Group | Plain | Augmented | Augmented − plain [95% interval] |
| --- | --- | --- | --- |
| Clean | 97.90 ± 0.02 | 97.72 ± 0.19 | -0.19 [-0.40, 0.04] |
| In-range mean (4) | 90.84 ± 0.50 | 97.43 ± 0.31 | +6.59 [6.27, 6.92] |
| Out-of-range mean (4) | 73.21 ± 0.99 | 91.99 ± 1.86 | +18.78 [18.34, 19.24] |
| Eight-condition mean | 82.02 ± 0.66 | 94.71 ± 0.93 | +12.69 [12.34, 13.04] |

Accuracy is in percent, mean ± sample SD over three paired seeds. Differences and intervals are in percentage points and calculated before rounding. Intervals use 2,000 paired image-ID bootstrap replicates, conditional on the six fitted models. Seed variation is reported separately; these intervals do not quantify uncertainty over new training runs or geographic regions.

Both transformed groups improve for every seed pair. The clean interval includes zero, so the observed clean difference does not establish a nonzero accuracy cost. Results cover controlled synthetic brightness/saturation changes.

Sources: `analysis/final/test/headline.csv`, `group_by_seed.csv`, and `results_summary.json`. The exact-overlap audit found zero ID/pixel overlaps with training/validation and zero repeated test pixel arrays; all 5,400 test images were retained. Near-duplicates and spatial dependence remain unexcluded.

![Test robustness curves](analysis/final/test/fig_robustness_curves.png)

![Class recall changes](analysis/final/test/fig_recall_change_heatmap.png)

## Data and model

| Resource | Source | Pinned revision |
| --- | --- | --- |
| EuroSAT RGB: 16,200 / 5,400 / 5,400 images, 64×64, 10 classes | [timm/eurosat-rgb](https://huggingface.co/datasets/timm/eurosat-rgb) | `b4e28552cd5f3932b6abc37eb20d3e84901ad728` |
| ResNet-18, ImageNet-1k weights | [timm/resnet18.tv_in1k](https://huggingface.co/timm/resnet18.tv_in1k) | `bbd144b3e5565108aad885f145491d11bc6ce807` |

Data, weights, and checkpoints are downloaded into the ignored `data/` directory. Pretrained weights are checked by SHA256 before use. Frozen checkpoint hashes are retained in `analysis/final/test_freeze.json`.

## Repository layout

```text
scripts/                    Python data, training, evaluation and analysis pipeline
  project_config.py         fixed protocol, revisions and references
  prepare_preliminary.py    data audit and RGB logistic-regression reference
  download_resnet_weights.py verified pretrained-weight download
  resnet_pilot.py           proposal-stage CNN pilot
  protocol_utils.py         conditions, augmentation factors, hashing, clipping
  experiment_common.py     device selection, Dataset, models and prediction
  train.py                  one training regime and seed
  evaluate.py               guarded model evaluation
  analyze.py                saved-prediction analysis and plotting
  test_protocol_utils.py    Torch-free protocol tests
  build_final_report.py     report source and numbers from saved outputs
analysis/
  preliminary_results.json, cnn_pilot/   proposal-stage results
  final/runs/               six training records and epoch/sample-order hashes
  final/validation/, final/test/         saved tables, figures and summaries
  final/predictions_*.csv.gz             formal per-image predictions
verification/               reproducibility, compilation and delivery checks
report/                     IEEE PDF, LaTeX/class files, figures and provenance
```

## Setup

Recorded training environment: Python 3.14.6, PyTorch 2.15.0, Apple-silicon MPS. The six run durations, including per-epoch validation, total 2.58 hours; final inference and analysis are excluded. Dependencies are pinned in the requirement files, except the plotting dependency explicitly specified by a minimum version.

```bash
python -m pip install -r requirements-final.txt
```

## Recompute the saved analysis without model inference

The formal prediction archives are included and are about 1.3 MiB each. These commands recompute tables and figures from saved predictions; they do not load checkpoints or evaluate test images again.

Fig. 1 is regenerated only after `scripts/prepare_preliminary.py` has downloaded the training data; otherwise the builder uses the committed figure after verifying its SHA256.

```bash
python scripts/test_protocol_utils.py
python scripts/analyze.py --split test
python scripts/analyze.py --split validation
python scripts/build_final_report.py
```

The report builder checks group summaries, protocol/frozen checkpoint records, and paired sample-order hashes. `report/number_provenance.json` records the generated numbers' sources, aggregation, precision, and source hashes. `verification/final_report_checks.json` records an additional comparison of saved predictions with reported metrics.

## Build the report PDF

The supplied `report/IEEEtran.cls` is unchanged and used in conference mode with standard fonts, font sizes, margins, and two columns. T1 text encoding is selected before the class initializes its Times fonts to prevent Unicode-engine font fallback. Tectonic or another compatible LaTeX distribution is needed only for PDF compilation.

After running the report builder:

```bash
cd report
tectonic main.tex
cp main.pdf Xu_Jiachen_Datasci507_Final_Report.pdf
```

The delivered PDF has five pages. Its 15 references are the verified handoff entries, reordered by first citation; invisible hash-break commands affect typesetting only.

## Independent training replication in a separate checkout

Do not rerun inference or modify checkpoints for the original frozen study. To perform an independent replication, use a separate checkout and move its published results into an ignored backup folder first, keeping the original checkout intact.

```bash
mkdir -p tmp
mv analysis/final tmp/published_final

python scripts/prepare_preliminary.py
python scripts/download_resnet_weights.py
python scripts/test_protocol_utils.py

for seed in 507 508 509; do
  for regime in plain augmented; do
    python scripts/train.py --regime "$regime" --seed "$seed"
  done
done

python scripts/evaluate.py --split validation
python scripts/analyze.py --split validation

# Only after validation analysis and the protocol/checkpoints are final:
python scripts/evaluate.py --split test --confirm-frozen
python scripts/analyze.py --split test
```

Training selects CUDA, Apple MPS, or CPU (`--device` overrides). Use the same device for all six runs. The evaluator checks the protocol, checkpoint hashes, and paired sample orders and records the test freeze before loading test images. It audits exact overlap and applies the predefined exclusion rule. Matching-checkpoint recovery exists for interrupted evaluation; it is not a new tuning or evaluation opportunity.

## Reproducibility and interpretation

- The frozen protocol hash is `fbdeeb5971d77df84beac340ddc54b4bef286aac5bc2bb4a40166e9796ed0e21`.
- Both regimes share initialization, sample order, epoch budget, and checkpoint rule for a seed.
- Augmentation factors depend on (seed, epoch, image index), independently of sample order.
- Training/evaluation use the same Pillow brightness-then-saturation implementation.
- Both regimes are fully fine-tuned; clean validation macro-F1 selects checkpoints.
- Bitwise equivalence across different hardware/software environments is not assumed.
- Synthetic coefficient extrapolation does not establish atmospheric or geographic robustness.
- Combined augmentation does not isolate the effect of either operation individually.

## Legacy material and repository scope

`README_CN.txt`, `REPRODUCE.txt`, and `EXPERIMENT_CN.md` are retained as historical supporting notes; this README is the final-project entry point. Proposal generators are not required for final analysis. `scripts/build_revised_documents.py` requires `PROPOSAL_FONT_ROOT` and optionally `PROPOSAL_CJK_FONT` to regenerate proposal PDFs.

Raw data, weights/checkpoints, temporary builds, proposal exports, prior deliverables, handoff drafts, and local launchers are ignored and remain on disk. Both formal prediction archives are below 50 MiB and are retained for offline analysis.

## Use of generative AI

The author set the research direction, made the final experimental and analysis decisions, and verified the code, numbers, and citations before submission. Following course policy and [U-M guidance for students](https://genai.umich.edu/resources/students), GenAI tools assisted under the author's direction: Codex (OpenAI) with topic refinement, literature search, coding, pilot runs, writing, and repository organization; Claude (Anthropic) with proposal and report review, drafting and verifying the final-experiment scripts, and initial drafts of the Introduction, Related Work, and Method.

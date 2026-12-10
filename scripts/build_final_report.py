"""Generate the IEEE report source and numeric tables from saved experiment outputs.

This script never trains, evaluates a model, or changes experimental results.
Run from any working directory: python scripts/build_final_report.py
Compile report/main.tex with the supplied, unchanged IEEEtran.cls.
"""
from pathlib import Path
import hashlib
import json
import re
import shutil

import pandas as pd

from make_transformation_figure import build_figure

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
FINAL = ROOT / "analysis/final"
TRANSFORMATION_FIGURE_SHA256 = "f1d7f176e4d327496c6314f390da217df7af739a82ee65d3e26595dbcdb0af58"


def read_json(relative):
    return json.loads((ROOT / relative).read_text())


def load_values():
    headline = pd.read_csv(FINAL / "test/headline.csv").set_index("summary")
    metrics = pd.read_csv(FINAL / "test/metrics_by_condition.csv")
    recall = pd.read_csv(FINAL / "test/recall_change.csv")
    per_class = pd.read_csv(FINAL / "test/per_class_recall.csv")
    clips = pd.read_csv(FINAL / "clipping_test.csv").set_index(["brightness", "label"])
    summary = read_json("analysis/final/test/results_summary.json")
    audit = read_json("analysis/final/test_overlap_audit.json")
    freeze = read_json("analysis/final/test_freeze.json")
    preliminary = read_json("analysis/preliminary_results.json")
    runs = [json.loads(p.read_text()) for p in sorted((FINAL / "runs").glob("*.json"))]
    assert len(runs) == 6 and not any(r["smoke"] for r in runs)
    assert {r["protocol_hash"] for r in runs} == {summary["protocol_hash"], freeze["protocol_hash"]}
    assert {r["run"]: r["checkpoint_sha256"] for r in runs} == freeze["checkpoint_sha256"]
    assert all(r["environment"]["device"] == "mps" for r in runs)
    protocol = runs[0]["protocol"]
    for seed in protocol["seeds"]:
        pair = [r for r in runs if r["seed"] == seed]
        assert len(pair) == 2 and pair[0]["order_sha256"] == pair[1]["order_sha256"]
    assert len(metrics) == len(runs) * metrics.condition.nunique()
    assert metrics.n.eq(audit["n_test"] - audit["n_dropped"]).all()
    for group, mask in {
        "Clean": metrics.group.eq("clean"),
        "In-range mean (4)": metrics.group.eq("in_range"),
        "Out-of-range mean (4)": metrics.group.eq("out_of_range"),
        "Eight-condition mean": metrics.group.ne("clean"),
    }.items():
        for regime in ["plain", "augmented"]:
            vals = metrics[mask & metrics.regime.eq(regime)].groupby("seed").accuracy.mean()
            assert abs(vals.mean() - headline.loc[group, f"{regime}_mean"]) < 1e-12

    values, provenance = {}, {}
    def put(name, value, source, calculation="direct", fmt=".2f"):
        rendered = format(value, fmt) if isinstance(value, (float, int)) else value
        values[name] = rendered
        provenance[name] = {"value": value, "rendered": rendered, "source": source, "calculation": calculation}

    for group, prefix in [("Clean", "Clean"), ("In-range mean (4)", "In"),
                          ("Out-of-range mean (4)", "Out"), ("Eight-condition mean", "All")]:
        row = headline.loc[group]
        for field, suffix in [("plain_mean", "Plain"), ("plain_sd", "PlainSD"),
                              ("augmented_mean", "Aug"), ("augmented_sd", "AugSD"),
                              ("difference_mean", "Diff"), ("bootstrap_ci_low", "Low"),
                              ("bootstrap_ci_high", "High")]:
            put(prefix + suffix, 100 * row[field], "analysis/final/test/headline.csv", f"{group}, {field} * 100")
    condition_means = metrics.groupby(["regime", "condition"])[["accuracy", "macro_f1"]].mean()
    for regime, prefix in [("plain", "Plain"), ("augmented", "Aug")]:
        for condition, tag in [("brightness_0.5", "Dark"), ("brightness_1.5", "Bright"),
                               ("saturation_0", "Gray"), ("saturation_2", "Vivid")]:
            put(prefix + tag, 100 * condition_means.loc[(regime, condition), "accuracy"],
                "analysis/final/test/metrics_by_condition.csv", f"mean accuracy across seeds: {regime}/{condition}, *100")
        for condition, tag in [("clean", "CleanF"), ("saturation_0", "GrayF")]:
            put(prefix + tag, condition_means.loc[(regime, condition), "macro_f1"],
                "analysis/final/test/metrics_by_condition.csv", f"mean macro-F1 across seeds: {regime}/{condition}", ".3f")
    class_mean = recall.groupby(["regime", "class"]).change.mean()
    for regime, prefix in [("plain", "Plain"), ("augmented", "Aug")]:
        for cls, tag in [("Residential", "Residential"), ("PermanentCrop", "Crop"),
                         ("Forest", "Forest"), ("SeaLake", "SeaLake")]:
            put(prefix + tag, 100 * class_mean.loc[(regime, cls)], "analysis/final/test/recall_change.csv",
                f"mean recall change over eight conditions: {regime}/{cls}, *100")
    for cls, tag, condition in [("Residential", "ResidentialGrayDrop", "saturation_0"),
                                ("Pasture", "PastureGrayDrop", "saturation_0"),
                                ("Residential", "ResidentialDarkDrop", "brightness_0.5")]:
        val = recall.query("regime == 'plain' and `class` == @cls and condition == @condition").change.item()
        put(tag, 100 * val, "analysis/final/test/recall_change.csv", f"plain/{cls}/{condition} *100")
    for b, tag in [(1.25, "Mild"), (1.5, "Strong")]:
        for label, cls in [("all", "All"), ("4", "Industrial"), ("0", "Annual")]:
            put("Clip" + cls + tag, 100 * clips.loc[(b, label), "newly_over_range_fraction"],
                "analysis/final/clipping_test.csv", f"brightness={b}, label={label}, newly_over_range_fraction *100")
    for r in runs:
        tag = ("Plain" if r["regime"] == "plain" else "Aug") + str(r["seed"])
        put(tag + "Epoch", r["selected_epoch"], f"analysis/final/runs/{r['run']}.json", fmt="d")
    put("TrainingHours", sum(r["total_seconds"] for r in runs) / 3600,
        "analysis/final/runs/*.json", "sum(total_seconds)/3600, includes per-epoch validation")
    put("ValMin", 100 * min(r["selected_validation"]["accuracy"] for r in runs), "analysis/final/runs/*.json", "min selected validation accuracy *100")
    put("ValMax", 100 * max(r["selected_validation"]["accuracy"] for r in runs), "analysis/final/runs/*.json", "max selected validation accuracy *100")
    for name, key in [("NTest", "n_test"), ("NDropped", "n_dropped"),
                      ("IDOverlap", "id_overlap_with_train_val"), ("PixelOverlap", "pixel_overlap_with_train_val"),
                      ("WithinDuplicates", "pixel_duplicates_within_test")]:
        put(name, audit[key], "analysis/final/test_overlap_audit.json", fmt=",d")
    for split, tag in [("train", "NTrain"), ("validation", "NVal")]:
        put(tag, preliminary["splits"][split]["n"], "analysis/preliminary_results.json", fmt=",d")
    put("NClasses", int(per_class.label.nunique()), "analysis/final/test/per_class_recall.csv", fmt="d")
    put("NConditions", int(metrics.condition.nunique()), "analysis/final/test/metrics_by_condition.csv", fmt="d")
    for condition, factor, tag in [("clean", 1, "BaselineClean"), ("brightness", .5, "BaselineDark"), ("saturation", 0, "BaselineGray")]:
        r = next(r for r in preliminary["pilot"] if r["condition"] == condition and r["factor"] == factor)
        put(tag, 100 * r["accuracy"], "analysis/preliminary_results.json", f"pilot/{condition}/{factor} accuracy *100")
    put("BaselineF", preliminary["pilot"][0]["macro_f1"], "analysis/preliminary_results.json", "clean validation macro-F1", ".3f")
    pilot = read_json("analysis/cnn_pilot/results.json")
    for name, value, source in [
        ("TorchVersion", runs[0]["environment"]["torch"], "analysis/final/runs/*.json"),
        ("PythonVersion", runs[0]["environment"]["python"], "analysis/final/runs/*.json"),
        ("TrainEpochs", str(protocol["max_epochs"]), "analysis/final/runs/*.json: protocol.max_epochs"),
        ("TrainBatch", str(protocol["batch_size"]), "analysis/final/runs/*.json: protocol.batch_size"),
        ("InputSize", str(pilot["input_size"][0]), "analysis/cnn_pilot/results.json: input_size"),
        ("BootstrapRepeats", format(protocol["bootstrap_repeats"], ",d"), "analysis/final/runs/*.json: protocol.bootstrap_repeats"),
    ]:
        put(name, value, source)
    # Derive seed ranges from full precision, not the rounded display strings.
    by_seed = pd.read_csv(FINAL / "test/group_by_seed.csv").pivot(index="seed", columns="regime", values="out_of_range_accuracy")
    delta = by_seed.augmented - by_seed.plain
    put("OutSeedMin", 100 * delta.min(), "analysis/final/test/group_by_seed.csv", "minimum augmented-minus-plain out-of-range difference *100")
    put("OutSeedMax", 100 * delta.max(), "analysis/final/test/group_by_seed.csv", "maximum augmented-minus-plain out-of-range difference *100")

    # New collapse statistics come only from saved test predictions, never inference.
    prediction_source = "analysis/final/predictions_test.csv.gz"
    predictions = pd.read_csv(ROOT / prediction_source, dtype={"image_id": str})
    labels = dict(per_class[["class", "label"]].drop_duplicates().itertuples(index=False, name=None))
    assert set(predictions.seed.unique()) == set(protocol["seeds"])
    assert predictions.groupby("image_id").label.nunique().eq(1).all()
    unique_images = predictions[["image_id", "label"]].drop_duplicates()
    assert len(unique_images) == audit["n_test"]
    numerator = int(unique_images.label.eq(labels["HerbaceousVegetation"]).sum())
    put("HerbTrueShare", 100 * numerator / len(unique_images), prediction_source,
        "100 * unique image IDs with true label HerbaceousVegetation / all unique image IDs", ".1f")
    provenance["HerbTrueShare"].update(numerator=numerator, denominator=len(unique_images),
        aggregation="one true label per unique image ID")
    for name, regime, condition, true_class, predicted_class in [
        ("PlainGrayHerb", "plain", "saturation_0", None, "HerbaceousVegetation"),
        ("PlainCleanHerb", "plain", "clean", None, "HerbaceousVegetation"),
        ("AugGrayHerb", "augmented", "saturation_0", None, "HerbaceousVegetation"),
        ("ResidentialGrayHerb", "plain", "saturation_0", "Residential", "HerbaceousVegetation"),
        ("PastureGrayHerb", "plain", "saturation_0", "Pasture", "HerbaceousVegetation"),
        ("PlainDarkForestSea", "plain", "brightness_0.5", "Forest", "SeaLake"),
        ("AugDarkForestSea", "augmented", "brightness_0.5", "Forest", "SeaLake"),
    ]:
        subset = predictions[predictions.regime.eq(regime) & predictions.condition.eq(condition)]
        if true_class is not None:
            subset = subset[subset.label.eq(labels[true_class])]
        assert subset.groupby("seed").image_id.nunique().nunique() == 1
        numerator = int(subset.pred.eq(labels[predicted_class]).sum())
        denominator = len(subset)
        put(name, 100 * numerator / denominator, prediction_source,
            f"100 * predicted {predicted_class} / all rows; {regime}/{condition}, true class={true_class or 'all'}; pool three seeds", ".1f")
        provenance[name].update(numerator=numerator, denominator=denominator,
            aggregation="pooled prediction rows over all three seeds", seeds=protocol["seeds"],
            regime=regime, condition=condition, true_class=true_class, predicted_class=predicted_class)
    return values, provenance, runs, protocol


BODY = r"""% Select the standard text encoding before IEEEtran initializes its Times fonts.
\RequirePackage[T1]{fontenc}
\documentclass[conference]{IEEEtran}
\usepackage{cite}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\input{results_values.tex}
\renewcommand{\dbltopfraction}{0.9}
\renewcommand{\dblfloatpagefraction}{0.8}
\begin{document}
\title{Effects of Brightness and Color Augmentation on\\
Satellite Image Classification Robustness}
\author{\IEEEauthorblockN{Jiachen Xu}
\IEEEauthorblockA{DATASCI 507: Data Science Analytics using Python\\
University of Michigan, Ann Arbor, MI, USA}}
\maketitle
\begin{abstract}
\boldmath
This study tests whether brightness and saturation augmentation improves EuroSAT RGB land-cover classification, which classes benefit, and whether gains extend beyond the training ranges. An ImageNet-pretrained ResNet-18 was fully fine-tuned under two regimes across three paired seeds and tested once under nine fixed conditions. Clean accuracy was \CleanPlain\% for plain training and \CleanAug\% for augmented training, a difference of $\CleanDiff$ percentage points (pp; 95\% paired image-bootstrap interval $[\CleanLow,\CleanHigh]$). In-range mean accuracy increased from \InPlain\% to \InAug\% ($\InDiff$ pp, $[\InLow,\InHigh]$); out-of-range accuracy increased from \OutPlain\% to \OutAug\% ($\OutDiff$ pp, $[\OutLow,\OutHigh]$). Dimming and desaturation caused the largest failures. Residential was most affected on average under plain training, while SeaLake remained stable. Augmentation improved robustness beyond its sampled ranges, although grayscale remained difficult. Intervals condition on the six fitted models; these synthetic tests do not establish geographic or atmospheric generalization.
\end{abstract}
\begin{IEEEkeywords}
remote sensing, land-cover classification, data augmentation, robustness, transfer learning
\end{IEEEkeywords}

\section{Introduction}
Land-cover maps support agriculture, urban planning, and environmental monitoring. Deep classifiers can be accurate on familiar satellite patches yet fail when illumination or color changes. EuroSAT~\cite{helber2019eurosat} provides a ten-class Sentinel-2 benchmark; Helber et al.\ reported 98.57\% overall accuracy, but their evaluation split differs from ours. Such clean accuracy does not establish photometric robustness.

This project asks: RQ1: how does accuracy respond to brightness and saturation? RQ2: which land-cover classes are most sensitive? RQ3: does training-time augmentation improve accuracy within and beyond its training ranges, and at what clean-accuracy cost? The goal is a reproducible, class-level intervention study with one pretrained backbone, two training regimes, three paired seeds, and a test split reserved until the protocol and checkpoints were frozen. Contributions are a paired, seed-controlled comparison that separates in-range from out-of-range gains, a class-level account of which land-cover classes fail and how predictions collapse, and a reproducible pipeline with pinned data, weights, and saved per-image predictions.

\section{Related Work}
\textit{Representations.} Residual networks~\cite{he2016resnet} provide a practical transfer-learning backbone. SatMAE~\cite{cong2022satmae} learns temporal and multispectral representations through masked pretraining, while RemoteCLIP~\cite{liu2024remoteclip} aligns remote-sensing images and language. These advances motivate studying reliability alongside accuracy; this project does not retrain or rank foundation models.

\textit{Robustness.} Mei et al.\ survey and benchmark natural and adversarial robustness in remote-sensing classification and detection, and release datasets with natural and adversarial noise for benchmarking~\cite{mei2024robustness}. REOBench evaluates Earth-observation foundation models across six tasks and twelve corruption types, and connects brightness changes to varying sun angles~\cite{li2025reobench}. Its evaluation found that masked-image-modeling, contrastive, and vision-language foundation models all degrade under corruption, with vision-language models comparatively more robust~\cite{li2025reobench}. Common-corruption benchmarks distinguish robustness from clean accuracy~\cite{hendrycks2019benchmarking}, and AugMix demonstrates a training-time augmentation approach~\cite{hendrycks2020augmix}.

\textit{Color dependence.} Willbo et al.\ found segmentation networks generally more sensitive to texture than to color distortions~\cite{willbo2024impacts}. Their result does not determine the outcome for patch classification. Photometric shift also occurs within EuroSAT itself: Risser et al.\ report that about 3\% of EuroSAT RGB images show an atmospheric blue-veil effect, with markedly higher error rates on those images~\cite{risser2022survey}. Shortcut learning motivates testing potentially brittle cues~\cite{geirhos2020shortcut}, although an accuracy drop alone cannot identify a shortcut. Mixed augmentation, normalization, multispectral inputs, and domain pretraining are alternatives. Here, two controlled photometric operations isolate a feasible intervention and its class-specific effects.

\section{Method}
\subsection{Problem and Data}
Inputs are RGB patches $x\in\{0,\ldots,255\}^{64\times64\times3}$ with labels in $\{0,\ldots,9\}$. A classifier $f_\theta(x)$ predicts class probabilities using cross-entropy training. The pinned Hugging Face EuroSAT RGB mirror~\cite{hf_eurosat} follows the split definitions associated with Neumann et al.~\cite{neumann2019indomain}: \NTrain{} training, \NVal{} validation, and \NTest{} test images. Training/validation audits found no missing labels, repeated IDs, or exact pixel duplicates. Before inference, a frozen rule checked test IDs and decoded pixels against both other splits and checked repeated test pixels. All three overlap counts were zero; \NDropped{} images were excluded and all \NTest{} were retained.

Training minimizes the empirical cross-entropy
\begin{equation}
\min_{\theta}\ \frac{1}{N}\sum_{i=1}^{N}\ell_{\mathrm{CE}}\big(f_\theta(T_i(x_i)),\,y_i\big),
\label{eq:objective}
\end{equation}
where $T_i$ is the identity for plain training and a randomly sampled photometric transform (Section~\ref{sec:transforms}) for augmented training, followed by resizing and normalization in both cases.

\subsection{Transformations and Training}
\label{sec:transforms}
Pillow brightness and saturation operations are applied at native resolution:
\begin{equation}
x_b=\operatorname{clip}(b x),\quad
x_s=\operatorname{clip}\big(g+s(x-g)\big),
\end{equation}
where $g$ is the RGB luma image and clipping limits channels to $[0,255]$. The actual implementation uses Pillow's 8-bit rounding. Brightness precedes saturation in both training and evaluation. Images are then resized bilinearly to $\InputSize\times\InputSize$ and normalized using ImageNet statistics.

\begin{figure}[tb]
\centering
\includegraphics[width=\columnwidth]{figures/transformation_examples.png}
\caption{Training-split Forest and River examples (not test images) under the original image, brightness $b \in \{0.5, 1.5\}$, and saturation $s \in \{0, 2\}$.}
\label{fig:examples}
\end{figure}

ResNet-18~\cite{he2016resnet} uses pinned ImageNet-1k weights from Hugging Face~\cite{hf_resnet18}. Pretrained tensors are strictly loaded, the classifier is replaced with a ten-way layer, and all parameters are fine-tuned. Both regimes use Adam with learning rate $10^{-4}$, batch size \TrainBatch, and \TrainEpochs{} epochs. Clean validation macro-F1 selects the saved checkpoint; test results never select epochs.

Plain training applies no photometric change. Augmented training independently samples $b\sim U[0.75,1.25]$ and $s\sim U[0.5,1.5]$ per image. No geometric augmentation is used. Within each seed (507, 508, 509), initialization, epoch budget, sample order, and checkpoint rule are shared. Augmentation factors depend on (seed, epoch, image index), independently of sample-order randomness. Saved hashes verify identical epoch orders within all three pairs.

\subsection{Evaluation and Uncertainty}
All six models use the same \NTest{} test images under \NConditions{} conditions: clean; brightness $b\in\{0.5,0.75,1.25,1.5\}$; and saturation $s\in\{0,0.5,1.5,2\}$, each varied alone. In-range boundaries are $b\in\{0.75,1.25\}$ and $s\in\{0.5,1.5\}$; the remaining four shifts are out-of-range. Equal condition weights describe this experiment because real-world frequencies are unknown. Training combines the operations, whereas evaluation changes one at a time.

We report accuracy, macro-F1, and per-class recall. For correctness $c^{r}_{ikj}$ of image $i$, seed $k$, condition $j$, and regime $r$, the paired image difference for group $G$ is
\begin{equation}
d_i=\frac{1}{3|G|}\sum_{k=1}^{3}\sum_{j\in G}
\left(c^{\mathrm{aug}}_{ikj}-c^{\mathrm{plain}}_{ikj}\right).
\end{equation}
The mean of $d_i$ estimates the accuracy difference. We resample image IDs with replacement \BootstrapRepeats{} times and use percentile 95\% intervals. Each ID carries all seeds, conditions, and regimes together. These intervals condition on the six fitted models; seed standard deviations (SDs) separately describe training variation. Spatial correlation may make image-level intervals optimistic.

To contextualize brightening losses, we measure the fraction of channels with $x<255$ and $b x>255$, overall and by class. This distinguishes newly over-range channels from originally saturated values; it does not causally partition accuracy loss.

\subsection{Python Implementation}
Course tools include OOP-based PyTorch \texttt{Dataset} and \texttt{DataLoader} classes, NumPy sampling, scikit-learn metrics and baseline fitting, pandas aggregation and pivots, and Matplotlib/Seaborn figures. Run records retain revisions, weight/checkpoint hashes, sample-order hashes, and epoch metrics.

\section{Results}
\subsection{Setup and Validation Reference}
The pipeline loads the pinned parquet splits, applies the photometric transform, resizes and normalizes images, fine-tunes and selects checkpoints on validation, freezes the protocol before a single test evaluation, and saves per-image predictions from which every table, interval, and figure is recomputed.

All six runs used Apple-silicon MPS with PyTorch \TorchVersion{} and Python \PythonVersion. Summed run time, including per-epoch validation, was \TrainingHours{} h; it excludes final inference and analysis. For seeds 507/508/509, selected epochs were \PlainFiveZeroSevenEpoch/\PlainFiveZeroEightEpoch/\PlainFiveZeroNineEpoch{} for plain and \AugFiveZeroSevenEpoch/\AugFiveZeroEightEpoch/\AugFiveZeroNineEpoch{} for augmented training. Selected clean validation accuracy ranged from \ValMin\% to \ValMax\%.

The proposal-stage logistic-regression reference used 30 full-image/quadrant RGB mean and standard-deviation features with training-only standardization. Its clean validation accuracy was \BaselineClean\% (macro-F1 \BaselineF), falling to \BaselineDark\% at $b=0.5$ and \BaselineGray\% at $s=0$. These are validation reference results; all CNN robustness results below are from the reserved test split.

\subsection{Brightness and Saturation Sensitivity (RQ1)}
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig_robustness_curves.png}
\caption{Test accuracy under separate brightness (a) and saturation (b) changes. Points average three seeds; bars show $\pm1$ SD. Shading marks the augmentation ranges; factor 1 is unchanged. Lines connect the evaluated conditions rather than additional measurements.}
\label{fig:curves}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=0.88\textwidth]{figures/fig_recall_change_heatmap.png}
\caption{Per-class recall change relative to each regime's own clean recall, averaged over three seeds (percentage points). B and S denote brightness and saturation factors. Negative values indicate losses. Cell labels are rounded to whole points; the prose uses the saved unrounded tables.}
\label{fig:heatmap}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=0.9\textwidth]{figures/fig_confusion.png}
\caption{Row-normalized test confusion matrices (\%), pooled over three seeds, for plain and augmented training at brightness 0.5 (a, b) and saturation 0 (c, d). Rows are true classes; columns are predictions; class names are abbreviated (e.g., HerbVeg is HerbaceousVegetation).}
\label{fig:confusion}
\end{figure*}
Fig.~\ref{fig:curves} shows asymmetric failures: plain accuracy falls from \CleanPlain\% to \PlainDark\% under half brightness, versus \PlainBright\% under $b=1.5$. Grayscale is the worst condition at \PlainGray\%, compared with \PlainVivid\% at $s=2$. Thus, removing brightness or chromatic information is more damaging here than increasing it.

Augmentation raises accuracy at $b=0.5$ to \AugDark\% and at $s=0$ to \AugGray\%. It also reaches \AugBright\% at $b=1.5$ and \AugVivid\% at $s=2$. The out-of-range benefit therefore extends beyond trained coefficient intervals. Grayscale remains a substantial residual weakness. Mean macro-F1 corroborates this pattern: plain/augmented clean scores are \PlainCleanF/\AugCleanF, versus \PlainGrayF/\AugGrayF{} under grayscale.

\subsection{Class Sensitivity (RQ2)}
Define average class sensitivity by its mean recall change across the eight shifts. In Fig.~\ref{fig:heatmap}, Residential has the largest average negative change under plain training (\PlainResidential{} pp), followed by PermanentCrop (\PlainCrop{} pp) and Forest (\PlainForest{} pp). SeaLake is least affected, with a mean change of \PlainSeaLake{} pp. The most severe individual changes occur for Residential (\ResidentialGrayDrop{} pp) and Pasture (\PastureGrayDrop{} pp) under grayscale; Residential's change at half brightness is \ResidentialDarkDrop{} pp.

Augmentation reduces Residential's average loss to \AugResidential{} pp. The remaining largest average losses shift to PermanentCrop (\AugCrop{} pp) and Forest (\AugForest{} pp), while SeaLake remains stable (\AugSeaLake{} pp). Thus, improvement is class-dependent and changes the sensitivity ranking.

Fig.~\ref{fig:confusion} shows the confusion patterns behind these drops. Pooling three seeds, plain grayscale predictions assign \PlainGrayHerb\% of images to HerbaceousVegetation (true share \HerbTrueShare\%; clean predictions \PlainCleanHerb\%), versus \AugGrayHerb\% with augmentation. Under plain grayscale, \ResidentialGrayHerb\% of Residential and \PastureGrayHerb\% of Pasture test images are predicted as HerbaceousVegetation. At $b=0.5$, \PlainDarkForestSea\% of Forest test images are predicted as SeaLake, versus \AugDarkForestSea\% with augmentation. This concentration in a few classes is consistent with shortcut-learning concerns~\cite{geirhos2020shortcut}, but does not prove a particular color shortcut.

Newly over-range channel fractions are \ClipAllMild\% at $b=1.25$ and \ClipAllStrong\% at $b=1.5$. Industrial has the largest clipping fractions (\ClipIndustrialMild\% and \ClipIndustrialStrong\%), followed by AnnualCrop (\ClipAnnualMild\% and \ClipAnnualStrong\%). Clipping alone cannot explain class-specific performance or measure the semantic information lost.

\subsection{Augmentation Gains and Clean Accuracy (RQ3)}
\begin{table}[!t]
\centering
\caption{Test Accuracy by Condition Group}
\label{tab:headline}
\input{headline_table.tex}
\par\vspace{3pt}\parbox{\columnwidth}{\footnotesize Accuracy in \%, mean $\pm$ SD over three seeds. $\Delta$ is augmented minus plain, computed before rounding; 95\% intervals use \BootstrapRepeats{} paired image-ID bootstrap replicates and condition on the six fitted models. In-range and out-of-range groups each average four conditions.}
\end{table}
Table~\ref{tab:headline} separates the range groups. The in-range gain is $\InDiff$ pp (95\% interval $[\InLow,\InHigh]$); the out-of-range gain is larger at $\OutDiff$ pp ($[\OutLow,\OutHigh]$). Both intervals exclude zero. All three seed pairs improve on both transformed groups; out-of-range per-seed gains span \OutSeedMin--\OutSeedMax{} pp. The secondary eight-condition gain is $\AllDiff$ pp, but that mixed summary conceals the range difference.

Clean accuracy changes by $\CleanDiff$ pp, with interval $[\CleanLow,\CleanHigh]$. The point estimate suggests a small clean-accuracy cost, but the interval includes zero and the individual seed differences have mixed signs. The data therefore support transformed-image gains without establishing a nonzero clean cost for the fixed models.

\section{Conclusion}
For RQ1, plain clean accuracy of \CleanPlain\% concealed large failures under dimming (\PlainDark\%) and grayscale (\PlainGray\%). For RQ2, Residential was most sensitive on average and SeaLake least affected; augmentation improved Residential's average recall change from \PlainResidential{} to \AugResidential{} pp. Under grayscale, plain-model predictions collapsed toward HerbaceousVegetation (\PlainGrayHerb\% of test images); augmentation reduced this share to \AugGrayHerb\%. For RQ3, augmentation improved in-range accuracy by \InDiff{} pp and out-of-range accuracy by \OutDiff{} pp, with a small, uncertain clean difference of $\CleanDiff$ pp. The controlled comparison answers the goal: gains extend beyond the sampled training ranges, with uneven class benefits and persistent grayscale weakness.

Limits include a single backbone/dataset, three seed pairs, synthetic transformations, and possible spatial dependence despite zero exact overlap. Brightness and saturation are not physical atmosphere or sensor models. The combined intervention cannot attribute gains to one operation. Single-operation ablations and independently validated real shifts, such as blue-veiled EuroSAT images discussed by Risser et al.~\cite{risser2022survey}, are future work; geographic transfer remains untested.

\section*{Use of Generative AI}
The author set the research direction, made the final experimental and analysis decisions, and verified the code, numbers, and citations before submission. Following course policy and U-M guidance~\cite{umich_genai}, GenAI tools assisted under the author's direction: Codex with topic refinement, literature search, coding, pilot runs, writing, and repository organization; Claude with proposal and report review, drafting and verifying the final-experiment scripts, and initial drafts of the Introduction, Related Work, and Method.

"""


def main():
    REPORT.mkdir(exist_ok=True)
    existing = REPORT / "main.tex"
    draft = ROOT / "final_report_handoff/report_draft/main.tex"
    bibliography_source = existing if existing.exists() else draft
    bibliography_text = bibliography_source.read_text().split("\\begin{thebibliography}{15}", 1)[1].split("\\end{thebibliography}", 1)[0]
    items = dict(re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\Z)", bibliography_text, re.S))
    citation_order = list(dict.fromkeys(key.strip() for group in re.findall(r"\\cite\{([^}]+)\}", BODY) for key in group.split(",")))
    assert set(citation_order) == set(items) and len(items) == 15
    # Reorder entries by first citation; retain every reference's visible content.
    bibliography = "\\begin{thebibliography}{15}\n"
    for key in citation_order:
        entry = items[key].strip()
        entry = entry.replace(r"\allowbreak{}", "")
        entry = re.sub(r"\b[a-f0-9]{40}\b", lambda m: r"\allowbreak{}".join(m.group()[i:i+8] for i in range(0,40,8)), entry)
        bibliography += "\\bibitem{" + key + "}\n" + entry + "\n\n"
    bibliography += "\\end{thebibliography}\n\n\\end{document}\n"
    values, provenance, runs, protocol = load_values()
    # TeX command names contain letters only.
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
    command = lambda s: "".join(digits.get(c, c) for c in s)
    def tex_number(s):
        rendered = s.replace(",", "{,}")
        return r"\ensuremath{" + rendered + "}" if s.startswith("-") else rendered
    (REPORT / "results_values.tex").write_text("% Generated from saved outputs; do not hand-edit.\n" + "\n".join(
        "\\newcommand{\\" + command(k) + "}{" + tex_number(v) + "}" for k,v in values.items()) + "\n")
    table = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"Group & Plain & Aug. & $\Delta$ (pp) & 95\% CI (pp) \\", r"\midrule"]
    for label, prefix in [("Clean", "Clean"), ("In-range", "In"), ("Out-of-range", "Out"), ("All eight", "All")]:
        table.append(label + " & $\\" + prefix + "Plain\\pm\\" + prefix + "PlainSD$ & $\\" + prefix + "Aug\\pm\\" + prefix + "AugSD$ & $\\" + prefix + "Diff$ & $[\\" + prefix + "Low,\\" + prefix + "High]$ \\\\")
    table.extend([r"\bottomrule", r"\end{tabular}"])
    (REPORT / "headline_table.tex").write_text("\n".join(table) + "\n")
    (REPORT / "main.tex").write_text(BODY + bibliography)
    cls = REPORT / "IEEEtran.cls"
    if not cls.exists():
        shutil.copy2(ROOT / "final_report_handoff/report_draft/IEEEtran.cls", cls)
    figs = REPORT / "figures"
    figs.mkdir(exist_ok=True)
    for name in ["fig_robustness_curves.png", "fig_recall_change_heatmap.png", "fig_confusion.png"]:
        shutil.copy2(FINAL / "test" / name, figs / name)
    transformation_figure = figs / "transformation_examples.png"
    if (ROOT / "data/eurosat/train-00000-of-00001.parquet").exists():
        build_figure(transformation_figure)
    else:
        if not transformation_figure.exists():
            raise FileNotFoundError("Raw training data and committed Fig. 1 are both absent")
        actual_hash = hashlib.sha256(transformation_figure.read_bytes()).hexdigest()
        if actual_hash != TRANSFORMATION_FIGURE_SHA256:
            raise ValueError("Committed Fig. 1 SHA256 does not match the audited record")
        print("raw data absent; using committed Fig. 1 (hash verified)")
    (REPORT / "number_provenance.json").write_text(json.dumps({
        "rounding": "Existing percentages and percentage points: two decimals; macro-F1: three decimals; new pooled prediction-collapse percentages: one decimal. Deltas are computed before rounding.",
        "generated_values": provenance,
        "protocol": protocol,
        "environment": runs[0]["environment"],
        "literature_numbers": {"98.57 percent": "helber2019eurosat", "six tasks and twelve corruptions": "li2025reobench", "about 3 percent blue-veil images": "risser2022survey (Sections 5.1 and 5.3; supplied revision-4 wording)"},
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [FINAL / "test/headline.csv", FINAL / "test/metrics_by_condition.csv", FINAL / "test/recall_change.csv",
             FINAL / "test/per_class_recall.csv", FINAL / "test/group_by_seed.csv", FINAL / "clipping_test.csv",
             FINAL / "test_overlap_audit.json", FINAL / "predictions_test.csv.gz", *sorted((FINAL / "runs").glob("*.json"))]},
    }, indent=2))
    print("Prepared report/main.tex, numeric inputs, figures, and number provenance.")


if __name__ == "__main__":
    main()

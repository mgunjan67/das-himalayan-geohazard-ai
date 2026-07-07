Research status: web-assisted draft; verify bibliographic metadata before publication.

# AI/ML Deep Research Review for DAS Geohazard Modeling

This review summarizes a publication-oriented model plan for DAS landslide,
glacier runoff, icequake, seismic event, and early-warning research. URLs listed
below were checked during project creation where possible, but final manuscripts
should still verify bibliographic metadata with a reference manager.

## Key References

- Comprehensive Dataset for Event Classification Using Distributed Acoustic
  Sensing DAS Systems: https://springernature.figshare.com/articles/dataset/Comprehensive_Dataset_for_Event_Classification_Using_Distributed_Acoustic_Sensing_DAS_Systems/27004732
- Scientific Data dataset paper: https://www.nature.com/articles/s41597-025-05088-4
- PubDAS paper: https://pubs.geoscienceworld.org/ssa/srl/article/94/2A/983/619682/PubDAS-A-PUBlic-Distributed-Acoustic-Sensing
- Hollin Hill landslide DAS reference: https://www.nature.com/articles/s41467-024-50604-6
- Albula River / Rhonegletscher reference: https://arxiv.org/abs/2503.20681
- PhaseNet-DAS semi-supervised arrival picking: https://arxiv.org/abs/2302.08747
- PhaseNet seismic phase picking: https://arxiv.org/abs/1803.03211
- Semblance-based DAS microseismic detector: https://arxiv.org/abs/2312.17688
- Seismic contrastive / self-supervised representation example: https://arxiv.org/abs/2206.08158
- Real-time seismic intensity prediction with self-supervised contrastive GNN:
  https://arxiv.org/abs/2306.14336

## DAS Event Classification

DAS event classification can be framed as time-series classification, image
classification of waterfall plots, or hybrid multimodal learning with physical
metadata. The labeled Figshare event dataset is the practical starting point for
supervised baselines. PubDAS is useful for broader seismic pretraining and
domain-transfer experiments, but size and metadata heterogeneity require a strict
subset workflow.

## Waterfall and Image-Based Learning

Time x channel DAS matrices naturally form images. CNNs, ResNets, EfficientNets,
Vision Transformers, Swin Transformers, and TimeSformer-style architectures are
candidate models. A strong research stack should compare raw waterfall images,
band-filtered waterfall images, spectrogram/PSD images, and multi-channel image
stacks containing raw plus filtered bands.

## Classical Baselines

Random Forest and gradient boosting models remain essential because they are
fast, interpretable, and robust on small labeled datasets. Feature sets should
include RMS, variance, kurtosis, skewness, zero-crossing rate, bandpower,
spectral centroid, entropy, dominant frequency, channel correlation, and spatial
coherence. Logistic regression and SVM provide additional reference points.

## STA/LTA Versus ML Detection

STA/LTA is transparent and useful for event picking, especially impulsive events.
It is less suited to slow landslide precursors and complex runoff tremor where
class-specific spectral and spatial patterns matter. Operational designs should
use STA/LTA as a baseline, quality-control channel, or proposal generator rather
than a complete replacement for calibrated ML.

## Self-Supervised and Contrastive Learning

Self-supervised learning is attractive because labeled DAS geohazard examples are
scarce. Useful tasks include masked time-channel reconstruction, temporal order
prediction, contrastive views from augmentations, cross-channel prediction, and
spectrogram-waterfall alignment. Pretraining on PubDAS or other non-Himalayan
DAS sources should be followed by careful adaptation and local validation.

## Domain Adaptation Risks

Non-Himalayan datasets may differ in cable installation, gauge length,
interrogator settings, lithology, hydrology, event catalog quality, and cultural
noise. Domain adaptation should use acquisition-level splits, held-out sites,
seasonal holdouts, calibration curves, and ablations that measure performance
under changed noise and coupling conditions.

## Physics-Informed ML for Runoff

Runoff modeling should combine DAS tremor features with hydrology covariates:
rainfall, air temperature, melt degree days, river stage, discharge, glacier
geometry, and seasonal state. Physics-informed losses can penalize impossible
negative discharge, enforce smoothness, or condition predictions on catchment
response times.

## Recommended Baseline Stack

1. STA/LTA trigger and bandpower threshold baselines.
2. RandomForestClassifier and HistGradientBoostingClassifier on feature tables.
3. LogisticRegression for calibrated linear reference.
4. 1D CNN over time with channels as input features.
5. 2D CNN / ResNet18 on waterfall images.
6. Transformer encoder for longer time-channel context.

## Recommended Evaluation Protocol

- Use temporal splits by acquisition run.
- Use group-aware splits by file, site, or cable segment when available.
- Report balanced accuracy, macro F1, per-class recall, confusion matrix, PR-AUC
  for rare hazards, calibration error, false-alarm rate, and missed-event rate.
- For warning experiments, report lead time, alert duration, duplicate-alert
  suppression, and sensitivity to persistence and hysteresis.

## Data Leakage Risks

Adjacent overlapping windows can leak near-identical samples across train and
test sets. File-level and acquisition-run splits are safer. Normalization and
feature scaling must be fit only on training data. Synthetic data must not be
mixed into real test metrics as if it were field data.

## Interpretability Strategy

Use feature importance and permutation importance for tree models. For CNNs,
use saliency, Grad-CAM-like maps on waterfall images, class activation maps, and
channel/time occlusion tests. Interpretability outputs should be checked by a
domain expert because nuisance noise can look predictive.

## Uncertainty and Calibration Strategy

Use probability calibration, temperature scaling, conformal prediction, ensembles,
and Monte Carlo dropout where appropriate. Operational warnings should threshold
calibrated probabilities, require persistence, and expose uncertainty and trend.

## Ablation Study Plan

- Raw versus filtered input.
- Time-series features versus image models.
- Waterfall versus spectrogram representations.
- With and without spatial coherence features.
- Temporal split versus random split.
- Site-specific versus transferred model.
- Persistence and hysteresis grid for early-warning false alarms.

## Publication-Grade Experiment Plan

Build a locked dataset catalog, define event labels, document exclusions, run
leakage-safe splits, tune on validation only, freeze final models, and report
confidence intervals by bootstrap over files or events. Include failure cases and
site-transfer experiments for Himalayan deployment relevance.

## BibTeX Follow-Up

Add verified BibTeX entries for the dataset paper, PubDAS, Hollin Hill, and
Albula/Rhonegletscher papers after web or library-manager verification.

# Cross-Site Distributed Acoustic Sensing Representation Learning for Retrospective Landslide Early-Warning Benchmarking

Submission-ready draft date: 2026-07-04

## Abstract

Distributed Acoustic Sensing (DAS) can resolve dense strain and strain-rate
changes along fiber-optic cables, creating a new opportunity for landslide
monitoring at meter-scale spatial resolution and sub-minute temporal resolution.
However, early-warning studies require more than high classification accuracy:
they must quantify alert lead time, false-alert burden, warning duration,
threshold sensitivity, and label uncertainty. We present a reproducible
retrospective benchmark using the public Hollin Hill rainfall-triggered
landslide DAS dataset. We integrate DAS strain-rate windows with rainfall and
ShapeArray displacement context, define literature-derived phase labels, and
evaluate transparent baselines, classical machine learning, convolutional neural
networks, temporal CNN-GRU models, calibrated ensembles, and external
representation transfer. A transparent DAS anomaly score with a 6 h rainfall
gate produces zero pre-rainfall false alerts and 3.58 h WARNING lead to the
approximate rupture-zone trigger. A temporal CNN-GRU model using consecutive
real-DAS tensor windows and rainfall context reaches held-out-section balanced
accuracy 0.934, ROC-AUC 0.994, and average precision 0.982, with 9.35 h WARNING
lead and zero pre-rainfall false alerts. To test whether external rock-slope DAS
data improve representation learning, we integrate the Brienz EnviDat DAS
dataset. Brienz self-supervised pretraining improves the Hollin Hill residual
single-window DAS encoder across three seeds, increasing mean average precision
from 0.371 to 0.662. A frozen Brienz residual encoder improves DAS-only temporal
GRU average precision from 0.680 to 0.812. Full end-to-end transfer is
model-dependent: Brienz initialization improves the rainfall-fused residual
temporal CNN-GRU from 0.502 to 0.820 mean average precision across three seeds,
but underperforms scratch in the seed-42 DAS-only end-to-end temporal model.
These results support cross-site DAS representation transfer and demonstrate
why landslide-warning models must be evaluated with warning-specific metrics.
All lead-time results remain single-event retrospective simulations with
approximate phase labels, not proof of operational generalization.

## Keywords

Distributed acoustic sensing; landslide early warning; representation learning;
transfer learning; temporal neural networks; natural hazards; Brienz; Hollin
Hill.

## 1. Introduction

Slow-moving landslides can remain active for long periods before undergoing
short episodes of acceleration, rupture-zone development, retrogression, or
flow-lobe motion. Monitoring these transitions is central to landslide hazard
assessment and early warning. Conventional instrumentation such as inclinometers,
piezometers, GNSS, radar, lidar, and remote sensing can be highly informative,
but many methods provide sparse spatial sampling, limited temporal resolution,
or incomplete sensitivity to shallow distributed deformation.

DAS converts an optical fiber into a dense array of strain-sensitive measurement
points [4-7]. The Hollin Hill DAS study showed that low-frequency DAS can reveal
rainfall-driven landslide processes at spatiotemporal resolution not previously
available from conventional instrumentation: head-scarp strain onset, rupture
zone triggering, upslope retrogression, flow-lobe surge, and subsequent
stabilization were interpreted from strain and strain-rate patterns during a
January 2021 rainfall event [1]. This public dataset is therefore an unusually rich
test case for asking whether DAS signals can support retrospective early-warning
simulation. Figure 1 summarizes the phase evidence and warning-target anchors
used in this benchmark.

The central challenge is methodological. A landslide-warning model should not be
judged only by classification accuracy on approximate event phases. Operationally
relevant evaluation must also report when alerts occur, how long the system
remains under warning, whether alerts occur before the triggering rainfall, how
sensitive results are to thresholds, and how uncertain phase-label anchors affect
lead-time claims.

This study contributes a reproducible real-data benchmark for retrospective
Hollin Hill DAS landslide warning; a comparison of transparent baselines,
classical ML, CNN, temporal CNN-GRU, ensemble, and transfer-learning models
under the same section-held-out split; and a warning-specific evaluation that
reports lead time, pre-rainfall false alerts, alert counts, warning duration,
threshold sensitivity, and label-timing caveats. We also audit the external
Brienz DAS dataset and test whether rock-slope DAS representation learning
improves Hollin Hill warning models. The claim is deliberately bounded: this is
a retrospective benchmark and representation-transfer study, not a deployed
operational early-warning system.

## 2. Data

### 2.1 Hollin Hill

The primary benchmark uses the public Hollin Hill landslide DAS dataset from
Ouellet et al. [1,2]. The dataset contains six processed strain-rate DAS NetCDF files,
rainfall observations, ShapeArray movement records, and coordinate metadata. The
processed benchmark used here contains six DAS sections and 836 total channels.
The DAS windows used for deep learning are 5 min strain-rate waterfall tensors,
sampled every 5 min and resized to 96 x 96 arrays.

Approximate phase labels are derived from the published interpretation of the
event sequence and divide the record into background, rainfall loading,
head-scarp initiation, rupture-zone triggering, retrogression/peak deformation,
and post-peak stabilization intervals.

The supervised positive class includes head-scarp initiation, rupture-zone
triggering, and retrogression/peak deformation. Warning replay evaluates WATCH
lead time to approximate head-scarp onset and WARNING lead time to approximate
rupture-zone triggering.

### 2.2 Brienz External DAS Dataset

The external transfer dataset is the EnviDat record `Distributed Acoustic Sensing
Brienz`, DOI `10.16904/envidat.541` [3]. The metadata describes DAS and Doppler
radar observations related to rock-slope failures before and during the
2023-06-15 Brienz major collapse, including background-noise challenges from
road and train traffic. The local download includes raw 20 Hz DAS HDF5 files,
manual labels, labeled features, published classifier outputs, STA/LTA
detections, radar detections, trained model artifacts, and noise-RMS products.

The Brienz package provides four dataset-native labels, C0-C3. The downloaded
README, notebook, source code, and labels do not define human-readable names for
these classes. The notebook treats class C2 as the DAS detection stream for
radar comparison. We therefore preserve the C0-C3 notation and use Brienz for
external event-classification audit and representation transfer, not as direct
validation of Hollin Hill warning lead time.

## 3. Methods

### 3.1 Splitting Protocol

All Hollin Hill supervised models use a section-held-out split, with DAS
sections 1-4 for training, section 5 for validation, and section 6 for testing.
This split tests spatial generalization across cable sections within the same
event. It is stronger than random window splitting, but it is not independent
event validation.

### 3.2 Transparent Warning Baseline

The transparent baseline computes robust DAS strain-rate anomaly scores from
60 s windows with 50 percent overlap. A 6 h rainfall gate suppresses
pre-rainfall overfiring. Alert states are generated with WATCH and WARNING
thresholds, persistence, and cooldown rules. This design follows the
early-warning principle that lead time must be interpreted together with
false-alarm burden and rainfall-trigger context [8-11].

### 3.3 Classical Machine Learning

Classical models use DAS-only window statistics and DAS plus rainfall features.
We evaluate logistic regression, random forest, and histogram gradient boosting.
The goal is not simply to maximize classification accuracy, but to establish
interpretable and reproducible baselines for warning replay.

### 3.4 Deep Learning

Single-window CNN models operate on 96 x 96 DAS strain-rate waterfall tensors.
We evaluate compact CNN, residual CNN, and rainfall-fused hybrid variants [15].

Temporal models use six consecutive 5 min DAS tensors, giving 30 min of prior
slope evolution. A frame encoder maps each tensor to an embedding, a GRU models
temporal evolution, and an attention head pools the sequence for binary warning
phase classification [16]. Both DAS-only and DAS plus rainfall variants are evaluated.

### 3.5 Ensembling

We evaluate equal-average and logistic-stacked ensembles over selected ML, CNN,
and temporal CNN-GRU probabilities. Stacking is trained on validation section 5
and evaluated on test section 6. Ensemble results are interpreted cautiously
because single-event validation can overstate generalization.

The full benchmark workflow and claim boundary are summarized in Figure 2.

### 3.6 Brienz External Audit and Transfer

The Brienz experiments serve three roles.

First, we perform a leakage-aware Brienz C0-C3 feature benchmark. The 15 feature
views associated with each manual label are averaged before splitting, yielding
a 1,491 x 14,336 grouped-feature matrix.

Second, we audit the published Brienz classifier outputs against manual labels,
STA/LTA detections, radar detections, and noise-RMS products. We reproduce the
notebook logic that uses class C2 with thresholds near 0.70-0.75 as the DAS
detection stream.

Third, we use 1,080 Brienz raw-DAS 96 x 96 tensors for self-supervised
autoencoder pretraining and transfer the learned residual DAS encoder to Hollin
Hill [17]. We test three transfer modes: single-window residual CNN
fine-tuning, frozen residual encoder plus temporal GRU, and full end-to-end
residual temporal CNN-GRU fine-tuning.

### 3.7 Metrics

Classification metrics are balanced accuracy, precision, recall, F1, ROC-AUC,
average precision, and Brier score [12,13]. Warning metrics are number of alerts,
pre-rainfall false alerts, first WATCH or WARNING time, first WARNING time,
lead time to head-scarp onset, lead time to rupture-zone triggering, time under
WATCH/WARNING, and time under WARNING. Probability calibration is interpreted
with modern neural-network calibration cautions in mind [14].

## 4. Results

### 4.1 Transparent Baselines

The DAS plus rainfall-gated baseline produces 16 alerts, zero pre-rainfall false
alerts, 3.98 h WATCH lead to approximate head-scarp onset, and 3.58 h WARNING
lead to approximate rupture-zone triggering. Rainfall-only warning is clean but
later. DAS-only warning is sensitive but produces pre-rainfall false alerts. The
combined DAS plus rainfall gate is the strongest transparent baseline.

### 4.2 Classical ML

DAS plus rainfall ML models separate approximate event phases strongly on the
held-out test section. Logistic regression provides a practical selected
operating point with 9.46 h WARNING lead and zero pre-rainfall false alerts, but
it spends 17.90 h under WARNING. DAS-only models are weaker but remain important
for isolating the contribution of strain-rate structure.

### 4.3 Single-Window CNN Models

The hybrid CNN plus rainfall model is the strongest single-window deep
classifier, with test balanced accuracy 0.911, ROC-AUC 0.987, average precision
0.952, and Brier score 0.041. Fixed-threshold replay gives 9.35 h WARNING lead
with zero pre-rainfall false alerts, but 16.17 h under WARNING.

The DAS-only residual CNN is weaker as a classifier, but its selected operating
point gives 9.51 h WARNING lead, 9.58 h under WARNING, and zero pre-rainfall
false alerts. This makes it a useful strain-rate-only benchmark.

### 4.4 Temporal CNN-GRU Models

Temporal modeling provides the strongest advanced-AI classification result. The
CNN-GRU plus rainfall model reaches test balanced accuracy 0.934, precision
0.923, recall 0.891, F1 0.906, ROC-AUC 0.994, average precision 0.982, and Brier
score 0.031. Warning replay gives 13 alerts, zero pre-rainfall false alerts,
2.35 h WATCH lead to head-scarp onset, 9.35 h WARNING lead to rupture-zone
triggering, and 15.75 h under WARNING.

The DAS-only CNN-GRU is more conservative but weaker. Its selected operating
point gives 6.01 h WARNING lead with 5.17 h under WARNING and zero pre-rainfall
false alerts.

### 4.5 Ensembles

The stacked rainfall ensemble reaches perfect held-out-section classification,
but fixed-threshold replay shows that classification perfection does not
automatically imply superior warning behavior. The rain equal-average ensemble
preserves 9.35 h WARNING lead with zero pre-rainfall false alerts. This
reinforces a central point: warning replay must be evaluated directly and cannot
be inferred from classification metrics alone.

Figure 3 compares held-out-section classification performance across model
families. Figure 4 compares WARNING lead time with total time under WARNING.

### 4.6 Brienz External Audit

The Brienz grouped-feature benchmark shows that the external C0-C3 labels are
learnable under leakage-aware splitting. The SGD log-loss classifier reaches
0.941 +/- 0.007 balanced accuracy under five-fold stratified label-group
cross-validation and 0.915 balanced accuracy on chronological holdout. The
published Brienz classifier outputs agree strongly with manual labels, with
accuracy 0.960, balanced accuracy 0.890, and macro F1 0.917.

Using C2 with threshold 0.75, the published outputs match 346 of 350 STA/LTA
events without the notebook's June 15 adjustment. With the notebook's June 15
adjustment, C2 threshold 0.75 gives radar precision 0.911 but radar recall 0.403.
High-size, lower-noise radar subsets can reach complete detection.

### 4.7 Brienz-to-Hollin Representation Transfer

Brienz pretraining is model-dependent. It slightly reduces performance for the
compact CNN, but strongly improves the residual CNN. Across three residual-CNN
seeds, Brienz pretraining increases mean test average precision from
0.371 +/- 0.119 to 0.662 +/- 0.041 and mean balanced accuracy from
0.535 +/- 0.052 to 0.684 +/- 0.027. The seed-42 selected operating point gives
11.26 h WARNING lead with zero pre-rainfall false alerts, at the cost of
13.08 h under WARNING.

Frozen temporal transfer strengthens the DAS-only sequential claim. Across
three seeds, a frozen Brienz residual encoder plus temporal GRU increases mean
DAS-only test average precision from 0.680 +/- 0.067 to 0.812 +/- 0.024 and
mean balanced accuracy from 0.679 +/- 0.092 to 0.838 +/- 0.015.

Full end-to-end temporal transfer is more nuanced. In the seed-42 DAS-only
residual temporal CNN-GRU, Brienz initialization underperforms scratch. In the
rainfall-fused residual temporal CNN-GRU, however, Brienz initialization
improves seed-42 average precision from 0.546 to 0.779 and balanced accuracy
from 0.612 to 0.725. Across seeds 7, 42, and 123, Brienz initialization improves
rainfall-fused residual temporal CNN-GRU average precision from 0.502 +/- 0.040
to 0.820 +/- 0.108. The mean AP gain is +0.317 +/- 0.115. Warning replay gives
9.35 h WARNING lead with zero pre-rainfall false alerts and 8.42 h under WARNING
for the seed-42 Brienz rainfall-fused model; the selected operating point
preserves 9.35 h lead with 6.67 h under WARNING.

Figure 5 summarizes the Brienz-to-Hollin transfer gains and the negative
DAS-only end-to-end boundary condition.

## 5. Discussion

The benchmark demonstrates that DAS strain-rate tensors contain warning-relevant
structure for a rainfall-triggered landslide. The strongest retrospective
warning performance is obtained when DAS is fused with rainfall context, which is
physically sensible for Hollin Hill but also scientifically delicate: rainfall
history encodes part of the single-event progression used in the approximate
phase labels. Therefore, hybrid models should be interpreted as practical
retrospective warning models, while DAS-only models provide a more conservative
test of strain-rate-only warning evidence.

Temporal sequence learning improves the advanced-AI result because the model can
use short-term slope evolution instead of a single DAS snapshot. The performance
gap between DAS-only and rainfall-fused models suggests that current DAS-only
models are not yet sufficient for broad operational warning claims, but they are
valuable for identifying deformation-sensitive representations.

The Brienz experiments materially strengthen the paper. They show that a second
public rock-slope DAS dataset can be audited reproducibly and used for external
representation learning. The transfer results are scientifically credible
precisely because they are not uniformly positive: Brienz pretraining helps the
residual single-window encoder, helps frozen DAS-only temporal embeddings, and
helps the rainfall-fused end-to-end temporal CNN-GRU, but hurts the seed-42
DAS-only end-to-end temporal model. This pattern supports a bounded claim about
model-dependent cross-site representation transfer rather than a blanket claim
of universal generalization.

The ensemble results also show why landslide warning evaluation must remain
warning-specific. A model can classify phases perfectly on a held-out section
and still produce later or longer warnings than a simpler model. Lead time,
false alerts, and time under warning must therefore be reported together.

## 6. Limitations

This study has important limitations. The Hollin Hill warning results are
single-event retrospective simulations, and the supervised split is
section-held-out rather than event-held-out or site-held-out. The phase labels
are literature-derived approximate intervals, not dense expert annotations, and
rainfall features strongly encode this event's progression. Consequently, the
rainfall-fused models should be interpreted as retrospective practical warning
models rather than proof of DAS-only prediction.

The Brienz results also require careful interpretation. The local public files
do not define human-readable C0-C3 class names, so C2 is used only
operationally as the DAS detection stream from the downloaded notebook. Brienz
transfer supports external representation learning, not direct external
validation of Hollin Hill warning lead time. Finally, no Himalayan, Nepalese,
earthquake, flood, or glacier warning claims are made from the present
landslide benchmark.

## 7. Conclusion

We present a reproducible real-data benchmark for retrospective DAS landslide
early-warning simulation at Hollin Hill. Transparent DAS plus rainfall gating
provides an interpretable baseline. CNN, temporal CNN-GRU, ensemble, and
transfer-learning models improve retrospective warning analysis when evaluated
with warning-specific metrics. External Brienz DAS experiments show that
cross-site representation learning can improve selected Hollin Hill models,
including a full rainfall-fused residual temporal CNN-GRU. The study advances a
carefully bounded research claim: public DAS landslide data can support
reproducible warning benchmarks and cross-site representation-learning
experiments, but operational early-warning generalization requires independent
multi-event validation and stakeholder-calibrated alert thresholds.

## Data and Code Availability

The Hollin Hill data are publicly available through Zenodo record 8356348 and
the corresponding Nature Communications article. The Brienz external DAS data
are publicly available through EnviDat record `10.16904/envidat.541`. This
repository contains scripts to regenerate processed data, model outputs, warning
metrics, figures, tables, and manuscript-supporting summaries. The analysis was
implemented in Python using the scientific Python and PyTorch ecosystems
[18-22].

## References

1. Ouellet, S. M. et al. Previously hidden landslide processes revealed using
   distributed acoustic sensing with nanostrain-rate sensitivity. Nature
   Communications 15, 6239 (2024). https://doi.org/10.1038/s41467-024-50604-6
2. Ouellet, S. M. et al. Dataset for "Previously hidden landslide processes
   revealed using distributed acoustic sensing with nanostrain-rate sensitivity".
   Zenodo record 8356348 (2024). https://doi.org/10.5281/zenodo.8356348
3. Kang, J., Walter, F., Paitz, P., Aichele, J., Edme, P., Meier, L. &
   Fichtner, A. Distributed Acoustic Sensing Brienz. EnviDat dataset, version
   1.0 (2024). https://doi.org/10.16904/envidat.541
4. Bao, X. & Chen, L. Recent progress in distributed fiber optic sensors.
   Sensors 12, 8601-8639 (2012). https://doi.org/10.3390/s120708601
5. Masoudi, A. & Newson, T. P. Contributed review: distributed optical fibre
   dynamic strain sensing. Review of Scientific Instruments 87, 011501 (2016).
   https://doi.org/10.1063/1.4939482
6. Lindsey, N. J. & Martin, E. R. Fiber-optic seismology. Annual Review of Earth
   and Planetary Sciences 49, 309-336 (2021).
   https://doi.org/10.1146/annurev-earth-072420-065213
7. Zhan, Z. Distributed acoustic sensing turns fiber-optic cables into sensitive
   seismic antennas. Seismological Research Letters 91, 1-15 (2020).
   https://doi.org/10.1785/0220190112
8. Intrieri, E., Gigli, G., Mugnai, F., Fanti, R. & Casagli, N. Design and
   implementation of a landslide early warning system. Engineering Geology
   147-148, 124-136 (2012). https://doi.org/10.1016/j.enggeo.2012.07.017
9. Piciullo, L., Calvello, M. & Cepeda, J. M. Territorial early warning systems
   for rainfall-induced landslides. Earth-Science Reviews 179, 228-247 (2018).
   https://doi.org/10.1016/j.earscirev.2018.02.013
10. Caine, N. The rainfall intensity-duration control of shallow landslides and
    debris flows. Geografiska Annaler: Series A, Physical Geography 62, 23-27
    (1980). https://doi.org/10.2307/520449
11. Guzzetti, F., Peruccacci, S., Rossi, M. & Stark, C. P. The rainfall
    intensity-duration control of shallow landslides and debris flows: an
    update. Landslides 5, 3-17 (2008). https://doi.org/10.1007/s10346-007-0112-1
12. Saito, T. & Rehmsmeier, M. The precision-recall plot is more informative
    than the ROC plot when evaluating binary classifiers on imbalanced datasets.
    PLOS ONE 10, e0118432 (2015). https://doi.org/10.1371/journal.pone.0118432
13. Brier, G. W. Verification of forecasts expressed in terms of probability.
    Monthly Weather Review 78, 1-3 (1950).
    https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2
14. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. On calibration of modern
    neural networks. Proceedings of the 34th International Conference on Machine
    Learning, 1321-1330 (2017). https://arxiv.org/abs/1706.04599
15. He, K., Zhang, X., Ren, S. & Sun, J. Deep residual learning for image
    recognition. Proceedings of the IEEE Conference on Computer Vision and
    Pattern Recognition, 770-778 (2016). https://doi.org/10.1109/CVPR.2016.90
16. Cho, K. et al. Learning phrase representations using RNN encoder-decoder for
    statistical machine translation. Proceedings of EMNLP, 1724-1734 (2014).
    https://arxiv.org/abs/1406.1078
17. Pan, S. J. & Yang, Q. A survey on transfer learning. IEEE Transactions on
    Knowledge and Data Engineering 22, 1345-1359 (2010).
    https://doi.org/10.1109/TKDE.2009.191
18. Harris, C. R. et al. Array programming with NumPy. Nature 585, 357-362
    (2020). https://doi.org/10.1038/s41586-020-2649-2
19. Virtanen, P. et al. SciPy 1.0: fundamental algorithms for scientific
    computing in Python. Nature Methods 17, 261-272 (2020).
    https://doi.org/10.1038/s41592-019-0686-2
20. Pedregosa, F. et al. Scikit-learn: machine learning in Python. Journal of
    Machine Learning Research 12, 2825-2830 (2011).
21. Paszke, A. et al. PyTorch: an imperative style, high-performance deep
    learning library. Advances in Neural Information Processing Systems 32
    (2019).
22. Hoyer, S. & Hamman, J. xarray: N-D labeled arrays and datasets in Python.
    Journal of Open Research Software 5, 10 (2017).
    https://doi.org/10.5334/jors.148

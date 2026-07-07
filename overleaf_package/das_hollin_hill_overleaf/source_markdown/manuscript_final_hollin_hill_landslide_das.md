# A Leakage-Aware Retrospective Benchmark for DAS-Based Landslide Alerts and Cross-Site Representation Transfer

Final submission package date: 2026-07-06

## Abstract

Distributed Acoustic Sensing (DAS) can resolve dense strain and strain-rate
changes along fiber-optic cables, creating a new opportunity for landslide
monitoring at meter-scale spatial resolution and sub-minute temporal resolution.
However, retrospective alert benchmarks can be confounded when rainfall
history, event time, and approximate phase labels all describe the same
single-event chronology. We present a reproducible alert-oriented benchmark
using the public Hollin Hill rainfall-triggered landslide DAS dataset. The main
contribution is an evaluation framework: literature-derived phase anchors,
section-held-out cable-section replay, transparent alert rules, validation-set
threshold selection, label-timing sensitivity, rainfall-only controls,
same-event unique-timestamp checks, and event-clock leakage probes. A
rainfall-only logistic control reaches held-out-section replay balanced accuracy
0.995 and average precision 0.998, and a rainfall-only temporal GRU reaches
average precision 0.9999 using the same 30 min rainfall-history sequence format.
Thus high rainfall-fused DAS scores at Hollin Hill are best interpreted as
single-storm chronology-confounded retrospective performance, not as proof that
DAS deformation information alone predicts rupture. Within this boundary, a
DAS-plus-rain temporal CNN-GRU reaches average precision 0.982, while the
DAS-only temporal selected operating point gives 6.01 h high-alert lead with
zero pre-rainfall false alerts and lower pre-rupture alert burden than the
rainfall-only logistic control. Because Hollin Hill cannot provide
event-independent validation, Brienz is used only as an external representation
stress test and collapse-window audit. These results support a bounded
conclusion: public DAS landslide data can support reproducible alert benchmarks,
chronology-confounding controls, external collapse-window audits, and
preliminary cross-site representation-transfer tests. They do not prove
operational alert generalization.

## Keywords

Distributed acoustic sensing; landslide alerting; representation learning;
transfer learning; temporal neural networks; natural hazards; Brienz; Hollin
Hill.

## 1. Introduction

Slow-moving landslides can remain active for long periods before undergoing
short episodes of acceleration, rupture-zone development, retrogression, or
flow-lobe motion. Monitoring these transitions is central to landslide hazard
assessment and alerting. Conventional instrumentation such as inclinometers,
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
test case for asking whether DAS signals can support retrospective alert
simulation. Figure 1 summarizes the phase evidence and alert-target anchors
used in this benchmark.

The central challenge is methodological. A landslide alert model should not be
judged only by classification accuracy on approximate event phases. Operationally
relevant evaluation must also report when alerts occur, how long the system
remains in an alert state, whether alerts occur before the triggering rainfall, how
sensitive results are to thresholds, and how uncertain phase-label anchors affect
lead-time claims.

The supervised task in this paper is therefore deliberately narrow: recovery of
literature-interpreted event phases under retrospective replay, not independent
prospective prediction of slope failure. This distinction matters because the
phase anchors were derived from the published interpretation of the same event,
including DAS evidence, and because rainfall history and elapsed event time are
strongly coupled to those anchors.

The paper is therefore framed around one central question: how should DAS-based
landslide alert models be evaluated when a single rainfall-triggered event
makes rainfall history, elapsed time, and interpreted landslide phases strongly
coupled? We make three contributions. First, we provide a reproducible
retrospective Hollin Hill alert benchmark that reports lead time,
pre-rainfall false alerts, alert-state duration, threshold sensitivity, and
label-timing caveats, rather than only classification scores. Second, we add
rainfall-only logistic, rainfall-only temporal, unique-timestamp, alert-burden,
and event-clock controls to expose chronology confounding in single-event
retrospective evaluation. Third, after establishing that within-site
rainfall-fused results are chronology-confounded, we use the independent Brienz
rock-slope DAS dataset only as a preliminary representation-learning stress
test. The model zoo supports the benchmark; it is not the primary novelty.

## 2. Data

### 2.1 Hollin Hill

The primary benchmark uses the public Hollin Hill landslide DAS dataset from
Ouellet et al. [1,2]. The dataset contains six processed strain-rate DAS NetCDF files,
rainfall observations, ShapeArray movement records, and coordinate metadata. The
processed benchmark used here contains six DAS sections and 836 total channels.
The DAS windows used for deep learning are 5 min strain-rate waterfall tensors,
sampled every 5 min and resized to 96 x 96 arrays.

ShapeArray displacement is used as contextual evidence in the phase-evidence
figure and label interpretation, but it is not used as an input feature for the
classifiers.

Approximate phase labels are derived from the published interpretation of the
event sequence and divide the record into background, rainfall loading,
head-scarp initiation, rupture-zone triggering, retrogression/peak deformation,
and post-peak stabilization intervals.

For interpretation, these labels are treated as benchmark targets rather than
independent ground truth. Rainfall timing supports the rainfall-loading
boundary, ShapeArray displacement is used only as contextual evidence in the
phase-evidence figure, and the head-scarp, rupture, retrogression, and peak
deformation anchors are primarily literature-interpreted DAS event phases. This
is why all supervised results are described as retrospective phase-recovery
benchmarks.

The supervised positive class includes head-scarp initiation, rupture-zone
triggering, and retrogression/peak deformation. Replay evaluates WATCH lead time
to approximate head-scarp onset and high-alert lead time to approximate
rupture-zone triggering.

### 2.2 Brienz External DAS Dataset

The external transfer dataset is the EnviDat record `Distributed Acoustic Sensing
Brienz`, DOI `10.16904/envidat.541` [3]. Brienz is included for a specific
reason: once Hollin Hill rainfall-fused results are shown to be confounded by
single-event chronology, an independent DAS site is needed to test whether
features learned from rock-slope DAS carry information beyond the Hollin Hill
storm timeline. The Brienz metadata describe DAS and Doppler radar observations
related to rock-slope failures before and during the 2023-06-15 major collapse,
including background-noise challenges from road and train traffic. The local
download includes raw 20 Hz DAS HDF5 files, manual labels, labeled features,
published classifier outputs, STA/LTA detections, radar detections, trained
model artifacts, and noise-RMS products. For this revision, we also downloaded
a targeted Brienz collapse-window subset from the same EnviDat record: 31
compact input-pixelate HDF5 files spanning 2023-06-14 01:46:11.520000 to
2023-06-16 22:02:11.520000. Each inspected file contains a
`csd_phase_pixelated` dataset with shape 400 x 3 x 64 x 448 and `uint8` dtype.
This subset is used only to audit external Brienz collapse-window coverage and
published detector behavior, not to train Hollin Hill models.

The Brienz package provides four dataset-native labels, C0-C3. The downloaded
README, notebook, source code, and labels do not define human-readable names for
these classes. The notebook treats class C2 as the DAS detection stream for
radar comparison. We therefore preserve the C0-C3 notation and use Brienz for
external event-classification audit and representation transfer, not as direct
validation of Hollin Hill lead time or as evidence of operational
generalization.

## 3. Methods

### 3.1 Splitting Protocol

All Hollin Hill supervised models use a section-held-out cable-section split,
with DAS sections 1-4 for training, section 5 for validation, and section 6 for
testing. This split is stronger than random window splitting because no channel
from the test cable section is used for training. Scientifically, however, it is
still the same rainfall event, the same storm chronology, and the same
literature-derived phase interpretation. We therefore refer to section 6 as the
held-out cable section or same-event replay section, not as independent event
validation. For rainfall-only controls, repeated cable-section rows do not add
independent rainfall information; therefore we also report unique-timestamp
control metrics after grouping predictions by sequence end time.

The processed temporal dataset contains 30 min sequences built from six
consecutive 5 min DAS tensor windows. Class balance and phase timing are
summarized in the main text, with complete generated tables reported as
Supplementary Tables S1-S34 so that imbalance, sample dependence, and lead-time
anchors remain auditable without crowding the main article.

### 3.2 Chronology-Confounding Controls

Because Hollin Hill is a single rainfall-triggered event, rainfall history and
record time can encode the same event progression used to define approximate
phase labels. We therefore train three diagnostic logistic-regression controls
under the same section-held-out cable-section split: rainfall-only,
event-clock-only, and rainfall plus event-clock. Logistic regression is used
deliberately as a transparent, low-capacity control: if a simple rainfall model
nearly solves the labels, then stronger rainfall-fused neural architectures
cannot by themselves establish evidence attributable primarily to DAS. The
rainfall-only model uses 30 min, 1 h, 6 h, and 24 h rainfall accumulations. The
event-clock-only model uses elapsed record time, time relative to rainfall
start, and time to the approximate rupture anchor. The latter feature is
intentionally non-deployable and represents an upper-bound leakage probe: it
tests how strongly the label sequence can be recovered from event chronology
itself, not a deployable alert model. Thresholds are
selected on validation section 5 and replayed unchanged on test cable section 6.
These controls are used to bound interpretation of rainfall-fused AI models, not
as proposed operational systems.

For rainfall-only and rainfall-fused controls, the section-held-out split does
not remove timestamp-level chronology leakage because rainfall features and
phase labels are global across cable sections. The unique-timestamp analysis
removes repeated-row inflation at evaluation time, but these controls remain
same-storm chronology probes rather than independent temporal validation.

To separate input-information effects from architecture effects, we add two
rainfall-only neural controls. A rainfall-only MLP uses the same four rainfall
accumulation features as the logistic control, and a rainfall-only temporal GRU
uses the six consecutive 5 min rainfall-feature vectors aligned with the 30 min
DAS sequence input. These controls use the same section 1-4 training, section 5
validation, and section 6 replay protocol as the temporal DAS models. They are
still same-event chronology controls, not operational rainfall models.

### 3.3 Transparent Alert Baseline

The transparent baseline computes robust DAS strain-rate anomaly scores from
60 s windows with 50 percent overlap. A 6 h rainfall gate suppresses
pre-rainfall overfiring. Alert states are generated with WATCH and high-alert
thresholds, persistence, and cooldown rules. This design follows the
alerting principle that lead time must be interpreted together with
false-alarm burden and rainfall-trigger context [8-11].

### 3.4 Classical Machine Learning

Classical models use DAS-only window statistics and DAS plus rainfall features.
We evaluate logistic regression, random forest, and histogram gradient boosting.
The goal is not simply to maximize classification accuracy, but to establish
interpretable and reproducible baselines for alert replay.

### 3.5 Deep Learning

Single-window CNN models operate on 96 x 96 DAS strain-rate waterfall tensors.
We evaluate compact CNN, residual CNN, and rainfall-fused hybrid variants [15].
For each section, DAS windows are centered and scaled using a robust baseline
estimated from the first 18 h of the record: median centering, median absolute
deviation scaling, clipping at +/-8 robust standard units, and resampling to
96 x 96 time-channel tensors. Rainfall features use 30 min, 1 h, 6 h, and 24 h
accumulations and are standardized using training sections only before
validation or test inference.

Temporal models use six consecutive 5 min DAS tensors, giving 30 min of prior
slope evolution. A frame encoder maps each tensor to an embedding, a GRU models
temporal evolution, and an attention head pools the sequence for binary phase
classification [16]. Both DAS-only and DAS plus rainfall variants are evaluated.
A compact architecture summary is reported in the main text, while optimizer,
learning-rate, batch-size, epoch, and seed settings are reported in
Supplementary Tables S1-S34. Deep models use deterministic seed initialization
where supported; seed replication is reported for Brienz transfer experiments.

### 3.6 Ensembling

We evaluate equal-average and logistic-stacked ensembles over selected ML, CNN,
and temporal CNN-GRU probabilities. Stacking is trained on validation section 5
and evaluated on test cable section 6. Ensemble results are interpreted cautiously
because single-event validation can overstate generalization.

The full benchmark workflow is implemented as a scripted reproducibility
pipeline. The central claim is evaluated by the chronology-confounding controls
rather than by classification scores alone.

### 3.7 Brienz External Audit and Transfer

The Brienz experiments are a secondary stress test motivated by the Hollin Hill
control result. If rainfall chronology limits what can be inferred from a single
event, then external DAS pretraining provides one way to ask whether the model is
learning transferable strain-rate structure rather than only the Hollin Hill
storm sequence. The Brienz experiments serve four roles.

First, we perform a leakage-aware Brienz C0-C3 feature benchmark. The 15 feature
views associated with each manual label are averaged before splitting, yielding
a 1,491 x 14,336 grouped-feature matrix.

Second, we audit the published Brienz classifier outputs against manual labels,
STA/LTA detections, radar detections, and noise-RMS products. We reproduce the
notebook logic that uses class C2 with thresholds near 0.70-0.75 as the DAS
detection stream.

Third, we audit the newly downloaded Brienz collapse-window input-pixelate files
from 2023-06-14 to 2023-06-16. For each file, we verify the CSDM image tensor
shape and summarize day-level coverage. We then align the published Brienz C2
probability stream, radar detections, and STA/LTA detections by day to check
whether the downloaded subset covers the known collapse window.

Fourth, we use 1,080 Brienz raw-DAS 96 x 96 tensors for self-supervised
autoencoder pretraining and transfer the learned residual DAS encoder to Hollin
Hill [17]. We test three transfer modes: single-window residual CNN
fine-tuning, frozen residual encoder plus temporal GRU, and full end-to-end
residual temporal CNN-GRU fine-tuning.

### 3.8 Metrics

Classification metrics are balanced accuracy, precision, recall, F1, ROC-AUC,
average precision, and Brier score [12,13]. Alert metrics are number of alerts,
pre-rainfall false alerts, first WATCH or high-alert time, lead time to
head-scarp onset, lead time to rupture-zone triggering, time in WATCH/high-alert
states, and time in the high-alert state. Probability calibration is interpreted
with modern neural-network calibration cautions in mind [14].

Because pre-rainfall false alerts can be suppressed by rainfall gates, we also
report stricter alert-burden metrics: high-alert hours after rainfall begins and
before head-scarp onset, high-alert hours after rainfall begins and before the
rupture anchor, post-peak high-alert hours, and time-in-state precision, defined
as the fraction of high-alert time falling within the positive phase interval.

Replay is reported in two forms. Fixed-threshold replay applies the default
model probabilities directly. Validation-selected operating points are chosen
only on validation section 5 from a grid of WATCH thresholds, high-alert
thresholds, and rainfall gates, prioritizing zero pre-rainfall false alerts and
positive rupture lead where possible; the selected thresholds are then replayed
unchanged on test cable section 6. Label-timing uncertainty is summarized by
jittering the approximate event anchors and reporting lead-time intervals.

## 4. Results

### 4.1 Transparent Baselines

The DAS plus rainfall-gated baseline produces 16 alerts, zero pre-rainfall false
alerts, 3.98 h WATCH lead to approximate head-scarp onset, and 3.58 h lead to
approximate rupture-zone triggering. Rainfall-only replay is clean but later.
DAS-only replay is sensitive but produces pre-rainfall false alerts. The
combined DAS plus rainfall gate is the strongest transparent baseline.

### 4.2 Chronology-Confounding Controls

The rainfall-only control is the key diagnostic result. On the held-out cable
section replay, the transparent rainfall logistic model reaches balanced accuracy
0.995, precision 0.971, recall 1.000, F1 0.985, ROC-AUC 0.999, average precision
0.998, and Brier score 0.010. Its selected validation-derived replay gives
14 alerts, zero pre-rainfall false alerts, 2.35 h WATCH lead to approximate
head-scarp onset, 9.35 h lead to rupture-zone triggering, and 16.25 h in the
high-alert state.

The stronger same-architecture check gives the same conclusion. On unique
section-6 timestamps, the rainfall-only MLP reaches average precision 0.999 and
balanced accuracy 0.986, while the rainfall-only temporal GRU reaches average
precision 0.9999 and balanced accuracy 0.996. These models use no DAS tensor
input. The rainfall-only temporal GRU therefore matches or exceeds the
rainfall-fused CNN-GRU phase-classification score, showing that the 30 min
temporal architecture does not remove storm-chronology confounding.

Rainfall plus event-clock features produce essentially the same classification
and replay results as rainfall alone. The event-clock-only control is much
weaker as a classifier, with balanced accuracy 0.666 and average precision
0.260, although its non-deployable use of event timing can produce very early
alerts at the cost of 30.83 h in the high-alert state. The stricter
alert-burden metrics also matter: the rainfall-only logistic control spends
4.25 h in high-alert state after rainfall begins and before the rupture anchor,
whereas the selected DAS-only temporal CNN-GRU spends 1.42 h in that interval.
These controls show that
rainfall-fused model performance is highly coupled to the single-event storm
chronology. Consequently, the rainfall-fused AI models are interpreted as
retrospective hybrid benchmarks, while DAS-only models and Brienz transfer
experiments provide stricter, but still preliminary, evidence for strain-rate
representation learning. Figure 2 summarizes the control classification and
replay tradeoff.

### 4.3 Classical ML

DAS plus rainfall ML models separate approximate event phases strongly on the
held-out cable section. Logistic regression provides a practical selected
operating point with 9.46 h lead and zero pre-rainfall false alerts, but it
spends 17.90 h in the high-alert state. DAS-only models are weaker but remain important
for isolating strain-rate structure from storm chronology.

### 4.4 Single-Window CNN Models

The hybrid CNN plus rainfall model is the strongest single-window deep
classifier, with test balanced accuracy 0.911, ROC-AUC 0.987, average precision
0.952, and Brier score 0.041. Fixed-threshold replay gives 9.35 h lead with
zero pre-rainfall false alerts, but 16.17 h in the high-alert state.

The DAS-only residual CNN is weaker as a classifier, but its selected operating
point gives 9.51 h lead, 9.58 h in the high-alert state, and zero pre-rainfall
false alerts. This makes it a useful strain-rate-only benchmark.

### 4.5 Temporal CNN-GRU Models

Temporal modeling provides the strongest DAS-plus-rain neural classification
result, but it is not stronger than rainfall-only temporal controls. The
CNN-GRU plus rainfall model reaches same-event section-6 balanced accuracy 0.934, precision
0.923, recall 0.891, F1 0.906, ROC-AUC 0.994, average precision 0.982, and Brier
score 0.031. Replay gives 13 alerts, zero pre-rainfall false alerts, 2.35 h
WATCH lead to head-scarp onset, 9.35 h lead to rupture-zone triggering, and
15.75 h in the high-alert state. Because the rainfall-only logistic and
rainfall-only temporal controls reach the same or stronger phase-recovery
performance, this result should not be interpreted as evidence attributable
primarily to DAS. Its value is instead as an advanced retrospective hybrid
benchmark against which stricter DAS-only and transfer-learning models can be
compared.

The DAS-only CNN-GRU is more conservative but weaker. At the fixed threshold
reported in the fixed-threshold replay table, it does not reach the high-alert state before
the rupture-zone anchor. Under the validation-selected operating point table, it
gives 6.01 h lead with 5.17 h in the high-alert state and zero pre-rainfall false
alerts.

### 4.6 Ensembles

The stacked rainfall ensemble reaches perfect held-out cable-section
classification, but fixed-threshold replay shows that classification perfection does not
automatically imply superior alert behavior. The rain equal-average ensemble
preserves 9.35 h lead with zero pre-rainfall false alerts, but this also
matches the rainfall-only control replay. This reinforces a central point:
alert replay must be evaluated directly, and rainfall-fused classification
scores cannot be read as evidence attributable primarily to DAS.

Figure 3 compares rupture lead time with total time in the high-alert state
across model families. Transparent rule-baseline points are included for
operational context but are visually distinguished because they use all-section
transparent replay rather than the supervised section-6 replay protocol.
Points with pre-rainfall false alerts are also marked separately. The full
model-zoo classification chart is retained as supplementary material because
the main paper focuses on alert-specific behavior rather than raw
classification ranking.

### 4.7 Brienz External Audit

The Brienz grouped-feature benchmark first checks that the external C0-C3 labels
are learnable under leakage-aware splitting before using Brienz for transfer.
The SGD log-loss classifier reaches
0.941 +/- 0.007 balanced accuracy under five-fold stratified label-group
cross-validation and 0.915 balanced accuracy on chronological holdout. The
published Brienz classifier outputs agree strongly with manual labels, with
accuracy 0.960, balanced accuracy 0.890, and macro F1 0.917.

Using C2 with threshold 0.75, the published outputs match 346 of 350 STA/LTA
events without the notebook's June 15 adjustment. With the notebook's June 15
adjustment, C2 threshold 0.75 gives radar precision 0.911 but radar recall 0.403.
High-size, lower-noise radar subsets can reach complete detection.

The targeted Brienz collapse-window subset confirms that the external data
cover the period surrounding the 2023-06-15 major failure. The downloaded
input-pixelate files provide 22.23 h of clipped civil-day compact CSDM coverage
on June 14, 24.00 h on June 15, and 24.00 h on June 16. In the published C2 detector stream
at threshold 0.75, high-confidence C2 duration is 0.41 h on June 14, 1.75 h on
June 15, and 0.06 h on June 16; the C2 probability 95th percentile rises from
0.063 on June 14 to 0.996 on June 15 and returns to 0.061 on June 16. STA/LTA
events likewise peak on June 15. This supports the use of Brienz as an
external DAS mass-movement representation source, while still falling short of
event-independent validation for Hollin Hill alert lead time.

### 4.8 Brienz-to-Hollin Representation Transfer

Brienz pretraining is model-dependent. It slightly reduces performance for the
compact CNN, but improves the residual CNN. Across three residual-CNN seeds,
Brienz pretraining increases mean held-out cable-section average precision from
0.371 +/- 0.119 to 0.662 +/- 0.041 and mean balanced accuracy from
0.535 +/- 0.052 to 0.684 +/- 0.027. The seed-42 selected operating point gives
11.26 h lead with zero pre-rainfall false alerts, at the cost of 13.08 h in the
high-alert state.

Frozen temporal transfer strengthens the DAS-only sequential result. Across
three seeds, a frozen Brienz residual encoder plus temporal GRU increases mean
DAS-only held-out cable-section average precision from 0.680 +/- 0.067 to
0.812 +/- 0.024 and mean balanced accuracy from 0.679 +/- 0.092 to
0.838 +/- 0.015.

Full end-to-end temporal transfer is more nuanced. In the seed-42 DAS-only
residual temporal CNN-GRU, Brienz initialization underperforms scratch. In the
rainfall-fused residual temporal CNN-GRU, however, Brienz initialization
improves seed-42 average precision from 0.546 to 0.779 and balanced accuracy
from 0.612 to 0.725. Across seeds 7, 42, and 123, Brienz initialization improves
rainfall-fused residual temporal CNN-GRU average precision from 0.502 +/- 0.040
to 0.820 +/- 0.108. The mean AP gain is +0.317 +/- 0.115. Replay gives 9.35 h
lead with zero pre-rainfall false alerts and 8.42 h in the high-alert state for
the seed-42 Brienz rainfall-fused model; the selected operating point preserves
9.35 h lead with 6.67 h in the high-alert state.

Figure 4 summarizes the Brienz-to-Hollin transfer gains and the negative
DAS-only end-to-end boundary condition.

### 4.9 Lead-Time Robustness

Label-timing uncertainty remains a major limitation because the event anchors
are literature-derived approximate times rather than dense expert annotations.
The robustness analysis therefore jitters the approximate target times and
summarizes lead-time intervals. For the transparent DAS-rain baseline, the
3.58 h lead has a label-jitter interval of approximately 2.63-4.53 h.
For ML DAS-rain logistic regression, the 9.46 h selected operating-point lead
has an interval of approximately 8.51-10.42 h. These intervals are sensitivity
ranges under approximate labels, not multi-event confidence intervals.

## 5. Discussion

The strongest scientific result is not the CNN-GRU score; it is the observation
that high retrospective phase-classification scores can be achieved without DAS
deformation information. This matters because rainfall-triggered landslide
benchmarks often treat rainfall-fused model skill as evidence of improved
deformation sensing. In a single event, however, storm chronology can encode the
same progression used to define phase labels. The Hollin Hill benchmark remains
valuable precisely because it makes this confounding visible and quantifies its
effect on alert replay.

The rainfall-only temporal GRU makes the boundary sharper than the logistic
control alone. It uses the same 30 min sequence framing as the DAS temporal
model but no DAS tensor input, and it nearly perfectly recovers the same-event
phase labels. This confirms that the main rainfall-fused neural result is not
evidence of a DAS-specific predictive mechanism. Instead, the meaningful
question for this dataset is how much stricter DAS-only models can recover from
strain-rate structure once rainfall chronology is removed.

Within this interpretation, the DAS results remain useful. DAS-only models are
weaker and more variable, but they provide the stricter test of strain-rate
information. The DAS-only temporal CNN-GRU selected operating point gives
6.01 h lead with zero pre-rainfall false alerts, and the DAS-only
residual CNN selected operating point gives 9.51 h lead with a longer alert
state. These are not operational guarantees, but they indicate that strain-rate
tensor structure can support alert-relevant representations beyond rainfall
chronology.

Temporal sequence learning remains scientifically valuable because it evaluates
whether short-term slope evolution improves representation over a single DAS
snapshot. The performance gap between DAS-only and rainfall-fused models
suggests that current DAS-only models are not yet sufficient for broad
operational alert claims. A stronger next study would require independent
event-level validation or multi-site transfer evaluation with dense expert
annotations and prospective threshold design.

The Brienz experiments should be read as a secondary response to the Hollin Hill
confounding result. They ask whether independent rock-slope DAS data can improve
Hollin Hill representations when within-site rainfall-fused performance is not
enough to establish DAS-specific skill. The new Brienz collapse-window audit
adds useful external context because the downloaded compact CSDM products and
published C2 stream show strongest detector activity on the known collapse day.
The transfer results are scientifically credible precisely because they are not
uniformly positive: Brienz pretraining helps the residual single-window encoder,
helps frozen DAS-only temporal embeddings, and helps the rainfall-fused
end-to-end temporal CNN-GRU, but hurts the seed-42 DAS-only end-to-end temporal
model. This pattern supports a bounded claim about model-dependent cross-site
representation transfer rather than a blanket claim of universal generalization.

The ensemble results also show why landslide alert evaluation must remain
time-specific. A model can classify phases perfectly on a held-out cable section
and still produce later or longer alert states than a simpler model. Lead time,
false alerts, high-alert duration, and chronology controls must therefore be
reported together.

## 6. Limitations

This study has important limitations. The Hollin Hill replay results are
single-event retrospective simulations, and the supervised split is
section-held-out rather than event-held-out or site-held-out. The phase labels
are literature-derived approximate intervals, not dense expert annotations, and
rainfall features strongly encode this event's progression. Consequently, the
rainfall-fused models should be interpreted as retrospective
storm-chronology-sensitive benchmarks rather than proof of DAS-only prediction.

Because 30 min temporal sequences are generated at 5 min stride, adjacent
samples are autocorrelated; classification metrics should therefore be
interpreted as retrospective replay metrics rather than independent-sample
estimates.

Statistical evidence is also limited. Transfer experiments are replicated across
three seeds, which is enough to expose model dependence but not enough for a
strong significance claim. The current manuscript reports sensitivity intervals
for label timing and threshold grids, but it does not provide paired bootstrap
tests over independent events because only one Hollin Hill landslide event is
available. A future revision with additional events should include formal paired
tests and uncertainty intervals at the event or site level. The rainfall-only
temporal ablation reduces, but does not eliminate, this limitation because it is
still trained and replayed within the same storm chronology.

The Brienz results also require careful interpretation. The local public files
do not define human-readable C0-C3 class names, so C2 is used only
operationally as the DAS detection stream from the downloaded notebook. Brienz
transfer and the collapse-window audit support external representation learning
and external DAS mass-movement context, not direct external validation of
Hollin Hill lead time. The collapse-window audit uses compact CSDM image
products and published Brienz detector outputs; it does not provide a
multi-event Hollin-style DAS-only landslide prediction test. Finally, no
Himalayan, Nepalese, earthquake, flood, or glacier alert claims are made from
the present landslide benchmark.

## 7. Conclusion

We present a reproducible real-data benchmark for retrospective DAS landslide
alert simulation at Hollin Hill. The evidence supports three bounded
conclusions. First, alert evaluation must include lead time, false alerts,
alert duration, threshold sensitivity, and chronology controls. Second,
rainfall-fused AI models can produce strong retrospective performance, but
rainfall-only controls show that these scores do not establish prediction
evidence attributable primarily to DAS. Third, DAS-only and Brienz-transfer
experiments provide preliminary representation-learning evidence that should be
tested in future multi-event validation. Public DAS landslide data can support
reproducible alert benchmarks and cross-site representation-learning
experiments, but operational alert generalization requires independent
multi-event validation, dense expert labels, and stakeholder-calibrated alert
thresholds.

## Data and Code Availability

The Hollin Hill data are publicly available through Zenodo record 8356348 and
the corresponding Nature Communications article. The Brienz external DAS data
are publicly available through EnviDat record `10.16904/envidat.541`; the
revision also includes a reproducible script for the targeted Brienz
collapse-window input-pixelate audit. The local analysis package contains
scripts to regenerate processed data, model outputs, alert metrics, figures,
tables, and manuscript-supporting summaries. The versioned code and
manuscript-release repository is available at
`https://github.com/mgunjan67/das-himalayan-geohazard-ai`. For peer review, the
same software and generated-results materials are also supplied as
Supplementary Software Archive S1, including the environment specification,
raw-data download scripts, processing scripts, table and figure regeneration
scripts, model-output summaries, and the Overleaf source package. Before final
publication, the repository release should also be archived with a permanent
DOI. The analysis was implemented in Python using the scientific Python and
PyTorch ecosystems [18-22].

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

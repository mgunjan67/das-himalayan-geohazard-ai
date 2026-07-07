# Cover Letter

Status date: 2026-07-06

Dear Editor,

We are pleased to submit our manuscript, "A Leakage-Aware Retrospective
Benchmark for DAS-Based Landslide Warning and Cross-Site Representation
Transfer," for consideration.

Distributed Acoustic Sensing (DAS) is opening a new observational regime for
slope monitoring by measuring dense strain and strain-rate signals along
fiber-optic cables. However, landslide early-warning studies require more than
high classification accuracy: they must evaluate warning lead time, false-alert
burden, warning duration, threshold sensitivity, and label uncertainty. Our
manuscript addresses this gap by presenting a reproducible real-data benchmark
for retrospective DAS landslide early-warning simulation using the public Hollin
Hill dataset.

The study makes three focused contributions. First, it provides a reproducible
warning-oriented benchmark that evaluates alert lead time, false alerts, warning
duration, operating-point selection, and label-timing sensitivity rather than
classification metrics alone. Second, it adds rainfall-only and event-clock
controls that quantify how strongly the single-event phase labels are coupled to
storm chronology. Third, after showing that within-site rainfall-fused results
are chronology-confounded, it integrates the public Brienz DAS dataset as a
secondary test of cross-site rock-slope DAS representation learning.

The strongest rainfall-fused temporal model achieves held-out cable-section balanced
accuracy `0.934`, ROC-AUC `0.994`, average precision `0.982`, and `9.35 h`
retrospective WARNING lead to the approximate rupture-zone trigger with zero
pre-rainfall false alerts. Crucially, a rainfall-only control reaches average
precision `0.998` and the same `9.35 h` WARNING lead, so we intentionally frame
rainfall-fused AI results as storm-chronology-sensitive retrospective benchmarks
rather than proof of DAS-only prediction. This interpretation boundary is
central to the manuscript and, in our view, makes the work more useful as a
foundation for future multi-event DAS landslide-warning research.

All data sources are public, and the repository includes scripts, command
manifests, an environment lock, figure-generation code, and release metadata to
support reproducibility. The manuscript should be of interest to readers working
on geophysical sensing, natural-hazard monitoring, DAS signal processing, and
machine learning for safety-critical environmental systems.

This manuscript is original, is not under consideration elsewhere, and all
authors have approved its submission. The authors declare no competing interests.

Sincerely,

To be completed by the project owner before journal upload:

Corresponding Author Name  
Affiliation  
Email

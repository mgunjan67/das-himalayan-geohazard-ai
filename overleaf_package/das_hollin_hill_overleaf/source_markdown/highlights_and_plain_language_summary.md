# Highlights And Plain-Language Summary

Status date: 2026-07-06

## Highlights

- Built a reproducible real-data DAS benchmark for retrospective landslide
  early-warning simulation at Hollin Hill.
- Centered the contribution on warning evaluation and chronology-confounding
  controls, with model comparisons used to support the benchmark rather than as
  the primary novelty.
- Added rainfall-only and event-clock controls showing that rainfall chronology
  nearly solves the current single-event labels, preventing overclaiming of
  rainfall-fused AI results as evidence attributable primarily to DAS.
- A temporal CNN-GRU with rainfall context reached balanced accuracy `0.934`,
  average precision `0.982`, and `9.35 h` retrospective WARNING lead with zero
  pre-rainfall false alerts, but a rainfall-only control reached average
  precision `0.998` and the same WARNING lead.
- Brienz self-supervised DAS pretraining improved selected Hollin Hill residual
  and temporal models across seeds, but transfer was model-dependent rather than
  universally positive.
- Warning lead time, false-alert burden, and time under warning are reported
  together to avoid overinterpreting classification accuracy as operational
  warning skill.

## Plain-Language Summary

Fiber-optic cables can be used as dense sensors that record small ground
deformation signals along a slope. This project tests whether such Distributed
Acoustic Sensing data can support landslide early-warning research using public
data from the Hollin Hill landslide in the United Kingdom. We compare simple
warning rules, machine-learning models, deep-learning models, and transfer
learning from a second public rock-slope DAS dataset from Brienz, Switzerland.

The best rainfall-fused temporal model produced a retrospective warning several
hours before the approximate rupture-zone trigger while avoiding false alerts
before rainfall started. However, rainfall alone also performed extremely well
on this single storm-triggered event. That means the rainfall-fused model should
not be described as proof that DAS alone can predict landslide rupture. The main
contribution is a reproducible benchmark and a careful demonstration that
warning models should be judged by lead time, false alerts, warning duration,
and chronology controls, not classification accuracy alone.

## Significance Statement

Distributed Acoustic Sensing is rapidly expanding the spatial and temporal
resolution of slope-monitoring data. This study turns a public DAS landslide
dataset into a reproducible early-warning benchmark and shows why single-event
rainfall-fused performance must be interpreted with chronology controls. External
rock-slope DAS representation learning is used as a secondary stress test for
transferable DAS features. The work provides a practical template
for evaluating future DAS landslide-warning models with transparent baselines,
rainfall/event-clock controls, deep temporal models, transfer learning,
threshold sensitivity, and explicit false-alert accounting.

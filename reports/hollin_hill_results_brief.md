# Hollin Hill Accepted-Label Results Brief

Phase-label review status: accepted for the current benchmark on 2026-07-02.

## Dataset

| dataset | start_time | end_time | sample_interval_s | n_sections | total_channels |
| --- | --- | --- | --- | --- | --- |
| Hollin Hill landslide DAS | 2021-01-12T11:38:10.000000000 | 2021-01-15T14:39:59.000000000 | 1.0 | 6 | 836 |

## Accepted Phase Summary

| phase | start | end | duration_hours | rain_6h_max | saa_eastern_max | risk_score_max | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| background | 2021-01-12T11:38:10 | 2021-01-13T12:00:00 | 24.36 | 0.00 | 0.31 | 5.69 | 0.00 |
| rainfall_loading | 2021-01-13T12:00:00 | 2021-01-13T20:00:00 | 8.00 | 2.11 | 0.30 | 5.61 | 0.00 |
| head_scarp_initiation | 2021-01-13T20:00:00 | 2021-01-14T03:00:00 | 7.00 | 5.14 | 0.28 | 4.36 | 0.04 |
| rupture_triggering | 2021-01-14T03:00:00 | 2021-01-14T12:00:00 | 9.00 | 9.60 | 0.51 | 6.35 | 6.11 |
| retrogression_and_peak_deformation | 2021-01-14T12:00:00 | 2021-01-14T15:00:00 | 3.00 | 9.96 | 0.78 | 6.72 | 3.00 |
| post_peak_stabilization | 2021-01-14T15:00:00 | 2021-01-15T14:39:59 | 23.67 | 7.26 | 1.12 | 5.68 | 3.23 |

## Baseline Warning Comparison

| baseline | n_alerts | false_alerts_before_rainfall | lead_hours_first_watch_to_head_scarp_onset | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- |
| rainfall_only | 18 | 0 | 1.96 | 0.76 | 15.19 |
| das_only | 28 | 6 | 32.02 | 14.61 | 13.88 |
| das_rain_gated | 16 | 0 | 3.98 | 3.58 | 12.38 |
| das_rain_strict | 12 | 0 | NA | NA | 8.44 |

Key baseline result: the DAS + rainfall-gated baseline produced 16 alerts, 0 pre-rainfall false alerts, 3.98 h WATCH lead to head-scarp onset, and 3.58 h WARNING lead to rupture triggering.

## Leakage And Event-Clock Controls

| feature_set | model | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rainfall_only | logistic_regression_control | 0.995 | 0.971 | 1.000 | 0.985 | 0.999 | 0.998 | 0.010 |
| event_clock_only | logistic_regression_control | 0.666 | 0.363 | 0.736 | 0.486 | 0.596 | 0.260 | 0.245 |
| rainfall_plus_event_clock | logistic_regression_control | 0.995 | 0.971 | 1.000 | 0.985 | 0.999 | 0.998 | 0.010 |

These controls test whether rainfall chronology or the event clock can explain the held-out-section labels. The rainfall-only control is intentionally treated as a hard negative control for overclaiming DAS-rain fusion: if rainfall alone is competitive, hybrid AI scores cannot be presented as DAS-only prediction evidence.

## Leakage-Control Warning Replay

| feature_set | model | watch_threshold | warning_threshold | min_rain_6h_mm | n_alerts | false_alerts_before_rainfall | lead_hours_first_watch_to_head_scarp_onset | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| event_clock_only | logistic_regression_control | 0.15 | 0.35 | 0.50 | 22 | 0 | 6.35 | 13.35 | 30.83 |
| rainfall_only | logistic_regression_control | 0.55 | 0.75 | 1.00 | 14 | 0 | 2.35 | 9.35 | 16.25 |
| rainfall_plus_event_clock | logistic_regression_control | 0.55 | 0.75 | 1.00 | 14 | 0 | 2.35 | 9.35 | 16.25 |

## Classical ML Classification

| feature_set | model | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| das_rain | random_forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.024 |
| das_rain | hist_gradient_boosting | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| das_rain | logistic_regression | 0.995 | 0.972 | 1.000 | 0.986 | 1.000 | 1.000 | 0.003 |
| das_only | logistic_regression | 0.626 | 0.412 | 0.461 | 0.435 | 0.814 | 0.583 | 0.195 |
| das_only | hist_gradient_boosting | 0.579 | 0.453 | 0.257 | 0.328 | 0.694 | 0.374 | 0.203 |
| das_only | random_forest | 0.500 | 0.241 | 1.000 | 0.389 | 0.500 | 0.241 | 0.250 |

## ML Warning Replay

| feature_set | model | n_alerts | false_alerts_before_rainfall | lead_hours_first_watch_to_head_scarp_onset | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- |
| das_rain | logistic_regression | 14 | 0 | 2.46 | 9.46 | 17.90 |
| das_rain | hist_gradient_boosting | 13 | 0 | NA | 6.96 | 17.52 |
| das_rain | random_forest | 15 | 0 | NA | 6.96 | 17.52 |
| das_only | logistic_regression | 23 | 0 | 6.46 | NA | 13.67 |
| das_only | random_forest | 23 | 0 | 6.46 | NA | 0.00 |
| das_only | hist_gradient_boosting | 11 | 0 | 1.59 | NA | 8.48 |

## Deep Learning Classification

| feature_set | model | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision | brier | best_epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| das_tensor_rain | hybrid_cnn_rain | 0.911 | 0.909 | 0.848 | 0.877 | 0.987 | 0.952 | 0.041 | 3 |
| das_tensor_rain | hybrid_residual_cnn_rain | 0.788 | 0.800 | 0.626 | 0.702 | 0.929 | 0.838 | 0.097 | 5 |
| das_tensor | compact_cnn | 0.630 | 0.982 | 0.261 | 0.412 | 0.757 | 0.609 | 0.156 | 2 |
| das_tensor | residual_cnn | 0.489 | 0.228 | 0.289 | 0.255 | 0.633 | 0.308 | 0.364 | 8 |

## Deep Learning Warning Replay

| feature_set | model | n_alerts | false_alerts_before_rainfall | lead_hours_first_watch_to_head_scarp_onset | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- |
| das_tensor | residual_cnn | 10 | 0 | 2.51 | 9.51 | 10.50 |
| das_tensor_rain | hybrid_cnn_rain | 15 | 0 | 2.35 | 9.35 | 16.17 |
| das_tensor_rain | hybrid_residual_cnn_rain | 13 | 0 | 2.26 | 6.10 | 11.92 |
| das_tensor | compact_cnn | 5 | 0 | 0.35 | NA | 4.33 |

The DL models use real Hollin Hill strain-rate waterfall tensors. They are section-held-out real-data experiments, not synthetic demonstrations and not independent event/site validation.

## Deep Learning Operating Points

| feature_set | model | watch_threshold | warning_threshold | min_rain_6h_mm | false_alerts_before_rainfall | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| das_tensor | compact_cnn | 0.25 | 0.35 | 0.50 | 0 | 7.35 | 6.08 |
| das_tensor | residual_cnn | 0.45 | 0.55 | 1.00 | 0 | 9.51 | 9.58 |
| das_tensor_rain | hybrid_cnn_rain | 0.15 | 0.75 | 0.00 | 0 | 9.35 | 13.17 |
| das_tensor_rain | hybrid_residual_cnn_rain | 0.35 | 0.45 | 0.50 | 0 | 9.26 | 12.67 |

These operating points are selected from a DL threshold grid with zero pre-rainfall false alerts and positive WARNING lead where possible.

## Temporal Sequence Classification

| feature_set | model | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision | brier | best_epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| das_sequence_rain | sequence_cnn_gru_rain | 0.934 | 0.923 | 0.891 | 0.906 | 0.994 | 0.982 | 0.031 | 6 |
| das_sequence | sequence_cnn_gru | 0.634 | 1.000 | 0.269 | 0.424 | 0.657 | 0.514 | 0.162 | 1 |

## Temporal Sequence Warning Replay

| feature_set | model | n_alerts | false_alerts_before_rainfall | lead_hours_first_watch_to_head_scarp_onset | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- |
| das_sequence_rain | sequence_cnn_gru_rain | 13 | 0 | 2.35 | 9.35 | 15.75 |
| das_sequence | sequence_cnn_gru | 5 | 0 | 1.76 | NA | 4.50 |

The temporal sequence models use consecutive real Hollin Hill DAS tensor windows to test whether warning performance improves when short-term slope evolution is modeled explicitly.

## Temporal Sequence Operating Points

| feature_set | model | watch_threshold | warning_threshold | min_rain_6h_mm | false_alerts_before_rainfall | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| das_sequence | sequence_cnn_gru | 0.15 | 0.45 | 0.50 | 0 | 6.01 | 5.17 |
| das_sequence_rain | sequence_cnn_gru_rain | 0.15 | 0.55 | 0.00 | 0 | 9.35 | 15.75 |

## Calibrated Ensemble Classification

| feature_set | model | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ensemble | rain_stacked_logistic | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| ensemble | all_stacked_logistic | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.002 |
| ensemble | rain_equal_average | 0.986 | 0.957 | 0.985 | 0.971 | 0.998 | 0.994 | 0.016 |
| ensemble | das_only_equal_average | 0.625 | 0.962 | 0.254 | 0.402 | 0.683 | 0.521 | 0.161 |

## Calibrated Ensemble Warning Replay

| feature_set | model | n_alerts | false_alerts_before_rainfall | lead_hours_first_watch_to_head_scarp_onset | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | rain_equal_average | 14 | 0 | 2.35 | 9.35 | 16.83 |
| ensemble | all_stacked_logistic | 14 | 0 | 2.01 | 6.85 | 16.75 |
| ensemble | rain_stacked_logistic | 13 | 0 | NA | 6.85 | 16.75 |
| ensemble | das_only_equal_average | 10 | 0 | NA | NA | 3.92 |

The ensemble comparison tests whether transparent ML, CNN, and temporal sequence probabilities provide complementary warning information on the held-out section. Perfect stacked classification should be treated as single-event retrospective evidence, not independent operational proof.

## Calibrated Ensemble Operating Points

| feature_set | model | watch_threshold | warning_threshold | min_rain_6h_mm | false_alerts_before_rainfall | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ensemble | all_stacked_logistic | 0.15 | 0.45 | 0.00 | 0 | 6.85 | 16.75 |
| ensemble | das_only_equal_average | 0.15 | 0.45 | 0.50 | 0 | 6.51 | 5.08 |
| ensemble | rain_equal_average | 0.15 | 0.65 | 0.00 | 0 | 9.35 | 15.42 |
| ensemble | rain_stacked_logistic | 0.15 | 0.35 | 0.00 | 0 | 6.85 | 16.75 |

## Frozen Brienz Temporal Transfer Classification

| feature_set | model | initialization | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_residual_sequence | frozen_residual_gru_brienz_autoencoder | brienz_autoencoder | 0.852 | 0.772 | 0.776 | 0.774 | 0.945 | 0.821 | 0.088 |
| frozen_residual_sequence | frozen_residual_gru_hollin_supervised | hollin_supervised | 0.460 | 0.179 | 0.184 | 0.181 | 0.650 | 0.374 | 0.351 |
| frozen_residual_sequence | frozen_residual_gru_random | random | 0.612 | 0.339 | 0.572 | 0.426 | 0.747 | 0.619 | 0.189 |
| frozen_residual_sequence_rain | frozen_residual_gru_rain_brienz_autoencoder | brienz_autoencoder | 0.972 | 0.848 | 1.000 | 0.918 | 0.998 | 0.994 | 0.024 |
| frozen_residual_sequence_rain | frozen_residual_gru_rain_hollin_supervised | hollin_supervised | 0.558 | 0.430 | 0.199 | 0.272 | 0.713 | 0.450 | 0.234 |
| frozen_residual_sequence_rain | frozen_residual_gru_rain_random | random | 0.974 | 0.870 | 0.995 | 0.928 | 0.995 | 0.984 | 0.029 |

## Frozen Brienz Temporal Transfer Warning Replay

| feature_set | model | n_alerts | false_alerts_before_rainfall | lead_hours_first_watch_to_head_scarp_onset | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- |
| frozen_residual_sequence_rain | frozen_residual_gru_rain_brienz_autoencoder | 16 | 0 | 2.35 | 9.35 | 19.33 |
| frozen_residual_sequence_rain | frozen_residual_gru_rain_random | 15 | 0 | 2.35 | 9.35 | 18.75 |
| frozen_residual_sequence | frozen_residual_gru_brienz_autoencoder | 14 | 0 | 2.26 | 7.76 | 15.25 |
| frozen_residual_sequence | frozen_residual_gru_random | 19 | 0 | 2.43 | 6.43 | 12.83 |
| frozen_residual_sequence | frozen_residual_gru_hollin_supervised | 7 | 0 | NA | NA | 7.33 |
| frozen_residual_sequence_rain | frozen_residual_gru_rain_hollin_supervised | 5 | 0 | NA | NA | 3.75 |

## Frozen Brienz Temporal Transfer Operating Points

| feature_set | model | watch_threshold | warning_threshold | min_rain_6h_mm | false_alerts_before_rainfall | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_residual_sequence | frozen_residual_gru_brienz_autoencoder | 0.55 | 0.75 | 1.00 | 0 | 9.18 | 12.17 |
| frozen_residual_sequence | frozen_residual_gru_hollin_supervised | 0.35 | 0.85 | 1.00 | 0 | NA | 5.42 |
| frozen_residual_sequence | frozen_residual_gru_random | 0.25 | 0.45 | 1.00 | 0 | 9.35 | 18.75 |
| frozen_residual_sequence_rain | frozen_residual_gru_rain_brienz_autoencoder | 0.15 | 0.55 | 0.00 | 0 | 9.35 | 19.33 |
| frozen_residual_sequence_rain | frozen_residual_gru_rain_hollin_supervised | 0.35 | 0.85 | 0.50 | 0 | NA | 2.92 |
| frozen_residual_sequence_rain | frozen_residual_gru_rain_random | 0.15 | 0.85 | 0.00 | 0 | 9.35 | 16.67 |

## Frozen Brienz Temporal Transfer Seed Summary

| initialization | balanced_accuracy_mean | balanced_accuracy_std | f1_mean | f1_std | roc_auc_mean | roc_auc_std | average_precision_mean | average_precision_std | brier_mean | brier_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| brienz_autoencoder | 0.838 | 0.015 | 0.760 | 0.017 | 0.940 | 0.012 | 0.812 | 0.024 | 0.092 | 0.004 |
| random | 0.679 | 0.092 | 0.523 | 0.142 | 0.773 | 0.049 | 0.680 | 0.067 | 0.170 | 0.027 |

This is a frozen-encoder representation-transfer ablation. It supports cross-site DAS representation learning, not operational external warning validation.

## Frozen Brienz Temporal Transfer Seed Deltas

| seed | delta_average_precision | delta_balanced_accuracy | delta_f1 | delta_roc_auc | delta_brier |
| --- | --- | --- | --- | --- | --- |
| 7 | 0.078 | 0.038 | 0.055 | 0.119 | -0.045 |
| 42 | 0.201 | 0.240 | 0.348 | 0.197 | -0.101 |
| 123 | 0.116 | 0.200 | 0.306 | 0.183 | -0.087 |

## End-To-End Brienz Temporal Transfer Classification

| feature_set | model | initialization | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| das_sequence_residual | residual_sequence_cnn_gru_brienz_autoencoder | brienz_autoencoder | 0.541 | 0.326 | 0.229 | 0.269 | 0.580 | 0.274 | 0.269 |
| das_sequence_residual | residual_sequence_cnn_gru_scratch | scratch | 0.695 | 0.478 | 0.592 | 0.529 | 0.827 | 0.666 | 0.194 |
| das_sequence_residual_rain | residual_sequence_cnn_gru_rain_brienz_autoencoder | brienz_autoencoder | 0.725 | 0.803 | 0.488 | 0.607 | 0.915 | 0.779 | 0.128 |
| das_sequence_residual_rain | residual_sequence_cnn_gru_rain_scratch | scratch | 0.612 | 0.350 | 0.537 | 0.424 | 0.741 | 0.546 | 0.276 |

## End-To-End Brienz Temporal Transfer Warning Replay

| feature_set | model | n_alerts | false_alerts_before_rainfall | lead_hours_first_watch_to_head_scarp_onset | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- |
| das_sequence_residual | residual_sequence_cnn_gru_scratch | 12 | 0 | 2.35 | 9.35 | 12.08 |
| das_sequence_residual_rain | residual_sequence_cnn_gru_rain_brienz_autoencoder | 9 | 0 | 2.35 | 9.35 | 8.42 |
| das_sequence_residual_rain | residual_sequence_cnn_gru_rain_scratch | 11 | 0 | 2.26 | 7.76 | 9.92 |
| das_sequence_residual | residual_sequence_cnn_gru_brienz_autoencoder | 6 | 0 | 1.51 | 6.60 | 4.33 |

## End-To-End Brienz Temporal Transfer Operating Points

| feature_set | model | watch_threshold | warning_threshold | min_rain_6h_mm | false_alerts_before_rainfall | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| das_sequence_residual | residual_sequence_cnn_gru_brienz_autoencoder | 0.15 | 0.75 | 1.00 | 0 | 7.76 | 2.50 |
| das_sequence_residual | residual_sequence_cnn_gru_scratch | 0.35 | 0.55 | 0.50 | 0 | 9.35 | 12.08 |
| das_sequence_residual_rain | residual_sequence_cnn_gru_rain_brienz_autoencoder | 0.35 | 0.85 | 0.50 | 0 | 9.35 | 6.67 |
| das_sequence_residual_rain | residual_sequence_cnn_gru_rain_scratch | 0.55 | 0.85 | 1.00 | 0 | 8.60 | 7.58 |

## End-To-End Brienz Temporal Transfer Seed Summary

| initialization | balanced_accuracy_mean | balanced_accuracy_std | f1_mean | f1_std | roc_auc_mean | roc_auc_std | average_precision_mean | average_precision_std | brier_mean | brier_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| brienz_autoencoder | 0.773 | 0.047 | 0.662 | 0.097 | 0.923 | 0.052 | 0.820 | 0.108 | 0.122 | 0.046 |
| scratch | 0.633 | 0.036 | 0.440 | 0.053 | 0.743 | 0.027 | 0.502 | 0.040 | 0.242 | 0.035 |

End-to-end temporal transfer is model-dependent: it improves the rainfall-fused residual CNN-GRU across three seeds, while the DAS-only end-to-end seed-42 run is weaker than scratch. This should be presented as nuanced transfer evidence.

## End-To-End Brienz Temporal Transfer Seed Deltas

| seed | delta_average_precision | delta_balanced_accuracy | delta_f1 | delta_roc_auc | delta_brier |
| --- | --- | --- | --- | --- | --- |
| 7 | 0.270 | 0.101 | 0.107 | 0.158 | -0.078 |
| 42 | 0.233 | 0.113 | 0.183 | 0.174 | -0.148 |
| 123 | 0.449 | 0.206 | 0.376 | 0.209 | -0.133 |

## Operating Points

| method | watch_threshold | warning_threshold | min_rain_6h_mm | false_alerts_before_rainfall | lead_hours_first_warning_to_rupture | time_under_warning_hours |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_das_rain | 2.50 | 3.50 | 1.00 | 0 | 3.58 | 12.30 |
| ml_das_only_hist_gradient_boosting | 0.35 | 0.45 | 1.00 | 0 | 8.59 | 9.97 |
| ml_das_only_logistic_regression | 0.25 | 0.45 | 1.00 | 0 | 6.46 | 20.88 |
| ml_das_only_random_forest | 0.25 | 0.45 | 0.50 | 0 | 13.46 | 32.38 |
| ml_das_rain_hist_gradient_boosting | 0.25 | 0.45 | 0.00 | 0 | 6.96 | 17.52 |
| ml_das_rain_logistic_regression | 0.25 | 0.55 | 0.00 | 0 | 9.46 | 17.90 |
| ml_das_rain_random_forest | 0.25 | 0.55 | 0.00 | 0 | 6.96 | 17.52 |

Recommended transparent baseline operating point: WATCH=2.50, WARNING=3.50, rain gate=1.00 mm / 6h, WARNING lead=3.58 h, time under WARNING=12.30 h.

## Warning Robustness

| analysis | analysis_group | method | n | estimate | q025 | q500 | q975 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| label_timing_jitter | baseline_comparison | das_rain_gated | 5000 | 3.58 | 2.63 | 3.57 | 4.53 |
| label_timing_jitter | ml_default_replay | ml_das_only_hist_gradient_boosting | 0 | NA | NA | NA | NA |
| label_timing_jitter | ml_default_replay | ml_das_rain_logistic_regression | 5000 | 9.46 | 8.51 | 9.46 | 10.42 |
| label_timing_jitter | selected_operating_point | baseline_das_rain | 5000 | 3.58 | 2.63 | 3.57 | 4.53 |
| label_timing_jitter | selected_operating_point | ml_das_only_hist_gradient_boosting | 5000 | 8.59 | 7.64 | 8.58 | 9.54 |
| label_timing_jitter | selected_operating_point | ml_das_rain_logistic_regression | 5000 | 9.46 | 8.51 | 9.46 | 10.42 |
| threshold_grid_sensitivity | zero_false_positive_threshold_grid | baseline_das_rain | 6 | 3.58 | 3.58 | 3.58 | 3.58 |
| threshold_grid_sensitivity | zero_false_positive_threshold_grid | ml_das_only_hist_gradient_boosting | 6 | 6.92 | 6.92 | 6.92 | 8.59 |
| threshold_grid_sensitivity | zero_false_positive_threshold_grid | ml_das_rain_logistic_regression | 51 | 6.96 | 5.46 | 6.96 | 9.46 |

These intervals are sensitivity intervals under approximate event-label timing and threshold-grid choices. They are not independent multi-event confidence intervals.

## Phase Label Refinement Audit

| candidate_id | target_event | candidate_time | accepted_time | offset_hours_candidate_minus_accepted | confidence |
| --- | --- | --- | --- | --- | --- |
| first_persistent_watch_state | approximate_head_scarp_onset | 2021-01-13T15:59:09 | 2021-01-13T20:00:00 | -4.01 | medium |
| saa_eastern_10pct_since_rain | approximate_head_scarp_onset | 2021-01-13T17:30:09 | 2021-01-13T20:00:00 | -2.50 | low |
| p95_abs_rolling_q95_exceedance | approximate_head_scarp_onset | 2021-01-14T02:40:09 | 2021-01-13T20:00:00 | 6.67 | medium |
| risk_rolling_q95_exceedance | approximate_head_scarp_onset | 2021-01-14T03:20:39 | 2021-01-13T20:00:00 | 7.34 | medium |
| peak_saa_eastern_velocity | peak_rupture_zone_strain_rate | 2021-01-14T11:30:09 | 2021-01-14T12:00:00 | -0.50 | low |
| peak_baseline_risk_active_window | peak_rupture_zone_strain_rate | 2021-01-14T12:04:09 | 2021-01-14T12:00:00 | 0.07 | medium |
| observed_rainfall_onset | rainfall_start | 2021-01-13T12:00:09 | 2021-01-13T12:00:00 | 0.00 | high |
| rain_6h_gate_0p5mm | rainfall_start | 2021-01-13T13:30:09 | 2021-01-13T12:00:00 | 1.50 | high |
| first_persistent_warning_state | rupture_zone_triggering | 2021-01-13T23:23:09 | 2021-01-14T03:00:00 | -3.61 | medium |
| saa_eastern_25pct_since_rain | rupture_zone_triggering | 2021-01-14T11:30:09 | 2021-01-14T03:00:00 | 8.50 | low |

These candidate times are diagnostic evidence for label review. They do not replace the accepted phase labels until the reference sequence figures are reproduced and reviewed.

## Caution For Manuscript

The labels are approximate literature-derived phase intervals. The ML split is section-held-out, not independent event-held-out validation. DAS + rainfall models perform very strongly because rainfall history is highly coupled to this single event's phase progression. Claims should therefore emphasize retrospective warning simulation and benchmark methodology, not operational generalization.

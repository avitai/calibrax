"""Statistical analysis: summary statistics, bootstrap CI, hypothesis testing, effect sizes."""

from calibrax.statistics.bootstrap import (
    bootstrap_interval,
    bootstrap_p_value,
    bootstrap_p_value_from_interval,
    BootstrapInterval,
    DEFAULT_RESAMPLES,
)
from calibrax.statistics.diebold_mariano import (
    diebold_mariano_test,
    DieboldMarianoResult,
)
from calibrax.statistics.ladder import (
    evaluate_baseline_ladder,
    LadderComparisonReport,
)
from calibrax.statistics.nadeau_bengio import (
    nadeau_bengio_t_test,
    NadeauBengioResult,
)
from calibrax.statistics.noninferiority import (
    evaluate_promotion_policy,
    PopulationMetricOutcome,
    PromotionDecision,
    PromotionPolicyResult,
    tango_paired_noninferiority,
    TangoNoninferiorityResult,
)
from calibrax.statistics.ranks import (
    conformal_plus_ranks,
    conformal_quantile_rank,
    decimal_fraction,
    discrete_bh_count_thresholds,
    farey_floor_rational,
    midranks,
    minimum_conformal_calibration_size,
    screening_cutoff_count,
)
from calibrax.statistics.repeatability import (
    estimate_repeatability_floor,
    MIN_EVALUATION_SAMPLES,
    RepeatabilitySummary,
)
from calibrax.statistics.sequential import (
    calibration_e_process,
    CalibrationEProcessResult,
    ConfidenceSequenceResult,
    empirical_bernstein_cs,
    hedged_betting_cs,
    hoeffding_bentkus_upper_bound,
    wsr_upper_bound,
)
from calibrax.statistics.significance import (
    alpha_investing,
    AlphaInvestingResult,
    benjamini_hochberg_adjust,
    benjamini_yekutieli_adjust,
    effect_size,
    f_survival,
    holm_bonferroni_adjust,
    mann_whitney_u,
    minimum_detectable_effect,
    paired_significance_test,
    statistical_power,
    target_decoy_qvalues,
    welch_t_test,
)
from calibrax.statistics.summary import (
    outlier_mask,
    OUTLIER_Z_THRESHOLD,
    SampleSummary,
    STABILITY_CV_THRESHOLD,
    summarize,
)
from calibrax.statistics.tukey import (
    RepeatedMeasuresTukeyResult,
    rm_tukey_hsd,
    TukeyPairwiseComparison,
)


__all__ = [
    "AlphaInvestingResult",
    "BootstrapInterval",
    "CalibrationEProcessResult",
    "ConfidenceSequenceResult",
    "DEFAULT_RESAMPLES",
    "DieboldMarianoResult",
    "LadderComparisonReport",
    "MIN_EVALUATION_SAMPLES",
    "NadeauBengioResult",
    "OUTLIER_Z_THRESHOLD",
    "PopulationMetricOutcome",
    "PromotionDecision",
    "PromotionPolicyResult",
    "RepeatabilitySummary",
    "RepeatedMeasuresTukeyResult",
    "STABILITY_CV_THRESHOLD",
    "SampleSummary",
    "TangoNoninferiorityResult",
    "TukeyPairwiseComparison",
    "alpha_investing",
    "benjamini_hochberg_adjust",
    "benjamini_yekutieli_adjust",
    "bootstrap_interval",
    "bootstrap_p_value",
    "bootstrap_p_value_from_interval",
    "calibration_e_process",
    "conformal_plus_ranks",
    "conformal_quantile_rank",
    "decimal_fraction",
    "diebold_mariano_test",
    "discrete_bh_count_thresholds",
    "effect_size",
    "empirical_bernstein_cs",
    "estimate_repeatability_floor",
    "evaluate_baseline_ladder",
    "evaluate_promotion_policy",
    "f_survival",
    "farey_floor_rational",
    "hedged_betting_cs",
    "hoeffding_bentkus_upper_bound",
    "holm_bonferroni_adjust",
    "mann_whitney_u",
    "midranks",
    "minimum_conformal_calibration_size",
    "minimum_detectable_effect",
    "nadeau_bengio_t_test",
    "outlier_mask",
    "paired_significance_test",
    "rm_tukey_hsd",
    "screening_cutoff_count",
    "statistical_power",
    "summarize",
    "tango_paired_noninferiority",
    "target_decoy_qvalues",
    "welch_t_test",
    "wsr_upper_bound",
]

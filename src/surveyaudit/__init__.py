"""surveyaudit: Automated statistical quality assurance for survey microdata."""

from surveyaudit.age import audit_age, myers_blended_index, whipple_index
from surveyaudit.auditor import AuditReport, SurveyAuditor, load_config_yaml, suggest_columns
from surveyaudit.benchmark import generate_clean_survey, generate_demo_survey
from surveyaudit.benford import (
    audit_benford,
    benford_suitability,
    benford_test,
    first_significant_digit,
    nigrini_conformity,
)
from surveyaudit.config import DEFAULT_SENTINELS, LogicRule, SurveyConfig
from surveyaudit.enumerator import audit_enumerators
from surveyaudit.hfc import (
    audit_duplicates,
    audit_duration,
    audit_hfc,
    audit_logic_rules,
    audit_numeric_outliers,
    audit_straightlining,
)
from surveyaudit.missingness import audit_missingness
from surveyaudit.results import CheckResult
from surveyaudit.stats_utils import benjamini_hochberg, robust_modified_z
from surveyaudit.weights import audit_weights, cluster_icc, gini_coefficient, kish_deff

__version__ = "0.2.0"

__all__ = [
    "AuditReport",
    "CheckResult",
    "DEFAULT_SENTINELS",
    "LogicRule",
    "SurveyAuditor",
    "SurveyConfig",
    "__version__",
    "audit_age",
    "audit_benford",
    "audit_duplicates",
    "audit_duration",
    "audit_enumerators",
    "audit_hfc",
    "audit_logic_rules",
    "audit_missingness",
    "audit_numeric_outliers",
    "audit_straightlining",
    "audit_weights",
    "benford_suitability",
    "benford_test",
    "benjamini_hochberg",
    "cluster_icc",
    "first_significant_digit",
    "generate_clean_survey",
    "generate_demo_survey",
    "gini_coefficient",
    "kish_deff",
    "load_config_yaml",
    "myers_blended_index",
    "nigrini_conformity",
    "robust_modified_z",
    "suggest_columns",
    "whipple_index",
]

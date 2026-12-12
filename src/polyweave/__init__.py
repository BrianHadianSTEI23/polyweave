"""PolyWeave dataset schema, UTF-8 byte-offset alignment, splitting, and validation utilities.

All core modules rely solely on the Python 3.10+ standard library and run on CPU
without requiring PyTorch, GPU hardware, or foundation model weights.
"""

from .schema import (
    ALLOWED_CONTEXTS,
    ALLOWED_DIRECTNESS,
    ALLOWED_EQUIVALENCE_STATUSES,
    ALLOWED_IMPOSITION_LEVELS,
    ALLOWED_LANGUAGES,
    ALLOWED_NATIVE_REVIEW_STATUSES,
    ALLOWED_PROPOSITIONAL_EQUIVALENCE,
    ALLOWED_REGISTERS,
    ALLOWED_SOCIAL_RELATIONSHIPS,
    ALLOWED_SPEECH_ACTS,
    ALLOWED_SPEECH_ACT_PRESERVATION,
    GROUND_TRUTH_ELIGIBLE_STATUS,
    PROVISIONAL_REVIEW_STATUSES,
    MarkerSpan,
    PragmaticAnnotations,
    PolyWeaveRecord,
)
from .utf8_alignment import (
    build_byte_to_char_map,
    build_char_to_byte_map,
    byte_length,
    byte_span_to_char_span,
    char_span_to_byte_span,
    count_multibyte_chars,
    find_substring_span,
    verify_marker_span,
)
from .dataset import (
    export_annotation_templates,
    load_jsonl_records,
    summarize_records,
)
from .splitting import (
    assign_grouped_splits,
    make_group_kfold,
    verify_no_split_leakage,
)
from .validation import (
    PairEligibilityResult,
    ValidationReport,
    check_pair_alignment_eligibility,
    check_researcher_pilot_alignment_eligibility,
    evaluate_alignment_eligibility,
    get_eligible_alignment_pairs,
    get_researcher_pilot_alignment_pairs,
    validate_dataset_file,
    validate_records,
)

__all__ = [
    "ALLOWED_CONTEXTS",
    "ALLOWED_DIRECTNESS",
    "ALLOWED_EQUIVALENCE_STATUSES",
    "ALLOWED_IMPOSITION_LEVELS",
    "ALLOWED_LANGUAGES",
    "ALLOWED_NATIVE_REVIEW_STATUSES",
    "ALLOWED_PROPOSITIONAL_EQUIVALENCE",
    "ALLOWED_REGISTERS",
    "ALLOWED_SOCIAL_RELATIONSHIPS",
    "ALLOWED_SPEECH_ACTS",
    "ALLOWED_SPEECH_ACT_PRESERVATION",
    "GROUND_TRUTH_ELIGIBLE_STATUS",
    "PROVISIONAL_REVIEW_STATUSES",
    "MarkerSpan",
    "PairEligibilityResult",
    "PragmaticAnnotations",
    "PolyWeaveRecord",
    "ValidationReport",
    "assign_grouped_splits",
    "build_byte_to_char_map",
    "build_char_to_byte_map",
    "byte_length",
    "byte_span_to_char_span",
    "char_span_to_byte_span",
    "check_pair_alignment_eligibility",
    "check_researcher_pilot_alignment_eligibility",
    "count_multibyte_chars",
    "evaluate_alignment_eligibility",
    "export_annotation_templates",
    "find_substring_span",
    "get_eligible_alignment_pairs",
    "get_researcher_pilot_alignment_pairs",
    "load_jsonl_records",
    "make_group_kfold",
    "summarize_records",
    "validate_dataset_file",
    "validate_records",
    "verify_marker_span",
    "verify_no_split_leakage",
]

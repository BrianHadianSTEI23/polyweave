"""Data schema and controlled vocabularies for PolyWeave Experiment B datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ALLOWED_LANGUAGES: frozenset[str] = frozenset({"id", "en"})
ALLOWED_REGISTERS: frozenset[str] = frozenset({"casual", "neutral", "formal"})
ALLOWED_SOCIAL_RELATIONSHIPS: frozenset[str] = frozenset({"peer", "superior", "unfamiliar"})
ALLOWED_SPEECH_ACTS: frozenset[str] = frozenset({"request", "refusal", "apology", "disagreement"})
ALLOWED_IMPOSITION_LEVELS: frozenset[str] = frozenset({"low", "medium", "high"})
ALLOWED_CONTEXTS: frozenset[str] = frozenset({"professional", "personal", "institutional"})

ALLOWED_EQUIVALENCE_STATUSES: frozenset[str] = frozenset(
    {
        "candidate_propositional_equivalent",
        "verified_propositional_equivalent",
        "partial_equivalent",
        "non_equivalent",
        "unverified",
    }
)

ALLOWED_NATIVE_REVIEW_STATUSES: frozenset[str] = frozenset(
    {
        "synthetic_provisional",
        "machine_candidate",
        "human_reviewed_single",
        "independently_adjudicated",
    }
)

PROVISIONAL_REVIEW_STATUSES: frozenset[str] = frozenset(
    {"synthetic_provisional", "machine_candidate"}
)
HUMAN_REVIEWED_STATUSES: frozenset[str] = frozenset(
    {"human_reviewed_single", "independently_adjudicated"}
)
GROUND_TRUTH_ELIGIBLE_STATUS: str = "independently_adjudicated"

ALLOWED_PROPOSITIONAL_EQUIVALENCE: frozenset[str] = frozenset(
    {"exact", "partial", "non_equivalent"}
)
ALLOWED_SPEECH_ACT_PRESERVATION: frozenset[str] = frozenset(
    {"preserved", "shifted", "lost"}
)
ALLOWED_DIRECTNESS: frozenset[str] = frozenset(
    {"direct", "conventionally_indirect", "non_conventionally_indirect"}
)

REQUIRED_RECORD_FIELDS: tuple[str, ...] = (
    "record_id",
    "scenario_id",
    "pair_id",
    "language",
    "text",
    "proposition_id",
    "speech_act",
    "register",
    "social_relationship",
    "imposition",
    "context",
    "pragmatic_annotations",
    "equivalence_status",
    "native_review_status",
    "source",
    "license",
    "split_group",
)

REQUIRED_PRAGMATIC_ANNOTATION_KEYS: tuple[str, ...] = (
    "propositional_equivalence",
    "speech_act_preservation",
    "naturalness",
    "pragmatic_appropriateness",
    "directness",
    "register_verified",
    "social_relationship_verified",
    "annotation_confidence",
    "marker_spans",
)


def _require_str(val: Any, field_name: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"Field '{field_name}' must be a string, got {type(val).__name__}")
    return val


def _optional_str(val: Any, field_name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(
            f"Field '{field_name}' must be a string or null, got {type(val).__name__}"
        )
    return val


def _require_strict_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"Field '{field_name}' must be an integer (not bool/float), got {type(val).__name__}"
        )
    return val


def _optional_strict_int(val: Any, field_name: str) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"Field '{field_name}' must be an integer or null (not bool/float), got {type(val).__name__}"
        )
    return val


@dataclass(frozen=True)
class MarkerSpan:
    """Character- and UTF-8 byte-aligned pragmatic or grammatical marker span."""

    label: str
    text: str
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MarkerSpan":
        if not isinstance(data, dict):
            raise ValueError(f"MarkerSpan must be a JSON object, got {type(data).__name__}")
        required = ("label", "text", "char_start", "char_end", "byte_start", "byte_end")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"MarkerSpan missing required keys: {missing}")
        return cls(
            label=_require_str(data["label"], "marker_span.label"),
            text=_require_str(data["text"], "marker_span.text"),
            char_start=_require_strict_int(data["char_start"], "marker_span.char_start"),
            char_end=_require_strict_int(data["char_end"], "marker_span.char_end"),
            byte_start=_require_strict_int(data["byte_start"], "marker_span.byte_start"),
            byte_end=_require_strict_int(data["byte_end"], "marker_span.byte_end"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "text": self.text,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
        }


@dataclass(frozen=True)
class PragmaticAnnotations:
    """Structured pragmatic annotations attached to a dataset record.

    For provisional/unreviewed records (`synthetic_provisional`, `machine_candidate`),
    human judgment scores may remain `None` until native-speaker review is completed.
    """

    propositional_equivalence: str | None = None
    speech_act_preservation: str | None = None
    naturalness: int | None = None
    pragmatic_appropriateness: int | None = None
    directness: str | None = None
    register_verified: str | None = None
    social_relationship_verified: str | None = None
    annotation_confidence: int | None = None
    marker_spans: tuple[MarkerSpan, ...] = field(default_factory=tuple)
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PragmaticAnnotations":
        if not isinstance(data, dict):
            raise ValueError(
                f"pragmatic_annotations must be a JSON object, got {type(data).__name__}"
            )
        missing = [k for k in REQUIRED_PRAGMATIC_ANNOTATION_KEYS if k not in data]
        if missing:
            raise ValueError(f"pragmatic_annotations missing required keys: {missing}")
        raw_spans = data["marker_spans"]
        if not isinstance(raw_spans, list):
            raise ValueError(
                f"pragmatic_annotations.marker_spans must be a list, got {type(raw_spans).__name__}"
            )
        spans = tuple(MarkerSpan.from_dict(item) for item in raw_spans)

        raw_notes = data.get("notes", "")
        notes = _require_str(raw_notes, "pragmatic_annotations.notes")

        return cls(
            propositional_equivalence=_optional_str(
                data["propositional_equivalence"],
                "pragmatic_annotations.propositional_equivalence",
            ),
            speech_act_preservation=_optional_str(
                data["speech_act_preservation"],
                "pragmatic_annotations.speech_act_preservation",
            ),
            naturalness=_optional_strict_int(
                data["naturalness"], "pragmatic_annotations.naturalness"
            ),
            pragmatic_appropriateness=_optional_strict_int(
                data["pragmatic_appropriateness"],
                "pragmatic_annotations.pragmatic_appropriateness",
            ),
            directness=_optional_str(data["directness"], "pragmatic_annotations.directness"),
            register_verified=_optional_str(
                data["register_verified"], "pragmatic_annotations.register_verified"
            ),
            social_relationship_verified=_optional_str(
                data["social_relationship_verified"],
                "pragmatic_annotations.social_relationship_verified",
            ),
            annotation_confidence=_optional_strict_int(
                data["annotation_confidence"],
                "pragmatic_annotations.annotation_confidence",
            ),
            marker_spans=spans,
            notes=notes,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "propositional_equivalence": self.propositional_equivalence,
            "speech_act_preservation": self.speech_act_preservation,
            "naturalness": self.naturalness,
            "pragmatic_appropriateness": self.pragmatic_appropriateness,
            "directness": self.directness,
            "register_verified": self.register_verified,
            "social_relationship_verified": self.social_relationship_verified,
            "annotation_confidence": self.annotation_confidence,
            "marker_spans": [span.to_dict() for span in self.marker_spans],
            "notes": self.notes,
        }


@dataclass(frozen=True)
class PolyWeaveRecord:
    """Single utterance record in a PolyWeave multilingual pragmatic dataset."""

    record_id: str
    scenario_id: str
    pair_id: str
    language: str
    text: str
    proposition_id: str
    speech_act: str
    register: str
    social_relationship: str
    imposition: str
    context: str
    pragmatic_annotations: PragmaticAnnotations
    equivalence_status: str
    native_review_status: str
    source: str
    license: str
    split_group: str

    @property
    def is_provisional(self) -> bool:
        return self.native_review_status in PROVISIONAL_REVIEW_STATUSES

    @property
    def is_ground_truth_eligible(self) -> bool:
        """Record-level prerequisite for ground truth.

        Note: Cross-lingual alignment supervision (`L_content`) requires full
        pair-level verification via `check_pair_alignment_eligibility()`.
        """
        return (
            self.native_review_status == GROUND_TRUTH_ELIGIBLE_STATUS
            and self.equivalence_status == "verified_propositional_equivalent"
            and self.pragmatic_annotations.propositional_equivalence == "exact"
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolyWeaveRecord":
        if not isinstance(data, dict):
            raise ValueError(f"Record must be a JSON object, got {type(data).__name__}")
        missing = [k for k in REQUIRED_RECORD_FIELDS if k not in data]
        if missing:
            raise ValueError(f"Record missing required fields: {missing}")
        annotations = PragmaticAnnotations.from_dict(data["pragmatic_annotations"])
        return cls(
            record_id=_require_str(data["record_id"], "record_id"),
            scenario_id=_require_str(data["scenario_id"], "scenario_id"),
            pair_id=_require_str(data["pair_id"], "pair_id"),
            language=_require_str(data["language"], "language"),
            text=_require_str(data["text"], "text"),
            proposition_id=_require_str(data["proposition_id"], "proposition_id"),
            speech_act=_require_str(data["speech_act"], "speech_act"),
            register=_require_str(data["register"], "register"),
            social_relationship=_require_str(data["social_relationship"], "social_relationship"),
            imposition=_require_str(data["imposition"], "imposition"),
            context=_require_str(data["context"], "context"),
            pragmatic_annotations=annotations,
            equivalence_status=_require_str(data["equivalence_status"], "equivalence_status"),
            native_review_status=_require_str(
                data["native_review_status"], "native_review_status"
            ),
            source=_require_str(data["source"], "source"),
            license=_require_str(data["license"], "license"),
            split_group=_require_str(data["split_group"], "split_group"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "scenario_id": self.scenario_id,
            "pair_id": self.pair_id,
            "language": self.language,
            "text": self.text,
            "proposition_id": self.proposition_id,
            "speech_act": self.speech_act,
            "register": self.register,
            "social_relationship": self.social_relationship,
            "imposition": self.imposition,
            "context": self.context,
            "pragmatic_annotations": self.pragmatic_annotations.to_dict(),
            "equivalence_status": self.equivalence_status,
            "native_review_status": self.native_review_status,
            "source": self.source,
            "license": self.license,
            "split_group": self.split_group,
        }

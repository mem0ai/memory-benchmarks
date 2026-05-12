"""BEAM source-set assembly utilities.

This module is benchmark-adapter scoped. It uses only serving-visible candidate
text and metadata; expected source ids, source ranks, rubrics, generated answers,
and judge output are intentionally absent from the public function signatures.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
import time
from typing import Any

MAX_GROUPING_CANDIDATES = 80
MAX_SOURCE_PRESSURE_SCAN_CANDIDATES = 80
MAX_SOURCE_PRESSURE_SWAP_ATTEMPTS = 80
MAX_SOURCE_PRESSURE_ATTEMPTS_PER_CANDIDATE = 8
MIN_REQUIRED_BUNDLE_IMPROVEMENT_SCORE = 0.7
HIGH_CONFIDENCE_SOURCE_IDENTITY_PROTECTION_SCORE = 0.85
SOURCE_LIKE_IDENTITY_REPLACEMENT_MIN_SCORE = 0.55
SOURCE_LIKE_IDENTITY_REPLACEMENT_DELTA = 0.04
SOURCE_SET_P95_TARGET_MS = 75.0
BASELINE_PASSTHRU_REASON = "COMPILER_PASSTHRU_BASELINE_COVERS_REQUIRED_SLOTS"
HIGH_WATER_FACTUAL_REASON = "high_water_factual_source_recovered"
HIGH_WATER_FACTUAL_MAX_INSERTIONS = 2
FACTUAL_SOURCE_QUESTION_TYPES = {"information_extraction", "knowledge_update"}
FACTUAL_SOURCE_STOPWORDS = {
    "about",
    "across",
    "after",
    "before",
    "both",
    "course",
    "direct",
    "evidence",
    "features",
    "find",
    "from",
    "have",
    "into",
    "many",
    "project",
    "source",
    "that",
    "this",
    "time",
    "used",
    "what",
    "when",
    "which",
    "with",
    "your",
}

_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "and",
        "before",
        "between",
        "does",
        "from",
        "have",
        "into",
        "only",
        "project",
        "that",
        "the",
        "then",
        "this",
        "what",
        "when",
        "where",
        "which",
        "with",
    }
)

_POSITIVE_MARKERS = frozenset(
    {
        "approved",
        "complete",
        "completed",
        "done",
        "fixed",
        "landed",
        "pass",
        "passed",
        "resolved",
        "shipped",
        "unblocked",
    }
)
_NEGATIVE_MARKERS = frozenset(
    {
        "absent",
        "blocked",
        "broken",
        "fail",
        "failed",
        "failing",
        "missing",
        "never",
        "not",
        "regressed",
        "rejected",
        "stalled",
    }
)
_EARLIER_STATE_ANCHORS = frozenset(
    {"begin", "began", "first", "initial", "start", "started", "starting"}
)
_LATER_STATE_ANCHORS = frozenset(
    {"complete", "completed", "done", "end", "ended", "finish", "finished", "later"}
)


@dataclass(frozen=True)
class BeamRetrievalPlan:
    question_type: str
    answer_window: int
    facets: tuple[tuple[str, str], ...]
    budgets: dict[str, int]
    required_relations: tuple[str, ...]


@dataclass(frozen=True)
class BeamEvidenceAtom:
    candidate_id: str
    candidate_index: int
    source_key: str
    source_turn_id: str
    source_role: str
    dates: tuple[str, ...]
    entities: tuple[str, ...]
    anchors: tuple[str, ...]
    variant_labels: tuple[str, ...]
    source_like_score: float
    relation_markers: tuple[str, ...]
    score: float


@dataclass(frozen=True)
class BeamSourceSetBundle:
    bundle_id: str
    bundle_type: str
    candidate_indexes: tuple[int, ...]
    score: float
    coverage_features: dict[str, Any]
    failure_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class BeamEvidenceSlot:
    slot_id: str
    slot_type: str
    required: bool
    anchors: tuple[str, ...] = ()
    relation_markers: tuple[str, ...] = ()


@dataclass(frozen=True)
class BeamCandidateCoverage:
    candidate_index: int
    slot_ids: tuple[str, ...]
    coverage_score: float
    evidence_features: dict[str, Any]
    non_match_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class BeamCompilerTrace:
    selected: tuple[dict[str, Any], ...]
    dropped: tuple[dict[str, Any], ...]
    unresolved_slots: tuple[str, ...]
    category_hints: tuple[str, ...]


def extract_query_anchors(query: str) -> tuple[str, ...]:
    """Extract stable, non-gold query anchors."""
    anchors: list[str] = []
    for token in re.findall(r"[A-Za-z0-9_+#./:-]+", query or ""):
        stripped = token.strip(".,:;!?")
        lowered = stripped.lower()
        if len(lowered) < 4 or lowered in _STOPWORDS:
            continue
        anchors.append(stripped)
    return tuple(dict.fromkeys(anchors))


def build_beam_retrieval_plan(
    query: str,
    question_type: str,
    answer_window: int,
    facets: list[tuple[str, str]] | tuple[tuple[str, str], ...] | None = None,
) -> BeamRetrievalPlan:
    """Build a question-type-specific source-set plan."""
    relation_map = {
        "contradiction_resolution": ("contradiction_pair", "earlier_later"),
        "event_ordering": ("ordered_event_chain", "date_diversity"),
        "multi_session_reasoning": ("cross_session_bridge", "entity_continuity"),
        "temporal_reasoning": ("temporal_anchor_set", "date_diversity"),
    }
    facet_tuple = tuple(facets or (("raw", " ".join((query or "").split())),))
    budgets = {label: max(2, min(12, answer_window)) for label, _text in facet_tuple}
    return BeamRetrievalPlan(
        question_type=question_type,
        answer_window=max(1, answer_window),
        facets=facet_tuple,
        budgets=budgets,
        required_relations=relation_map.get(question_type, ("source_evidence",)),
    )


def build_evidence_slots(
    plan: BeamRetrievalPlan,
    query_anchors: tuple[str, ...],
) -> tuple[BeamEvidenceSlot, ...]:
    """Build serving-visible evidence slots for the question type."""
    if plan.question_type == "contradiction_resolution":
        return (
            BeamEvidenceSlot("target_claim", "claim", True, query_anchors, ("positive",)),
            BeamEvidenceSlot("counterclaim", "claim", True, query_anchors, ("negative",)),
            BeamEvidenceSlot("resolution_context", "support", False, query_anchors),
        )
    if plan.question_type == "event_ordering":
        return (
            BeamEvidenceSlot("event_chain_start", "event", True, query_anchors),
            BeamEvidenceSlot("event_chain_middle", "event", False, query_anchors),
            BeamEvidenceSlot("event_chain_end", "event", True, query_anchors),
            BeamEvidenceSlot("temporal_anchor", "date", True, query_anchors),
        )
    if plan.question_type == "multi_session_reasoning":
        return (
            BeamEvidenceSlot("primary_fact", "fact", True, query_anchors),
            BeamEvidenceSlot("bridge_fact", "bridge", True, query_anchors),
            BeamEvidenceSlot("supporting_fact", "support", False, query_anchors),
            BeamEvidenceSlot("session_diversity", "diversity", False, query_anchors),
        )
    if plan.question_type == "temporal_reasoning":
        return (
            BeamEvidenceSlot("earlier_state", "state", True, query_anchors),
            BeamEvidenceSlot("later_state", "state", True, query_anchors),
            BeamEvidenceSlot("date_anchor", "date", True, query_anchors),
        )
    return (
        BeamEvidenceSlot("source_evidence", "support", True, query_anchors),
    )


def _non_raw_variants(atom: BeamEvidenceAtom) -> set[str]:
    return {variant for variant in atom.variant_labels if variant != "raw"}


def _slot_support(atom: BeamEvidenceAtom) -> bool:
    return bool(atom.anchors or _non_raw_variants(atom) or "source_marker" in atom.relation_markers)


def _anchor_matches(atom: BeamEvidenceAtom, values: frozenset[str]) -> bool:
    return bool({anchor.lower() for anchor in atom.anchors} & values)


def compute_candidate_coverage(
    atom: BeamEvidenceAtom,
    slots: tuple[BeamEvidenceSlot, ...],
) -> BeamCandidateCoverage:
    """Match one candidate atom to serving-visible evidence slots."""
    matched: list[str] = []
    features = {
        "anchors": list(atom.anchors[:8]),
        "dates": list(atom.dates[:6]),
        "variants": list(atom.variant_labels[:8]),
        "relation_markers": list(atom.relation_markers),
        "source_key": atom.source_key,
        "source_turn_id": atom.source_turn_id,
        "source_role": atom.source_role,
        "source_like_score": round(atom.source_like_score, 4),
    }
    relation_markers = set(atom.relation_markers)
    variants = _non_raw_variants(atom)
    supported_marker = _slot_support(atom)

    for slot in slots:
        if slot.relation_markers:
            if set(slot.relation_markers) & relation_markers and supported_marker:
                matched.append(slot.slot_id)
            continue
        if slot.slot_id == "resolution_context" and atom.anchors:
            matched.append(slot.slot_id)
        elif slot.slot_id == "temporal_anchor" and atom.dates and supported_marker:
            matched.append(slot.slot_id)
        elif slot.slot_id == "date_anchor" and atom.dates and supported_marker:
            matched.append(slot.slot_id)
        elif slot.slot_id == "event_chain_start" and atom.dates and supported_marker:
            matched.append(slot.slot_id)
        elif slot.slot_id == "event_chain_middle" and atom.dates and (
            len(atom.dates) > 1 or "source_marker" in relation_markers or variants
        ):
            matched.append(slot.slot_id)
        elif slot.slot_id == "event_chain_end" and atom.dates and (
            atom.anchors or "source_marker" in relation_markers or variants
        ):
            matched.append(slot.slot_id)
        elif slot.slot_id == "primary_fact" and (atom.anchors or atom.source_like_score >= 0.45):
            matched.append(slot.slot_id)
        elif slot.slot_id == "bridge_fact" and (variants or atom.dates):
            matched.append(slot.slot_id)
        elif slot.slot_id == "supporting_fact" and atom.source_like_score >= 0.35:
            matched.append(slot.slot_id)
        elif slot.slot_id == "session_diversity" and variants:
            matched.append(slot.slot_id)
        elif slot.slot_id == "earlier_state" and atom.dates and supported_marker:
            earlier_hint = _anchor_matches(atom, _EARLIER_STATE_ANCHORS)
            later_hint = _anchor_matches(atom, _LATER_STATE_ANCHORS)
            if earlier_hint or not later_hint:
                matched.append(slot.slot_id)
        elif slot.slot_id == "later_state" and atom.dates and supported_marker:
            earlier_hint = _anchor_matches(atom, _EARLIER_STATE_ANCHORS)
            later_hint = _anchor_matches(atom, _LATER_STATE_ANCHORS)
            if later_hint or not earlier_hint:
                matched.append(slot.slot_id)
        elif slot.slot_id == "source_evidence" and (atom.anchors or atom.source_like_score >= 0.35):
            matched.append(slot.slot_id)

    slot_ids = tuple(dict.fromkeys(matched))
    required_slots = {slot.slot_id for slot in slots if slot.required}
    required_hits = len(required_slots & set(slot_ids))
    coverage_score = (
        0.45 * (required_hits / max(1, len(required_slots)))
        + 0.20 * (len(slot_ids) / max(1, len(slots)))
        + 0.15 * atom.source_like_score
        + 0.10 * min(1.0, len(variants) / 3)
        + 0.10 * min(1.0, atom.score)
    )
    non_match_reasons: list[str] = []
    if not slot_ids:
        if relation_markers and not supported_marker:
            non_match_reasons.append("marker_without_topic_support")
        else:
            non_match_reasons.append("no_slot_match")

    return BeamCandidateCoverage(
        candidate_index=atom.candidate_index,
        slot_ids=slot_ids,
        coverage_score=round(coverage_score, 6),
        evidence_features=features,
        non_match_reasons=tuple(non_match_reasons),
    )


def compute_all_candidate_coverage(
    atoms: list[BeamEvidenceAtom],
    slots: tuple[BeamEvidenceSlot, ...],
) -> list[BeamCandidateCoverage]:
    """Compute slot coverage for every extracted atom."""
    return [compute_candidate_coverage(atom, slots) for atom in atoms]


def _date_values(candidate: dict[str, Any], memory: str) -> tuple[str, ...]:
    values: list[str] = []
    created_at = str(candidate.get("created_at", "") or "")
    if len(created_at) >= 10:
        values.append(created_at[:10])
    values.extend(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", memory))
    return tuple(dict.fromkeys(values))


def _entity_values(memory: str) -> tuple[str, ...]:
    entities: list[str] = []
    for token in re.findall(r"\b[A-Z][A-Za-z0-9_+#.-]{2,}\b", memory):
        if token.lower() not in _STOPWORDS:
            entities.append(token)
    for token in re.findall(r"\b[a-z0-9_+#./-]{4,}\b", memory.lower()):
        if token not in _STOPWORDS:
            entities.append(token)
    return tuple(dict.fromkeys(entities[:24]))


def extract_evidence_atom(
    candidate: dict[str, Any],
    candidate_index: int,
    query_anchors: tuple[str, ...],
) -> BeamEvidenceAtom:
    """Extract serving-visible evidence features for one candidate."""
    memory = str(candidate.get("memory", "") or "")
    lowered = memory.lower()
    anchors = tuple(anchor for anchor in query_anchors if anchor.lower() in lowered)
    dates = _date_values(candidate, memory)
    entities = _entity_values(memory)
    score_debug = candidate.get("score_debug") if isinstance(candidate.get("score_debug"), dict) else {}
    variants = tuple(str(v) for v in score_debug.get("variants", []) if v)

    markers: list[str] = []
    words = set(re.findall(r"[a-z0-9_+#./-]+", lowered))
    if words & _POSITIVE_MARKERS:
        markers.append("positive")
    if words & _NEGATIVE_MARKERS:
        markers.append("negative")
    if re.search(r"\b(i'm|i am|i've|i need|i completed|we completed|we need)\b", lowered):
        markers.append("first_person")
    if "->->" in lowered or "[observed:" in lowered or "time anchor" in lowered:
        markers.append("source_marker")

    source_like = 0.0
    if anchors:
        source_like += 0.25
    if dates:
        source_like += 0.20
    if "first_person" in markers:
        source_like += 0.20
    if "source_marker" in markers:
        source_like += 0.10
    if 60 <= len(memory) <= 900:
        source_like += 0.15

    return BeamEvidenceAtom(
        candidate_id=str(candidate.get("id", "") or f"candidate-{candidate_index}"),
        candidate_index=candidate_index,
        source_key=str(candidate.get("beam_source_key", "") or ""),
        source_turn_id=str(candidate.get("beam_source_turn_id", "") or ""),
        source_role=str(candidate.get("beam_source_role", "") or ""),
        dates=dates,
        entities=entities,
        anchors=anchors,
        variant_labels=variants,
        source_like_score=max(0.0, min(1.0, source_like)),
        relation_markers=tuple(dict.fromkeys(markers)),
        score=float(candidate.get("score", 0.0) or 0.0),
    )


def extract_evidence_atoms(
    candidates: list[dict[str, Any]],
    query: str,
    max_grouping_candidates: int = MAX_GROUPING_CANDIDATES,
) -> list[BeamEvidenceAtom]:
    """Extract atoms for the bounded candidate pool."""
    query_anchors = extract_query_anchors(query)
    capped = candidates[: max(1, max_grouping_candidates)]
    return [
        extract_evidence_atom(candidate, index, query_anchors)
        for index, candidate in enumerate(capped)
    ]


def _overlap(left: tuple[str, ...], right: tuple[str, ...]) -> set[str]:
    return {value.lower() for value in left} & {value.lower() for value in right}


def _bundle_score(
    bundle_type: str,
    atoms: tuple[BeamEvidenceAtom, ...],
    plan: BeamRetrievalPlan,
) -> tuple[float, dict[str, Any]]:
    dates = {date for atom in atoms for date in atom.dates}
    variants = {variant for atom in atoms for variant in atom.variant_labels}
    anchors = {anchor.lower() for atom in atoms for anchor in atom.anchors}
    relation_markers = {marker for atom in atoms for marker in atom.relation_markers}
    source_groups = {
        _source_group_key_from_identity(atom.source_key)
        for atom in atoms
        if _source_group_key_from_identity(atom.source_key)
    }
    shared_entities = set()
    if len(atoms) > 1:
        shared_entities = _overlap(atoms[0].entities, atoms[1].entities)
        for atom in atoms[2:]:
            shared_entities &= {entity.lower() for entity in atom.entities}

    required = set(plan.required_relations)
    relation_coverage = 1.0 if bundle_type in required else 0.35
    if "positive" in relation_markers and "negative" in relation_markers:
        relation_coverage = max(relation_coverage, 0.85)
    entity_anchor_overlap = min(1.0, (len(shared_entities) + len(anchors)) / 4)
    date_diversity = min(1.0, len(dates) / max(1, min(3, len(atoms))))
    facet_diversity = min(1.0, len(variants) / 3)
    source_group_coherence = 1.0 if source_groups and len(source_groups) == 1 else 0.0
    max_member_score = max((atom.score for atom in atoms), default=0.0)
    source_like_mean = (
        sum(atom.source_like_score for atom in atoms) / len(atoms) if atoms else 0.0
    )
    score = (
        0.35 * relation_coverage
        + 0.20 * entity_anchor_overlap
        + 0.15 * date_diversity
        + 0.15 * max_member_score
        + 0.10 * facet_diversity
        + 0.08 * source_group_coherence
        + 0.05 * source_like_mean
    )
    features = {
        "relation_coverage": round(relation_coverage, 4),
        "entity_anchor_overlap": round(entity_anchor_overlap, 4),
        "date_diversity": round(date_diversity, 4),
        "max_member_score": round(max_member_score, 4),
        "facet_diversity": round(facet_diversity, 4),
        "source_group_coherence": round(source_group_coherence, 4),
        "source_like_mean": round(source_like_mean, 4),
        "dates": sorted(dates),
        "variants": sorted(variants),
        "relation_markers": sorted(relation_markers),
    }
    return score, features


def _make_bundle(
    bundle_type: str,
    atoms: tuple[BeamEvidenceAtom, ...],
    plan: BeamRetrievalPlan,
    suffix: str,
) -> BeamSourceSetBundle:
    score, features = _bundle_score(bundle_type, atoms, plan)
    indexes = tuple(atom.candidate_index for atom in atoms)
    return BeamSourceSetBundle(
        bundle_id=f"{bundle_type}:{suffix}",
        bundle_type=bundle_type,
        candidate_indexes=indexes,
        score=round(score, 6),
        coverage_features=features,
    )


def build_beam_source_set_bundles(
    candidates: list[dict[str, Any]],
    atoms: list[BeamEvidenceAtom],
    plan: BeamRetrievalPlan,
) -> list[BeamSourceSetBundle]:
    """Build relation-aware candidate bundles."""
    bundles: list[BeamSourceSetBundle] = []
    for atom in atoms:
        bundles.append(_make_bundle("fallback_singleton", (atom,), plan, str(atom.candidate_index)))

    for left_index, left in enumerate(atoms):
        for right in atoms[left_index + 1 :]:
            shared_entities = _overlap(left.entities, right.entities)
            shared_anchors = _overlap(left.anchors, right.anchors)
            shared = shared_entities or shared_anchors
            date_diverse = bool(set(left.dates) ^ set(right.dates))
            variant_diverse = bool(set(left.variant_labels) ^ set(right.variant_labels))
            markers = set(left.relation_markers) | set(right.relation_markers)

            if (
                plan.question_type == "contradiction_resolution"
                and shared
                and {"positive", "negative"}.issubset(markers)
            ):
                bundles.append(
                    _make_bundle(
                        "contradiction_pair",
                        (left, right),
                        plan,
                        f"{left.candidate_index}-{right.candidate_index}",
                    )
                )
            if (
                plan.question_type == "event_ordering"
                and date_diverse
                and (shared or variant_diverse)
            ):
                bundles.append(
                    _make_bundle(
                        "ordered_event_chain",
                        (left, right),
                        plan,
                        f"{left.candidate_index}-{right.candidate_index}",
                    )
                )
            if (
                plan.question_type == "multi_session_reasoning"
                and variant_diverse
                and (shared or date_diverse)
            ):
                bundles.append(
                    _make_bundle(
                        "cross_session_bridge",
                        (left, right),
                        plan,
                        f"{left.candidate_index}-{right.candidate_index}",
                    )
                )
            if (
                plan.question_type == "temporal_reasoning"
                and date_diverse
                and (shared or left.anchors or right.anchors)
            ):
                bundles.append(
                    _make_bundle(
                        "temporal_anchor_set",
                        (left, right),
                        plan,
                        f"{left.candidate_index}-{right.candidate_index}",
                    )
                )

    bundles.sort(
        key=lambda bundle: (
            bundle.bundle_type == "fallback_singleton",
            -bundle.score,
            len(bundle.candidate_indexes),
            bundle.candidate_indexes,
        )
    )
    return bundles


def _candidate_trace_identity(candidate: dict[str, Any]) -> dict[str, Any]:
    payload = {"id": candidate.get("id", "")}
    for key in ("beam_source_key", "beam_source_turn_id", "beam_source_role"):
        value = candidate.get(key)
        if value is not None and value != "":
            payload[key] = value
    return payload


def _source_identity_key(candidate: dict[str, Any]) -> str:
    for key in ("beam_source_key", "beam_source_turn_id"):
        value = str(candidate.get(key, "") or "")
        if value:
            return value
    return ""


def _source_group_key_from_identity(identity: str) -> str:
    return identity.split(":", 1)[0] if ":" in identity else ""


def _source_group_key(candidate: dict[str, Any]) -> str:
    return _source_group_key_from_identity(str(candidate.get("beam_source_key", "") or ""))


def _source_marker_signal(candidate: dict[str, Any]) -> bool:
    memory = str(candidate.get("memory", "") or "").lower()
    return "->->" in memory or "[observed:" in memory or "time anchor" in memory


def _factual_query_terms(query: str) -> list[str]:
    terms: list[str] = []
    for raw in re.findall(r"[A-Za-z0-9_./#-]{4,}", query or ""):
        term = raw.lower()
        if term in FACTUAL_SOURCE_STOPWORDS:
            continue
        if term not in terms:
            terms.append(term)
    return terms[:12]


def _factual_source_support_hits(candidate: dict[str, Any], query_terms: list[str]) -> list[str]:
    memory = str(candidate.get("memory", "") or "").lower()
    hits: list[str] = []
    for term in query_terms:
        if term in memory and term not in hits:
            hits.append(term)
    return hits


def _candidate_recovery_key(candidate: dict[str, Any]) -> str:
    return _source_identity_key(candidate) or str(candidate.get("id", "") or "")


def _high_water_factual_trace(
    *,
    attempted: bool,
    reason: str | None = None,
    inserted: list[str] | None = None,
    displaced: list[str] | None = None,
    candidate_rows: list[dict[str, Any]] | None = None,
    rejected_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "attempted": attempted,
        "family": "factual_source",
        "reason": reason,
        "inserted_source_keys": inserted or [],
        "displaced_candidate_keys": displaced or [],
        "candidate_rows": candidate_rows or [],
        "rejected_candidate_rows": rejected_rows or [],
        "per_family_budget": {"factual_source": HIGH_WATER_FACTUAL_MAX_INSERTIONS},
    }


def _high_water_factual_candidate_row(
    candidate: dict[str, Any],
    *,
    rank: int,
    decision: str,
    support_hits: list[str],
    displacement_rank: int | None = None,
    victim: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        **_candidate_trace_identity(candidate),
        "original_rank": rank,
        "decision": decision,
        "support_hits": support_hits,
    }
    if displacement_rank is not None:
        row["displacement_rank"] = displacement_rank
    if victim is not None:
        row["victim"] = _candidate_trace_identity(victim)
    return row


def _select_high_water_factual_candidates(
    candidates: list[dict[str, Any]],
    ordered_original_ranks: list[int],
    query: str,
    question_type: str,
    answer_window: int,
    return_limit: int,
) -> tuple[list[int], dict[str, Any]]:
    if question_type not in FACTUAL_SOURCE_QUESTION_TYPES:
        return ordered_original_ranks, _high_water_factual_trace(attempted=False, reason="unsupported_question_type")

    query_terms = _factual_query_terms(query)
    if not query_terms:
        return ordered_original_ranks, _high_water_factual_trace(attempted=False, reason="no_query_terms")

    selected_ranks = [rank for rank in ordered_original_ranks[:answer_window] if 1 <= rank <= len(candidates)]
    selected_keys = {
        _candidate_recovery_key(candidates[rank - 1])
        for rank in selected_ranks
        if _candidate_recovery_key(candidates[rank - 1])
    }
    eligible_rows: list[tuple[tuple[int, float, int, str], int, dict[str, Any], list[str]]] = []
    rejected_rows: list[dict[str, Any]] = []
    scan_limit = min(return_limit, len(candidates))
    for rank, candidate in enumerate(candidates[:scan_limit], start=1):
        key = _candidate_recovery_key(candidate)
        support_hits = _factual_source_support_hits(candidate, query_terms)
        rejection_reason: str | None = None
        if rank in selected_ranks or key in selected_keys:
            rejection_reason = "already_selected"
        elif rank <= answer_window:
            rejection_reason = "already_in_answer_window"
        elif not (_source_identity_key(candidate) or _source_marker_signal(candidate)):
            rejection_reason = "not_source_visible"
        elif len(support_hits) < 2:
            rejection_reason = "support_below_floor"

        if rejection_reason:
            rejected_rows.append(
                _high_water_factual_candidate_row(
                    candidate,
                    rank=rank,
                    decision=f"rejected:{rejection_reason}",
                    support_hits=support_hits,
                )
            )
            continue

        score = float(candidate.get("score", 0.0) or 0.0)
        eligible_rows.append(((-len(support_hits), -score, rank, key), rank, candidate, support_hits))

    current_ranks = list(ordered_original_ranks)
    inserted: list[str] = []
    displaced: list[str] = []
    candidate_rows: list[dict[str, Any]] = []
    for _sort_key, candidate_rank, candidate, support_hits in sorted(eligible_rows, key=lambda item: item[0]):
        if len(inserted) >= HIGH_WATER_FACTUAL_MAX_INSERTIONS:
            rejected_rows.append(
                _high_water_factual_candidate_row(
                    candidate,
                    rank=candidate_rank,
                    decision="rejected:budget_exhausted",
                    support_hits=support_hits,
                )
            )
            continue
        selected_ranks = [rank for rank in current_ranks[:answer_window] if 1 <= rank <= len(candidates)]
        victim_rank = min(
            selected_ranks,
            key=lambda rank: (
                len(_factual_source_support_hits(candidates[rank - 1], query_terms)),
                float(candidates[rank - 1].get("score", 0.0) or 0.0),
                -rank,
            ),
            default=None,
        )
        if victim_rank is None:
            rejected_rows.append(
                _high_water_factual_candidate_row(
                    candidate,
                    rank=candidate_rank,
                    decision="rejected:no_displacement_slot",
                    support_hits=support_hits,
                )
            )
            continue
        victim = candidates[victim_rank - 1]
        victim_hits = _factual_source_support_hits(victim, query_terms)
        if len(support_hits) <= len(victim_hits):
            rejected_rows.append(
                _high_water_factual_candidate_row(
                    candidate,
                    rank=candidate_rank,
                    decision="rejected:no_support_improvement",
                    support_hits=support_hits,
                )
            )
            continue
        victim_pos = current_ranks.index(victim_rank)
        current_ranks[victim_pos] = candidate_rank
        current_ranks = current_ranks[:answer_window] + [
            rank for rank in range(1, len(candidates) + 1) if rank not in set(current_ranks[:answer_window])
        ][: max(0, return_limit - answer_window)]
        inserted_key = _candidate_recovery_key(candidate)
        victim_key = _candidate_recovery_key(victim)
        inserted.append(inserted_key)
        displaced.append(victim_key)
        candidate_rows.append(
            _high_water_factual_candidate_row(
                candidate,
                rank=candidate_rank,
                decision="inserted",
                support_hits=support_hits,
                displacement_rank=victim_rank,
                victim=victim,
            )
        )

    return current_ranks[:return_limit], _high_water_factual_trace(
        attempted=True,
        reason=HIGH_WATER_FACTUAL_REASON if inserted else None,
        inserted=inserted,
        displaced=displaced,
        candidate_rows=candidate_rows,
        rejected_rows=rejected_rows,
    )


def _indexes_from_ordered_ranks(
    ordered_original_ranks: list[int],
    candidates: list[dict[str, Any]],
    answer_window: int,
) -> list[int]:
    indexes: list[int] = []
    seen: set[int] = set()
    for rank in ordered_original_ranks:
        index = int(rank) - 1
        if index < 0 or index >= len(candidates) or index in seen:
            continue
        indexes.append(index)
        seen.add(index)
        if len(indexes) >= answer_window:
            break
    return indexes


def _window_metrics(
    indexes: list[int],
    candidates: list[dict[str, Any]],
    bundles: list[BeamSourceSetBundle],
    coverage_by_index: dict[int, BeamCandidateCoverage],
    required_slots: set[str],
    required_bundle_types: set[str],
) -> dict[str, Any]:
    index_set = set(indexes)
    covered_slots = {
        slot_id
        for index in indexes
        for slot_id in (
            coverage_by_index.get(index) or BeamCandidateCoverage(index, (), 0.0, {})
        ).slot_ids
    }
    source_identities = {
        identity
        for index in indexes
        if index < len(candidates)
        for identity in (_source_identity_key(candidates[index]),)
        if identity
    }
    source_groups = {
        group
        for index in indexes
        if index < len(candidates)
        for group in (_source_group_key(candidates[index]),)
        if group
    }
    required_bundles = [
        bundle
        for bundle in bundles
        if bundle.bundle_type in required_bundle_types
        and set(bundle.candidate_indexes) <= index_set
    ]
    non_singleton_bundles = [
        bundle
        for bundle in bundles
        if bundle.bundle_type != "fallback_singleton"
        and set(bundle.candidate_indexes) <= index_set
    ]
    return {
        "covered_required_slots": len(required_slots & covered_slots),
        "covered_slots": sorted(covered_slots),
        "source_identity_count": len(source_identities),
        "source_group_count": len(source_groups),
        "required_relation_bundle_count": len(required_bundles),
        "non_singleton_bundle_count": len(non_singleton_bundles),
        "best_required_bundle_score": max((bundle.score for bundle in required_bundles), default=0.0),
        "best_bundle_score": max((bundle.score for bundle in non_singleton_bundles), default=0.0),
    }


def evaluate_beam_source_window_metrics(
    ordered_original_ranks: list[int],
    candidates: list[dict[str, Any]],
    coverage_by_index: dict[int, BeamCandidateCoverage],
    required_slots: set[str],
    required_bundle_types: set[str],
    bundles: list[BeamSourceSetBundle],
    answer_window: int,
) -> dict[str, Any]:
    """Evaluate serving-visible source evidence in an answer window."""
    indexes = _indexes_from_ordered_ranks(ordered_original_ranks, candidates, answer_window)
    metrics = _window_metrics(
        indexes,
        candidates,
        bundles,
        coverage_by_index,
        required_slots,
        required_bundle_types,
    )
    baseline_indexes = list(range(min(answer_window, len(candidates))))
    selected_set = set(indexes)
    displaced_baseline_ranks = [
        index + 1 for index in baseline_indexes if index not in selected_set
    ]
    source_marker_count = sum(
        1
        for index in indexes
        if index < len(candidates) and _source_marker_signal(candidates[index])
    )
    anchor_hit_count = sum(
        len(
            (
                coverage_by_index.get(index)
                or BeamCandidateCoverage(index, (), 0.0, {})
            ).evidence_features.get("anchors", [])
            or []
        )
        for index in indexes
    )
    return {
        **metrics,
        "source_marker_count": source_marker_count,
        "anchor_hit_count": anchor_hit_count,
        "required_slot_count": len(required_slots),
        "displaced_baseline_ranks": displaced_baseline_ranks,
        "displaced_high_confidence_count": sum(
            1
            for rank in displaced_baseline_ranks
            if float(candidates[rank - 1].get("score", 0.0) or 0.0) >= 0.7
        ),
        "ordered_original_ranks": [index + 1 for index in indexes],
    }


def evaluate_beam_answer_window_metrics_for_candidates(
    candidates: list[dict[str, Any]],
    query: str,
    question_type: str,
    ordered_original_ranks: list[int],
    answer_window: int,
    facets: list[tuple[str, str]] | tuple[tuple[str, str], ...] | None = None,
) -> dict[str, Any]:
    """Build compiler evidence and score an answer-window order."""
    plan = build_beam_retrieval_plan(query, question_type, answer_window, facets=facets)
    slots = build_evidence_slots(plan, extract_query_anchors(query))
    atoms = extract_evidence_atoms(candidates, query)
    coverage = compute_all_candidate_coverage(atoms, slots)
    coverage_by_index = {
        item.candidate_index: item
        for item in coverage
        if item.candidate_index < len(candidates)
    }
    required_slots = {
        slot_id
        for item in coverage_by_index.values()
        for slot_id in item.slot_ids
        if not slot_id.endswith("_context")
    }
    bundles = build_beam_source_set_bundles(candidates, atoms, plan)
    return evaluate_beam_source_window_metrics(
        ordered_original_ranks,
        candidates,
        coverage_by_index,
        required_slots,
        set(plan.required_relations),
        bundles,
        answer_window,
    )


def _source_pressure_candidate_value(
    candidate: dict[str, Any],
    coverage: BeamCandidateCoverage | None,
    selected_identities: set[str],
    rank: int,
) -> tuple[int, int, int, int, float]:
    identity = _source_identity_key(candidate)
    evidence_features = coverage.evidence_features if coverage else {}
    anchors = evidence_features.get("anchors", []) or []
    required_slot_count = sum(
        1
        for slot_id in (coverage.slot_ids if coverage else [])
        if not slot_id.endswith("_context")
    )
    source_marker = int(_source_marker_signal(candidate))
    source_pressure_slot_priority = required_slot_count + int(
        bool(source_marker and len(anchors) >= 3)
    )
    coverage_score = float((coverage.coverage_score if coverage else 0.0) or 0.0)
    return (
        int(bool(identity and identity not in selected_identities)),
        source_pressure_slot_priority,
        source_marker,
        len(anchors),
        coverage_score,
    )


def _beam_late_source_pressure_candidates(
    candidates: list[dict[str, Any]],
    coverage_by_index: dict[int, BeamCandidateCoverage],
    selected_ordered_original_ranks: list[int],
    *,
    scan_limit: int = MAX_SOURCE_PRESSURE_SCAN_CANDIDATES,
) -> list[int]:
    selected_indexes = set(
        _indexes_from_ordered_ranks(
            selected_ordered_original_ranks,
            candidates,
            len(selected_ordered_original_ranks) or len(candidates),
        )
    )
    selected_identities = {
        identity
        for index in selected_indexes
        for identity in (_source_identity_key(candidates[index]),)
        if identity
    }
    ranked: list[tuple[tuple[int, int, int, int, float], int]] = []
    for index, candidate in enumerate(candidates[: max(1, scan_limit)]):
        if index in selected_indexes:
            continue
        coverage = coverage_by_index.get(index)
        evidence_features = coverage.evidence_features if coverage else {}
        identity = _source_identity_key(candidate)
        source_like_score = float(evidence_features.get("source_like_score", 0.0) or 0.0)
        anchors = evidence_features.get("anchors", []) or []
        eligible = (
            bool(identity and identity not in selected_identities)
            or _source_marker_signal(candidate)
            or bool(anchors)
            or source_like_score >= 0.35
        )
        if not eligible:
            continue
        rank = index + 1
        ranked.append(
            (
                _source_pressure_candidate_value(
                    candidate,
                    coverage,
                    selected_identities,
                    rank,
                ),
                rank,
            )
        )
    ranked.sort(
        key=lambda item: (
            -item[0][0],
            -item[0][1],
            -item[0][2],
            -item[0][3],
            -item[0][4],
            item[1],
        )
    )
    return [rank for _value, rank in ranked]


def _beam_replace_rank(
    selected_ordered_original_ranks: list[int],
    removed_rank: int,
    added_rank: int,
) -> list[int]:
    proposed = [
        added_rank if int(rank) == int(removed_rank) else int(rank)
        for rank in selected_ordered_original_ranks
    ]
    seen: set[int] = set()
    deduped: list[int] = []
    for rank in proposed:
        if rank in seen:
            continue
        seen.add(rank)
        deduped.append(rank)
    return deduped


def _beam_replaceable_ranks_by_weakness(
    candidates: list[dict[str, Any]],
    coverage_by_index: dict[int, BeamCandidateCoverage],
    selected_ordered_original_ranks: list[int],
    answer_window: int,
) -> list[int]:
    indexes = _indexes_from_ordered_ranks(
        selected_ordered_original_ranks,
        candidates,
        answer_window,
    )

    def weakness(index: int) -> tuple[float, float, float, int]:
        coverage = coverage_by_index.get(index)
        coverage_score = float((coverage.coverage_score if coverage else 0.0) or 0.0)
        source_like = float(
            (coverage.evidence_features.get("source_like_score") if coverage else 0.0)
            or 0.0
        )
        score = float(candidates[index].get("score", 0.0) or 0.0)
        return (coverage_score, source_like, score, -index)

    return [index + 1 for index in sorted(indexes, key=weakness)]


def _source_pressure_value_improved(
    candidates: list[dict[str, Any]],
    coverage_by_index: dict[int, BeamCandidateCoverage],
    selected_ordered_original_ranks: list[int],
    removed_rank: int,
    added_rank: int,
) -> bool:
    added_index = int(added_rank) - 1
    removed_index = int(removed_rank) - 1
    if not (0 <= added_index < len(candidates) and 0 <= removed_index < len(candidates)):
        return False

    added_identity = _source_identity_key(candidates[added_index])
    if not (added_identity or _source_marker_signal(candidates[added_index])):
        return False

    selected_identities = {
        identity
        for rank in selected_ordered_original_ranks
        for index in (int(rank) - 1,)
        if 0 <= index < len(candidates)
        for identity in (_source_identity_key(candidates[index]),)
        if identity
    }
    removed_identity = _source_identity_key(candidates[removed_index])
    removed_selected_identities = set(selected_identities)
    if removed_identity:
        removed_selected_identities.discard(removed_identity)

    added_value = _source_pressure_candidate_value(
        candidates[added_index],
        coverage_by_index.get(added_index),
        selected_identities,
        int(added_rank),
    )
    removed_value = _source_pressure_candidate_value(
        candidates[removed_index],
        coverage_by_index.get(removed_index),
        removed_selected_identities,
        int(removed_rank),
    )
    return added_value > removed_value


def _beam_source_pressure_swap_allowed(
    before_metrics: dict[str, Any],
    after_metrics: dict[str, Any],
    candidates: list[dict[str, Any]],
    selected_ordered_original_ranks: list[int],
    removed_rank: int,
    added_rank: int,
    coverage_by_index: dict[int, BeamCandidateCoverage] | None = None,
) -> tuple[bool, str]:
    if after_metrics["covered_required_slots"] < before_metrics["covered_required_slots"]:
        return False, "required_slot_regression"
    relation_bundle_count_delta = (
        after_metrics["required_relation_bundle_count"]
        - before_metrics["required_relation_bundle_count"]
    )
    if (
        before_metrics.get("source_group_count", 0) > 1
        and after_metrics.get("source_group_count", 0) < before_metrics.get("source_group_count", 0)
    ):
        return False, "source_group_regression"

    selected_identities = {
        identity
        for rank in selected_ordered_original_ranks
        for index in (int(rank) - 1,)
        if 0 <= index < len(candidates)
        for identity in (_source_identity_key(candidates[index]),)
        if identity
    }
    added_index = int(added_rank) - 1
    added_identity = (
        _source_identity_key(candidates[added_index])
        if 0 <= added_index < len(candidates)
        else ""
    )
    if added_identity and added_identity in selected_identities:
        return False, "duplicate_source_identity"

    identity_improved = (
        after_metrics.get("source_identity_count", 0)
        > before_metrics.get("source_identity_count", 0)
    )
    marker_anchor_improved = (
        after_metrics.get("source_identity_count", 0)
        >= before_metrics.get("source_identity_count", 0)
        and after_metrics.get("source_marker_count", 0)
        > before_metrics.get("source_marker_count", 0)
        and after_metrics.get("anchor_hit_count", 0)
        > before_metrics.get("anchor_hit_count", 0)
    )
    added_has_source_signal = bool(added_identity) or (
        0 <= added_index < len(candidates)
        and _source_marker_signal(candidates[added_index])
    )
    anchor_hit_improved = (
        after_metrics.get("source_identity_count", 0)
        >= before_metrics.get("source_identity_count", 0)
        and after_metrics.get("source_marker_count", 0)
        >= before_metrics.get("source_marker_count", 0)
        and after_metrics.get("anchor_hit_count", 0)
        > before_metrics.get("anchor_hit_count", 0)
        and added_has_source_signal
    )
    added_candidate = candidates[added_index] if 0 <= added_index < len(candidates) else {}
    added_score = float(added_candidate.get("score", 0.0) or 0.0)
    added_source_role = str(added_candidate.get("beam_source_role", "") or "").lower()
    best_required_bundle_preserved = (
        after_metrics.get("best_required_bundle_score", 0.0)
        >= before_metrics.get("best_required_bundle_score", 0.0)
    )
    best_bundle_preserved = (
        after_metrics.get("best_bundle_score", 0.0)
        >= before_metrics.get("best_bundle_score", 0.0)
    )
    required_bundle_source_confident = (
        added_source_role == "user"
        or added_score >= MIN_REQUIRED_BUNDLE_IMPROVEMENT_SCORE
    )
    required_bundle_improved = (
        bool(added_identity)
        and required_bundle_source_confident
        and after_metrics.get("required_relation_bundle_count", 0)
        > before_metrics.get("required_relation_bundle_count", 0)
        and after_metrics.get("covered_required_slots", 0)
        >= before_metrics.get("covered_required_slots", 0)
        and after_metrics.get("source_marker_count", 0)
        >= before_metrics.get("source_marker_count", 0)
        and after_metrics.get("displaced_high_confidence_count", 0)
        <= before_metrics.get("displaced_high_confidence_count", 0)
    )
    removed_index = int(removed_rank) - 1
    removed_candidate = candidates[removed_index] if 0 <= removed_index < len(candidates) else {}
    removed_score = float(removed_candidate.get("score", 0.0) or 0.0)
    removed_identity = _source_identity_key(removed_candidate)
    added_coverage = (
        coverage_by_index.get(added_index)
        if coverage_by_index is not None and 0 <= added_index < len(candidates)
        else None
    )
    removed_coverage = (
        coverage_by_index.get(removed_index)
        if coverage_by_index is not None and 0 <= removed_index < len(candidates)
        else None
    )
    added_anchors = (
        (added_coverage.evidence_features.get("anchors", []) or [])
        if added_coverage is not None
        else []
    )
    removed_anchors = (
        (removed_coverage.evidence_features.get("anchors", []) or [])
        if removed_coverage is not None
        else []
    )
    added_source_like = (
        float(added_coverage.evidence_features.get("source_like_score", 0.0) or 0.0)
        if added_coverage is not None
        else 0.0
    )
    removed_source_like = (
        float(removed_coverage.evidence_features.get("source_like_score", 0.0) or 0.0)
        if removed_coverage is not None
        else 0.0
    )
    source_like_identity_replacement = (
        bool(added_identity)
        and bool(removed_identity)
        and added_score >= SOURCE_LIKE_IDENTITY_REPLACEMENT_MIN_SCORE
        and removed_score < HIGH_CONFIDENCE_SOURCE_IDENTITY_PROTECTION_SCORE
        and added_source_like
        >= removed_source_like + SOURCE_LIKE_IDENTITY_REPLACEMENT_DELTA
        and len(added_anchors) >= len(removed_anchors)
        and after_metrics.get("covered_required_slots", 0)
        >= before_metrics.get("covered_required_slots", 0)
        and after_metrics.get("source_identity_count", 0)
        >= before_metrics.get("source_identity_count", 0)
        and after_metrics.get("source_group_count", 0)
        >= before_metrics.get("source_group_count", 0)
        and after_metrics.get("anchor_hit_count", 0)
        >= before_metrics.get("anchor_hit_count", 0)
        and after_metrics.get("source_marker_count", 0)
        >= before_metrics.get("source_marker_count", 0) - 1
        and after_metrics.get("required_relation_bundle_count", 0)
        >= before_metrics.get("required_relation_bundle_count", 0)
    )
    protected_identity_displacement = (
        bool(removed_identity)
        and removed_score >= HIGH_CONFIDENCE_SOURCE_IDENTITY_PROTECTION_SCORE
        and added_score < removed_score
        and not identity_improved
        and not required_bundle_improved
        and not source_like_identity_replacement
    )
    candidate_value_improved = (
        coverage_by_index is not None
        and after_metrics.get("source_marker_count", 0)
        >= before_metrics.get("source_marker_count", 0)
        and after_metrics.get("anchor_hit_count", 0)
        >= before_metrics.get("anchor_hit_count", 0)
        and after_metrics.get("displaced_high_confidence_count", 0)
        <= before_metrics.get("displaced_high_confidence_count", 0)
        and _source_pressure_value_improved(
            candidates,
            coverage_by_index,
            selected_ordered_original_ranks,
            removed_rank,
            added_rank,
        )
    )
    identity_context_preserved = (
        bool(added_identity)
        and _source_marker_signal(added_candidate)
        and len(added_anchors) >= 1
        and added_source_like >= 0.9
        and added_score >= 0.55
        and after_metrics.get("covered_required_slots", 0)
        >= before_metrics.get("covered_required_slots", 0)
        and after_metrics.get("required_relation_bundle_count", 0)
        >= before_metrics.get("required_relation_bundle_count", 0)
        and after_metrics.get("source_identity_count", 0)
        >= before_metrics.get("source_identity_count", 0)
        and after_metrics.get("source_group_count", 0)
        >= before_metrics.get("source_group_count", 0)
        and after_metrics.get("source_marker_count", 0)
        >= before_metrics.get("source_marker_count", 0)
        and after_metrics.get("anchor_hit_count", 0)
        >= before_metrics.get("anchor_hit_count", 0)
        and after_metrics.get("displaced_high_confidence_count", 0)
        <= before_metrics.get("displaced_high_confidence_count", 0)
    )
    marker_loss_identity_replacement = (
        bool(added_identity)
        and not _source_marker_signal(added_candidate)
        and len(added_anchors) >= 1
        and (added_score >= 0.7 or source_like_identity_replacement)
        and after_metrics.get("covered_required_slots", 0)
        >= before_metrics.get("covered_required_slots", 0)
        and after_metrics.get("required_relation_bundle_count", 0)
        >= before_metrics.get("required_relation_bundle_count", 0)
        and after_metrics.get("source_identity_count", 0)
        >= before_metrics.get("source_identity_count", 0)
        and after_metrics.get("source_group_count", 0)
        >= before_metrics.get("source_group_count", 0)
        and after_metrics.get("source_marker_count", 0)
        == before_metrics.get("source_marker_count", 0) - 1
        and after_metrics.get("anchor_hit_count", 0)
        >= before_metrics.get("anchor_hit_count", 0)
        and (
            after_metrics.get("displaced_high_confidence_count", 0)
            <= before_metrics.get("displaced_high_confidence_count", 0)
            or source_like_identity_replacement
        )
    )
    relation_bundle_quality_preserved = (
        relation_bundle_count_delta < 0
        and relation_bundle_count_delta >= -1
        and bool(added_identity)
        and best_required_bundle_preserved
        and best_bundle_preserved
        and after_metrics.get("covered_required_slots", 0)
        >= before_metrics.get("covered_required_slots", 0)
        and after_metrics.get("source_group_count", 0)
        >= before_metrics.get("source_group_count", 0)
        and after_metrics.get("source_identity_count", 0)
        >= before_metrics.get("source_identity_count", 0)
        and after_metrics.get("source_marker_count", 0)
        > before_metrics.get("source_marker_count", 0)
        and after_metrics.get("anchor_hit_count", 0)
        > before_metrics.get("anchor_hit_count", 0)
    )
    if relation_bundle_count_delta < 0 and not relation_bundle_quality_preserved:
        return False, "required_relation_bundle_regression"
    if protected_identity_displacement and not relation_bundle_quality_preserved:
        return False, "high_confidence_identity_displacement_without_identity_gain"
    if not (
        identity_improved
        or marker_anchor_improved
        or anchor_hit_improved
        or required_bundle_improved
        or candidate_value_improved
        or identity_context_preserved
        or marker_loss_identity_replacement
        or relation_bundle_quality_preserved
    ):
        return False, "source_pressure_not_improved"

    removed_high_confidence = (
        0 <= removed_index < len(candidates)
        and float(candidates[removed_index].get("score", 0.0) or 0.0) >= 0.7
    )
    if removed_high_confidence and not (
        identity_improved or anchor_hit_improved or source_like_identity_replacement
    ):
        return False, "high_confidence_displacement_without_identity_gain"
    if (
        after_metrics["displaced_high_confidence_count"]
        > before_metrics["displaced_high_confidence_count"]
        and not (identity_improved or anchor_hit_improved or source_like_identity_replacement)
    ):
        return False, "high_confidence_displacement_without_identity_gain"
    if anchor_hit_improved and not (identity_improved or marker_anchor_improved):
        return True, "anchor_hit_count_improved"
    if required_bundle_improved and not (
        identity_improved or marker_anchor_improved or anchor_hit_improved
    ):
        return True, "required_relation_bundle_improved"
    if identity_context_preserved and not (
        identity_improved
        or marker_anchor_improved
        or anchor_hit_improved
        or required_bundle_improved
    ):
        return True, "source_identity_context_preserved"
    if marker_loss_identity_replacement and not (
        identity_improved
        or marker_anchor_improved
        or anchor_hit_improved
        or required_bundle_improved
        or identity_context_preserved
    ):
        return True, "source_marker_loss_identity_replacement"
    if candidate_value_improved and not (
        identity_improved
        or marker_anchor_improved
        or anchor_hit_improved
        or required_bundle_improved
        or identity_context_preserved
        or marker_loss_identity_replacement
        or relation_bundle_quality_preserved
    ):
        return True, "source_pressure_value_improved"
    if relation_bundle_quality_preserved:
        return True, "source_pressure_quality_preserved"
    return True, "source_pressure_improved"


SOURCE_PRESSURE_TRACE_METRIC_KEYS = (
    "covered_required_slots",
    "source_identity_count",
    "source_group_count",
    "required_relation_bundle_count",
    "source_marker_count",
    "anchor_hit_count",
    "displaced_high_confidence_count",
)


def _compact_source_pressure_metrics(metrics: dict[str, Any]) -> dict[str, int | float]:
    compact: dict[str, int | float] = {}
    for key in SOURCE_PRESSURE_TRACE_METRIC_KEYS:
        value = metrics.get(key, 0)
        if isinstance(value, float):
            compact[key] = round(value, 6)
        else:
            compact[key] = int(value or 0)
    return compact


def _source_pressure_metric_delta(
    before_metrics: dict[str, Any],
    after_metrics: dict[str, Any],
) -> dict[str, int | float]:
    before = _compact_source_pressure_metrics(before_metrics)
    after = _compact_source_pressure_metrics(after_metrics)
    return {
        key: round(float(after.get(key, 0)) - float(before.get(key, 0)), 6)
        for key in SOURCE_PRESSURE_TRACE_METRIC_KEYS
    }


def _source_pressure_rank_features(
    candidate: dict[str, Any],
    coverage: BeamCandidateCoverage | None,
) -> dict[str, Any]:
    evidence_features = coverage.evidence_features if coverage else {}
    anchors = evidence_features.get("anchors", []) or []
    slots = sorted(str(slot_id) for slot_id in (coverage.slot_ids if coverage else ()))
    required_slot_count = sum(1 for slot_id in slots if not slot_id.endswith("_context"))
    return {
        "has_source_identity": bool(_source_identity_key(candidate)),
        "has_source_marker": bool(_source_marker_signal(candidate)),
        "slots": slots,
        "required_slot_count": required_slot_count,
        "anchor_count": len(anchors),
        "source_like_score": round(
            float(evidence_features.get("source_like_score", 0.0) or 0.0),
            6,
        ),
    }


def _rank_position_map(ordered_ranks: list[int]) -> dict[int, int]:
    positions: dict[int, int] = {}
    for position, rank in enumerate(ordered_ranks, start=1):
        try:
            rank_int = int(rank)
        except (TypeError, ValueError):
            continue
        positions.setdefault(rank_int, position)
    return positions


def _source_set_support_pack_reason_by_rank(
    selected_reasons: list[dict[str, Any]],
) -> dict[int, str]:
    reason_by_rank: dict[int, str] = {}
    for reason in selected_reasons:
        try:
            rank = int(reason.get("from_rank", 0) or 0)
        except (TypeError, ValueError):
            continue
        if rank > 0:
            reason_by_rank[rank] = str(reason.get("reason", "") or "")
    return reason_by_rank


def _source_set_support_pack_row(
    candidate: dict[str, Any],
    *,
    rank: int,
    baseline_position: int | None,
    compiled_position: int | None,
    movement_role: str,
    reason: str,
    coverage: BeamCandidateCoverage | None,
) -> dict[str, Any]:
    features = _source_pressure_rank_features(candidate, coverage)
    return {
        **_candidate_trace_identity(candidate),
        "original_rank": int(rank),
        "baseline_position": baseline_position,
        "compiled_position": compiled_position,
        "movement_role": movement_role,
        "reason": reason,
        "source_group": _source_group_key(candidate),
        "score": round(float(candidate.get("score", 0.0) or 0.0), 6),
        "features": features,
    }


def build_beam_source_set_support_pack_ledger(
    candidates: list[dict[str, Any]],
    baseline_top_ranks: list[int],
    compiled_top_ranks: list[int],
    answer_window: int,
    coverage_by_index: dict[int, BeamCandidateCoverage],
    selected_reasons: list[dict[str, Any]],
    category_hints: list[str],
) -> dict[str, Any]:
    """Build diagnostic-only movement ledger for BEAM source-set support evidence."""
    baseline_positions = _rank_position_map(baseline_top_ranks[:answer_window])
    compiled_positions = _rank_position_map(compiled_top_ranks[:answer_window])
    reason_by_rank = _source_set_support_pack_reason_by_rank(selected_reasons)
    baseline_rank_set = set(baseline_positions)
    compiled_rank_set = set(compiled_positions)
    preserved_ranks = sorted(baseline_rank_set & compiled_rank_set)
    added_ranks = sorted(compiled_rank_set - baseline_rank_set)
    displaced_ranks = sorted(baseline_rank_set - compiled_rank_set)

    rows: list[dict[str, Any]] = []
    row_order: list[tuple[str, int]] = [
        *[("control_preserved", rank) for rank in preserved_ranks],
        *[("target_added", rank) for rank in added_ranks],
        *[("control_displaced", rank) for rank in displaced_ranks],
    ]
    for movement_role, rank in row_order:
        index = int(rank) - 1
        if index < 0 or index >= len(candidates):
            continue
        rows.append(
            _source_set_support_pack_row(
                candidates[index],
                rank=rank,
                baseline_position=baseline_positions.get(rank),
                compiled_position=compiled_positions.get(rank),
                movement_role=movement_role,
                reason=reason_by_rank.get(rank, "baseline_source_window")
                if movement_role != "control_displaced"
                else "displaced_from_baseline_source_window",
                coverage=coverage_by_index.get(index),
            )
        )

    def identity_count(ranks: set[int]) -> int:
        return len(
            {
                _source_identity_key(candidates[rank - 1])
                for rank in ranks
                if 1 <= rank <= len(candidates)
                and _source_identity_key(candidates[rank - 1])
            }
        )

    def source_group_count(ranks: set[int]) -> int:
        return len(
            {
                _source_group_key(candidates[rank - 1])
                for rank in ranks
                if 1 <= rank <= len(candidates)
                and _source_group_key(candidates[rank - 1])
            }
        )

    return {
        "schema_version": 1,
        "enabled": True,
        "diagnostic_only": True,
        "used_gold": False,
        "answer_window": int(answer_window),
        "baseline_top_ranks": list(baseline_top_ranks[:answer_window]),
        "compiled_top_ranks": list(compiled_top_ranks[:answer_window]),
        "movement_summary": {
            "preserved_count": len(preserved_ranks),
            "target_added_count": len(added_ranks),
            "control_displaced_count": len(displaced_ranks),
            "preserved_ranks": preserved_ranks,
            "target_added_ranks": added_ranks,
            "control_displaced_ranks": displaced_ranks,
        },
        "source_identity_summary": {
            "baseline_count": identity_count(baseline_rank_set),
            "compiled_count": identity_count(compiled_rank_set),
            "target_added_count": identity_count(set(added_ranks)),
            "control_displaced_count": identity_count(set(displaced_ranks)),
        },
        "source_group_summary": {
            "baseline_count": source_group_count(baseline_rank_set),
            "compiled_count": source_group_count(compiled_rank_set),
        },
        "category_hints": list(category_hints),
        "rows": rows,
    }


def _source_pressure_placeholder_displacement_signal(
    added_features: dict[str, Any],
    removed_features: dict[str, Any],
    reason: str,
    metric_delta: dict[str, int | float],
) -> str:
    added_has_identity = bool(added_features.get("has_source_identity"))
    removed_has_identity = bool(removed_features.get("has_source_identity"))
    if (
        added_has_identity
        and not removed_has_identity
        and reason == "required_relation_bundle_regression"
    ):
        return "identity_candidate_blocked_by_relation_bundle"
    if (
        added_has_identity
        and not removed_has_identity
        and reason == "required_slot_regression"
    ):
        return "identity_candidate_blocked_by_required_slot"
    if added_has_identity and reason == "source_pressure_not_improved":
        return "identity_candidate_not_value_dominant"
    if not added_has_identity and (
        added_features.get("has_source_marker")
        or float(added_features.get("source_like_score", 0.0) or 0.0) >= 0.35
    ):
        return "non_identity_source_signal_blocked"
    return "none"


def _source_pressure_followup_rank_value(
    candidate: dict[str, Any],
    coverage: BeamCandidateCoverage | None,
    metric_delta: dict[str, int | float],
) -> tuple[float, float, float, float]:
    evidence_features = coverage.evidence_features if coverage else {}
    anchors = evidence_features.get("anchors", []) or []
    return (
        float(evidence_features.get("source_like_score", 0.0) or 0.0),
        float(metric_delta.get("anchor_hit_count", 0.0) or 0.0),
        float(len(anchors)),
        float(candidate.get("score", 0.0) or 0.0),
    )


def _source_pressure_plan_value(
    metrics: dict[str, Any],
    swaps: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    coverage_by_index: dict[int, BeamCandidateCoverage],
) -> tuple[float, ...]:
    """Rank bounded source-pressure plans without benchmark gold labels."""
    final_added_rank = int(swaps[-1]["added_rank"]) if swaps else 0
    final_candidate = (
        candidates[final_added_rank - 1]
        if 1 <= final_added_rank <= len(candidates)
        else {}
    )
    final_coverage = coverage_by_index.get(final_added_rank - 1)
    final_features = _source_pressure_rank_features(final_candidate, final_coverage)
    reasons = {str(swap.get("reason", "")) for swap in swaps}
    return (
        float(metrics.get("source_identity_count", 0.0) or 0.0),
        float(metrics.get("source_group_count", 0.0) or 0.0),
        float(metrics.get("covered_required_slots", 0.0) or 0.0),
        float(metrics.get("required_relation_bundle_count", 0.0) or 0.0),
        float(metrics.get("anchor_hit_count", 0.0) or 0.0),
        -float(metrics.get("displaced_high_confidence_count", 0.0) or 0.0),
        1.0 if "source_marker_loss_identity_replacement" in reasons else 0.0,
        1.0 if final_features.get("has_source_identity") else 0.0,
        float(final_features.get("source_like_score", 0.0) or 0.0),
        float(final_candidate.get("score", 0.0) or 0.0),
        -float(final_added_rank or 0),
    )


def _source_pressure_guarded_best_decision(
    first_debug: dict[str, Any],
    best_debug: dict[str, Any],
    candidates: list[dict[str, Any]],
    coverage_by_index: dict[int, BeamCandidateCoverage],
) -> tuple[bool, str, dict[str, Any]]:
    """Decide whether a best-plan replay may replace first-accepted output."""
    first_after = first_debug.get("after_metrics") or {}
    best_after = best_debug.get("after_metrics") or {}
    first_swaps = list(first_debug.get("accepted_swap_details") or [])
    best_swaps = list(best_debug.get("accepted_swap_details") or [])
    first_value = _source_pressure_plan_value(
        first_after,
        first_swaps,
        candidates,
        coverage_by_index,
    )
    best_value = _source_pressure_plan_value(
        best_after,
        best_swaps,
        candidates,
        coverage_by_index,
    )
    non_regression_keys = (
        "source_identity_count",
        "source_group_count",
        "covered_required_slots",
        "required_relation_bundle_count",
        "source_marker_count",
        "anchor_hit_count",
    )
    regressions = {
        key: {
            "first": first_after.get(key, 0),
            "best": best_after.get(key, 0),
        }
        for key in non_regression_keys
        if float(best_after.get(key, 0) or 0) < float(first_after.get(key, 0) or 0)
    }
    displaced_delta = float(best_after.get("displaced_high_confidence_count", 0) or 0) - float(
        first_after.get("displaced_high_confidence_count", 0) or 0
    )
    marker_replacement_delta = best_value[6] - first_value[6]
    final_source_like_delta = best_value[8] - first_value[8]
    comparison = {
        "first_value": list(first_value),
        "best_value": list(best_value),
        "regressions": regressions,
        "displaced_high_confidence_delta": round(displaced_delta, 6),
        "marker_replacement_delta": round(marker_replacement_delta, 6),
        "final_source_like_delta": round(final_source_like_delta, 6),
    }
    if not best_swaps:
        return False, "best_plan_no_swaps", comparison
    if regressions:
        return False, "best_plan_metric_regression", comparison
    if displaced_delta > 0:
        return False, "best_plan_displaces_more_high_confidence", comparison
    if marker_replacement_delta < 0:
        return False, "best_plan_marker_replacement_regression", comparison
    if final_source_like_delta < 0:
        return False, "best_plan_final_source_like_regression", comparison
    if best_value <= first_value:
        return False, "best_plan_not_runtime_visible_improvement", comparison
    return True, "best_plan_runtime_visible_improvement", comparison


def _source_pressure_late_rank_rescue_decision(
    first_debug: dict[str, Any],
    best_debug: dict[str, Any],
    *,
    answer_window: int,
    rank_threshold: int = 25,
) -> tuple[bool, dict[str, Any]]:
    """Allow a narrow experimental rescue for late best-only source candidates."""
    first_ranks = [
        int(rank)
        for rank in (first_debug.get("selected_ordered_original_ranks") or [])[
            :answer_window
        ]
    ]
    best_ranks = [
        int(rank)
        for rank in (best_debug.get("selected_ordered_original_ranks") or [])[
            :answer_window
        ]
    ]
    first_rank_set = set(first_ranks)
    best_only_ranks = sorted(rank for rank in best_ranks if rank not in first_rank_set)
    eligible_ranks = [rank for rank in best_only_ranks if rank > rank_threshold]
    allowed = bool(best_only_ranks) and len(eligible_ranks) == len(best_only_ranks)
    return allowed, {
        "rank_threshold": rank_threshold,
        "best_only_ranks": best_only_ranks,
        "eligible_ranks": eligible_ranks,
    }


def _source_pressure_attempt_trace_row(
    candidate_rank: int,
    removed_rank: int | None,
    accepted: bool,
    reason: str,
    limit_state: str,
    before_metrics: dict[str, Any],
    after_metrics: dict[str, Any],
    candidate_features: dict[str, Any] | None = None,
    removed_features: dict[str, Any] | None = None,
    placeholder_displacement_signal: str | None = None,
) -> dict[str, Any]:
    row = {
        "candidate_rank": int(candidate_rank),
        "removed_rank": int(removed_rank) if removed_rank is not None else None,
        "accepted": bool(accepted),
        "reason": str(reason),
        "limit_state": str(limit_state),
        "before_metrics": _compact_source_pressure_metrics(before_metrics),
        "after_metrics": _compact_source_pressure_metrics(after_metrics),
        "metric_delta": _source_pressure_metric_delta(before_metrics, after_metrics),
    }
    if (
        removed_rank is not None
        and placeholder_displacement_signal
        and placeholder_displacement_signal != "none"
    ):
        row["placeholder_displacement"] = {
            "signal": placeholder_displacement_signal,
            "candidate": candidate_features or {},
            "removed": removed_features or {},
        }
    return row


def merge_beam_late_source_pressure(
    candidates: list[dict[str, Any]],
    query: str,
    question_type: str,
    selected_ordered_original_ranks: list[int],
    answer_window: int,
    facets: list[tuple[str, str]] | tuple[tuple[str, str], ...] | None = None,
    *,
    scan_limit: int = MAX_SOURCE_PRESSURE_SCAN_CANDIDATES,
    swap_attempt_limit: int = MAX_SOURCE_PRESSURE_SWAP_ATTEMPTS,
    candidate_attempt_limit: int = MAX_SOURCE_PRESSURE_ATTEMPTS_PER_CANDIDATE,
    emit_attempt_trace: bool = False,
    primary_arbitration: str = "first_accepted",
) -> dict[str, Any]:
    """Apply bounded, slot-preserving late source-pressure swaps."""
    if primary_arbitration not in {
        "first_accepted",
        "best_primary_once",
        "best_primary_once_guarded",
        "best_primary_once_guarded_late_rank_rescue",
    }:
        raise ValueError(f"unknown source-pressure primary arbitration: {primary_arbitration}")
    selected = [
        rank
        for rank in selected_ordered_original_ranks
        if 1 <= int(rank) <= len(candidates)
    ][:answer_window]
    if not selected:
        selected = list(range(1, min(answer_window, len(candidates)) + 1))

    plan = build_beam_retrieval_plan(query, question_type, answer_window, facets=facets)
    slots = build_evidence_slots(plan, extract_query_anchors(query))
    atoms = extract_evidence_atoms(candidates, query)
    coverage = compute_all_candidate_coverage(atoms, slots)
    coverage_by_index = {
        item.candidate_index: item
        for item in coverage
        if item.candidate_index < len(candidates)
    }
    required_slots = {
        slot_id
        for item in coverage_by_index.values()
        for slot_id in item.slot_ids
        if not slot_id.endswith("_context")
    }
    bundles = build_beam_source_set_bundles(candidates, atoms, plan)

    def metrics_for(ranks: list[int]) -> dict[str, Any]:
        return evaluate_beam_source_window_metrics(
            ranks,
            candidates,
            coverage_by_index,
            required_slots,
            set(plan.required_relations),
            bundles,
            answer_window,
        )

    before_metrics = metrics_for(selected)
    current_metrics = before_metrics
    pressure_candidates = _beam_late_source_pressure_candidates(
        candidates,
        coverage_by_index,
        selected,
        scan_limit=scan_limit,
    )
    rejected_reasons: list[str] = []
    accepted_swaps: list[dict[str, Any]] = []
    accepted_added_ranks: set[int] = set()
    attempt_trace: list[dict[str, Any]] = []
    attempted_swaps = 0
    followup_attempted_swaps = 0
    candidate_attempt_cap = max(0, int(candidate_attempt_limit))

    if primary_arbitration in {
        "best_primary_once_guarded",
        "best_primary_once_guarded_late_rank_rescue",
    }:
        first_result = merge_beam_late_source_pressure(
            candidates,
            query,
            question_type,
            selected_ordered_original_ranks,
            answer_window,
            facets,
            scan_limit=scan_limit,
            swap_attempt_limit=swap_attempt_limit,
            candidate_attempt_limit=candidate_attempt_limit,
            emit_attempt_trace=emit_attempt_trace,
            primary_arbitration="first_accepted",
        )
        best_result = merge_beam_late_source_pressure(
            candidates,
            query,
            question_type,
            selected_ordered_original_ranks,
            answer_window,
            facets,
            scan_limit=scan_limit,
            swap_attempt_limit=swap_attempt_limit,
            candidate_attempt_limit=candidate_attempt_limit,
            emit_attempt_trace=emit_attempt_trace,
            primary_arbitration="best_primary_once",
        )
        allow_best, guard_reason, comparison = _source_pressure_guarded_best_decision(
            first_result["debug"],
            best_result["debug"],
            candidates,
            coverage_by_index,
        )
        late_rank_rescue: dict[str, Any] | None = None
        if (
            not allow_best
            and primary_arbitration == "best_primary_once_guarded_late_rank_rescue"
        ):
            rescue_allowed, rescue_debug = _source_pressure_late_rank_rescue_decision(
                first_result["debug"],
                best_result["debug"],
                answer_window=answer_window,
            )
            late_rank_rescue = {
                "decision": "best_primary_once_promoted_by_late_rank_rescue"
                if rescue_allowed
                else "late_rank_rescue_not_eligible",
                **rescue_debug,
            }
            if rescue_allowed:
                allow_best = True
                guard_reason = "best_plan_late_rank_rescue"
        chosen = best_result if allow_best else first_result
        chosen_debug = dict(chosen["debug"])
        chosen_debug["primary_arbitration"] = primary_arbitration
        chosen_debug["guarded_best_decision"] = {
            "decision": "best_primary_once_promoted"
            if allow_best
            else "first_accepted_preserved",
            "reason": guard_reason,
            "comparison": comparison,
            **(
                {
                    "late_rank_rescue": late_rank_rescue,
                }
                if late_rank_rescue is not None
                else {}
            ),
            "first_accepted": {
                "decision": first_result["debug"].get("decision"),
                "accepted_swaps": first_result["debug"].get("accepted_swaps"),
                "after_metrics": first_result["debug"].get("after_metrics"),
                "accepted_swap_details": first_result["debug"].get(
                    "accepted_swap_details"
                ),
            },
            "best_primary_once": {
                "decision": best_result["debug"].get("decision"),
                "accepted_swaps": best_result["debug"].get("accepted_swaps"),
                "after_metrics": best_result["debug"].get("after_metrics"),
                "accepted_swap_details": best_result["debug"].get(
                    "accepted_swap_details"
                ),
            },
            "used_gold": False,
        }
        return {
            "selected_ordered_original_ranks": chosen[
                "selected_ordered_original_ranks"
            ],
            "debug": chosen_debug,
        }

    if primary_arbitration == "best_primary_once":
        best_plan: dict[str, Any] | None = None
        for candidate_offset, candidate_rank in enumerate(
            pressure_candidates[: max(0, swap_attempt_limit)]
        ):
            if attempted_swaps >= swap_attempt_limit:
                if emit_attempt_trace:
                    attempt_trace.append(
                        _source_pressure_attempt_trace_row(
                            candidate_rank,
                            None,
                            False,
                            "swap_attempt_limit_reached",
                            "candidate_unattempted_due_limit",
                            current_metrics,
                            current_metrics,
                        )
                    )
                break
            replacement_ranks = _beam_replaceable_ranks_by_weakness(
                candidates,
                coverage_by_index,
                selected,
                answer_window,
            )
            candidate_attempts = 0
            for removed_rank in replacement_ranks:
                if (
                    attempted_swaps >= swap_attempt_limit
                    or candidate_attempts >= candidate_attempt_cap
                ):
                    break
                attempted_swaps += 1
                candidate_attempts += 1
                proposed = _beam_replace_rank(selected, removed_rank, candidate_rank)
                after_metrics = metrics_for(proposed)
                accepted, reason = _beam_source_pressure_swap_allowed(
                    current_metrics,
                    after_metrics,
                    candidates,
                    selected,
                    removed_rank,
                    candidate_rank,
                    coverage_by_index,
                )
                candidate_index = int(candidate_rank) - 1
                removed_index = int(removed_rank) - 1
                candidate_features = _source_pressure_rank_features(
                    candidates[candidate_index],
                    coverage_by_index.get(candidate_index),
                )
                removed_features = _source_pressure_rank_features(
                    candidates[removed_index],
                    coverage_by_index.get(removed_index),
                )
                metric_delta = _source_pressure_metric_delta(
                    current_metrics,
                    after_metrics,
                )
                placeholder_signal = _source_pressure_placeholder_displacement_signal(
                    candidate_features,
                    removed_features,
                    reason,
                    metric_delta,
                )
                if emit_attempt_trace:
                    attempt_trace.append(
                        _source_pressure_attempt_trace_row(
                            candidate_rank,
                            removed_rank,
                            accepted,
                            reason,
                            "attempted",
                            current_metrics,
                            after_metrics,
                            candidate_features,
                            removed_features,
                            placeholder_signal,
                        )
                    )
                if not accepted:
                    rejected_reasons.append(reason)
                    continue

                plan_selected = proposed
                plan_metrics = after_metrics
                plan_swaps = [
                    {
                        "removed_rank": removed_rank,
                        "added_rank": candidate_rank,
                        "reason": reason,
                    }
                ]
                if reason == "source_pressure_improved":
                    best_followup: dict[str, Any] | None = None
                    followup_candidate_attempts = 0
                    for followup_rank in pressure_candidates[candidate_offset + 1 :]:
                        if followup_candidate_attempts >= candidate_attempt_cap:
                            break
                        if followup_rank == candidate_rank:
                            continue
                        followup_candidate_attempts += 1
                        followup_attempted_swaps += 1
                        followup_proposed = _beam_replace_rank(
                            proposed,
                            candidate_rank,
                            followup_rank,
                        )
                        followup_metrics = metrics_for(followup_proposed)
                        followup_accepted, followup_reason = (
                            _beam_source_pressure_swap_allowed(
                                after_metrics,
                                followup_metrics,
                                candidates,
                                proposed,
                                candidate_rank,
                                followup_rank,
                                coverage_by_index,
                            )
                        )
                        followup_metric_delta = _source_pressure_metric_delta(
                            after_metrics,
                            followup_metrics,
                        )
                        followup_candidate_index = int(followup_rank) - 1
                        followup_removed_index = int(candidate_rank) - 1
                        followup_candidate_features = _source_pressure_rank_features(
                            candidates[followup_candidate_index],
                            coverage_by_index.get(followup_candidate_index),
                        )
                        followup_removed_features = _source_pressure_rank_features(
                            candidates[followup_removed_index],
                            coverage_by_index.get(followup_removed_index),
                        )
                        followup_placeholder_signal = (
                            _source_pressure_placeholder_displacement_signal(
                                followup_candidate_features,
                                followup_removed_features,
                                followup_reason,
                                followup_metric_delta,
                            )
                        )
                        if emit_attempt_trace:
                            attempt_trace.append(
                                _source_pressure_attempt_trace_row(
                                    followup_rank,
                                    candidate_rank,
                                    followup_accepted,
                                    followup_reason,
                                    "followup_attempted",
                                    after_metrics,
                                    followup_metrics,
                                    followup_candidate_features,
                                    followup_removed_features,
                                    followup_placeholder_signal,
                                )
                            )
                        if not followup_accepted:
                            rejected_reasons.append(followup_reason)
                            continue
                        if followup_reason != "source_marker_loss_identity_replacement":
                            continue
                        followup_value = _source_pressure_followup_rank_value(
                            candidates[followup_candidate_index],
                            coverage_by_index.get(followup_candidate_index),
                            followup_metric_delta,
                        )
                        if (
                            best_followup is None
                            or followup_value > best_followup["value"]
                        ):
                            best_followup = {
                                "rank": followup_rank,
                                "reason": followup_reason,
                                "proposed": followup_proposed,
                                "metrics": followup_metrics,
                                "value": followup_value,
                            }
                    if best_followup is not None:
                        plan_selected = best_followup["proposed"]
                        plan_metrics = best_followup["metrics"]
                        plan_swaps.append(
                            {
                                "removed_rank": candidate_rank,
                                "added_rank": best_followup["rank"],
                                "reason": best_followup["reason"],
                            }
                        )

                plan_value = _source_pressure_plan_value(
                    plan_metrics,
                    plan_swaps,
                    candidates,
                    coverage_by_index,
                )
                if best_plan is None or plan_value > best_plan["value"]:
                    best_plan = {
                        "selected": plan_selected,
                        "metrics": plan_metrics,
                        "swaps": plan_swaps,
                        "value": plan_value,
                    }

        if best_plan is not None:
            selected = best_plan["selected"]
            current_metrics = best_plan["metrics"]
            accepted_swaps.extend(best_plan["swaps"])

        decision = "source_pressure_merged" if accepted_swaps else (
            "source_pressure_preserved"
            if pressure_candidates
            else "source_pressure_unavailable"
        )
        full_order = selected + [
            rank
            for rank in selected_ordered_original_ranks
            if 1 <= int(rank) <= len(candidates) and int(rank) not in set(selected)
        ]
        full_order.extend(
            rank
            for rank in range(1, len(candidates) + 1)
            if rank not in set(full_order)
        )
        return {
            "selected_ordered_original_ranks": full_order,
            "debug": {
                "enabled": True,
                "decision": decision,
                "primary_arbitration": primary_arbitration,
                "scan_limit": scan_limit,
                "swap_attempt_limit": swap_attempt_limit,
                "candidate_attempt_limit": candidate_attempt_cap,
                "candidate_count": len(pressure_candidates),
                "attempted_swaps": attempted_swaps,
                "followup_attempted_swaps": followup_attempted_swaps,
                "accepted_swaps": len(accepted_swaps),
                "accepted_swap_details": accepted_swaps,
                "rejected_reasons": rejected_reasons,
                "before_metrics": before_metrics,
                "after_metrics": current_metrics,
                "selected_ordered_original_ranks": full_order,
                "used_gold": False,
                **(
                    {
                        "source_pressure_candidate_ranks": pressure_candidates,
                        "attempt_trace": attempt_trace,
                    }
                    if emit_attempt_trace
                    else {}
                ),
            },
        }

    for candidate_offset, candidate_rank in enumerate(
        pressure_candidates[: max(0, swap_attempt_limit)]
    ):
        if attempted_swaps >= swap_attempt_limit:
            if emit_attempt_trace:
                attempt_trace.append(
                    _source_pressure_attempt_trace_row(
                        candidate_rank,
                        None,
                        False,
                        "swap_attempt_limit_reached",
                        "candidate_unattempted_due_limit",
                        current_metrics,
                        current_metrics,
                    )
                )
            break
        replacement_ranks = _beam_replaceable_ranks_by_weakness(
            candidates,
            coverage_by_index,
            selected,
            answer_window,
        )
        replacement_ranks = [
            rank for rank in replacement_ranks if rank not in accepted_added_ranks
        ]
        accepted_this_candidate = False
        candidate_attempts = 0
        for removed_rank in replacement_ranks:
            if (
                attempted_swaps >= swap_attempt_limit
                or candidate_attempts >= candidate_attempt_cap
            ):
                break
            attempted_swaps += 1
            candidate_attempts += 1
            proposed = _beam_replace_rank(selected, removed_rank, candidate_rank)
            after_metrics = metrics_for(proposed)
            accepted, reason = _beam_source_pressure_swap_allowed(
                current_metrics,
                after_metrics,
                candidates,
                selected,
                removed_rank,
                candidate_rank,
                coverage_by_index,
            )
            if emit_attempt_trace:
                candidate_index = int(candidate_rank) - 1
                removed_index = int(removed_rank) - 1
                candidate_features = _source_pressure_rank_features(
                    candidates[candidate_index],
                    coverage_by_index.get(candidate_index),
                )
                removed_features = _source_pressure_rank_features(
                    candidates[removed_index],
                    coverage_by_index.get(removed_index),
                )
                metric_delta = _source_pressure_metric_delta(
                    current_metrics,
                    after_metrics,
                )
                placeholder_signal = _source_pressure_placeholder_displacement_signal(
                    candidate_features,
                    removed_features,
                    reason,
                    metric_delta,
                )
                attempt_trace.append(
                    _source_pressure_attempt_trace_row(
                        candidate_rank,
                        removed_rank,
                        accepted,
                        reason,
                        "attempted",
                        current_metrics,
                        after_metrics,
                        candidate_features,
                        removed_features,
                        placeholder_signal,
                    )
                )
            if accepted:
                selected = proposed
                current_metrics = after_metrics
                accepted_swaps.append(
                    {
                        "removed_rank": removed_rank,
                        "added_rank": candidate_rank,
                        "reason": reason,
                    }
                )
                accepted_added_ranks.add(candidate_rank)
                if reason == "source_pressure_improved":
                    best_followup: dict[str, Any] | None = None
                    followup_candidate_attempts = 0
                    for followup_rank in pressure_candidates[candidate_offset + 1 :]:
                        if followup_candidate_attempts >= candidate_attempt_cap:
                            break
                        if followup_rank in accepted_added_ranks:
                            continue
                        followup_candidate_attempts += 1
                        followup_attempted_swaps += 1
                        followup_proposed = _beam_replace_rank(
                            selected,
                            candidate_rank,
                            followup_rank,
                        )
                        followup_metrics = metrics_for(followup_proposed)
                        followup_accepted, followup_reason = (
                            _beam_source_pressure_swap_allowed(
                                current_metrics,
                                followup_metrics,
                                candidates,
                                selected,
                                candidate_rank,
                                followup_rank,
                                coverage_by_index,
                            )
                        )
                        followup_metric_delta = _source_pressure_metric_delta(
                            current_metrics,
                            followup_metrics,
                        )
                        followup_candidate_index = int(followup_rank) - 1
                        followup_removed_index = int(candidate_rank) - 1
                        followup_candidate_features = _source_pressure_rank_features(
                            candidates[followup_candidate_index],
                            coverage_by_index.get(followup_candidate_index),
                        )
                        followup_removed_features = _source_pressure_rank_features(
                            candidates[followup_removed_index],
                            coverage_by_index.get(followup_removed_index),
                        )
                        followup_placeholder_signal = (
                            _source_pressure_placeholder_displacement_signal(
                                followup_candidate_features,
                                followup_removed_features,
                                followup_reason,
                                followup_metric_delta,
                            )
                        )
                        if emit_attempt_trace:
                            attempt_trace.append(
                                _source_pressure_attempt_trace_row(
                                    followup_rank,
                                    candidate_rank,
                                    followup_accepted,
                                    followup_reason,
                                    "followup_attempted",
                                    current_metrics,
                                    followup_metrics,
                                    followup_candidate_features,
                                    followup_removed_features,
                                    followup_placeholder_signal,
                                )
                            )
                        if not followup_accepted:
                            rejected_reasons.append(followup_reason)
                            continue
                        if followup_reason != "source_marker_loss_identity_replacement":
                            continue
                        followup_value = _source_pressure_followup_rank_value(
                            candidates[followup_candidate_index],
                            coverage_by_index.get(followup_candidate_index),
                            followup_metric_delta,
                        )
                        if (
                            best_followup is None
                            or followup_value > best_followup["value"]
                        ):
                            best_followup = {
                                "rank": followup_rank,
                                "reason": followup_reason,
                                "proposed": followup_proposed,
                                "metrics": followup_metrics,
                                "value": followup_value,
                            }
                    if best_followup is not None:
                        selected = best_followup["proposed"]
                        current_metrics = best_followup["metrics"]
                        accepted_swaps.append(
                            {
                                "removed_rank": candidate_rank,
                                "added_rank": best_followup["rank"],
                                "reason": best_followup["reason"],
                            }
                        )
                        accepted_added_ranks.add(best_followup["rank"])
                accepted_this_candidate = True
                break
            rejected_reasons.append(reason)
        if (
            emit_attempt_trace
            and not accepted_this_candidate
            and candidate_attempts == 0
            and candidate_attempt_cap <= 0
        ):
            attempt_trace.append(
                _source_pressure_attempt_trace_row(
                    candidate_rank,
                    None,
                    False,
                    "candidate_attempt_limit_reached",
                    "candidate_unattempted_due_limit",
                    current_metrics,
                    current_metrics,
                )
            )
        if accepted_this_candidate and attempted_swaps >= swap_attempt_limit:
            break

    decision = "source_pressure_merged" if accepted_swaps else (
        "source_pressure_preserved" if pressure_candidates else "source_pressure_unavailable"
    )
    full_order = selected + [
        rank
        for rank in selected_ordered_original_ranks
        if 1 <= int(rank) <= len(candidates) and int(rank) not in set(selected)
    ]
    full_order.extend(
        rank
        for rank in range(1, len(candidates) + 1)
        if rank not in set(full_order)
    )
    return {
        "selected_ordered_original_ranks": full_order,
        "debug": {
            "enabled": True,
            "decision": decision,
            "primary_arbitration": primary_arbitration,
            "scan_limit": scan_limit,
            "swap_attempt_limit": swap_attempt_limit,
            "candidate_attempt_limit": candidate_attempt_cap,
            "candidate_count": len(pressure_candidates),
            "attempted_swaps": attempted_swaps,
            "followup_attempted_swaps": followup_attempted_swaps,
            "accepted_swaps": len(accepted_swaps),
            "accepted_swap_details": accepted_swaps,
            "rejected_reasons": rejected_reasons,
            "before_metrics": before_metrics,
            "after_metrics": current_metrics,
            "selected_ordered_original_ranks": full_order,
            "used_gold": False,
            **(
                {
                    "source_pressure_candidate_ranks": pressure_candidates,
                    "attempt_trace": attempt_trace,
                }
                if emit_attempt_trace
                else {}
            ),
        },
    }


def choose_beam_answer_window_challenger(
    source_set_debug: dict[str, Any],
    packer_debug: dict[str, Any],
    source_set_metrics: dict[str, Any],
    packer_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Choose whether a serving-visible packer window should replace source-set order."""
    decision = "source_set_preserved"
    reason = "source_set_metrics_preserved"
    if packer_metrics["covered_required_slots"] < source_set_metrics["covered_required_slots"]:
        reason = "required_slot_regression"
    elif (
        packer_metrics["displaced_high_confidence_count"]
        > source_set_metrics["displaced_high_confidence_count"]
        and packer_metrics["source_identity_count"]
        <= source_set_metrics["source_identity_count"]
        and packer_metrics.get("source_marker_count", 0)
        <= source_set_metrics.get("source_marker_count", 0)
        and packer_metrics.get("anchor_hit_count", 0)
        <= source_set_metrics.get("anchor_hit_count", 0)
    ):
        reason = "high_confidence_displacement_without_identity_gain"
    elif (
        packer_metrics["required_relation_bundle_count"]
        > source_set_metrics["required_relation_bundle_count"]
    ):
        decision = "packer_promoted"
        reason = "required_relation_bundle_improved"
    elif (
        packer_metrics["source_identity_count"]
        >= source_set_metrics["source_identity_count"] + 2
    ):
        decision = "packer_promoted"
        reason = "source_identity_count_improved_by_two"
    elif (
        packer_metrics["source_identity_count"]
        >= source_set_metrics["source_identity_count"] + 1
        and packer_metrics["source_group_count"] >= source_set_metrics["source_group_count"]
    ):
        decision = "packer_promoted"
        reason = "source_identity_count_improved"
    elif (
        packer_metrics["required_relation_bundle_count"]
        >= source_set_metrics["required_relation_bundle_count"]
        and packer_metrics["source_identity_count"] >= source_set_metrics["source_identity_count"]
        and packer_metrics["source_group_count"] >= source_set_metrics["source_group_count"]
        and packer_metrics.get("source_marker_count", 0)
        > source_set_metrics.get("source_marker_count", 0)
        and packer_metrics.get("anchor_hit_count", 0)
        > source_set_metrics.get("anchor_hit_count", 0)
    ):
        decision = "packer_promoted"
        reason = "source_marker_anchor_evidence_improved"

    selected_order = (
        packer_debug.get("ordered_original_ranks", [])
        if decision == "packer_promoted"
        else source_set_debug.get("ordered_original_ranks", [])
    )
    return {
        "enabled": True,
        "decision": decision,
        "reason": reason,
        "source_set_metrics": source_set_metrics,
        "packer_metrics": packer_metrics,
        "source_set_ordered_original_ranks": source_set_debug.get("ordered_original_ranks", []),
        "packer_ordered_original_ranks": packer_debug.get("ordered_original_ranks", []),
        "selected_ordered_original_ranks": selected_order,
        "used_gold": False,
    }


def _build_source_set_challenger(
    candidates: list[dict[str, Any]],
    bundles: list[BeamSourceSetBundle],
    coverage_by_index: dict[int, BeamCandidateCoverage],
    required_slots: set[str],
    answer_window: int,
) -> tuple[list[int], list[str]]:
    best_indexes: list[int] = []
    best_reasons: list[str] = []
    best_value = float("-inf")
    non_singletons = [bundle for bundle in bundles if bundle.bundle_type != "fallback_singleton"]

    for seed_bundle in non_singletons[:80]:
        selected: list[int] = []
        selected_set: set[int] = set()
        reasons: dict[int, str] = {}
        covered_slots: set[str] = set()
        source_identities: set[str] = set()
        source_groups: set[str] = set()

        def add(index: int, reason: str) -> None:
            if index in selected_set or len(selected) >= answer_window:
                return
            selected.append(index)
            selected_set.add(index)
            reasons[index] = reason
            coverage = coverage_by_index.get(index)
            if coverage:
                covered_slots.update(coverage.slot_ids)
            identity = _source_identity_key(candidates[index])
            if identity:
                source_identities.add(identity)
            group = _source_group_key(candidates[index])
            if group:
                source_groups.add(group)

        for index in seed_bundle.candidate_indexes:
            if index < len(candidates):
                add(index, f"challenger_seed:{seed_bundle.bundle_id}")

        while len(selected) < answer_window:
            best_next: tuple[float, int, str] | None = None
            for index, candidate in enumerate(candidates):
                if index in selected_set:
                    continue
                coverage = coverage_by_index.get(index)
                slot_ids = set(coverage.slot_ids) if coverage else set()
                marginal_slots = slot_ids - covered_slots
                identity = _source_identity_key(candidate)
                new_identity = bool(identity and identity not in source_identities)
                group = _source_group_key(candidate)
                same_source_group = bool(group and group in source_groups)
                group_known = bool(group)
                anchor_count = len((coverage.evidence_features.get("anchors") if coverage else []) or [])
                source_like = float(
                    (coverage.evidence_features.get("source_like_score") if coverage else 0.0) or 0.0
                )
                candidate_score = float(candidate.get("score", 0.0) or 0.0)
                value = (
                    100.0 * len(required_slots & marginal_slots)
                    + 20.0 * len(marginal_slots)
                    + 18.0 * int(same_source_group)
                    + 8.0 * int(new_identity and (same_source_group or not source_groups))
                    + 2.0 * min(anchor_count, 6)
                    + 3.0 * source_like
                    + (coverage.coverage_score if coverage else 0.0)
                    + (0.01 * candidate_score)
                    - 4.0 * int(bool(source_groups) and group_known and not same_source_group)
                    - (0.001 * index)
                )
                if best_next is None or value > best_next[0]:
                    reason = "challenger_marginal_coverage"
                    if new_identity:
                        reason = "challenger_marginal_source_identity"
                    best_next = (value, index, reason)
            if best_next is None:
                break
            _value, index, reason = best_next
            add(index, reason)

        if len(selected) < answer_window:
            for index in range(len(candidates)):
                if len(selected) >= answer_window:
                    break
                add(index, "challenger_score_fill")

        metrics = _window_metrics(
            selected,
            candidates,
            bundles,
            coverage_by_index,
            required_slots,
            set(),
        )
        value = (
            1000.0 * metrics["covered_required_slots"]
            + 100.0 * metrics["source_identity_count"]
            + 10.0 * seed_bundle.score
            - (0.01 * sum(selected))
        )
        if value > best_value:
            best_value = value
            best_indexes = selected
            best_reasons = [reasons.get(index, "") for index in selected]

    return best_indexes, best_reasons


def _challenger_beats_baseline(
    baseline: dict[str, Any],
    challenger: dict[str, Any],
) -> bool:
    if challenger["covered_required_slots"] < baseline["covered_required_slots"]:
        return False
    baseline_source_groups = int(baseline.get("source_group_count", 0) or 0)
    challenger_source_groups = int(challenger.get("source_group_count", 0) or 0)
    if (
        baseline_source_groups > 1
        and 0 < challenger_source_groups < baseline_source_groups
        and challenger["covered_required_slots"] == baseline["covered_required_slots"]
    ):
        return False
    if (
        challenger["required_relation_bundle_count"] > baseline["required_relation_bundle_count"]
        and challenger["source_identity_count"] > baseline["source_identity_count"]
    ):
        return True
    if (
        challenger["required_relation_bundle_count"] >= baseline["required_relation_bundle_count"]
        and challenger["source_identity_count"] >= max(2, baseline["source_identity_count"] + 1)
    ):
        return True
    if (
        challenger["source_identity_count"] > baseline["source_identity_count"]
        and challenger["best_required_bundle_score"] > baseline["best_required_bundle_score"]
    ):
        return True
    return False


def compile_beam_answer_context(
    candidates: list[dict[str, Any]],
    bundles: list[BeamSourceSetBundle],
    plan: BeamRetrievalPlan,
    return_limit: int,
    candidate_coverage: list[BeamCandidateCoverage] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile answer candidates from ranked source-set coverage."""
    answer_window = max(1, min(plan.answer_window, len(candidates)))
    return_limit = max(answer_window, min(return_limit, len(candidates)))
    baseline_indexes = list(range(answer_window))
    selected: list[int] = []
    selected_set: set[int] = set()
    selected_bundle_ids: list[str] = []
    selected_reasons: dict[int, str] = {}
    selected_trace: list[dict[str, Any]] = []
    fallback_reason = None

    non_singleton_exists = any(
        bundle.bundle_type != "fallback_singleton" for bundle in bundles
    )
    coverage_by_index = {
        coverage.candidate_index: coverage
        for coverage in (candidate_coverage or [])
        if coverage.candidate_index < len(candidates)
    }
    candidate_bundle_bonus: dict[int, tuple[float, str]] = {}
    bundles_by_id = {bundle.bundle_id: bundle for bundle in bundles}
    for bundle in bundles:
        if bundle.bundle_type == "fallback_singleton":
            continue
        for index in bundle.candidate_indexes:
            current = candidate_bundle_bonus.get(index, (0.0, ""))
            if bundle.score > current[0]:
                candidate_bundle_bonus[index] = (bundle.score, bundle.bundle_id)

    all_slots = {slot_id for coverage in coverage_by_index.values() for slot_id in coverage.slot_ids}
    required_slots = {
        slot_id
        for coverage in coverage_by_index.values()
        for slot_id in coverage.slot_ids
        if not slot_id.endswith("_context")
    }
    baseline_covered_slots = {
        slot_id
        for index in baseline_indexes
        for slot_id in (coverage_by_index.get(index) or BeamCandidateCoverage(index, (), 0.0, {})).slot_ids
    }
    covered_slots: set[str] = set()

    required_bundle_types = set(plan.required_relations)
    baseline_metrics = _window_metrics(
        baseline_indexes,
        candidates,
        bundles,
        coverage_by_index,
        required_slots,
        required_bundle_types,
    )
    baseline_source_sufficient = True
    if plan.question_type == "contradiction_resolution":
        baseline_source_sufficient = (
            baseline_metrics["required_relation_bundle_count"] > 0
            or (
                baseline_metrics["source_identity_count"] >= 2
                and baseline_metrics["source_group_count"] > 1
            )
        )

    if (
        required_slots
        and required_slots <= baseline_covered_slots
        and baseline_source_sufficient
    ):
        challenger_indexes, challenger_reason_labels = _build_source_set_challenger(
            candidates,
            bundles,
            coverage_by_index,
            required_slots,
            answer_window,
        )
        challenger_metrics = _window_metrics(
            challenger_indexes[:answer_window],
            candidates,
            bundles,
            coverage_by_index,
            required_slots,
            required_bundle_types,
        )
        if challenger_indexes and _challenger_beats_baseline(baseline_metrics, challenger_metrics):
            selected = challenger_indexes[:answer_window]
            selected_set = set(selected)
            ordered_indexes = selected + [
                idx for idx in range(len(candidates)) if idx not in selected_set
            ]
            reranked = [candidates[index] for index in ordered_indexes[:return_limit]]
            selected_reasons_payload = [
                {
                    **_candidate_trace_identity(candidates[index]),
                    "from_rank": index + 1,
                    "to_rank": new_index + 1,
                    "reason": challenger_reason_labels[new_index]
                    if new_index < len(challenger_reason_labels)
                    else "source_set_challenger",
                    "slot_ids": list(
                        (
                            coverage_by_index.get(index)
                            or BeamCandidateCoverage(index, (), 0.0, {})
                        ).slot_ids
                    ),
                }
                for new_index, index in enumerate(selected)
            ]
            compiler_trace = BeamCompilerTrace(
                selected=tuple(
                    {
                        **_candidate_trace_identity(candidates[index]),
                        "from_rank": index + 1,
                        "reason": selected_reasons_payload[new_index]["reason"],
                        "marginal_slots": [],
                        "covered_slots": challenger_metrics["covered_slots"],
                    }
                    for new_index, index in enumerate(selected)
                ),
                dropped=(),
                unresolved_slots=(),
                category_hints=("SOURCE_SET_CHALLENGER_PROMOTED",),
            )
            debug = {
                "selected_bundle_ids": [],
                "selected_reasons": selected_reasons_payload,
                "ordered_original_ranks": [index + 1 for index in ordered_indexes[:return_limit]],
                "fallback_reason": None,
                "compiler_trace": asdict(compiler_trace),
                "unresolved_slots": [],
                "category_hints": ["SOURCE_SET_CHALLENGER_PROMOTED"],
                "baseline_top_ranks": [index + 1 for index in baseline_indexes],
                "compiled_top_ranks": [index + 1 for index in ordered_indexes[:answer_window]],
                "displaced_baseline_ranks": [
                    index + 1 for index in baseline_indexes if index not in selected_set
                ],
                "displaced_high_confidence_count": sum(
                    1
                    for index in baseline_indexes
                    if index not in selected_set
                    and float(candidates[index].get("score", 0.0) or 0.0) >= 0.7
                ),
                "compiler_passthru_reason": None,
                "slot_overcoverage_candidates": [
                    index + 1
                    for index, coverage in coverage_by_index.items()
                    if len(set(coverage.slot_ids) & required_slots) == len(required_slots)
                    and index not in baseline_indexes
                ],
                "non_regression_guard_triggered": False,
                "challenger_metrics": {
                    "baseline": baseline_metrics,
                    "challenger": challenger_metrics,
                    "decision": "promoted",
                },
            }
            return reranked, debug

        ordered_indexes = baseline_indexes + [
            idx for idx in range(len(candidates)) if idx not in set(baseline_indexes)
        ]
        reranked = [candidates[index] for index in ordered_indexes[:return_limit]]
        compiler_trace = BeamCompilerTrace(
            selected=tuple(
                {
                    **_candidate_trace_identity(candidates[index]),
                    "from_rank": index + 1,
                    "reason": "baseline_required_slot_coverage",
                    "marginal_slots": [],
                    "covered_slots": sorted(baseline_covered_slots),
                }
                for index in baseline_indexes
            ),
            dropped=(),
            unresolved_slots=(),
            category_hints=(BASELINE_PASSTHRU_REASON,),
        )
        debug = {
            "selected_bundle_ids": [],
            "selected_reasons": [
                {
                    **_candidate_trace_identity(candidates[index]),
                    "from_rank": index + 1,
                    "to_rank": index + 1,
                    "reason": "baseline_required_slot_coverage",
                    "slot_ids": list(
                        (coverage_by_index.get(index) or BeamCandidateCoverage(index, (), 0.0, {})).slot_ids
                    ),
                }
                for index in baseline_indexes
            ],
            "ordered_original_ranks": [index + 1 for index in ordered_indexes[:return_limit]],
            "fallback_reason": None,
            "compiler_trace": asdict(compiler_trace),
            "unresolved_slots": [],
            "category_hints": [BASELINE_PASSTHRU_REASON],
            "baseline_top_ranks": [index + 1 for index in baseline_indexes],
            "compiled_top_ranks": [index + 1 for index in ordered_indexes[:answer_window]],
            "displaced_baseline_ranks": [],
            "displaced_high_confidence_count": 0,
            "compiler_passthru_reason": BASELINE_PASSTHRU_REASON,
            "slot_overcoverage_candidates": [
                index + 1
                for index, coverage in coverage_by_index.items()
                if len(set(coverage.slot_ids) & required_slots) == len(required_slots)
                and index not in baseline_indexes
            ],
            "non_regression_guard_triggered": True,
            "challenger_metrics": {
                "baseline": baseline_metrics,
                "challenger": challenger_metrics,
                "decision": "baseline_preserved",
            },
        }
        return reranked, debug

    for bundle in bundles:
        if len(selected) >= answer_window:
            break
        if bundle.bundle_type == "fallback_singleton":
            continue
        for index in bundle.candidate_indexes:
            if len(selected) >= answer_window or index in selected_set:
                continue
            coverage = coverage_by_index.get(index)
            if not coverage or not coverage.slot_ids:
                continue
            slot_ids = set(coverage.slot_ids)
            marginal_slots = slot_ids - covered_slots
            selected.append(index)
            selected_set.add(index)
            covered_slots |= slot_ids
            selected_reasons[index] = f"bundle_seed:{bundle.bundle_id}"
            if bundle.bundle_id not in selected_bundle_ids:
                selected_bundle_ids.append(bundle.bundle_id)
            selected_trace.append(
                {
                    **_candidate_trace_identity(candidates[index]),
                    "from_rank": index + 1,
                    "reason": f"bundle_seed:{bundle.bundle_id}",
                    "marginal_slots": sorted(marginal_slots),
                    "covered_slots": sorted(covered_slots),
                }
            )

    while len(selected) < answer_window:
        best: tuple[float, int, set[str], str] | None = None
        for index in range(len(candidates)):
            if index in selected_set:
                continue
            coverage = coverage_by_index.get(index)
            slot_ids = set(coverage.slot_ids) if coverage else set()
            marginal_slots = slot_ids - covered_slots
            if not marginal_slots:
                continue
            bundle_score, bundle_id = candidate_bundle_bonus.get(index, (0.0, ""))
            candidate_score = float(candidates[index].get("score", 0.0) or 0.0)
            value = (
                100.0 * len(required_slots & marginal_slots)
                + 10.0 * len(marginal_slots)
                + (coverage.coverage_score if coverage else 0.0)
                + bundle_score
                + (0.01 * candidate_score)
            )
            if best is None or (value, -index) > (best[0], -best[1]):
                reason = "marginal_slot_coverage"
                if bundle_id:
                    reason = f"marginal_slot_coverage:{bundle_id}"
                best = (value, index, marginal_slots, reason)
        if best is None:
            break
        _value, index, marginal_slots, reason = best
        selected.append(index)
        selected_set.add(index)
        covered_slots |= marginal_slots
        selected_reasons[index] = reason
        bundle_id = candidate_bundle_bonus.get(index, (0.0, ""))[1]
        if bundle_id and bundle_id not in selected_bundle_ids:
            selected_bundle_ids.append(bundle_id)
        selected_trace.append(
            {
                **_candidate_trace_identity(candidates[index]),
                "from_rank": index + 1,
                "reason": reason,
                "marginal_slots": sorted(marginal_slots),
                "covered_slots": sorted(covered_slots),
            }
        )
        bundle = bundles_by_id.get(bundle_id)
        if bundle:
            for member_index in bundle.candidate_indexes:
                if len(selected) >= answer_window or member_index in selected_set:
                    continue
                member_coverage = coverage_by_index.get(member_index)
                member_slots = set(member_coverage.slot_ids) if member_coverage else set()
                member_marginal_slots = member_slots - covered_slots
                selected.append(member_index)
                selected_set.add(member_index)
                covered_slots |= member_slots
                selected_reasons[member_index] = f"bundle_member:{bundle.bundle_id}"
                selected_trace.append(
                    {
                        **_candidate_trace_identity(candidates[member_index]),
                        "from_rank": member_index + 1,
                        "reason": f"bundle_member:{bundle.bundle_id}",
                        "marginal_slots": sorted(member_marginal_slots),
                        "covered_slots": sorted(covered_slots),
                    }
                )

    if not selected or not any(
        bundles_by_id.bundle_id in selected_bundle_ids
        and bundles_by_id.bundle_type != "fallback_singleton"
        for bundles_by_id in bundles
    ) and not covered_slots:
        fallback_reason = "NO_BUNDLE_FORMED_FALLBACK"
        selected = []
        selected_set = set()
        selected_reasons = {}
        selected_trace = []
        covered_slots = set()

    for bundle in bundles:
        if len(selected) >= answer_window:
            break
        if bundle.bundle_type == "fallback_singleton":
            continue
        for index in bundle.candidate_indexes:
            if len(selected) >= answer_window:
                break
            if index in selected_set:
                continue
            coverage = coverage_by_index.get(index)
            if not coverage or not coverage.slot_ids:
                continue
            selected.append(index)
            selected_set.add(index)
            selected_reasons[index] = f"bundle_context_fill:{bundle.bundle_id}"

    for index in range(len(candidates)):
        if len(selected) >= answer_window:
            break
        if index not in selected_set:
            selected.append(index)
            selected_set.add(index)
            selected_reasons.setdefault(index, "score_order_fill")

    ordered_indexes = selected + [idx for idx in range(len(candidates)) if idx not in selected_set]
    reranked = [candidates[index] for index in ordered_indexes[:return_limit]]
    compiled_top_set = set(ordered_indexes[:answer_window])
    displaced_baseline_ranks = [
        index + 1 for index in baseline_indexes if index not in compiled_top_set
    ]
    selected_reasons_payload = [
        {
            **_candidate_trace_identity(candidates[index]),
            "from_rank": index + 1,
            "to_rank": new_index + 1,
            "reason": selected_reasons.get(index, ""),
            "slot_ids": list((coverage_by_index.get(index) or BeamCandidateCoverage(index, (), 0.0, {})).slot_ids),
        }
        for new_index, index in enumerate(selected)
    ]
    dropped_payload = [
        {
            **_candidate_trace_identity(candidates[index]),
            "from_rank": index + 1,
            "slot_ids": list(coverage.slot_ids),
            "reason": "lower_marginal_coverage" if coverage.slot_ids else "no_slot_match",
        }
        for index, coverage in sorted(
            coverage_by_index.items(),
            key=lambda item: (-item[1].coverage_score, item[0]),
        )
        if index not in selected_set
    ][:12]
    unresolved_slots = tuple(sorted((required_slots or all_slots) - covered_slots))
    category_hints: list[str] = []
    if fallback_reason:
        category_hints.append("ASSEMBLER_NO_BUNDLE_FALLBACK")
    if unresolved_slots:
        category_hints.append("SOURCE_SET_INCOMPLETE")
    if plan.question_type == "event_ordering" and unresolved_slots:
        category_hints.append("RECALL_DEBT:event_chain_missing")
    if not all_slots:
        category_hints.append("RECALL_DEBT:no_slot_candidates")
    compiler_trace = BeamCompilerTrace(
        selected=tuple(selected_trace),
        dropped=tuple(dropped_payload),
        unresolved_slots=unresolved_slots,
        category_hints=tuple(dict.fromkeys(category_hints)),
    )
    debug = {
        "selected_bundle_ids": selected_bundle_ids,
        "selected_reasons": selected_reasons_payload,
        "ordered_original_ranks": [index + 1 for index in ordered_indexes[:return_limit]],
        "fallback_reason": fallback_reason,
        "compiler_trace": asdict(compiler_trace),
        "unresolved_slots": list(unresolved_slots),
        "category_hints": list(compiler_trace.category_hints),
        "baseline_top_ranks": [index + 1 for index in baseline_indexes],
        "compiled_top_ranks": [index + 1 for index in ordered_indexes[:answer_window]],
        "displaced_baseline_ranks": displaced_baseline_ranks,
        "displaced_high_confidence_count": sum(
            1
            for rank in displaced_baseline_ranks
            if float(candidates[rank - 1].get("score", 0.0) or 0.0) >= 0.7
        ),
        "compiler_passthru_reason": None,
        "slot_overcoverage_candidates": [
            index + 1
            for index, coverage in coverage_by_index.items()
            if len(set(coverage.slot_ids) & required_slots) == len(required_slots)
        ],
        "non_regression_guard_triggered": False,
    }
    return reranked, debug


def assemble_beam_source_set_context(
    candidates: list[dict[str, Any]],
    query: str,
    question_type: str,
    answer_window: int,
    return_limit: int,
    facets: list[tuple[str, str]] | tuple[tuple[str, str], ...] | None = None,
    max_grouping_candidates: int = MAX_GROUPING_CANDIDATES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Plan, group, and compile BEAM answer context from source-set bundles."""
    started = time.perf_counter()
    if not candidates:
        return [], {
            "enabled": True,
            "question_type": question_type,
            "candidate_count": 0,
            "answer_window": 0,
            "return_limit": 0,
            "max_grouping_candidates": max_grouping_candidates,
            "fallback_reason": "NO_CANDIDATES",
            "ordered_original_ranks": [],
            "selected_reasons": [],
            "high_water_recovery_reconciliation": None,
            "elapsed_ms": 0.0,
        }

    plan = build_beam_retrieval_plan(query, question_type, answer_window, facets=facets)
    query_anchors = extract_query_anchors(query)
    slots = build_evidence_slots(plan, query_anchors)
    atoms = extract_evidence_atoms(
        candidates,
        query,
        max_grouping_candidates=max_grouping_candidates,
    )
    candidate_coverage = compute_all_candidate_coverage(atoms, slots)
    bundles = build_beam_source_set_bundles(candidates, atoms, plan)
    reranked, compiler_debug = compile_beam_answer_context(
        candidates,
        bundles,
        plan,
        return_limit,
        candidate_coverage=candidate_coverage,
    )
    high_water_recovery_reconciliation: dict[str, Any] | None = None
    high_water_ordered_ranks, high_water_recovery_reconciliation = _select_high_water_factual_candidates(
        candidates,
        list(compiler_debug["ordered_original_ranks"]),
        query,
        question_type,
        max(1, min(answer_window, len(candidates))),
        max(1, min(return_limit, len(candidates))),
    )
    if high_water_recovery_reconciliation.get("inserted_source_keys"):
        selected_ranks = high_water_ordered_ranks[: max(1, min(answer_window, len(candidates)))]
        selected_rank_set = set(selected_ranks)
        reason_by_rank = {
            int(reason.get("from_rank", 0) or 0): reason
            for reason in compiler_debug["selected_reasons"]
        }
        inserted_keys = set(high_water_recovery_reconciliation.get("inserted_source_keys") or [])
        compiler_debug["ordered_original_ranks"] = high_water_ordered_ranks
        compiler_debug["compiled_top_ranks"] = selected_ranks
        compiler_debug["displaced_baseline_ranks"] = [
            rank for rank in compiler_debug["baseline_top_ranks"] if rank not in selected_rank_set
        ]
        compiler_debug["displaced_high_confidence_count"] = sum(
            1
            for rank in compiler_debug["displaced_baseline_ranks"]
            if float(candidates[rank - 1].get("score", 0.0) or 0.0) >= 0.7
        )
        compiler_debug["compiler_passthru_reason"] = None
        compiler_debug["selected_reasons"] = [
            {
                **_candidate_trace_identity(candidates[rank - 1]),
                "from_rank": rank,
                "to_rank": new_index,
                "reason": HIGH_WATER_FACTUAL_REASON
                if _candidate_recovery_key(candidates[rank - 1]) in inserted_keys
                else reason_by_rank.get(rank, {}).get("reason", "score_order_fill"),
                "slot_ids": reason_by_rank.get(rank, {}).get("slot_ids", []),
            }
            for new_index, rank in enumerate(selected_ranks, start=1)
        ]
        category_hints = list(compiler_debug.get("category_hints") or [])
        category_hints.append("HIGH_WATER_FACTUAL_RECOVERED")
        compiler_debug["category_hints"] = list(dict.fromkeys(category_hints))
        reranked = [candidates[rank - 1] for rank in high_water_ordered_ranks if 1 <= rank <= len(candidates)]
    coverage_by_index = {
        coverage.candidate_index: coverage
        for coverage in candidate_coverage
        if coverage.candidate_index < len(candidates)
    }
    support_pack_ledger = build_beam_source_set_support_pack_ledger(
        candidates,
        compiler_debug["baseline_top_ranks"],
        compiler_debug["compiled_top_ranks"],
        max(1, min(answer_window, len(candidates))),
        coverage_by_index,
        compiler_debug["selected_reasons"],
        compiler_debug["category_hints"],
    )
    bundle_counts: dict[str, int] = {}
    for bundle in bundles:
        bundle_counts[bundle.bundle_type] = bundle_counts.get(bundle.bundle_type, 0) + 1
    top_bundles = [
        {
            "bundle_id": bundle.bundle_id,
            "bundle_type": bundle.bundle_type,
            "candidate_ranks": [idx + 1 for idx in bundle.candidate_indexes],
            "score": bundle.score,
            "coverage_features": bundle.coverage_features,
        }
        for bundle in bundles[:12]
    ]
    debug = {
        "enabled": True,
        "question_type": question_type,
        "candidate_count": len(candidates),
        "answer_window": max(1, min(answer_window, len(candidates))),
        "return_limit": max(1, min(return_limit, len(candidates))),
        "max_grouping_candidates": max_grouping_candidates,
        "plan": asdict(plan),
        "coverage_plan": {
            "slots": [asdict(slot) for slot in slots],
            "required_slot_count": sum(1 for slot in slots if slot.required),
        },
        "atom_summary": {
            "count": len(atoms),
            "dated": sum(1 for atom in atoms if atom.dates),
            "anchored": sum(1 for atom in atoms if atom.anchors),
            "source_like_mean": round(
                sum(atom.source_like_score for atom in atoms) / max(1, len(atoms)),
                4,
            ),
        },
        "bundle_summary": {
            "count": len(bundles),
            "by_type": dict(sorted(bundle_counts.items())),
            "top_bundles": top_bundles,
        },
        "compiler_summary": {
            "selected_bundle_ids": compiler_debug["selected_bundle_ids"],
            "fallback_reason": compiler_debug["fallback_reason"],
        },
        "coverage_summary": {
            "covered_slot_count": len(
                {
                    slot_id
                    for reason in compiler_debug["selected_reasons"]
                    for slot_id in reason.get("slot_ids", [])
                }
            ),
            "unresolved_slot_count": len(compiler_debug["unresolved_slots"]),
            "candidate_coverage_count": sum(
                1 for coverage in candidate_coverage if coverage.slot_ids
            ),
        },
        "compiler_trace": compiler_debug["compiler_trace"],
        "source_set_support_pack_ledger": support_pack_ledger,
        "unresolved_slots": compiler_debug["unresolved_slots"],
        "category_hints": compiler_debug["category_hints"],
        "fallback_reason": compiler_debug["fallback_reason"],
        "selected_reasons": compiler_debug["selected_reasons"],
        "ordered_original_ranks": compiler_debug["ordered_original_ranks"],
        "baseline_top_ranks": compiler_debug["baseline_top_ranks"],
        "compiled_top_ranks": compiler_debug["compiled_top_ranks"],
        "displaced_baseline_ranks": compiler_debug["displaced_baseline_ranks"],
        "displaced_high_confidence_count": compiler_debug["displaced_high_confidence_count"],
        "compiler_passthru_reason": compiler_debug["compiler_passthru_reason"],
        "slot_overcoverage_candidates": compiler_debug["slot_overcoverage_candidates"],
        "non_regression_guard_triggered": compiler_debug["non_regression_guard_triggered"],
        "high_water_recovery_reconciliation": high_water_recovery_reconciliation,
        "challenger_metrics": compiler_debug.get("challenger_metrics"),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
    }
    return reranked, debug

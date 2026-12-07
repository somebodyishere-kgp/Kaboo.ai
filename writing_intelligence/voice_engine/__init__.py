"""
Streamlined Personal Voice Engine.

Replaces bloated multi-version rule stacks with the empirically strongest core:
1. VoiceStore: real writing samples, empirical rhythm stats, and verified personal anchors.
2. ExemplarRetriever: diverse, register-matched verbatim passages for genuine in-context voice transfer.
3. VoiceBriefBuilder: clean writing brief without rigid headings or forced closing templates.
4. HygieneAuditor: honest, non-circular factual/tell checks (no fake human-likelihood scores).
"""

from writing_intelligence.voice_engine.ai_detector import (
    AIDetectionReport,
    AIDetector,
    SentenceDetection,
    SpanDetection,
)
from writing_intelligence.voice_engine.entropy_rewriter import (
    EntropyRewriter,
    EntropyRewriteReport,
    FactLockResult,
    FactLockVerifier,
    SentenceEdit,
    build_anti_curvature_processor,
)
from writing_intelligence.voice_engine.exemplar_retriever import (
    ExemplarRetriever,
    RetrievedExemplar,
)
from writing_intelligence.voice_engine.hygiene_auditor import (
    HygieneAuditor,
    HygieneIssue,
    HygieneReport,
)
from writing_intelligence.voice_engine.quality_metrics import (
    QualityEvaluator,
    RewriteQualityReport,
)
from writing_intelligence.voice_engine.quality_metrics_v2 import (
    QualityEvaluatorV2,
    RewriteQualityReportV2,
)
from writing_intelligence.voice_engine.stages import (
    CandidateGenerator,
    CandidateSelector,
    StagePlan,
    StructuralPreparer,
)
from writing_intelligence.voice_engine.voice_brief import VoiceBriefBuilder
from writing_intelligence.voice_engine.voice_store import (
    PersonalAnchors,
    VoiceRecord,
    VoiceStore,
)

__all__ = [
    "PersonalAnchors",
    "VoiceRecord",
    "VoiceStore",
    "RetrievedExemplar",
    "ExemplarRetriever",
    "VoiceBriefBuilder",
    "HygieneIssue",
    "HygieneReport",
    "HygieneAuditor",
]

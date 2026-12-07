"""Writing Intelligence — Ingestion Data Schemas."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class ContextType(str, Enum):
    CASUAL_CHAT = "casual_chat"
    PROFESSIONAL_EMAIL = "professional_email"
    TECHNICAL_DOC = "technical_doc"
    ESSAY_OR_BLOG = "essay_or_blog"
    SOCIAL_MEDIA = "social_media"
    CREATIVE = "creative"
    GENERAL = "general"


@dataclass
class DocumentMetadata:
    created_at: Optional[datetime] = None
    language: str = "en"
    source: str = "direct_input"
    word_count: int = 0
    char_count: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Document:
    doc_id: str
    author_id: str
    text: str
    context: ContextType = ContextType.GENERAL
    topic: str = "general"
    metadata: DocumentMetadata = field(default_factory=DocumentMetadata)

    def __post_init__(self):
        if not self.metadata.char_count:
            self.metadata.char_count = len(self.text)
        if not self.metadata.word_count:
            self.metadata.word_count = len(self.text.split())
        if not self.metadata.created_at:
            self.metadata.created_at = datetime.now(timezone.utc)

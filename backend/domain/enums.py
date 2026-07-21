"""Controlled vocabulary used by structured experiment records."""

from enum import StrEnum


class ComponentRole(StrEnum):
    """Allowed formulation component roles."""

    POLYOL = "polyol"
    DIISOCYANATE = "diisocyanate"
    INTERNAL_EMULSIFIER = "internal_emulsifier"
    CHAIN_EXTENDER = "chain_extender"
    NEUTRALIZER = "neutralizer"
    CROSSLINKER = "crosslinker"
    THICKENER = "thickener"
    SURFACTANT = "surfactant"
    CATALYST = "catalyst"
    ADDITIVE = "additive"
    WATER = "water"
    OTHER = "other"


class DataQualityStatus(StrEnum):
    """High-level validation state retained with an experiment."""

    VALID = "valid"
    WARNING = "warning"
    ERROR = "error"


class QueryRoute(StrEnum):
    """Supported deterministic assistant routes."""

    STRUCTURED_DATA = "structured_data"
    LITERATURE_RAG = "literature_rag"
    MIXED_ANALYSIS = "mixed_analysis"
    OUT_OF_SCOPE = "out_of_scope"

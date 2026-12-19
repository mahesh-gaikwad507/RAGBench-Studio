class IngestionError(Exception):
    """Base class for ingestion failures."""


class ValidationError(IngestionError):
    """Upload rejected before parsing (type, size, content mismatch)."""


class UnreadableDocument(IngestionError):
    """File passed validation but could not be parsed (corrupt, encrypted)."""

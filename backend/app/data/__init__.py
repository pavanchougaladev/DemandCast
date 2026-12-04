"""Dataset adapters for DemandCast AI.

The rest of the application consumes one canonical long-format table:
one row per store / SKU / day.  The adapters in this package convert
external retail datasets (M5, Favorita, UCI) into that schema and write a
sidecar manifest describing provenance and every derived field.
"""

from .schema import (CANONICAL_COLUMNS, DERIVED_FIELD_NOTES,
                     DatasetValidationError, read_dataset, validate_dataset,
                     write_dataset)

__all__ = [
    "CANONICAL_COLUMNS",
    "DERIVED_FIELD_NOTES",
    "DatasetValidationError",
    "read_dataset",
    "validate_dataset",
    "write_dataset",
]

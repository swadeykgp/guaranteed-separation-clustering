"""Guaranteed-Separation Clustering for robust patch-codebook inference."""

from .api import GSCImagePurifier
from .certificates import CertificateResult, certify, patch_margins
from .codebook import CodebookReport, GuaranteedSeparationCodebook
from .purifier import (
    GSCPreprocessor,
    extract_patches_flat,
    gsc_purify,
    gsc_purify_straight_through,
    reconstruct_from_flat,
)

__all__ = [
    "GSCImagePurifier",
    "GuaranteedSeparationCodebook",
    "CodebookReport",
    "GSCPreprocessor",
    "CertificateResult",
    "extract_patches_flat",
    "reconstruct_from_flat",
    "gsc_purify",
    "gsc_purify_straight_through",
    "patch_margins",
    "certify",
]

__version__ = "0.1.0"

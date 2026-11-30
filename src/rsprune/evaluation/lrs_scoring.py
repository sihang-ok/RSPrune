"""LRS-VQA lowercase exact matching and WordNet path-similarity scoring.

Decoded model text is stripped before evaluation. WordNet is prepared
explicitly; inference never downloads language resources.
"""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Any


ANSWER_PROTOCOL = "lrs_wordnet_path_similarity_gt_0_8"
WORDNET_THRESHOLD = 0.8
_WORDNET = None


def prepare_lrs_scoring(data_root: str | Path | None = None) -> dict[str, str]:
    """Load installed English WordNet before expensive model initialization.

    Corpus lookup includes the dataset's ``nltk_data`` directory, a project
    cache, NLTK's usual locations, and optional ``RSPRUNE_NLTK_DATA`` locations.
    Exporting the chosen search paths also makes them available to spawned
    inference workers. Missing dependencies/resources are reported explicitly.
    """
    global _WORDNET
    try:
        import nltk
        from nltk.corpus import wordnet
    except ImportError as exc:
        raise RuntimeError(
            "LRS-VQA scoring requires nltk and the English WordNet corpus. "
            "Install nltk and configure NLTK_DATA before running evaluation."
        ) from exc

    candidates = []
    if data_root is not None:
        root = Path(data_root).expanduser()
        if root.is_file():
            root = root.parent
        candidates.append(str(root / "nltk_data"))
    candidates.extend(
        value for value in os.environ.get("RSPRUNE_NLTK_DATA", "").split(os.pathsep) if value
    )
    candidates.append(str(Path(__file__).resolve().parents[1] / ".cache" / "nltk_data"))
    for directory in reversed(candidates):
        directory = str(Path(directory).expanduser())
        if directory not in nltk.data.path:
            nltk.data.path.insert(0, directory)
    inherited = [value for value in os.environ.get("NLTK_DATA", "").split(os.pathsep) if value]
    exported = list(dict.fromkeys([*candidates, *inherited]))
    os.environ["NLTK_DATA"] = os.pathsep.join(exported)
    if _WORDNET is None:
        try:
            wordnet.ensure_loaded()
            wordnet.synsets("car")
        except LookupError as exc:
            raise RuntimeError(
                "LRS-VQA scoring requires the English WordNet corpus. "
                "Place wordnet.zip under DATA_ROOT/nltk_data/corpora/ or configure "
                "NLTK_DATA. Resources are not downloaded during inference."
            ) from exc
        _WORDNET = wordnet
        _synsets.cache_clear()
        _wordnet_match.cache_clear()
    return {
        "answer_protocol": ANSWER_PROTOCOL,
        "wordnet_version": str(_WORDNET.get_version()),
    }


@lru_cache(maxsize=8192)
def _synsets(word: str):
    if _WORDNET is None:
        prepare_lrs_scoring()
    return tuple(_WORDNET.synsets(word))


@lru_cache(maxsize=65536)
def _wordnet_match(ground_truth: str, prediction: str) -> bool:
    for left in _synsets(ground_truth):
        for right in _synsets(prediction):
            similarity = left.path_similarity(right)
            if similarity is not None and similarity > WORDNET_THRESHOLD:
                return True
    return False


def score_lrs_prediction(gt: Any, prediction: Any) -> tuple[str, bool, dict[str, Any]]:
    """Apply the released protocol without MCQ extraction or text relaxation."""
    if not isinstance(gt, str) or not gt.strip():
        raise ValueError("LRS-VQA ground truth must be a nonempty short-answer string")
    canonical = str(prediction if prediction is not None else "").strip().lower()
    truth = gt.lower()
    exact = bool(canonical) and truth == canonical
    synonym = bool(canonical) and not exact and _wordnet_match(truth, canonical)
    hit = exact or synonym
    return (
        canonical,
        hit,
        {
            "status": "correct" if hit else "incorrect",
            "answer_parse_valid": bool(canonical),
            "answer_protocol": ANSWER_PROTOCOL,
            "match_kind": "exact" if exact else "wordnet_synonym" if synonym else "none",
            "exact_match": exact,
            "wordnet_similarity_threshold": WORDNET_THRESHOLD,
        },
    )


__all__ = ["ANSWER_PROTOCOL", "prepare_lrs_scoring", "score_lrs_prediction"]

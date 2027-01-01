"""Spanish syllabification for lyric timing. No extra models."""
from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", re.UNICODE)
_VOWELS = set("aeiouáéíóúü")
_ACCENTED_WEAK = set("íú")
_STRONG = set("aeoáéó")
_WEAK = set("iuü")
_ONSETS = {
    "pr",
    "br",
    "tr",
    "dr",
    "cr",
    "gr",
    "fr",
    "pl",
    "bl",
    "cl",
    "gl",
    "fl",
    "kr",
}
_DIGRAPHS = ("ch", "ll", "rr", "qu", "gu")


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def _is_vowel(char: str) -> bool:
    return char.lower() in _VOWELS


def _nuclei(word: str) -> list[tuple[int, int]]:
    """Return inclusive vowel-group spans that form syllable nuclei."""
    lower = word.lower()
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(lower)
    while i < n:
        if not _is_vowel(lower[i]):
            i += 1
            continue
        start = i
        i += 1
        while i < n and _is_vowel(lower[i]):
            prev = lower[i - 1]
            cur = lower[i]
            if prev in _STRONG and cur in _STRONG:
                break
            if prev in _ACCENTED_WEAK or cur in _ACCENTED_WEAK:
                if prev != cur:
                    break
            i += 1
        spans.append((start, i - 1))
    return spans


def _split_consonants(cluster: str) -> tuple[str, str]:
    if not cluster:
        return "", ""
    lower = cluster.lower()
    if len(cluster) == 1:
        return "", cluster
    if lower[-2:] in _DIGRAPHS or lower[-2:] in _ONSETS:
        return cluster[:-2], cluster[-2:]
    if lower[-1] in "lr" and lower[-2] not in "lr":
        return cluster[:-2], cluster[-2:]
    return cluster[:-1], cluster[-1]


def syllabify_word(word: str) -> list[str]:
    raw = _fold(word).strip()
    letters = "".join(ch for ch in raw if ch.isalpha())
    if not letters:
        return []
    nuclei = _nuclei(letters)
    if not nuclei:
        return [letters]
    syllables: list[str] = []
    cursor = 0
    for index, (start, end) in enumerate(nuclei):
        if index == 0:
            onset = letters[cursor:start]
        else:
            cluster = letters[cursor:start]
            _coda, onset = _split_consonants(cluster)
            if syllables:
                syllables[-1] = syllables[-1] + _coda
        piece = onset + letters[start : end + 1]
        syllables.append(piece)
        cursor = end + 1
    if cursor < len(letters) and syllables:
        syllables[-1] = syllables[-1] + letters[cursor:]
    return [item for item in syllables if item]


def words_in(text: str) -> list[str]:
    return _WORD.findall(_fold(text))


def syllabify_line(text: str) -> list[str]:
    out: list[str] = []
    for word in words_in(text):
        parts = syllabify_word(word)
        out.extend(parts or [word])
    return out


def syllable_count(text: str) -> int:
    return max(1, len(syllabify_line(text)))

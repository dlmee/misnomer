"""Prepare English model replies for scoring (no deps).

Save the raw reply separately. Normalize token-limit finish reasons to "length"
at the provider boundary. Other finish reasons leave the scoring text intact.
"""

import re
from collections.abc import Iterator
from typing import Literal, TypedDict

# Recognize unordered and numbered list markers (including bare cutoff markers).
_LIST_MARKER = re.compile(r"^[ \t]*(?:[-+*]|\d+[.)])(?:[ \t]+|$)")
# Mask internal periods in common titles and abbreviations before finding boundaries.
_ABBREVIATION = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|e\.g|i\.e)\."
    r"|\b(?:No|Vol|Fig)\.(?=[ \t]+\d)",
    re.IGNORECASE,
)
# Mask the final period of an initialism when text follows, as in "U.S. Senate".
_INITIALISM = re.compile(r"\b(?:[A-Z]\.){2,}(?=\s+\S)")
# Accept terminal punctuation with optional closing quotes, brackets, or Markdown.
_SENTENCE_END = re.compile(r"""[.!?]+["'”’»*_)\]~]*(?=\s|$)""")


# Scoring copy states: unchanged, cut off with usable text, or cut off with none.
TrimStatus = Literal["unchanged", "cutoff", "cutoff_no_complete_sentence"]


class ScoringCopy(TypedDict):
    """Derived scoring text, trim outcome, and count of recognized complete units."""

    text: str
    status: TrimStatus
    unit_count: int


def _blocks(reply: str) -> Iterator[tuple[int, int, bool]]:
    """Yield text offsets for paragraphs and individual Markdown list items."""
    block = None
    offset = 0
    for raw_line in reply.splitlines(keepends=True):
        line = raw_line.rstrip()
        marker = _LIST_MARKER.match(line)
        if block is not None and (not line or marker):
            yield block
            block = None
        if line:
            end = offset + len(line)
            if block is None:
                start = offset + (marker.end() if marker else 0)
                block = (start, end, marker is not None)
            else:
                block = (block[0], end, block[2])
        offset += len(raw_line)
    if block is not None:
        yield block


def _mask_periods(match: re.Match[str]) -> str:
    """Hide abbreviation periods from the boundary search without shifting offsets.

    Replace each matched period with a middle dot in the working copy.
    The one-for-one replacement preserves offsets into the original reply.
    """
    return match[0].replace(".", "·")


def scoring_copy(reply: str, finish_reason: str | None) -> ScoringCopy:
    """Keep complete units through the last safe boundary on a token cutoff.

    Each list item can contain several sentences. Its final unpunctuated text
    counts if a later block establishes the boundary or the generation stopped
    normally. An empty list marker never counts.
    """
    cutoff = finish_reason == "length"
    raw_end = len(reply.rstrip())
    last_complete_end = 0
    unit_count = 0
    scanned = 0
    open_parentheses = 0

    # Find sentence boundaries within each paragraph or list item.
    for start, end, bullet in _blocks(reply):
        text = _ABBREVIATION.sub(_mask_periods, reply[start:end])
        text = _INITIALISM.sub(_mask_periods, text)
        boundaries = [start + match.end() for match in _SENTENCE_END.finditer(text)]
        closed_bullet = bullet and bool(text.strip()) and (end < raw_end or not cutoff)
        if closed_bullet and (not boundaries or boundaries[-1] != end):
            boundaries.append(end)

        for boundary in boundaries:
            for character in reply[scanned:boundary]:
                if character == "(":
                    open_parentheses += 1
                elif character == ")" and open_parentheses:
                    open_parentheses -= 1
            scanned = boundary
            if open_parentheses == 0:
                last_complete_end = boundary
                unit_count += 1

    status: TrimStatus = "unchanged"
    if cutoff:
        status = "cutoff" if last_complete_end else "cutoff_no_complete_sentence"

    return {
        "text": reply[:last_complete_end] if cutoff else reply,
        "status": status,
        "unit_count": unit_count,
    }

"""Cut a segment's text into the pieces the speech model reads, one generate() call each.

Two limits, both about how the speech models fail rather than about a length cap:

- MAX_CHARS: long inputs drift and rush. A sentence longer than this is cut after its last
  clause break (", ", "; ", ": ", " — " or " – ") in the back two-thirds of the limit, else
  at the last space before the limit, so a single long sentence never reaches the model
  whole. Only a run of more than MAX_CHARS characters with no space at all is cut mid-word.
- MIN_CHARS: short inputs are the unstable ones for autoregressive TTS. The model runs on
  or holds a final token instead of stopping. A piece shorter than this is folded into a
  neighbour, letting the merged piece run to MERGE_SLACK x MAX_CHARS (its closing comma
  included), because a slightly long piece is safer than a very short one. This only applies to pieces this module cut:
  a segment that is short to begin with (a one-word reply) stays as it is.

A cut made mid-sentence gets a comma, so the model hears a continuation rather than an
unfinished line. Text the book wrote is never changed otherwise.

Pattern from KittenTTS (kittenml/kittentts2/text.py::split_for_synthesis, _merge_short,
_ensure_terminal_punct @ c9b0694), which measured these failure modes on its own model.
MIN_CHARS is borrowed from there, not tuned here; qc.py's retake rate is the check.
"""
import re

MAX_CHARS = 400      # longer pieces are cut
MIN_CHARS = 130      # shorter cut pieces are merged into a neighbour
MERGE_SLACK = 1.4    # a merged piece is at most MERGE_SLACK x MAX_CHARS, comma included

_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
_CLAUSE_BREAKS = (", ", "; ", ": ", " — ", " – ")
_TERMINAL = ".!?,;:…—–-"
_CLOSERS = "\"'’”)]"


def split(text, max_chars=MAX_CHARS, min_chars=MIN_CHARS):
    """The pieces of text, in order; [text] when it already fits."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    pieces = []                       # (text, ends_mid_sentence)
    cur = ""
    for sentence in _SENTENCE_END.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        while len(sentence) > max_chars:
            cut = _cut_point(sentence, max_chars)
            if cur:
                pieces.append((cur, False))
                cur = ""
            pieces.append((sentence[:cut].strip(), True))
            sentence = sentence[cut:].strip()
        if cur and len(cur) + 1 + len(sentence) > max_chars:
            pieces.append((cur, False))
            cur = sentence
        else:
            cur = f"{cur} {sentence}".strip()
    if cur:
        pieces.append((cur, False))
    return [_close(p) if mid else p for p, mid in _merge_short(pieces, max_chars, min_chars)]


def _cut_point(sentence, max_chars):
    """Where to cut an over-long sentence: just after the last clause break in the back
    two-thirds of the budget, else at the last space before the limit, else (no space at
    all) hard at the limit. A short head left by an early space is merged later."""
    # Cut after the mark, so the comma or dash stays with the words before it.
    best = -1
    for brk in _CLAUSE_BREAKS:
        i = sentence.rfind(brk, 0, max_chars)
        if i >= 0:
            best = max(best, i + len(brk.rstrip()))
    if best > max_chars // 3:
        return best
    space = sentence.rfind(" ", 0, max_chars)
    return space if space > 0 else max_chars


def _merge_short(pieces, max_chars, min_chars):
    """Fold pieces under min_chars into the smaller neighbour that leaves room.

    Merging only removes a cut, never adds one. A piece with no neighbour that fits stays.
    """
    out = list(pieces)
    limit = int(max_chars * MERGE_SLACK) - 1      # room for the comma _close may add
    changed = True
    while changed and len(out) > 1:
        changed = False
        for i, (piece, _) in enumerate(out):
            if len(piece) >= min_chars:
                continue
            prev_ok = i > 0 and len(out[i - 1][0]) + 1 + len(piece) <= limit
            next_ok = i < len(out) - 1 and len(piece) + 1 + len(out[i + 1][0]) <= limit
            if prev_ok and (not next_ok or len(out[i - 1][0]) <= len(out[i + 1][0])):
                # The merged piece ends where this one did.
                out[i - 1] = (out[i - 1][0] + " " + piece, out[i][1])
                out.pop(i)
            elif next_ok:
                out[i] = (piece + " " + out[i + 1][0], out[i + 1][1])
                out.pop(i + 1)
            else:
                continue
            changed = True
            break
    return out


def _close(piece):
    """A piece cut mid-sentence ends with a comma unless it already has a mark."""
    stripped = piece.rstrip(_CLOSERS)
    if not stripped or stripped[-1] in _TERMINAL:
        return piece
    return piece + ","

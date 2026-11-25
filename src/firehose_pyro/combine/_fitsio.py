"""Card-level FITS header editing and writing as IDL astrolib does it (``sxaddpar``/``sxdelpar``/``mwrfits``).

The combine outputs (``FSpec/<obj>_F.fits``) are written from an edited copy of a table
header, and IDL leaves keywords where ``sxaddpar`` put them (e.g. ``NAXIS1`` near the end),
which astropy would reorder. To write the files card for card as IDL did, headers here are
plain lists of 80-character card images and the file is written by :func:`write_image`.

Formatting (astrolib ``sxaddpar``): value right-justified in columns 11-30 (doubles as
``%#.12G``, i.e. IDL ``G19.12``), strings quoted, padded to 8 characters and left-justified,
then ``" /"`` and the comment. An existing keyword is updated in place and keeps its comment;
a new one goes before ``END`` (after any ``HISTORY``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

COMMENTARY = ("HISTORY", "COMMENT", "")


def header_cards(hdr: fits.Header) -> list[str]:
    """Card images of an astropy header (unmodified cards keep their original text)."""
    return [c.image for c in hdr.cards]


def _key(card: str) -> str:
    return card[:8].strip()


def _comment(card: str) -> str:
    """Comment of an existing ``KEY = value / comment`` card (text after the first '/' outside quotes)."""
    if card[8:10] != "= ":
        return ""
    s = card[10:]
    inq = False
    for i, ch in enumerate(s):
        if ch == "'":
            inq = not inq
        elif ch == "/" and not inq:
            return s[i + 1:].rstrip()
    return ""


def format_card(key: str, value, comment: str = "") -> str:
    """One card image formatted like astrolib ``sxaddpar``."""
    if isinstance(value, (bool, np.bool_)) or (isinstance(value, str) and value in ("T", "F")):
        v = ("T" if value is True or value == "T" else "F").rjust(20)
    elif isinstance(value, (int, np.integer)):
        v = f"{int(value):>20d}"
    elif isinstance(value, (float, np.floating)):
        v = format(float(value), "#.12G").rjust(20)
    else:
        v = ("'" + str(value).ljust(8) + "'").ljust(20)
    return f"{key.upper():<8}= {v} /{comment}"[:80].ljust(80)


def sxdelpar(cards: list[str], keys) -> list[str]:
    """astrolib ``sxdelpar``: remove every card with one of ``keys``."""
    keys = {keys} if isinstance(keys, str) else set(keys)
    return [c for c in cards if _key(c) not in keys]


def sxaddpar(cards: list[str], key: str, value, comment: str | None = None, before: str | None = None) -> list[str]:
    """astrolib ``sxaddpar``: update the first ``key`` card in place, or insert (before ``before``/at the end)."""
    key = key.upper()
    cards = list(cards)
    for i, c in enumerate(cards):
        if _key(c) == key:
            cards[i] = format_card(key, value, _comment(c) if comment is None else comment)
            return cards
    card = format_card(key, value, comment or "")
    if before is not None:
        for i, c in enumerate(cards):
            if _key(c) == before.upper():
                cards.insert(i, card)
                return cards
    cards.append(card)
    return cards


def get(cards: list[str], key: str):
    """Value of ``key`` (parsed by astropy) or ``None``."""
    for c in cards:
        if _key(c) == key.upper():
            return fits.Card.fromstring(c).value
    return None


def write_image(path: str | Path, data: np.ndarray, cards: list[str]) -> None:
    """``mwrfits, data, path, cards, /create`` for a 1-D image as primary HDU.

    As observed in the IDL products: ``SIMPLE`` stays first, ``BITPIX`` is inserted after it,
    ``NAXIS``/``NAXIS1`` are updated where they are (or added), ``EXTEND = T`` ("Extensions may
    be present") follows ``NAXIS``.
    """
    data = np.asarray(data)
    bitpix = {np.dtype(np.float32): -32, np.dtype(np.float64): -64}[data.dtype]
    cards = sxdelpar(cards, ["BITPIX", "EXTEND"])
    if not cards or _key(cards[0]) != "SIMPLE":
        cards = [format_card("SIMPLE", True)] + sxdelpar(cards, "SIMPLE")
    cards = sxaddpar(cards, "NAXIS", 1, "Required value" if get(cards, "NAXIS") is None else None)
    cards = sxaddpar(cards, "NAXIS1", int(data.size))
    cards.insert(1, format_card("BITPIX", bitpix))
    inaxis = next(i for i, c in enumerate(cards) if _key(c) == "NAXIS")
    cards.insert(inaxis + 1, format_card("EXTEND", True, "Extensions may be present"))
    text = "".join(c[:80].ljust(80) for c in cards) + "END".ljust(80)
    text += " " * (-len(text) % 2880)
    raw = data.astype(data.dtype.newbyteorder(">")).tobytes()
    raw += b"\0" * (-len(raw) % 2880)
    Path(path).write_bytes(text.encode("ascii") + raw)

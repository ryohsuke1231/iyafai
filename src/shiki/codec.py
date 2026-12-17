"""Byte codecs for the model's input/output stream.

utf8  : raw UTF-8 (identity).
pad   : raw UTF-8, but a character never straddles a patch boundary: before a character that would
        cross it, the patch is filled with PAD (0xFF, never valid in UTF-8). Every patch then starts on
        a character, so the decoder emits whole characters and the encoder sees whole characters.
k2pad : a fixed, reversible character code + the same padding. ASCII stays 1 byte; the 16,384 most
        frequent non-ASCII characters (kana, common kanji, punctuation) take 2 bytes
        (lead 0x80-0xBF, any trail byte); every other code point takes 3 bytes (lead 0xC0-0xD0).
        Japanese costs 2 bytes per character instead of 3. This is a character encoding with a
        frequency-ordered code table, not a learned tokenizer: one code per character, no merges.

All streams are positioned: encode(text, pos) pads relative to the absolute stream offset `pos`
(mod patch), so a session that has already fed `pos` bytes stays aligned.
"""
from __future__ import annotations

import json
from pathlib import Path

PAD = 0xFF


class Codec:
    name = "utf8"

    def __init__(self, patch: int = 8):
        self.P = patch

    def char_codes(self, text: str):
        for ch in text:
            yield ch.encode("utf-8")

    def encode(self, text: str, pos: int = 0) -> bytes:
        if self.name == "utf8":
            return text.encode("utf-8")
        out = bytearray()
        P = self.P
        for code in self.char_codes(text):
            r = (pos + len(out)) % P
            if r + len(code) > P:
                out += bytes([PAD]) * (P - r)
            out += code
        return bytes(out)

    def decode(self, data: bytes, final: bool = True) -> tuple[str, bytes]:
        """Decode as much as possible; returns (text, leftover incomplete bytes)."""
        if self.name == "utf8":
            if final:
                return data.decode("utf-8", "replace"), b""
            for cut in range(len(data), max(-1, len(data) - 4), -1):
                try:
                    return data[:cut].decode("utf-8"), data[cut:]
                except UnicodeDecodeError:
                    continue
            return data.decode("utf-8", "replace"), b""
        return self._decode(data, final)

    def _decode(self, data: bytes, final: bool):
        data = bytes(b for b in data if b != PAD)
        try:
            return data.decode("utf-8"), b""
        except UnicodeDecodeError:
            if not final:
                for cut in range(len(data) - 1, max(-1, len(data) - 4), -1):
                    try:
                        return data[:cut].decode("utf-8"), data[cut:]
                    except UnicodeDecodeError:
                        continue
            return data.decode("utf-8", "replace"), b""

    def to_dict(self):
        return {"name": self.name, "patch": self.P}


class PadCodec(Codec):
    name = "pad"


class K2Codec(Codec):
    name = "k2pad"

    def __init__(self, patch: int = 8, table: list[str] | None = None):
        super().__init__(patch)
        self.table = list(table or [])[:16384]
        self.index = {c: i for i, c in enumerate(self.table)}

    def code(self, ch: str) -> bytes:
        o = ord(ch)
        if o < 0x80:
            return bytes([o])
        i = self.index.get(ch)
        if i is not None:
            return bytes([0x80 + (i >> 8), i & 0xFF])
        return bytes([0xC0 + (o >> 16), (o >> 8) & 0xFF, o & 0xFF])

    def char_codes(self, text: str):
        for ch in text:
            yield self.code(ch)

    def _decode(self, data: bytes, final: bool):
        out, i, n = [], 0, len(data)
        while i < n:
            b = data[i]
            if b == PAD:
                i += 1
            elif b < 0x80:
                out.append(chr(b)); i += 1
            elif b < 0xC0:
                if i + 1 >= n:
                    break
                j = ((b - 0x80) << 8) | data[i + 1]
                out.append(self.table[j] if j < len(self.table) else "�"); i += 2
            else:
                if i + 2 >= n:
                    break
                o = ((b - 0xC0) << 16) | (data[i + 1] << 8) | data[i + 2]
                out.append(chr(o) if o <= 0x10FFFF and not 0xD800 <= o < 0xE000 else "�"); i += 3
        rest = data[i:]
        if final and rest:
            out.append("�"); rest = b""
        return "".join(out), rest

    def to_dict(self):
        return {"name": self.name, "patch": self.P, "table": "".join(self.table)}


def make(spec: dict | str | None, patch: int = 8) -> Codec:
    if spec is None or spec == "utf8":
        return Codec(patch)
    if isinstance(spec, str):
        spec = {"name": spec}
    p = spec.get("patch", patch)
    if spec["name"] == "pad":
        return PadCodec(p)
    if spec["name"] == "k2pad":
        t = spec.get("table")
        if isinstance(t, str) and Path(t).suffix == ".json":
            t = json.loads(Path(t).read_text())
        return K2Codec(p, list(t) if t else None)
    return Codec(p)

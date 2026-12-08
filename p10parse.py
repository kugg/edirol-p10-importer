"""Read and write the observed Edirol P-10 card layout."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import re
import stat
import struct
from typing import BinaryIO, Iterable, Iterator

PAD_NAME = "P10_PAD.SYS"
SYS_NAME = "P10_SYS.SYS"
LETTERS = "ABCDEF"
BANKS_PER_LETTER = 12
PADS_PER_BANK = 12
BANK_COUNT = len(LETTERS) * BANKS_PER_LETTER
PAD_COUNT = BANK_COUNT * PADS_PER_BANK
RECORD_SIZE = 0x554
PAD_SIZE = PAD_COUNT * RECORD_SIZE
SYSTEM_SIZE = 0x92
MAX_HEADER_CHUNKS = 4096

EMPTY_RECORD = bytes(RECORD_SIZE)
MOVIE_KIND = 1
NAME_START, NAME_END = 0x08, 0x18
START_FRAME, END_FRAME = 0x1C, 0x20
MOVIE_FLAGS = 0x3C
CARD_NAMES = re.compile(rb"P10_([0-9]{4})\.(?:AVI|JPG)", re.IGNORECASE)


class FormatError(ValueError):
    """A file does not match the layout that this importer understands."""


class AviProfileError(FormatError):
    """Readable AVI headers which do not describe a directly importable movie."""


def terminal_text(text: str) -> str:
    return "".join(c if c.isprintable() else "?" for c in text)


def bank_label(index: int) -> str:
    letter, page = divmod(index, BANKS_PER_LETTER)
    return f"{LETTERS[letter]}{page + 1}"


@dataclass(frozen=True, order=True)
class Slot:
    index: int

    def __post_init__(self) -> None:
        if not 0 <= self.index < PAD_COUNT:
            raise ValueError(f"Pad index must be 0–{PAD_COUNT - 1}")

    @classmethod
    def parse(cls, text: str) -> Slot:
        m = re.fullmatch(r"([A-Fa-f])(0?[1-9]|1[0-2]):(0?[1-9]|1[0-2])", text)
        if m is None:
            raise ValueError("Pad must be in A1:01–F12:12 format (for example B3:07)")
        letter, bank, pad = m.groups()
        bank_index = LETTERS.index(letter.upper()) * BANKS_PER_LETTER + int(bank) - 1
        return cls(bank_index * PADS_PER_BANK + int(pad) - 1)

    @property
    def bank(self) -> str:
        return bank_label(self.index // PADS_PER_BANK)

    @property
    def pad(self) -> int:
        return self.index % PADS_PER_BANK + 1

    @property
    def offset(self) -> int:
        return self.index * RECORD_SIZE

    def __str__(self) -> str:
        return f"{self.bank}:{self.pad:02d}"


def media_number(name: str) -> int | None:
    match = CARD_NAMES.fullmatch(name.encode("ascii", errors="replace"))
    return (int(match[1]) or None) if match else None


def u32(data: bytes, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


@dataclass(frozen=True)
class PadRecord:
    slot: Slot
    raw: bytes

    @property
    def empty(self) -> bool:
        # A nonzero unrecognized record could be a still/slideshow or saved settings.
        return self.raw == EMPTY_RECORD

    @property
    def kind(self) -> int:
        return u32(self.raw, 0)

    @property
    def movie(self) -> str | None:
        if self.kind != MOVIE_KIND:
            return None
        name = self.raw[NAME_START:NAME_END].split(b"\0", 1)[0]
        return name.decode("ascii", errors="backslashreplace") if name else None

    @property
    def start_frame(self) -> int:
        return u32(self.raw, START_FRAME)

    @property
    def end_frame(self) -> int:
        return u32(self.raw, END_FRAME)

    @classmethod
    def new_movie(cls, slot: Slot, name: str, frames: int) -> PadRecord:
        if not media_number(name) or not name.endswith(".AVI") or name.upper() != name:
            raise FormatError(f"Expected a P10_0001.AVI–P10_9999.AVI filename, got {name!r}")
        if not 1 <= frames <= 0xFFFFFFFF:
            raise FormatError(f"Invalid movie frame count: {frames}")
        raw = bytearray(RECORD_SIZE)
        struct.pack_into("<I", raw, 0, MOVIE_KIND)
        raw[NAME_START:NAME_START + len(name)] = name.encode("ascii")
        struct.pack_into("<I", raw, END_FRAME, frames)
        # The two default words are identical in all 124 observed movie records.
        struct.pack_into("<II", raw, MOVIE_FLAGS, 0x0400, 1)
        return cls(slot, bytes(raw))


def _read_fixed(path: Path, size: int) -> bytes:
    if not stat.S_ISREG(path.stat().st_mode):
        raise FormatError(f"Not a regular file: {path}")
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    if len(raw) != size:
        raise FormatError(f"{path}: expected exactly {size:,} bytes")
    return raw


@dataclass(frozen=True)
class PadDatabase:
    raw: bytes

    def __post_init__(self) -> None:
        if len(self.raw) != PAD_SIZE:
            raise FormatError(f"{PAD_NAME} must be {PAD_SIZE:,} bytes ({PAD_COUNT} pad records)")

    @classmethod
    def read(cls, path: str | Path) -> PadDatabase:
        return cls(_read_fixed(Path(path), PAD_SIZE))

    @classmethod
    def blank(cls) -> PadDatabase:
        return cls(bytes(PAD_SIZE))

    def record(self, slot: Slot) -> PadRecord:
        return PadRecord(slot, self.raw[slot.offset:slot.offset + RECORD_SIZE])

    def __iter__(self) -> Iterator[PadRecord]:
        return (self.record(Slot(index)) for index in range(PAD_COUNT))

    def referenced_numbers(self) -> set[int]:
        # Also reserve names in record types we don't edit, such as slideshow entries.
        return {int(match[1]) for match in CARD_NAMES.finditer(self.raw)} - {0}

    def with_movies(
        self, movies: Iterable[tuple[Slot, str, int]], *, replace_slots: Iterable[Slot] = ()
    ) -> PadDatabase:
        """Assign movies; only overwrite occupied pads listed in replace_slots."""
        raw = bytearray(self.raw)
        replacements = set(replace_slots)
        for slot, name, frames in movies:
            start = slot.offset
            end = start + RECORD_SIZE
            if raw[start:end] != EMPTY_RECORD and slot not in replacements:
                raise FormatError(f"Pad {slot} is already occupied")
            raw[start:end] = PadRecord.new_movie(slot, name, frames).raw
            replacements.discard(slot)
        return PadDatabase(bytes(raw))


@dataclass(frozen=True)
class SystemBackup:
    """Lossless copy of a settings backup; no guessed settings are written."""

    raw: bytes

    def __post_init__(self) -> None:
        if len(self.raw) != SYSTEM_SIZE or self.raw[0x18:0x1A] != b"\xAA\x55":
            raise FormatError(f"Unsupported {SYS_NAME} (expected {SYSTEM_SIZE} bytes and a 55AA marker)")

    @classmethod
    def read(cls, path: str | Path) -> SystemBackup:
        return cls(_read_fixed(Path(path), SYSTEM_SIZE))


def extract_p10_sys_mapping(filepath: str | Path) -> list[dict]:
    """Compatibility helper for the older script; reads P10_PAD.SYS."""
    return [
        {"Record Index": record.slot.index, "Bank": record.slot.bank,
         "Pad": record.slot.pad, "Filename": record.movie}
        for record in PadDatabase.read(filepath) if record.movie
    ]


@dataclass(frozen=True)
class AviInfo:
    frames: int
    fps: Fraction


def _read_at(stream: BinaryIO, start: int, size: int) -> bytes:
    stream.seek(start)
    data = stream.read(size)
    if len(data) != size:
        raise FormatError("truncated AVI header")
    return data


def _chunks(stream: BinaryIO, start: int, end: int, budget: Iterator[int]) -> Iterator[tuple[bytes, int, int]]:
    while start < end:
        if next(budget, None) is None:
            raise FormatError("too many AVI header chunks")
        if end - start < 8:
            raise FormatError("truncated RIFF chunk header")
        tag, size = struct.unpack("<4sI", _read_at(stream, start, 8))
        body = start + 8
        start = body + size + (size & 1)
        if start > end or (tag == b"LIST" and size < 4):
            raise FormatError(f"invalid RIFF {tag!r} chunk size")
        yield tag, body, body + size


def _video_info(stream: BinaryIO, start: int, end: int, budget: Iterator[int]) -> tuple[AviInfo, str | None]:
    total = None
    video = None
    profile_error = None
    for tag, a, b in _chunks(stream, start, end, budget):
        if tag == b"avih":
            if total is not None or b - a < 56:
                raise FormatError("invalid or duplicate AVI main header")
            total = u32(_read_at(stream, a, 20), 16)
        if tag != b"LIST" or _read_at(stream, a, 4) != b"strl":
            continue
        headers = {}
        for t, x, y in _chunks(stream, a + 4, b, budget):
            if t in (b"strh", b"strf"):
                if t in headers:
                    raise FormatError(f"duplicate AVI {t!r} chunk")
                headers[t] = x, y
        h, h_end = headers.get(b"strh", (0, 0))
        if h_end - h < 56:
            raise FormatError("incomplete AVI stream header")
        if _read_at(stream, h, 4) != b"vids":
            continue
        f, f_end = headers.get(b"strf", (0, 0))
        if f_end - f < 40:
            raise FormatError("incomplete AVI video stream header")
        strh, strf = _read_at(stream, h, 36), _read_at(stream, f, 40)
        width, height = struct.unpack_from("<ii", strf, 4)
        if width <= 0 or height == 0:
            raise FormatError("invalid AVI frame size")
        scale, rate, _, frames = struct.unpack_from("<4I", strh, 20)
        if not scale or not rate:
            raise FormatError("AVI video stream has no frame rate")
        fps = Fraction(rate, scale)
        if video is not None:
            profile_error = "expected one AVI video stream"
            continue
        if (width, abs(height)) != (640, 480) or strf[16:20].upper() != b"MJPG":
            profile_error = "expected 640×480 Motion JPEG (MJPG) video"
        elif fps not in (25, Fraction(30000, 1001), Fraction(2997, 100)):
            profile_error = f"expected 25 fps (PAL) or 29.97 fps (NTSC), got {float(fps):g}"
        video = AviInfo(frames, fps)
    if total is None:
        raise FormatError("missing AVI main header")
    if video is None or not (video.frames or total):
        raise FormatError("AVI has no video frame count")
    return AviInfo(video.frames or total, video.fps), profile_error


def read_avi(path: str | Path) -> AviInfo:
    """Read timing from an already converted AVI, without reading its media payload."""
    path = Path(path)
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise FormatError("not a regular AVI file")
        with path.open("rb") as stream:
            riff, size, kind = struct.unpack("<4sI4s", _read_at(stream, 0, 12))
            if riff != b"RIFF" or kind != b"AVI ":
                raise FormatError("expected a RIFF AVI file")
            file_size = stream.seek(0, 2)
            # The supplied Roland AVI stores the complete file size in the RIFF
            # length word, instead of the standard file size minus eight bytes.
            end = file_size if size == file_size else size + 8
            if not 12 <= end <= file_size:
                raise FormatError("invalid or truncated AVI RIFF container")
            info, has_movi = None, False
            profile_error = None
            budget = iter(range(MAX_HEADER_CHUNKS))
            for tag, a, b in _chunks(stream, 12, end, budget):
                if tag == b"LIST":
                    list_type = _read_at(stream, a, 4)
                    if list_type == b"hdrl":
                        if info is not None:
                            raise FormatError("duplicate AVI main header")
                        info, profile_error = _video_info(stream, a + 4, b, budget)
                    elif list_type == b"movi":
                        has_movi = b > a + 4
            if info is None or not has_movi:
                raise FormatError("missing AVI header or movie data")
            if profile_error:
                raise AviProfileError(profile_error)
            return info
    except FormatError as exc:
        raise type(exc)(f"{path.name}: {exc}") from exc

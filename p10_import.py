#!/usr/bin/env python3
"""Convert and assign movies to pads on an Edirol P-10 card."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from typing import BinaryIO, Callable, Iterable, Iterator, NoReturn, TextIO

from p10_convert import FRAME_RATES, VIDEO_SUFFIXES, converted_movie, find_ffmpeg
from p10parse import (
    PAD_COUNT, PAD_NAME, SYS_NAME, AviInfo, AviProfileError, FormatError, PadDatabase, Slot,
    SystemBackup, media_number, read_avi, terminal_text,
)

ACTIVE_DIR = Path("DCIM", "000EDROL")
SYSTEM_DIRS = tuple(Path(path) for path in ("/dev", "/etc", "/private/etc", "/proc", "/sys", "/System"))


def _local_path(path: Path, *, strict: bool = True) -> Path:
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise FormatError(f"Path must not be a symbolic link: {expanded}")
    resolved = expanded.resolve(strict=strict)
    # System paths are not card images, media, or settings backups.
    system_path = Path(str(resolved).lower())
    if resolved == Path("/") or any(system_path.is_relative_to(Path(str(p).lower())) for p in SYSTEM_DIRS):
        raise FormatError(f"Cannot use a system path: {resolved}")
    return resolved


@dataclass(frozen=True)
class Card:
    root: Path
    media: Path

    @classmethod
    def locate(cls, target: Path, *, for_init: bool = False) -> Card:
        target = _local_path(target, strict=False)
        if not target.is_dir():
            raise FormatError(f"Not a directory: {target}")
        nested = target / ACTIVE_DIR
        for path in (nested.parent, nested):
            if path.is_symlink():
                raise FormatError(f"Card path must not be a symbolic link: {path}")
        if nested.is_dir():
            return cls(target, nested)
        if target.name.upper() == "000EDROL" and target.parent.name.upper() == "DCIM":
            return cls(target.parent.parent, target)
        if (target / PAD_NAME).exists() or (target / SYS_NAME).exists():
            return cls(target, target)  # A flat copy of the active directory.
        if for_init:
            return cls(target, nested)
        raise FormatError(f"No P-10 database in {target}; use init for a new card copy")

    @property
    def pad_path(self) -> Path:
        return self.media / PAD_NAME

    @property
    def system_path(self) -> Path:
        return self.media / SYS_NAME

    def check_paths(self) -> None:
        for path in (self.root, self.media.parent, self.media, self.pad_path, self.system_path):
            if path.is_symlink():
                raise FormatError(f"Card path must not be a symbolic link: {path}")
        if not self.media.resolve().is_relative_to(self.root):
            raise FormatError(f"Media directory is outside the card: {self.media}")
        for path in (self.pad_path, self.system_path):
            if path.exists() and not path.is_file():
                raise FormatError(f"Card settings path must be a regular file: {path}")

    def read_pads(self) -> PadDatabase:
        self.check_paths()
        if not self.pad_path.is_file():
            raise FormatError(f"Missing {self.pad_path}; use init to create or restore it")
        return PadDatabase.read(self.pad_path)


@contextmanager
def _new_file(path: Path) -> Iterator[BinaryIO]:
    """Create a file without overwriting an existing path; clean up a partial write."""
    stream = path.open("xb")
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        with suppress(OSError):
            path.unlink()
        raise


def _replace_pads(path: Path, data: bytes) -> None:
    # Stage on the same filesystem so readers see the old or the complete new DB.
    fd, temp = tempfile.mkstemp(prefix=".p10-pad-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(temp)
        raise


def initialize(card: Card, system_template: Path | None, pad_template: Path | None) -> list[Path]:
    card.check_paths()
    pending = {}
    if not card.system_path.exists():
        if system_template is None:
            raise FormatError(f"Missing {SYS_NAME}; pass --system-template with your known-good backup")
        pending[card.system_path] = SystemBackup.read(_local_path(system_template)).raw
    if card.pad_path.exists():
        card.read_pads()
    else:
        pads = PadDatabase.read(_local_path(pad_template)) if pad_template else PadDatabase.blank()
        pending[card.pad_path] = pads.raw

    card.media.mkdir(parents=True, exist_ok=True)
    for path, data in pending.items():
        with _new_file(path) as stream:
            stream.write(data)
    return list(pending)


def _backup(card: Card, pads: PadDatabase) -> Path:
    folder = card.root / ".p10-backups"
    if folder.is_symlink():
        raise FormatError(f"Backup directory must not be a symbolic link: {folder}")
    folder.mkdir(exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    backup = Path(tempfile.mkdtemp(prefix=prefix, dir=folder))
    with _new_file(backup / PAD_NAME) as stream:
        stream.write(pads.raw)
    if card.system_path.is_file():
        with card.system_path.open("rb") as source, _new_file(backup / SYS_NAME) as stream:
            shutil.copyfileobj(source, stream)
    return backup


def _stamp(path: Path) -> tuple[int, int, int, int]:
    st = path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise FormatError(f"Not a regular movie file: {path}")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def collect_sources(paths: Iterable[Path]) -> list[Path]:
    sources: dict[Path, None] = {}
    for path in paths:
        path = _local_path(path)
        if path.is_dir():
            for entry in sorted(path.iterdir(), key=lambda p: p.name.casefold()):
                if (not entry.name.startswith(".") and entry.suffix.lower() in VIDEO_SUFFIXES
                        and not entry.is_symlink() and entry.is_file()):
                    sources[entry] = None
        elif path.suffix.lower() in VIDEO_SUFFIXES and path.is_file():
            sources[path] = None
        else:
            raise FormatError(f"Expected a video file (AVI, MP4, MOV, etc.) or a source directory: {path}")
    return list(sources)


@dataclass(frozen=True)
class ImportItem:
    slot: Slot
    source: Path
    name: str
    avi: AviInfo | None
    copy: bool
    stamp: tuple[int, int, int, int]
    previous_assignment: str | None = None

    def describe(self, video_format: str) -> str:
        if self.avi is None:
            detail = f"convert to {video_format.upper()} on save"
        else:
            action = "copy" if self.copy else "link existing"
            detail = f"{self.avi.frames} frames at {float(self.avi.fps):g} fps; {action}"
        if self.previous_assignment is not None:
            return f"replaces {self.previous_assignment}; {detail}"
        return detail


class ImportSession:
    def __init__(self, card: Card, *, video_format: str = "pal", force_convert: bool = False):
        self.card = card
        self.pads = card.read_pads()
        self.video_format = video_format
        self.force_convert = force_convert
        self.staged: dict[Slot, ImportItem] = {}
        self.references = self.pads.referenced_numbers()

    def next_empty(self, start: int = 0) -> Slot | None:
        for index in range(start, PAD_COUNT):
            slot = Slot(index)
            if slot not in self.staged and self.pads.record(slot).empty:
                return slot
        return None

    def stage(self, source: Path, slot: Slot, *, replace: bool = False) -> ImportItem:
        if slot in self.staged:
            raise FormatError(f"Pad {slot} already has a staged import; undo it first")
        old = self.pads.record(slot)
        if not old.empty and not replace:
            raise FormatError(f"Pad {slot} is already occupied; select an empty pad or request replacement")
        source = _local_path(source)
        stamp = _stamp(source)
        avi = None
        if source.suffix.lower() == ".avi":
            with suppress(AviProfileError):
                avi = read_avi(source)
        if self.force_convert:
            avi = None
        if _stamp(source) != stamp:
            raise FormatError(f"Source changed during inspection: {source}")

        names = {path.name for path in self.card.media.iterdir()}
        preferred = media_number(source.name)
        in_place = (
            avi is not None and source.parent == self.card.media.resolve() and preferred is not None
            and source.name == source.name.upper() and source.suffix == ".AVI"
            and {n for n in names if n.upper() == source.name} == {source.name}
        )
        if in_place:
            name = source.name
        else:
            used = self.references | {n for name in names if (n := media_number(name)) is not None}
            used.update(int(item.name[4:8]) for item in self.staged.values())
            number = preferred if preferred not in used else None
            if number is None:
                number = max(used, default=0) + 1
                if number > 9999:
                    number = next((i for i in range(1, 10000) if i not in used), None)
            if number is None:
                raise FormatError("No available P10_0001–P10_9999 filenames")
            name = f"P10_{number:04d}.AVI"

        previous = None if old.empty else (old.movie or f"pad type {old.kind}")
        item = ImportItem(slot, source, name, avi, not in_place, stamp, previous)
        self.staged[slot] = item
        return item

    def _check_pads(self) -> None:
        if self.card.read_pads().raw != self.pads.raw:
            raise FormatError(f"{PAD_NAME} changed since opening this card; reopen it and stage again")

    def commit(self, progress: Callable[[str], None] | None = None) -> Path:
        if not self.staged:
            raise FormatError("No clips staged")
        self._check_pads()
        items = list(self.staged.values())
        names = {path.name for path in self.card.media.iterdir()}
        used = {media_number(name) for name in names}
        for item in items:
            if _stamp(item.source) != item.stamp:
                raise FormatError(f"Source changed since staging: {item.source}")
            if item.copy and media_number(item.name) in used:
                raise FormatError(f"Filename {item.name} is no longer available; stage the clip again")
            if not item.copy and {n for n in names if n.upper() == item.name} != {item.name}:
                raise FormatError(f"On-card clip {item.name} changed since staging")
        ffmpeg = find_ffmpeg() if any(item.avi is None for item in items) else None
        copied: list[Path] = []
        movies: list[tuple[Slot, str, int]] = []
        publishing = False
        try:
            for index, item in enumerate(items, start=1):
                if _stamp(item.source) != item.stamp:
                    raise FormatError(f"Source changed during import: {item.source}")
                if item.avi is None:
                    assert ffmpeg is not None
                    if progress:
                        progress(f"[{index}/{len(items)}] Converting {item.source.name} to {self.video_format.upper()}...")
                    prepared = converted_movie(ffmpeg, item.source, self.video_format)
                else:
                    prepared = nullcontext((item.source, item.avi))
                with prepared as (media, info):
                    if item.copy:
                        if progress:
                            progress(f"[{index}/{len(items)}] Copying {item.name}...")
                        self.card.check_paths()
                        dest = self.card.media / item.name
                        with media.open("rb") as source, _new_file(dest) as stream:
                            shutil.copyfileobj(source, stream, length=1024 * 1024)
                        copied.append(dest)
                    if _stamp(item.source) != item.stamp:
                        raise FormatError(f"Source changed during import: {item.source}")
                    movies.append((item.slot, item.name, info.frames))

            replacements = {item.slot for item in items if item.previous_assignment is not None}
            updated = self.pads.with_movies(movies, replace_slots=replacements)
            self._check_pads()
            backup = _backup(self.card, self.pads)
            self._check_pads()
            publishing = True
            _replace_pads(self.card.pad_path, updated.raw)
        except (OSError, FormatError, KeyboardInterrupt) as exc:
            # An interrupt at the rename may occur after the new pads are live.
            if not publishing or not isinstance(exc, KeyboardInterrupt):
                for path in copied:
                    with suppress(OSError):
                        path.unlink()
            raise

        self.pads = updated
        self.references = updated.referenced_numbers()
        self.staged.clear()
        return backup


def _print_line(text: str, *, file: TextIO | None = None, flush: bool = False) -> None:
    print(terminal_text(text), file=file, flush=flush)


def inspect_card(card: Card, *, show_empty: bool, as_json: bool) -> None:
    pads = card.read_pads()
    filenames = {p.name.upper() for p in card.media.iterdir() if p.is_file()}
    records = []
    for record in pads:
        if record.empty and not show_empty:
            continue
        records.append({
            "slot": str(record.slot), "index": record.slot.index, "offset": record.slot.offset,
            "kind": record.kind, "empty": record.empty, "filename": record.movie,
            "start_frame": record.start_frame if record.movie else None,
            "end_frame": record.end_frame if record.movie else None,
            "present": record.movie.upper() in filenames if record.movie else None,
        })

    try:
        system = SystemBackup.read(card.system_path)
        system_status = f"settings backup ({len(system.raw)} bytes)"
    except FileNotFoundError:
        system_status = "missing"
    except FormatError:
        system_status = "unrecognized format"
    occupied = sum(not r["empty"] for r in records)
    missing = sum(r["present"] is False for r in records)
    if as_json:
        print(json.dumps({
            "directory": str(card.media), "occupied": occupied, "capacity": PAD_COUNT,
            "missing_movies": missing, "system": system_status, "pads": records,
        }, indent=2))
        return

    _print_line(str(card.media))
    _print_line(f"{occupied}/{PAD_COUNT} pads occupied; {missing} referenced movies missing")
    _print_line(f"{SYS_NAME}: {system_status}")
    _print_line(f"{'Pad':>7}  {'Offset':>9}  {'Movie or type':16}  Frame range")
    for record in records:
        name = record["filename"] or ("(empty)" if record["empty"] else f"(type {record['kind']})")
        frames = f"{record['start_frame']}–{record['end_frame']}" if record["filename"] else "-"
        missing_marker = "  [missing]" if record["present"] is False else ""
        _print_line(f"{record['slot']:>7}  {record['offset']:#09x}  {name:16}  {frames}{missing_marker}")


def _slot_argument(value: str) -> Slot:
    try:
        return Slot.parse(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        super().error(terminal_text(message))


def main(argv: list[str] | None = None) -> int:
    cli = _ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="list pad assignments and settings backup status")
    inspect.add_argument("target", type=Path, nargs="?", default=Path.cwd())
    inspect.add_argument("--all", action="store_true", help="include empty pads")
    inspect.add_argument("--json", action="store_true", help="emit JSON instead of a table")

    init = commands.add_parser("init", help="create missing database files on a card or scratch copy")
    init.add_argument("target", type=Path, help="existing SD card root or working directory")
    init.add_argument("--system-template", type=Path, help=f"known-good {SYS_NAME} to copy if missing")
    init.add_argument("--pad-template", type=Path, help=f"{PAD_NAME} to restore instead of starting blank")

    batch = commands.add_parser("import", help="convert and assign one or more videos")
    batch.add_argument("target", type=Path, help="card root, active media directory, or flat copy")
    batch.add_argument("sources", type=Path, nargs="+", help="video files or directories of videos")
    batch.add_argument("--at", type=_slot_argument, help="first pad, e.g. A1:10; others use the next empty pads")
    batch.add_argument("--replace", action="store_true", help="write consecutive pads from --at, even if occupied")
    batch.add_argument("--dry-run", action="store_true", help="show planned assignments without writing")

    tui = commands.add_parser("tui", help="interactively convert and assign videos to pads")
    tui.add_argument("target", type=Path, help="card root, active media directory, or flat copy")
    tui.add_argument("sources", type=Path, nargs="*", help="video paths or directories (default: current directory)")
    for mode in (batch, tui):
        mode.add_argument("--video-format", choices=FRAME_RATES, default="pal",
                          help="frame rate for conversions: PAL (25 fps, default) or NTSC (29.97 fps)")
        mode.add_argument("--force-convert", action="store_true", help="also re-encode AVIs that pass the P-10 header check")

    args = cli.parse_args(argv)
    if args.command == "import" and args.replace and args.at is None:
        batch.error("--replace requires --at to select the first pad")
    try:
        card = Card.locate(args.target, for_init=args.command == "init")
        if args.command == "inspect":
            inspect_card(card, show_empty=args.all, as_json=args.json)
        elif args.command == "init":
            for created in initialize(card, args.system_template, args.pad_template):
                _print_line(f"Created {created}")
            _print_line(f"P-10 media directory: {card.media}")
        else:
            session = ImportSession(card, video_format=args.video_format, force_convert=args.force_convert)
            sources = collect_sources(args.sources or [Path.cwd()])
            if args.command == "tui":
                from p10_tui import run_tui

                run_tui(session, sources)
                return 0
            if not sources:
                raise FormatError("No video files found")
            slot = args.at if args.at is not None else session.next_empty()
            if args.replace and slot is not None and slot.index + len(sources) > PAD_COUNT:
                raise FormatError("Replacement range extends past the last pad (F12:12)")
            _print_line(f"Destination: {card.media}")
            for source in sources:
                if slot is None:
                    raise FormatError("No empty pads left after the starting position")
                item = session.stage(source, slot, replace=args.replace)
                _print_line(f"  {slot}  {source.name} -> {item.name}  ({item.describe(session.video_format)})")
                following = slot.index + 1
                if args.replace:
                    slot = Slot(following) if following < PAD_COUNT else None
                else:
                    slot = session.next_empty(following)
            if args.dry_run:
                print("Dry run; no conversions run or files written.")
            else:
                backup = session.commit(progress=lambda status: _print_line(status, flush=True))
                _print_line(f"Imported {len(sources)} clip(s). Database backup: {backup}")
    except (FormatError, OSError) as exc:
        _print_line(f"p10-import: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

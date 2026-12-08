"""Terminal front end for the P-10 import session."""

from __future__ import annotations

from contextlib import suppress
import curses
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from p10parse import (
    BANK_COUNT, BANKS_PER_LETTER, LETTERS, PADS_PER_BANK, FormatError, Slot, bank_label, terminal_text,
)

if TYPE_CHECKING:
    from p10_import import ImportSession


def _draw(screen, y: int, x: int, text: str, width: int, attr: int = 0) -> None:
    # A resize can change the bounds between getmaxyx() and addnstr().
    with suppress(curses.error):
        screen.addnstr(y, x, terminal_text(text), max(0, width), attr)


def _present(session: ImportSession) -> set[str]:
    return {p.name.upper() for p in session.card.media.iterdir() if p.is_file()}


def _screen(screen, session: ImportSession, sources: list[Path]) -> tuple[int, Path | None]:
    with suppress(curses.error):
        curses.curs_set(0)
    initial = session.next_empty() or Slot(0)
    bank, pad = divmod(initial.index, PADS_PER_BANK)
    clip = 0
    pads_focused = True
    names = _present(session)
    message = "Choose a pad and a clip: Enter adds, r replaces."
    last_backup = None
    written = 0

    def show_progress(text: str) -> None:
        height, cols = screen.getmaxyx()
        row = max(0, height - 4)
        with suppress(curses.error):
            screen.move(row, 0)
            screen.clrtoeol()
            _draw(screen, row, 0, text, cols - 1, curses.A_BOLD)
            screen.refresh()

    while True:
        height, cols = screen.getmaxyx()
        width = cols - 1
        screen.erase()
        if height < 22 or cols < 68:
            _draw(screen, 0, 0, "Resize to at least 68×22, or press q to quit.", width)
            if screen.getch() == ord("q"):
                break
            continue

        split = min(42, width // 2)
        _draw(screen, 0, 0, "EDIROL P-10  /  MOVIE IMPORTER", width, curses.A_BOLD)
        _draw(screen, 1, 0, f"Card: {session.card.media}", width)
        _draw(screen, 2, 0, f"{len(session.staged)} staged  |  {written} saved  |  Convert: {session.video_format.upper()}", width)
        _draw(screen, 4, 0, f"PADS  {bank_label(bank)}  ({bank + 1}/{BANK_COUNT})", split, curses.A_BOLD)
        _draw(screen, 4, split, f"SOURCE VIDEOS  ({len(sources)})", width - split, curses.A_BOLD)

        first_clip = clip // PADS_PER_BANK * PADS_PER_BANK
        for i in range(PADS_PER_BANK):
            y = 5 + i
            slot = Slot(bank * PADS_PER_BANK + i)
            record = session.pads.record(slot)
            item = session.staged.get(slot)
            if item:
                action = "convert" if item.avi is None else "staged"
                if item.previous_assignment is not None:
                    action = "replace"
                label = f"{item.name}  [{action}]"
            elif record.empty:
                label = "-- empty --"
            elif record.movie:
                label = record.movie + ("" if record.movie.upper() in names else "  [missing]")
            else:
                label = f"(occupied, type {record.kind})"
            pad_line = f"{'>' if i == pad else ' '} {slot.pad:02d}  {label}"
            _draw(screen, y, 0, pad_line, split - 1, curses.A_REVERSE if i == pad and pads_focused else 0)

            j = first_clip + i
            if j < len(sources):
                clip_line = f"{'>' if j == clip else ' '} {sources[j].name}"
                _draw(screen, y, split, clip_line, width - split,
                      curses.A_REVERSE if j == clip and not pads_focused else 0)

        if sources:
            _draw(screen, height - 5, 0, f"Clip {clip + 1}/{len(sources)}: {sources[clip]}", width)
        else:
            _draw(screen, height - 5, 0, "No videos found. Pass a clip or source directory when launching.", width)
        _draw(screen, height - 4, 0, message, width, curses.A_BOLD)
        _draw(screen, height - 3, 0, "Tab Focus  Up/Down Move  [ / ] Bank  A–F Jump", width)
        _draw(screen, height - 2, 0, "Enter Add  r Replace  u Undo last  w Save  q Quit", width)

        key = screen.getch()
        if key == ord("q"):
            break
        if key == 9:
            pads_focused = not pads_focused
        elif key in (curses.KEY_LEFT, curses.KEY_RIGHT):
            pads_focused = key == curses.KEY_LEFT
        elif key in (curses.KEY_UP, curses.KEY_DOWN):
            delta = -1 if key == curses.KEY_UP else 1
            if pads_focused:
                pad = (pad + delta) % PADS_PER_BANK
            elif sources:
                clip = (clip + delta) % len(sources)
        elif key in (ord("["), ord("]")):
            bank = (bank + (-1 if key == ord("[") else 1)) % BANK_COUNT
        elif ord("A") <= key <= ord("F"):
            bank = LETTERS.index(chr(key)) * BANKS_PER_LETTER
        elif key in (curses.KEY_ENTER, 10, 13, ord("a"), ord("r")):
            if not sources:
                message = "No video selected."
                continue
            slot = Slot(bank * PADS_PER_BANK + pad)
            try:
                item = session.stage(sources[clip], slot, replace=key == ord("r"))
            except (FormatError, OSError) as exc:
                message = str(exc)
                continue
            message = f"Staged {slot} -> {item.name} ({item.describe(session.video_format)})."
            if item.previous_assignment is None:
                following = session.next_empty(slot.index + 1) or session.next_empty()
                if following is not None:
                    bank, pad = divmod(following.index, PADS_PER_BANK)
            clip = min(clip + 1, len(sources) - 1)
        elif key == ord("u"):
            if session.staged:
                slot, item = session.staged.popitem()
                bank, pad = divmod(slot.index, PADS_PER_BANK)
                clip = sources.index(item.source)
                message = f"Unstaged {slot}."
            else:
                message = "Nothing staged."
        elif key == ord("w"):
            count = len(session.staged)
            if not count:
                message = "Nothing staged."
                continue
            show_progress(f"Importing {count} clip(s)...")
            try:
                last_backup = session.commit(progress=show_progress)
            except (FormatError, OSError) as exc:
                message = str(exc)
                continue
            written += count
            names = _present(session)
            message = f"Saved {count} import(s). Backup: {last_backup.name}"

    return written, last_backup


def run_tui(session: ImportSession, sources: list[Path]) -> None:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise FormatError("The TUI needs an interactive terminal; use the import command for batch work")
    try:
        count, backup = curses.wrapper(_screen, session, sources)
    except curses.error as exc:
        raise FormatError(f"Could not use the terminal UI: {exc}") from exc
    if count:
        print(terminal_text(f"Imported {count} clip(s). Latest database backup: {backup}"))

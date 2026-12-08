"""The P-10 Motion JPEG preset, adapted from converter_fixed2.sh."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Iterator

from p10parse import AviInfo, FormatError, read_avi

FRAME_RATES = {"pal": "25", "ntsc": "30000/1001"}
VIDEO_SUFFIXES = frozenset({
    ".avi", ".dv", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg",
    ".mts", ".m2ts", ".webm", ".wmv",
})
INPUT_FORMATS = "avi,dv,m4v,matroska,mov,mpeg,mpegts,mpegvideo,asf"


def find_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FormatError("Conversion needs FFmpeg on PATH. On macOS, run: brew install ffmpeg")
    return ffmpeg


@contextmanager
def converted_movie(ffmpeg: str, source: Path, video_format: str) -> Iterator[tuple[Path, AviInfo]]:
    """Produce a temporary P-10 AVI, then read the actual emitted frame count."""
    fps = FRAME_RATES[video_format]
    with tempfile.TemporaryDirectory(prefix="p10-convert-") as temp:
        output = Path(temp) / "clip.avi"
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-xerror",
            "-protocol_whitelist", "file", "-format_whitelist", INPUT_FORMATS,
            "-fflags", "+genpts", "-i", str(source),
            # Use the first real video and optional audio. A MOV/MP4 timecode
            # (or other ancillary stream) isn't a playable track in a P-10 AVI.
            "-map", "0:V:0", "-map", "0:a:0?",
            "-vf", f"fps={fps},scale=640:480,setdar=4/3",
            "-pix_fmt", "yuvj422p", "-colorspace", "bt470bg", "-color_range", "pc",
            "-chroma_sample_location", "center", "-c:v", "mjpeg", "-q:v", "3",
            "-g", "1", "-tag:v", "MJPG", "-aspect", "4:3", "-disposition:v", "0",
            "-metadata:s:v:0", "software=Roland Corporation", "-metadata:s:v:0", "comment=",
            "-metadata", "encoder=", "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
            "-tag:a", "0x0001", "-disposition:a", "0", "-f", "avi", str(output),
        ]
        with tempfile.TemporaryFile(dir=temp) as errors:
            result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=errors, shell=False, check=False)
            if result.returncode:
                end = errors.seek(0, 2)
                errors.seek(max(0, end - 2048))
                lines = errors.read(2048).decode(errors="replace").strip().splitlines()
                detail = lines[-1] if lines else f"FFmpeg exit status {result.returncode}"
                raise FormatError(f"Could not convert {source.name}: {detail}")
        try:
            info = read_avi(output)
        except FormatError as exc:
            raise FormatError(f"Invalid conversion output for {source.name}: {exc}") from exc
        yield output, info

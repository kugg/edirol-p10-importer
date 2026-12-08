"""Import/conversion tests with temporary cards and generated media."""

from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from io import StringIO
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from p10_import import Card, ImportSession, collect_sources, initialize, main
from p10parse import PAD_NAME, SYS_NAME, FormatError, PadDatabase, Slot, read_avi

FFMPEG = shutil.which("ffmpeg")


class ConversionTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        target = self.root / "test card"
        target.mkdir()
        self.card = Card.locate(target, for_init=True)
        settings = self.root / "settings-template"
        # A synthetic fixture for the settings-file length and marker checks.
        settings.write_bytes(b"\0" * 0x18 + b"\xAA\x55" + b"\0" * (146 - 0x1A))
        initialize(self.card, settings, None)

    def make_mp4(self) -> Path:
        assert FFMPEG is not None
        source = self.root / "source video.mp4"
        subprocess.run([
            FFMPEG, "-v", "error", "-nostdin", "-f", "lavfi", "-i", "color=size=320x240:rate=25:d=1",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "mpeg4",
            "-c:a", "aac", "-shortest", str(source),
        ], check=True)
        return source

    def test_dry_run_does_not_invoke_ffmpeg_or_write_files(self):
        source = self.root / "source\nvideo.mp4"
        source.touch()
        old_pads = self.card.pad_path.read_bytes()
        with patch("p10_import.find_ffmpeg", side_effect=AssertionError("dry run called FFmpeg")):
            with redirect_stdout(StringIO()) as output:
                result = main(["import", str(self.card.root), str(source), "--dry-run"])
        self.assertEqual(result, 0)
        self.assertIn("convert to PAL on save", output.getvalue())
        self.assertIn("source?video.mp4", output.getvalue())
        self.assertEqual(self.card.pad_path.read_bytes(), old_pads)
        self.assertFalse((self.card.root / ".p10-backups").exists())
        self.assertEqual(list(self.card.media.glob("*.AVI")), [])

    def test_missing_ffmpeg_is_reported_at_save(self):
        source = self.root / "video.mp4"
        source.touch()
        session = ImportSession(self.card)
        session.stage(source, Slot(0))
        with patch("p10_convert.shutil.which", return_value=None):
            with self.assertRaisesRegex(FormatError, "Conversion needs FFmpeg on PATH"):
                session.commit()
        self.assertTrue(self.card.read_pads().record(Slot(0)).empty)
        self.assertEqual(list(self.card.media.glob("*.AVI")), [])

    def test_refuses_a_card_root_alias_and_symlinked_active_directory(self):
        alias = self.root / "alias"
        alias.symlink_to(self.card.root, target_is_directory=True)
        with self.assertRaisesRegex(FormatError, "must not be a symbolic link"):
            Card.locate(alias)
        other = self.root / "other card"
        (other / "DCIM").mkdir(parents=True)
        (other / "DCIM" / "000EDROL").symlink_to(self.card.media, target_is_directory=True)
        with self.assertRaisesRegex(FormatError, "must not be a symbolic link"):
            ImportSession(Card.locate(other))

    def test_scanning_a_source_directory_skips_file_aliases(self):
        source = self.root / "video.mp4"
        source.touch()
        folder = self.root / "sources"
        folder.mkdir()
        alias = folder / "alias.mp4"
        alias.symlink_to(source)
        self.assertEqual(collect_sources([folder]), [])
        with self.assertRaisesRegex(FormatError, "must not be a symbolic link"):
            ImportSession(self.card).stage(alias, Slot(0))

    def test_truncated_avi_is_rejected_before_staging(self):
        source = self.root / "incomplete.avi"
        source.write_bytes(b"RIFF")
        session = ImportSession(self.card, force_convert=True)
        with self.assertRaisesRegex(FormatError, "truncated AVI header"):
            session.stage(source, Slot(0))
        self.assertEqual(session.staged, {})

    def test_batch_replace_preview_uses_consecutive_pads_across_a_bank_boundary(self):
        first, second = Slot.parse("A1:12"), Slot.parse("A2:01")
        previous = PadDatabase.blank().with_movies([
            (first, "P10_0001.AVI", 25), (second, "P10_0002.AVI", 25),
        ])
        self.card.pad_path.write_bytes(previous.raw)
        one, two = self.root / "first.mp4", self.root / "second.mp4"
        one.touch()
        two.touch()

        with redirect_stdout(StringIO()) as output:
            result = main(["import", str(self.card.root), str(one), str(two),
                           "--at", "A1:12", "--replace", "--dry-run"])
        self.assertEqual(result, 0)
        self.assertIn("A1:12  first.mp4 -> P10_0003.AVI  (replaces P10_0001.AVI;", output.getvalue())
        self.assertIn("A2:01  second.mp4 -> P10_0004.AVI  (replaces P10_0002.AVI;", output.getvalue())
        self.assertEqual(self.card.pad_path.read_bytes(), previous.raw)

    def test_batch_replace_requires_a_start_and_cannot_wrap(self):
        one, two = self.root / "first.mp4", self.root / "second.mp4"
        one.touch()
        two.touch()
        args = ["import", str(self.card.root), str(one), str(two), "--replace"]
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as exc:
            main(args)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--replace requires --at", errors.getvalue())
        with redirect_stderr(StringIO()) as errors:
            result = main(args + ["--at", "F12:12"])
        self.assertEqual(result, 1)
        self.assertIn("extends past the last pad", errors.getvalue())
        self.assertEqual(self.card.read_pads().raw, PadDatabase.blank().raw)
        self.assertFalse((self.card.root / ".p10-backups").exists())

    @unittest.skipUnless(FFMPEG, "FFmpeg not installed")
    def test_pal_from_mp4_and_ntsc_from_existing_avi(self):
        source = self.make_mp4()
        original = source.read_bytes()
        session = ImportSession(self.card)
        session.stage(source, Slot(0))
        session.commit()
        pal = self.card.read_pads().record(Slot(0))
        self.assertEqual((pal.movie, pal.end_frame), ("P10_0001.AVI", 25))
        pal_path = self.card.media / "P10_0001.AVI"
        self.assertEqual(read_avi(pal_path).fps, Fraction(25))
        original_pal = pal_path.read_bytes()

        session = ImportSession(self.card, video_format="ntsc", force_convert=True)
        session.stage(pal_path, Slot(1))
        session.commit()
        ntsc = self.card.read_pads().record(Slot(1))
        self.assertEqual((ntsc.movie, ntsc.end_frame), ("P10_0002.AVI", 30))
        self.assertEqual(read_avi(self.card.media / "P10_0002.AVI").fps, Fraction(30000, 1001))
        self.assertEqual(pal_path.read_bytes(), original_pal)
        self.assertEqual(source.read_bytes(), original)

    @unittest.skipUnless(FFMPEG, "FFmpeg not installed")
    def test_replacement_backs_up_assignment_and_keeps_shared_media(self):
        first, neighbor = Slot(0), Slot(1)
        source = self.make_mp4()
        session = ImportSession(self.card)
        session.stage(source, first)
        session.commit()
        old_movie = self.card.media / "P10_0001.AVI"
        old_media = old_movie.read_bytes()
        # Two pads can share an AVI. Replacing one must preserve the shared file.
        session.stage(old_movie, neighbor)
        session.commit()
        old_pads = self.card.read_pads()
        old_settings = self.card.system_path.read_bytes()

        session = ImportSession(self.card, video_format="ntsc")
        with self.assertRaisesRegex(FormatError, "already occupied"):
            session.stage(source, first)
        replacement = session.stage(source, first, replace=True)
        self.assertEqual(replacement.previous_assignment, old_movie.name)
        self.assertEqual(self.card.read_pads().raw, old_pads.raw)
        backup = session.commit()

        pads = self.card.read_pads()
        self.assertEqual((pads.record(first).movie, pads.record(first).end_frame), ("P10_0002.AVI", 30))
        self.assertEqual(pads.raw[neighbor.offset:], old_pads.raw[neighbor.offset:])
        self.assertEqual(old_movie.read_bytes(), old_media)
        self.assertEqual((backup / PAD_NAME).read_bytes(), old_pads.raw)
        self.assertEqual((backup / SYS_NAME).read_bytes(), old_settings)
        self.assertEqual(self.card.system_path.read_bytes(), old_settings)

    @unittest.skipUnless(FFMPEG, "FFmpeg not installed")
    def test_converts_valid_avi_with_an_incompatible_codec(self):
        assert FFMPEG is not None
        avi = self.root / "mpeg4 source.avi"
        subprocess.run([
            FFMPEG, "-v", "error", "-nostdin", "-i", str(self.make_mp4()),
            "-an", "-c:v", "copy", str(avi),
        ], check=True)
        session = ImportSession(self.card)
        self.assertIsNone(session.stage(avi, Slot(0)).avi)
        session.commit()
        self.assertEqual(self.card.read_pads().record(Slot(0)).end_frame, 25)

    @unittest.skipUnless(FFMPEG, "FFmpeg not installed")
    def test_conversion_failure_rolls_back_earlier_copy(self):
        valid = self.make_mp4()
        invalid = self.root / "invalid.mp4"
        invalid.write_bytes(b"Not a video file")
        old_pads = self.card.pad_path.read_bytes()
        session = ImportSession(self.card)
        session.stage(valid, Slot(0))
        session.stage(invalid, Slot(1))
        with self.assertRaisesRegex(FormatError, r"Could not convert invalid\.mp4"):
            session.commit()
        self.assertEqual(self.card.pad_path.read_bytes(), old_pads)
        self.assertEqual(list(self.card.media.glob("*.AVI")), [])
        self.assertFalse((self.card.root / ".p10-backups").exists())


if __name__ == "__main__":
    unittest.main()

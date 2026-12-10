"""Render slide images and synchronize them with per-slide narration WAVs."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import wave
from typing import Any


class VideoGenerationError(RuntimeError):
    """Raised when slide rendering or video assembly fails."""


@dataclass(frozen=True)
class VideoGenerationResult:
    output_path: Path
    timing_path: Path
    duration_seconds: float
    slide_count: int
    width: int
    height: int
    frame_rate: int


@dataclass(frozen=True)
class _SlideAudio:
    slide_number: int
    image_path: Path
    audio_path: Path
    audio_duration: float
    buffer_after: float


class PresentationVideoGenerator:
    """Create a slide-synchronized H.264/AAC video from a PPTX and narration WAVs.

    PowerPoint exports each slide to PNG. FFmpeg keeps each rendered slide on
    screen for the matching WAV duration, then inserts a configurable silent
    buffer before the following slide.
    """

    def __init__(
        self,
        *,
        ffmpeg_bin: str | None = None,
        ffprobe_bin: str | None = None,
        powershell_bin: str | None = None,
        width: int = 1920,
        height: int = 1080,
        frame_rate: int = 30,
        buffer_seconds: float = 1.0,
    ):
        self.ffmpeg_bin = ffmpeg_bin or shutil.which("ffmpeg")
        self.ffprobe_bin = ffprobe_bin or shutil.which("ffprobe")
        self.powershell_bin = powershell_bin or shutil.which("powershell") or shutil.which("pwsh")
        self.width = width
        self.height = height
        self.frame_rate = frame_rate
        self.buffer_seconds = buffer_seconds
        if self.width < 2 or self.height < 2 or self.frame_rate < 1:
            raise ValueError("Video dimensions and frame rate must be positive.")
        if not math.isfinite(self.buffer_seconds) or self.buffer_seconds < 0:
            raise ValueError("buffer_seconds must be a finite, non-negative number.")

    def generate(
        self,
        presentation_path: str | Path,
        normalized_json_path: str | Path,
        audio_dir: str | Path,
        output_path: str | Path,
        *,
        audio_manifest_path: str | Path | None = None,
        work_dir: str | Path | None = None,
        slides_directory: str | Path | None = None,
    ) -> VideoGenerationResult:
        presentation = Path(presentation_path).resolve()
        normalized_path = Path(normalized_json_path).resolve()
        audio_root = Path(audio_dir).resolve()
        destination = Path(output_path).resolve()
        if destination.suffix.lower() != ".mp4":
            raise VideoGenerationError("Output path must use the .mp4 extension.")
        work = Path(work_dir).resolve() if work_dir else destination.parent / f"{destination.stem}_work"
        slides_dir = Path(slides_directory).resolve() if slides_directory else work / "slides"
        if slides_directory is None:
            slides_dir.mkdir(parents=True, exist_ok=True)
        destination.parent.mkdir(parents=True, exist_ok=True)

        for path, label in ((presentation, "presentation"), (normalized_path, "normalized JSON")):
            if not path.is_file():
                raise VideoGenerationError(f"{label} file was not found: {path}")
        if not audio_root.is_dir():
            raise VideoGenerationError(f"Audio directory was not found: {audio_root}")
        if not self.ffmpeg_bin or not self.ffprobe_bin:
            raise VideoGenerationError("FFmpeg and ffprobe must be installed and available on PATH.")
        if slides_directory is not None and not slides_dir.is_dir():
            raise VideoGenerationError(f"Rendered slide image directory was not found: {slides_dir}")
        if slides_directory is None and not self.powershell_bin:
            raise VideoGenerationError("PowerShell is required to export PPTX slides through Microsoft PowerPoint.")

        try:
            document = json.loads(normalized_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise VideoGenerationError(f"Could not read normalized JSON '{normalized_path}': {exc}") from exc

        slide_items = [item for item in document.get("content_items", []) if item.get("kind") == "slide"]
        if not slide_items:
            raise VideoGenerationError("The normalized JSON contains no slide content items.")
        slide_number_by_content_id: dict[str, int] = {}
        ordered_slide_numbers: list[int] = []
        for ordinal, item in enumerate(slide_items, start=1):
            metadata = item.get("metadata", {})
            number = metadata.get("slide_number", item.get("index", ordinal))
            try:
                number = int(number)
            except (TypeError, ValueError):
                number = ordinal
            if number < 1 or number in ordered_slide_numbers:
                number = ordinal
            ordered_slide_numbers.append(number)
            slide_number_by_content_id[item["id"]] = number

        narration_by_slide: dict[int, dict[str, Any]] = {}
        for narration in document.get("narration", []):
            matched = [slide_number_by_content_id[item_id]
                       for item_id in narration.get("content_item_ids", [])
                       if item_id in slide_number_by_content_id]
            if not matched:
                continue
            number = matched[0]
            if number in narration_by_slide:
                raise VideoGenerationError(f"More than one narration item maps to slide {number}.")
            narration_by_slide[number] = narration

        missing_narrations = [number for number in ordered_slide_numbers if number not in narration_by_slide]
        if missing_narrations:
            raise VideoGenerationError(f"Slides have no narration: {missing_narrations}")

        manifest_by_slide: dict[int, dict[str, Any]] = {}
        if audio_manifest_path:
            manifest_path = Path(audio_manifest_path).resolve()
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise VideoGenerationError(f"Could not read audio manifest '{manifest_path}': {exc}") from exc
            for record in manifest.get("slides", []):
                try:
                    number = int(record["slide_number"])
                except (KeyError, TypeError, ValueError):
                    continue
                manifest_by_slide[number] = record

        if slides_directory is None:
            print(f"Exporting {len(ordered_slide_numbers)} slides from {presentation.name}...", flush=True)
            self._export_slides(presentation, slides_dir)
        else:
            print(f"Reusing slide images from {slides_dir}...", flush=True)
        slide_audio: list[_SlideAudio] = []
        for position, number in enumerate(ordered_slide_numbers):
            image = self._find_slide_image(slides_dir, number)
            audio = self._find_audio(number, narration_by_slide[number], manifest_by_slide, audio_root)
            if not image.is_file():
                raise VideoGenerationError(f"PowerPoint did not export an image for slide {number}: {image}")
            if not audio.is_file():
                raise VideoGenerationError(f"Narration WAV for slide {number} was not found: {audio}")
            duration = self._wav_duration(audio)
            buffer_after = self.buffer_seconds if position < len(ordered_slide_numbers) - 1 else 0.0
            slide_audio.append(_SlideAudio(number, image, audio, duration, buffer_after))

        timing_records = self._build_timing_records(slide_audio)
        timing_path = destination.with_name(f"{destination.stem}_timing.json")
        self._write_json_atomic(timing_path, {
            "video": str(destination),
            "presentation": str(presentation),
            "normalized_json": str(normalized_path),
            "audio_buffer_seconds": self.buffer_seconds,
            "duration_seconds": round(sum(record.audio_duration + record.buffer_after for record in slide_audio), 3),
            "slides": timing_records,
        })

        temporary_output = destination.with_name(f"{destination.stem}.rendering{destination.suffix or '.mp4'}")
        self._assemble(slide_audio, temporary_output)
        duration, stream_types = self._probe_video(temporary_output)
        expected_duration = sum(record.audio_duration + record.buffer_after for record in slide_audio)
        if "video" not in stream_types or "audio" not in stream_types:
            raise VideoGenerationError("FFmpeg output is missing a video or audio stream.")
        if abs(duration - expected_duration) > max(0.25, 2 / self.frame_rate):
            raise VideoGenerationError(
                f"Rendered duration {duration:.3f}s differs from expected {expected_duration:.3f}s."
            )
        temporary_output.replace(destination)
        print(f"Created {destination} ({duration:.2f}s)", flush=True)
        return VideoGenerationResult(
            destination, timing_path, duration, len(slide_audio), self.width, self.height, self.frame_rate,
        )

    def _export_slides(self, presentation: Path, slides_dir: Path) -> None:
        script = Path(__file__).with_name("render_pptx.ps1")
        if not script.is_file():
            raise VideoGenerationError(f"PowerPoint slide-export script was not found: {script}")
        command = [
            self.powershell_bin or "powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(script), "-PresentationPath", str(presentation), "-OutputDirectory", str(slides_dir),
            "-Width", str(self.width), "-Height", str(self.height),
        ]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
        except subprocess.TimeoutExpired as exc:
            raise VideoGenerationError("PowerPoint slide export timed out after five minutes.") from exc
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}"
            raise VideoGenerationError(f"PowerPoint could not export slide images: {detail}")

    def _assemble(self, slides: list[_SlideAudio], output: Path) -> None:
        command = [self.ffmpeg_bin or "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y"]
        for slide in slides:
            target_duration = slide.audio_duration + slide.buffer_after
            command.extend([
                "-loop", "1", "-framerate", str(self.frame_rate), "-t", f"{target_duration:.6f}",
                "-i", str(slide.image_path), "-i", str(slide.audio_path),
            ])

        filters: list[str] = []
        for index, slide in enumerate(slides):
            target_duration = slide.audio_duration + slide.buffer_after
            filters.append(
                f"[{index * 2}:v]scale={self.width}:{self.height}:force_original_aspect_ratio=decrease,"
                f"pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,"
                f"fps={self.frame_rate},format=yuv420p,trim=duration={target_duration:.6f},"
                f"setpts=PTS-STARTPTS[v{index}]"
            )
            audio_chain = f"[{index * 2 + 1}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            if slide.buffer_after > 0:
                audio_chain += f"apad=pad_dur={slide.buffer_after:.6f},"
            filters.append(
                f"{audio_chain}atrim=duration={target_duration:.6f},asetpts=PTS-STARTPTS[a{index}]"
            )
        concat_inputs = "".join(f"[v{index}][a{index}]" for index in range(len(slides)))
        filters.append(f"{concat_inputs}concat=n={len(slides)}:v=1:a=1[vout][aout]")
        command.extend([
            "-filter_complex", ";".join(filters), "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-r", str(self.frame_rate), "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-movflags", "+faststart", str(output),
        ])
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
        except subprocess.TimeoutExpired as exc:
            raise VideoGenerationError("FFmpeg video assembly timed out after 30 minutes.") from exc
        if completed.returncode != 0:
            detail = completed.stderr.strip() or f"exit code {completed.returncode}"
            raise VideoGenerationError(f"FFmpeg could not assemble the video: {detail[-4000:]}")

    def _probe_video(self, path: Path) -> tuple[float, set[str]]:
        command = [
            self.ffprobe_bin or "ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
            "-of", "json", str(path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
        if completed.returncode != 0:
            raise VideoGenerationError(f"ffprobe could not validate the rendered MP4: {completed.stderr.strip()}")
        try:
            probe = json.loads(completed.stdout)
            return float(probe["format"]["duration"]), {stream["codec_type"] for stream in probe.get("streams", [])}
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise VideoGenerationError(f"ffprobe returned invalid video metadata: {exc}") from exc

    @staticmethod
    def _find_slide_image(slides_dir: Path, slide_number: int) -> Path:
        for name in (f"Slide{slide_number}.PNG", f"Slide{slide_number}.png"):
            candidate = slides_dir / name
            if candidate.is_file():
                return candidate
        return slides_dir / f"Slide{slide_number}.PNG"

    @staticmethod
    def _find_audio(
        slide_number: int,
        narration: dict[str, Any],
        manifest: dict[int, dict[str, Any]],
        audio_root: Path,
    ) -> Path:
        record = manifest.get(slide_number)
        if record and record.get("status") not in {"complete", "already_complete"}:
            raise VideoGenerationError(f"Audio manifest marks slide {slide_number} as incomplete.")
        if record and record.get("audio_path"):
            return Path(record["audio_path"]).resolve()
        for audio_artifact in narration.get("metadata", {}).get("audio_artifacts", []):
            if audio_artifact.get("path"):
                return Path(audio_artifact["path"]).resolve()
        return audio_root / f"slide_{slide_number:02d}.wav"

    @staticmethod
    def _wav_duration(path: Path) -> float:
        try:
            with wave.open(str(path), "rb") as wav_file:
                rate = wav_file.getframerate()
                frames = wav_file.getnframes()
                if rate <= 0 or frames <= 0:
                    raise ValueError("WAV contains no audio frames")
                return frames / rate
        except (wave.Error, OSError, ValueError) as exc:
            raise VideoGenerationError(f"Invalid narration WAV '{path}': {exc}") from exc

    @staticmethod
    def _build_timing_records(slides: list[_SlideAudio]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        cursor = 0.0
        for slide in slides:
            end_speech = cursor + slide.audio_duration
            end_slide = end_speech + slide.buffer_after
            records.append({
                "slide_number": slide.slide_number,
                "image_path": str(slide.image_path),
                "audio_path": str(slide.audio_path),
                "start_seconds": round(cursor, 3),
                "speech_end_seconds": round(end_speech, 3),
                "slide_end_seconds": round(end_slide, 3),
                "audio_duration_seconds": round(slide.audio_duration, 3),
                "buffer_after_seconds": slide.buffer_after,
            })
            cursor = end_slide
        return records

    @staticmethod
    def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
        temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Generate a slide video synchronized to per-slide narration WAVs.")
    parser.add_argument("--presentation", required=True, help="Source PPTX file")
    parser.add_argument("--normalized-json", required=True, help="Pipeline normalized.json with slide narration mapping")
    parser.add_argument("--audio-dir", required=True, help="Directory containing slide_XX.wav narration files")
    parser.add_argument("--audio-manifest", help="Optional manifest.json that maps slide numbers to WAV paths")
    parser.add_argument("--output", required=True, help="Output MP4 path")
    parser.add_argument("--buffer-seconds", type=float, default=1.0, help="Silent pause between slides (default: 1 second)")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--work-dir", help="Directory for rendered slide PNGs")
    parser.add_argument("--slides-dir", help="Reuse existing SlideN.PNG renders instead of exporting through PowerPoint")
    args = parser.parse_args(argv)

    try:
        result = PresentationVideoGenerator(
            width=args.width,
            height=args.height,
            frame_rate=args.fps,
            buffer_seconds=args.buffer_seconds,
        ).generate(
            args.presentation,
            args.normalized_json,
            args.audio_dir,
            args.output,
            audio_manifest_path=args.audio_manifest,
            work_dir=args.work_dir,
            slides_directory=args.slides_dir,
        )
    except (VideoGenerationError, ValueError) as exc:
        print(f"Video generation failed: {exc}", file=sys.stderr)
        return 2
    print(f"Video: {result.output_path}")
    print(f"Timing map: {result.timing_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

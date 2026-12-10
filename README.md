# Context-Aware Multimodal Presentation Generation

This repository contains **Review 1 — Task 1** of the B.Tech CS(AI) project
*A Context-Aware Multimodal Presentation Generation Framework Using Few-Shot
Voice Cloning and Adaptive Speech Synthesis*.

The current prototype includes multimodal ingestion, narration generation,
semantic instruction parsing, and experimental speech-analysis adapters. The
end-to-end cloned-voice presentation video workflow is still under development.

## Scope

Implemented:

- input detection and validation for PPTX, PDF, video, audio, TXT, and DOCX;
- structured PPTX/PDF/text extraction;
- audio/video metadata extraction, video audio extraction, and pluggable ASR;
- a unified Pydantic/JSON schema;
- deterministic narration generation and an optional OpenAI-compatible LLM
  backend;
- semantic (not time-aligned) instruction parsing;
- a CLI, logging, and automated tests.

Available as optional or baseline components: word-level ASR alignment,
frame-based pitch/energy/rate measurements, a SpeechBrain speaker-embedding
adapter, a Piper TTS adapter, and Qwen3-TTS few-shot voice cloning. A Windows
video renderer exports PPTX slides through Microsoft PowerPoint and assembles
them with the matching narration WAVs through FFmpeg.

## Architecture

```text
PPTX / PDF / Video / Audio / TXT / DOCX
                 |
       validation + modality extractor
                 |
       NormalizedRepresentation (versioned JSON)
              /                         \
  NarrationGenerator              InstructionParser
              \                         /
                 narration + semantic control plan
```

Source content is immutable within a pipeline result. Generated narration and
the original user instruction are separate fields. Source timestamps only come
from an input media container or ASR; semantic directives intentionally have no
invented audio timing.

## Installation

Use Python 3.11+ and install the base dependencies:

```powershell
python -m pip install -r requirements.txt
```

For audio/video processing, install FFmpeg and ensure `ffmpeg` and `ffprobe`
are on `PATH`. Rendering PPTX slides to images currently requires Microsoft
PowerPoint on Windows. For local transcription, install the optional ASR dependencies:

```powershell
python -m pip install -r requirements-asr.txt
```

`faster-whisper` downloads the selected Whisper model on its first use. A CPU
machine can use `--asr-model base` (or `tiny`) and `--asr-compute-type int8`.
GPU use is optional.

## Configuration

The CLI reads the project `.env` file for OpenAI-compatible narration or
instruction planning; process environment variables take precedence:

```powershell
$env:LLM_API_KEY = "..."
$env:LLM_BASE_URL = "https://your-provider.example/v1"
$env:LLM_MODEL = "your-model"
```

For Gemini, install the SDK with `python -m pip install -r requirements-llm.txt`.
When `LLM_BASE_URL` points to Google's Gemini API host, the CLI uses the Gemini
SDK; other OpenAI-compatible providers continue to use the HTTP backend.

The default `template` narration mode is fully local and deterministic. Use
`--narration-mode api` for LLM-generated narration per slide/page/section. The
LLM mode creates a spoken explanation of the source rather than reading its
sentences or bullets verbatim. The extracted source remains unchanged under
`content_items`; the explanatory talk track is stored separately under
`narration`. API narration follows presentation flow: it opens with a greeting,
uses transitions between sections, and closes with a short recap and thanks.
The default greeting is “Hello everyone”; choose another with
`--narration-greeting morning|afternoon|evening|hello_everyone`. The default
instruction parser is rule-based and produces a semantic plan.

## Run

```powershell
# Preserve a supplied script and add a semantic plan
python main.py --input samples/script.txt --instruction "Speak calmly during the introduction" --output-dir outputs/text

# PPTX/PDF with deterministic narration
python main.py --input samples/deck.pptx --generate-narration --instruction "Emphasize the accuracy value" --output-dir outputs/pptx
python main.py --input samples/report.pdf --generate-narration --output-dir outputs/pdf

# Audio/video: requires FFmpeg and faster-whisper
python main.py --input samples/talk.wav --asr-model base --output-dir outputs/audio
python main.py --input samples/talk.mp4 --asr-model base --output-dir outputs/video

# Use the LLM settings from .env to generate narration scripts
python main.py --input samples/deck.pptx --generate-narration --narration-mode api --output-dir outputs/api

# Generate per-slide cloned-voice WAV files with the local Qwen3-TTS model
python main.py --input samples/mqtt.pptx --generate-narration --narration-mode api --generate-audio --output-dir outputs/qwen_clone
```

Each run writes `<output-dir>/normalized.json`. Video-derived WAV files are
placed in `<output-dir>/derived/` and referenced under `artifacts`.

## Browser workspace

Start the local demo server with:

```powershell
python demo.py
```

Then open `http://127.0.0.1:8765` in a browser. The local workspace accepts a
source file, lets you choose template or API narration, select an opening
greeting for presentation-style narration, accepts an optional custom WAV voice
reference and transcript, and provides controls for speech analysis and PPTX
video rendering. API mode uses the project `.env`; credentials are not
displayed in the page. The interface shows job progress and logs, then
offers the normalized JSON, generated WAVs, and (for PPTX) the rendered MP4 and
timing map. Jobs and outputs are saved under `outputs/browser_demo/jobs/`.
LLM narration requires outbound HTTPS access from the Python process running
`demo.py`; pipeline workers inherit that process's network restrictions. Start
the server from a terminal with access to the configured LLM host.

Only one generation job runs at a time to avoid competing for local GPU memory.
The browser upload limit is 500 MB. Video generation requires PPTX, narration,
and cloned audio; a silent pause between slides is configurable. The server
binds to localhost only. Custom reference audio must be WAV and needs its
transcript; otherwise the CLI’s configured default reference is used.

## Generate a synchronized presentation video

After producing one narration WAV per slide, render a 1080p MP4 with a one
second silent hold between slides. The slide remains visible during the pause;
the final slide has no trailing pause.

```powershell
python render_video.py `
  --presentation samples/mqtt.pptx `
  --normalized-json outputs/browser_demo/<run-id>/normalized.json `
  --audio-dir outputs/qwen_voice_clone/slides `
  --audio-manifest outputs/qwen_voice_clone/slides/manifest.json `
  --output outputs/qwen_voice_clone/presentation.mp4 `
  --buffer-seconds 1.0
```

When PowerPoint slide images were already exported in a previous run, pass
`--slides-dir path/to/slides` to reuse them and skip PowerPoint COM export. This
is useful for resuming a render from existing narration WAV files.

The renderer writes a `<video-name>_timing.json` file with each slide's start,
speech-end, and slide-end timestamps. Use `--width`, `--height`, `--fps`, and
`--buffer-seconds` to adjust the video format and pauses.

## Development sequence

1. Extract source content and generate an editable narration script with the
   LLM (current step; saved in `normalized.json`).
2. Qwen3-TTS narration voice cloning is now integrated as an optional pipeline
   stage; verify output quality and refine reference-voice controls.
3. Align generated speech to narration segments and associate them with
   slides/pages.
4. Render slides to video and synchronize each slide duration to its narration;
   slide rendering and audio timing are now implemented for PPTX.

## Output outline

```json
{
  "schema_version": "1.0",
  "input": {"kind": "pptx", "metadata": {}},
  "content_items": [{"kind": "slide", "index": 1, "text": "..."}],
  "narration": [{"origin": "generated", "content_item_ids": ["..."]}],
  "instructions": {"raw_text": "Emphasize accuracy"},
  "semantic_control_plan": {
    "status": "semantic_pending_alignment",
    "directives": [{"target": {"selector_value": "accuracy"}, "attributes": {"emphasis": 0.9}}]
  }
}
```

## Limitations

- PDF OCR is intentionally not enabled in this review. Image-only pages are
  retained as empty pages with an explicit warning.
- Slide images, charts, and video imagery are not interpreted.
- Media transcription requires the optional local model/runtime; the pipeline
  gives an actionable error if it is unavailable.
- ASR word/segment timestamps are source evidence, not forced alignment.
- The rule parser recognizes common control phrasing. An API parser is optional
  and always schema-validated; neither parser assigns future audio timestamps.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The test suite generates PPTX, PDF, TXT, WAV, and mocked-FFmpeg video fixtures
at runtime. It verifies actual extractor fields and normalized JSON, rather
than merely checking that calls do not raise errors.

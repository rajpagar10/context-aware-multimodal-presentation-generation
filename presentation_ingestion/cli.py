from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from urllib.parse import urlparse

from .errors import PipelineError
from .instructions import ApiInstructionParser, RuleBasedInstructionParser
from .llm import GoogleGenAIBackend, OpenAICompatibleBackend, load_project_env
from .narration import ApiNarrationGenerator, TemplateNarrationGenerator
from .pipeline import IngestionPipeline, PipelineConfig
from .transcription import FasterWhisperTranscriber
from .tts import Qwen3TTSVoiceCloneEngine
from .utils import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Review 1 multimodal ingestion and semantic-instruction pipeline")
    parser.add_argument("--input", required=True, help="PPTX, PDF, video, audio, TXT, or DOCX input")
    parser.add_argument("--output-dir", required=True, help="Directory for normalized.json and derived media")
    parser.add_argument("--instruction", help="Natural-language semantic delivery instruction")
    parser.add_argument("--generate-narration", action="store_true", help="Generate narration for document/presentation content")
    parser.add_argument("--rewrite-existing-speech", action="store_true", help="Explicitly allow narration generation for audio/video transcripts")
    parser.add_argument("--enable-speech-analysis", action="store_true", help="Run Task 2 speech analysis (word alignment, prosody, speaker embedding)")
    parser.add_argument("--generate-audio", action="store_true", help="Synthesize each narration item as a cloned-voice WAV")
    parser.add_argument("--reference-audio", help="Voice-clone reference WAV (defaults to samples/yuv.wav)")
    parser.add_argument("--reference-text-file", help="Transcript of the reference WAV (defaults to voice_references/yuv_ref.txt)")
    parser.add_argument("--tts-model", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base", help="Local Qwen3-TTS Base model name or path")
    parser.add_argument("--tts-device", default="auto", choices=("auto", "cpu", "cuda"), help="Qwen model device")
    parser.add_argument("--narration-mode", choices=("template", "api"), default="template")
    parser.add_argument(
        "--narration-greeting", choices=("morning", "afternoon", "evening", "hello_everyone"),
        default="hello_everyone", help="Opening greeting for API-generated presentation narration",
    )
    parser.add_argument("--instruction-mode", choices=("rule", "api"), default="rule")
    parser.add_argument("--asr-model", default="base", help="faster-whisper model name")
    parser.add_argument("--asr-device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--asr-compute-type", default="int8")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    try:
        if "api" in {args.narration_mode, args.instruction_mode}:
            load_project_env()
        backend = None
        if "api" in {args.narration_mode, args.instruction_mode}:
            if urlparse(os.getenv("LLM_BASE_URL", "")).hostname == "generativelanguage.googleapis.com":
                backend = GoogleGenAIBackend()
            else:
                backend = OpenAICompatibleBackend()
        narrator = ApiNarrationGenerator(backend, greeting=args.narration_greeting) if args.narration_mode == "api" and backend else TemplateNarrationGenerator()
        instruction_parser = ApiInstructionParser(backend) if args.instruction_mode == "api" and backend else RuleBasedInstructionParser()
        tts_engine = None
        if args.generate_audio:
            project_root = Path(__file__).resolve().parent.parent
            reference_audio = Path(args.reference_audio) if args.reference_audio else project_root / "samples" / "yuv.wav"
            reference_text_path = Path(args.reference_text_file) if args.reference_text_file else project_root / "voice_references" / "yuv_ref.txt"
            if not reference_text_path.is_file():
                raise PipelineError("Reference transcript file was not found.", stage="tts", path=str(reference_text_path), modality="audio")
            reference_text = reference_text_path.read_text(encoding="utf-8-sig").strip()
            tts_engine = Qwen3TTSVoiceCloneEngine(
                reference_audio, reference_text, model_name=args.tts_model, device=args.tts_device,
            )
        pipeline = IngestionPipeline(
            PipelineConfig(Path(args.output_dir), generate_narration=args.generate_narration, rewrite_existing_speech=args.rewrite_existing_speech, enable_speech_analysis=args.enable_speech_analysis, generate_audio=args.generate_audio),
            transcriber=FasterWhisperTranscriber(args.asr_model, args.asr_device, args.asr_compute_type), narrator=narrator,
            instruction_parser=instruction_parser, tts_engine=tts_engine,
        )
        _, output = pipeline.run(args.input, instruction=args.instruction)
    except PipelineError as exc:
        logging.error("Pipeline failed at %s for %s (%s): %s", exc.stage, exc.path or args.input, exc.modality or "unknown modality", exc)
        return 2
    except ValueError as exc:
        logging.error("Pipeline returned invalid structured data: %s", exc)
        return 2
    print(output)
    return 0

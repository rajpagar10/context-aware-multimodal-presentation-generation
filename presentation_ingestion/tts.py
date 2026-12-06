"""Replaceable local text-to-speech engines for the Task 2 baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any
import wave

from .errors import DependencyUnavailableError, PipelineError

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TTSResult:
    """A validated WAV artifact created by a TTS engine."""

    output_path: Path
    sample_rate: int
    duration_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


class TTSEngine(ABC):
    """Replaceable interface for text-to-WAV synthesis."""

    @abstractmethod
    def synthesize(self, text: str, output_path: str | Path) -> TTSResult:
        """Synthesize non-empty text to a valid WAV file."""


class PiperTTSEngine(TTSEngine):
    """Lazy Piper TTS adapter for one locally available voice model.

    ``model_path`` must point to a Piper ``.onnx`` voice model (with its
    corresponding ``.onnx.json`` configuration available to Piper). Piper
    writes PCM WAV directly; its model and runtime are never loaded on module
    import or engine construction. CUDA is used only when an ONNX Runtime CUDA
    provider is available; otherwise the backend uses CPU.
    """

    backend_name = "piper-tts"

    def __init__(
        self,
        model_path: str | Path,
        *,
        config_path: str | Path | None = None,
        use_cuda: bool | None = None,
        voice_loader: Callable[[Path, Path | None, bool], object] | None = None,
    ):
        self.model_path = Path(model_path)
        self.config_path = Path(config_path) if config_path is not None else None
        self.use_cuda = use_cuda
        self._voice_loader = voice_loader or self._load_piper_voice
        self._voice: object | None = None
        self._active_use_cuda: bool | None = None

    def synthesize(self, text: str, output_path: str | Path) -> TTSResult:
        """Synthesize text through Piper and validate its non-empty WAV output."""
        if not isinstance(text, str) or not text.strip():
            raise PipelineError("TTS requires non-empty text.", stage="tts", modality="audio")

        destination = Path(output_path)
        if destination.suffix.lower() != ".wav":
            raise PipelineError("TTS output_path must use the .wav extension.", stage="tts", path=str(destination), modality="audio")
        if destination.exists() and destination.is_dir():
            raise PipelineError("TTS output_path must be a file, not a directory.", stage="tts", path=str(destination), modality="audio")
        destination.parent.mkdir(parents=True, exist_ok=True)

        voice = self._get_voice()
        try:
            with wave.open(str(destination), "wb") as wav_file:
                voice.synthesize(text.strip(), wav_file)  # type: ignore[attr-defined]
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(
                f"Piper could not synthesize speech: {exc}",
                stage="tts",
                path=str(destination),
                modality="audio",
            ) from exc

        try:
            with wave.open(str(destination), "rb") as wav_file:
                sample_rate = wav_file.getframerate()
                frame_count = wav_file.getnframes()
                if sample_rate <= 0 or frame_count <= 0:
                    raise ValueError("WAV has no valid audio frames")
                duration_seconds = frame_count / sample_rate
        except (wave.Error, OSError, ValueError) as exc:
            raise PipelineError(
                f"Piper did not produce a valid non-empty WAV file: {exc}",
                stage="tts",
                path=str(destination),
                modality="audio",
            ) from exc

        return TTSResult(
            output_path=destination,
            sample_rate=sample_rate,
            duration_seconds=duration_seconds,
            metadata={
                "backend": self.backend_name,
                "model": self.model_path.name,
                "device": "cuda" if self._active_use_cuda else "cpu",
            },
        )

    def _get_voice(self) -> object:
        if self._voice is not None:
            return self._voice
        if not self.model_path.is_file():
            raise PipelineError(
                f"Piper voice model was not found: '{self.model_path}'.",
                stage="tts",
                path=str(self.model_path),
                modality="audio",
            )

        self._active_use_cuda = self.use_cuda if self.use_cuda is not None else self._default_use_cuda()
        try:
            self._voice = self._voice_loader(self.model_path, self.config_path, self._active_use_cuda)
        except DependencyUnavailableError:
            raise
        except Exception as exc:
            raise PipelineError(
                f"Could not load Piper voice model '{self.model_path.name}': {exc}",
                stage="tts",
                path=str(self.model_path),
                modality="audio",
            ) from exc
        return self._voice

    @staticmethod
    def _load_piper_voice(model_path: Path, config_path: Path | None, use_cuda: bool) -> object:
        try:
            from piper import PiperVoice
        except ImportError as exc:
            raise DependencyUnavailableError(
                "Baseline TTS requires Piper. Install requirements-tts.txt and provide a local Piper voice model.",
                stage="tts",
                modality="audio",
            ) from exc
        return PiperVoice.load(model_path, config_path=config_path, use_cuda=use_cuda)

    @staticmethod
    def _default_use_cuda() -> bool:
        try:
            import onnxruntime
        except ImportError:
            return False
        return "CUDAExecutionProvider" in onnxruntime.get_available_providers()


class Qwen3TTSVoiceCloneEngine(TTSEngine):
    """Few-shot voice cloning with Qwen3-TTS Base and a local reference clip."""

    backend_name = "qwen3-tts-voice-clone"

    def __init__(
        self,
        reference_audio: str | Path,
        reference_text: str,
        *,
        model_name: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device: str = "auto",
        language: str = "English",
        model_loader: Callable[[str, str, object], object] | None = None,
    ):
        self.reference_audio = Path(reference_audio)
        self.reference_text = reference_text.strip()
        self.model_name = model_name
        self.requested_device = device
        self.language = language
        self._model_loader = model_loader or self._load_qwen_model
        self._model: object | None = None
        self._clone_prompt: object | None = None
        self._active_device: str | None = None

    def synthesize(self, text: str, output_path: str | Path) -> TTSResult:
        if not isinstance(text, str) or not text.strip():
            raise PipelineError("TTS requires non-empty text.", stage="tts", modality="audio")
        if not self.reference_audio.is_file():
            raise PipelineError(
                f"Voice-clone reference audio was not found: '{self.reference_audio}'.",
                stage="tts", path=str(self.reference_audio), modality="audio",
            )
        if not self.reference_text:
            raise PipelineError("Voice-clone reference transcript must not be empty.", stage="tts", modality="audio")

        destination = Path(output_path)
        if destination.suffix.lower() != ".wav" or destination.exists() and destination.is_dir():
            raise PipelineError("TTS output_path must be a WAV file.", stage="tts", path=str(destination), modality="audio")
        destination.parent.mkdir(parents=True, exist_ok=True)

        try:
            model = self._get_model()
            prompt = self._get_clone_prompt(model)
            LOGGER.info("Synthesizing narration to %s", destination.name)
            max_new_tokens = max(192, min(2048, int(len(text.strip()) * 1.15) + 32))
            wavs, sample_rate = model.generate_voice_clone(  # type: ignore[attr-defined]
                text=text.strip(), language=self.language, voice_clone_prompt=prompt,
                max_new_tokens=max_new_tokens,
            )
            if not wavs or sample_rate <= 0:
                raise ValueError("Qwen returned no audio or an invalid sample rate")
            import soundfile as sf
            sf.write(str(destination), wavs[0], sample_rate, subtype="PCM_16", format="WAV")
            LOGGER.info("Wrote cloned-voice audio: %s", destination)
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(
                f"Qwen3-TTS voice cloning failed: {exc}", stage="tts", path=str(destination), modality="audio",
            ) from exc

        try:
            with wave.open(str(destination), "rb") as wav_file:
                sample_rate = wav_file.getframerate()
                frame_count = wav_file.getnframes()
                if sample_rate <= 0 or frame_count <= 0:
                    raise ValueError("WAV has no valid audio frames")
                duration_seconds = frame_count / sample_rate
        except (wave.Error, OSError, ValueError) as exc:
            raise PipelineError(
                f"Qwen3-TTS did not produce a valid WAV file: {exc}",
                stage="tts", path=str(destination), modality="audio",
            ) from exc

        return TTSResult(
            output_path=destination,
            sample_rate=sample_rate,
            duration_seconds=duration_seconds,
            metadata={
                "backend": self.backend_name,
                "model": self.model_name,
                "device": self._active_device,
                "reference_audio": self.reference_audio.name,
                "voice_clone_mode": "in_context_learning",
                "max_new_tokens": max_new_tokens,
            },
        )

    def _get_model(self) -> object:
        if self._model is not None:
            return self._model
        try:
            import torch
        except ImportError as exc:
            raise DependencyUnavailableError(
                "Qwen3-TTS requires PyTorch. Install the PyTorch build that matches your CUDA setup and requirements-tts.txt.",
                stage="tts", modality="audio",
            ) from exc
        self._active_device = self.requested_device
        if self._active_device == "auto":
            self._active_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif self._active_device == "cuda":
            self._active_device = "cuda:0"
        dtype = torch.float32
        if self._active_device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        try:
            LOGGER.info("Loading Qwen3-TTS model %s on %s", self.model_name, self._active_device)
            self._model = self._model_loader(self.model_name, self._active_device, dtype)
            LOGGER.info("Qwen3-TTS model loaded")
        except DependencyUnavailableError:
            raise
        except Exception as exc:
            raise PipelineError(
                f"Could not load Qwen3-TTS model '{self.model_name}': {exc}", stage="tts", modality="audio",
            ) from exc
        return self._model

    def _get_clone_prompt(self, model: object) -> object:
        if self._clone_prompt is None:
            try:
                LOGGER.info("Preparing voice-clone prompt from %s", self.reference_audio.name)
                self._clone_prompt = model.create_voice_clone_prompt(  # type: ignore[attr-defined]
                    ref_audio=str(self.reference_audio), ref_text=self.reference_text,
                )
                LOGGER.info("Voice-clone prompt is ready")
            except Exception as exc:
                raise PipelineError(
                    f"Could not prepare the Qwen voice-clone reference: {exc}",
                    stage="tts", path=str(self.reference_audio), modality="audio",
                ) from exc
        return self._clone_prompt

    @staticmethod
    def _load_qwen_model(model_name: str, device: str, dtype: object) -> object:
        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise DependencyUnavailableError(
                "Qwen3-TTS requires qwen-tts. Install requirements-tts.txt.", stage="tts", modality="audio",
            ) from exc
        model_path = Path(model_name)
        if not model_path.is_dir():
            try:
                from huggingface_hub import snapshot_download
                model_path = Path(snapshot_download(model_name, local_files_only=True))
            except Exception as exc:
                raise PipelineError(
                    f"Qwen3-TTS model '{model_name}' is not available in the local Hugging Face cache. "
                    "Download it first, then run voice cloning again.", stage="tts", modality="audio",
                ) from exc
        load_options: dict[str, object] = {}
        try:
            from importlib.util import find_spec
            if find_spec("flash_attn") is not None and device.startswith("cuda"):
                load_options["attn_implementation"] = "flash_attention_2"
                LOGGER.info("FlashAttention 2 is available; enabling it for Qwen3-TTS")
        except (ImportError, ValueError):
            # FlashAttention is an optional acceleration; keep the default backend otherwise.
            pass
        return Qwen3TTSModel.from_pretrained(
            str(model_path), device_map=device, dtype=dtype, local_files_only=True, **load_options,
        )

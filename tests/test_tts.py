from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from presentation_ingestion.errors import PipelineError
from presentation_ingestion.tts import PiperTTSEngine, Qwen3TTSVoiceCloneEngine, TTSEngine, TTSResult


class FakeVoice:
    def synthesize(self, text: str, wav_file: wave.Wave_write) -> None:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * 160)


class FakeTTSEngine(TTSEngine):
    def synthesize(self, text: str, output_path: str | Path) -> TTSResult:
        return TTSResult(Path(output_path), 16000, 0.01, {"backend": "fake"})


class TTSTests(unittest.TestCase):
    def _engine(self, model_path: Path, loaded_devices: list[bool] | None = None) -> PiperTTSEngine:
        def load_voice(_: Path, __: Path | None, use_cuda: bool) -> FakeVoice:
            if loaded_devices is not None:
                loaded_devices.append(use_cuda)
            return FakeVoice()

        return PiperTTSEngine(model_path, voice_loader=load_voice)

    def test_abstraction_is_replaceable(self) -> None:
        result = FakeTTSEngine().synthesize("Hello", "output.wav")

        self.assertIsInstance(FakeTTSEngine(), TTSEngine)
        self.assertEqual(result.output_path, Path("output.wav"))
        self.assertEqual(result.metadata["backend"], "fake")

    def test_piper_writes_and_validates_wav_with_metadata(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            model_path = root / "voice.onnx"
            model_path.touch()
            output_path = root / "nested" / "baseline.wav"

            result = self._engine(model_path).synthesize("Hello, world.", output_path)

            self.assertEqual(result.output_path, output_path)
            self.assertTrue(output_path.exists())
            self.assertEqual(result.sample_rate, 16000)
            self.assertGreater(result.duration_seconds, 0)
            self.assertEqual(result.metadata["backend"], "piper-tts")
            self.assertEqual(result.metadata["model"], "voice.onnx")
            self.assertEqual(result.metadata["device"], "cpu")
            with wave.open(str(output_path), "rb") as wav_file:
                self.assertEqual(wav_file.getframerate(), 16000)
                self.assertGreater(wav_file.getnframes(), 0)

    def test_qwen_voice_clone_reuses_reference_prompt_and_writes_wav(self) -> None:
        class FakeQwenModel:
            def __init__(self) -> None:
                self.prompt_calls = 0
                self.generated_texts: list[str] = []

            def create_voice_clone_prompt(self, *, ref_audio: str, ref_text: str) -> list[str]:
                self.prompt_calls += 1
                self.asserted_reference = (Path(ref_audio).name, ref_text)
                return ["cached-prompt"]

            def generate_voice_clone(
                self, *, text: str, language: str, voice_clone_prompt: list[str], max_new_tokens: int
            ):
                self.generated_texts.append(text)
                self.asserted_generation = (language, voice_clone_prompt, max_new_tokens)
                return [np.zeros(3200, dtype=np.float32)], 16000

        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            with wave.open(str(reference), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(b"\0\0" * 1600)
            model = FakeQwenModel()
            engine = Qwen3TTSVoiceCloneEngine(reference, "Reference words")
            engine._model = model
            engine._active_device = "cpu"

            first = engine.synthesize("First sentence.", root / "first.wav")
            second = engine.synthesize("Second sentence.", root / "second.wav")

            self.assertEqual(model.prompt_calls, 1)
            self.assertEqual(model.generated_texts, ["First sentence.", "Second sentence."])
            self.assertEqual(model.asserted_generation[2], 192)
            self.assertEqual(first.metadata["max_new_tokens"], 192)
            self.assertEqual(model.asserted_reference, ("reference.wav", "Reference words"))
            self.assertEqual(model.asserted_generation, ("English", ["cached-prompt"], 192))
            self.assertEqual(first.sample_rate, 16000)
            self.assertEqual(second.duration_seconds, 0.2)
            self.assertEqual(first.metadata["backend"], "qwen3-tts-voice-clone")

    def test_qwen_voice_clone_requires_reference_audio_and_text(self) -> None:
        engine = Qwen3TTSVoiceCloneEngine("missing.wav", "")
        with self.assertRaisesRegex(PipelineError, "reference audio was not found"):
            engine.synthesize("A sentence.", "output.wav")

    def test_empty_text_and_non_wav_output_are_rejected(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            model_path = root / "voice.onnx"
            model_path.touch()
            engine = self._engine(model_path)

            with self.assertRaises(PipelineError):
                engine.synthesize("   ", root / "baseline.wav")
            with self.assertRaises(PipelineError):
                engine.synthesize("Hello", root / "baseline.mp3")

    def test_cpu_fallback_and_lazy_model_loading(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            model_path = root / "voice.onnx"
            model_path.touch()
            loaded_devices: list[bool] = []
            with patch.object(PiperTTSEngine, "_default_use_cuda", return_value=False):
                engine = self._engine(model_path, loaded_devices)
                self.assertEqual(loaded_devices, [])
                engine.synthesize("Hello", root / "baseline.wav")

            self.assertEqual(loaded_devices, [False])


if __name__ == "__main__":
    unittest.main()

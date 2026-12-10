from __future__ import annotations

import json
import unittest

from presentation_ingestion.models import ContentItem, ContentKind, ContentStructure
from presentation_ingestion.narration import ApiNarrationGenerator


class RecordingBackend:
    name = "recording"

    def __init__(self) -> None:
        self.system_prompt = ""
        self.user_prompt = ""

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        return "The figures show how the main result improves over time."


class ApiNarrationGeneratorTests(unittest.TestCase):
    def test_prompt_requests_an_explanatory_talk_track_without_reading_source_verbatim(self) -> None:
        backend = RecordingBackend()
        item = ContentItem(
            id="content_1",
            kind=ContentKind.SLIDE,
            index=1,
            text="Accuracy increased from 82% to 94%. Latency fell from 210 ms to 120 ms.",
            structure=ContentStructure(
                title="Evaluation results",
                bullets=["Accuracy: 82% → 94%", "Latency: 210 ms → 120 ms"],
                speaker_notes="Explain the practical impact.",
            ),
        )

        narration = ApiNarrationGenerator(backend).generate(item)

        self.assertEqual(narration, "The figures show how the main result improves over time.")
        self.assertIn("spoken explanation", backend.system_prompt)
        self.assertIn("Substantially rephrase the source", backend.system_prompt)
        self.assertIn("Do not invent facts", backend.system_prompt)
        self.assertIn("make a property sound stronger than the source", backend.system_prompt)
        self.assertIn("unless the source explicitly states them", backend.system_prompt)
        self.assertIn("avoid a bullet-by-bullet reading", backend.system_prompt)
        self.assertIn("not as a script to repeat", backend.user_prompt)
        source_payload = json.loads(backend.user_prompt.split("\n\n", 1)[1])
        self.assertEqual(source_payload["source_content"], item.text)
        self.assertNotIn("original_text", source_payload)


if __name__ == "__main__":
    unittest.main()

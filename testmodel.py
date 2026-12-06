import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

# Load the model
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    device_map="cuda:0",
    dtype=torch.bfloat16,
    #attn_implementation="flash_attention_2",
)

# Reference audio for cloning
ref_audio = "context-aware-multimodal-presentation-generation/samples/yuv.wav"
ref_text  = "Nature is a wonderful gift that surrounds us everyday, it includes tall green tress, bright flowers, flowing rivers and fresh air that helps all living things breathe and grow. Spending time outdoors makes us feel calm and happy. Because nature takes care of us we must protect it by not wasting water or cutting down too many trees."

# Generate speech
wavs, sr = model.generate_voice_clone(
    text="The main objective of our project is to build a context-aware multimodal presentation generation framework. The first objective is to accept different types of input, including PPTX, PDF, DOCX, TXT, audio and video, and convert all of them into a common, versioned JSON representation. The second objective is to automatically generate narration from this content and convert user instructions, such as speaking calmly or emphasizing a particular point, into a structured semantic speech-control plan. The third objective is to clone a user's voice using approximately ten seconds of reference audio, while supporting different emotion styles and speech-speed control. Finally, we want to combine both systems so that the presentation content is first understood and converted into narration and control instructions, and then this information is passed to the voice-cloning system to generate expressive speech. In later stages, we also plan to incorporate speaker verification, alignment, pitch, energy and emotion analysis for more precise prosody control.",
    language="English",
    ref_audio=ref_audio,
    ref_text=ref_text,
)

# Save the resulting audio
sf.write("yuv_voice_clone.wav", wavs[0], sr)

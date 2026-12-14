"""Download the speech models before starting the local server."""
from pathlib import Path
from faster_whisper import WhisperModel
from huggingface_hub import hf_hub_download
from shutil import copyfile

root = Path(__file__).resolve().parent
if __name__ == "__main__":
    print("Preparing Whisper tiny.en")
    WhisperModel("tiny.en", device="cpu", compute_type="int8")
    for ext in (".onnx", ".onnx.json"):
        name = "en_US-lessac-medium" + ext
        path = root / name
        if not path.exists():
            src = hf_hub_download("rhasspy/piper-voices", "en/en_US/lessac/medium/" + name)
            copyfile(src, path)
        print("Ready", name)

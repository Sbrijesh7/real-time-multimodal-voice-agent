"""Measure the first streamed audio clip using a repeatable local replay."""

import argparse
import asyncio
import csv
import math
import struct
import wave
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from statistics import median
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps
from websockets import connect
from websockets.exceptions import WebSocketException


SAMPLE_RATE = 16_000
FRAME_SECONDS = 0.020
FRAME_SAMPLES = 320
FRAME_BYTES = FRAME_SAMPLES * 2
DEFAULT_VOICE = Path(__file__).with_name("en_US-lessac-medium.onnx")


@dataclass
class Result:
    run: int
    status: str = "ok"
    transcript: str = ""
    scene_check: str = "unknown"
    route: str = "unknown"
    first_phrase: str = ""
    source_end_to_first_audio_ms: float | None = None
    speech_end_event_to_first_audio_ms: float | None = None


def make_image(path: Path, width_limit=320) -> bytes:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        width = min(width_limit, image.width)
        height = max(1, round(image.height * width / image.width))
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        output = BytesIO()
        image.save(output, format="JPEG", quality=70)
        return output.getvalue()


def make_question_samples(voice_path: Path, question: str) -> np.ndarray:
    from piper_tts import PiperVoice

    voice = PiperVoice.load(str(voice_path))
    wav = BytesIO()
    with wave.open(wav, "wb") as output:
        voice.synthesize_wav(question, output)
    wav.seek(0)

    with wave.open(wav, "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("The Piper voice must produce mono, 16-bit WAV audio.")
        source_rate = source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")

    return trim_and_resample(samples, source_rate)


def trim_and_resample(samples: np.ndarray, source_rate: int) -> np.ndarray:
    if samples.size == 0:
        raise ValueError("Piper produced no audio.")

    if source_rate != SAMPLE_RATE:
        duration_samples = max(1, round(len(samples) * SAMPLE_RATE / source_rate))
        positions = np.arange(duration_samples) * source_rate / SAMPLE_RATE
        samples = np.rint(
            np.interp(positions, np.arange(len(samples)), samples)
        ).astype("<i2")

    levels = np.abs(samples.astype(np.int32))
    threshold = max(64, round(int(levels.max()) * 0.01))
    audible = np.flatnonzero(levels >= threshold)
    if audible.size == 0:
        raise ValueError("The generated question contains no audible speech.")

    return samples[audible[0] : audible[-1] + 1]


async def send_question(socket, samples: np.ndarray, source_end: asyncio.Future):
    loop = asyncio.get_running_loop()
    lead_in = 10 * FRAME_SAMPLES
    speech_stop = lead_in + len(samples)
    final_speech_frame = math.ceil(speech_stop / FRAME_SAMPLES)
    final_frame_padding = final_speech_frame * FRAME_SAMPLES - speech_stop

    # Include 200 ms of lead-in and 800 ms of silence after the last speech frame.
    pcm = np.pad(samples, (lead_in, final_frame_padding + 40 * FRAME_SAMPLES))
    pcm_bytes = pcm.astype("<i2", copy=False).tobytes()
    started_at = loop.time()

    for offset in range(0, len(pcm_bytes), FRAME_BYTES):
        frame_number = offset // FRAME_BYTES + 1
        send_at = started_at + frame_number * FRAME_SECONDS
        await asyncio.sleep(max(0, send_at - loop.time()))

        # The browser normally sends a packet after capturing the whole frame.
        if frame_number == final_speech_frame:
            source_end.set_result(loop.time() - final_frame_padding / SAMPLE_RATE)
        await socket.send(pcm_bytes[offset : offset + FRAME_BYTES])


async def collect_result(socket, source_end: asyncio.Future, result: Result):
    loop = asyncio.get_running_loop()
    speech_starts = 0
    confirmed_end_at = None
    active_turn = None

    async for message in socket:
        received_at = loop.time()

        if isinstance(message, str):
            if message == "speech_started":
                speech_starts += 1
            elif message.startswith("speech_ended:"):
                confirmed_end_at = received_at
                active_turn = int(message.split(":", 1)[1])
            elif message.startswith("First phrase: "):
                result.first_phrase = message.removeprefix("First phrase: ")
            elif message.startswith("Scene check: "):
                result.scene_check = message.removeprefix("Scene check: ")
            elif message.startswith("Route: "):
                result.route = message[7:]
            elif message.startswith("Transcript: "):
                result.transcript = message.removeprefix("Transcript: ")
            elif message.startswith("Gemini request failed"):
                result.status = message
                return
            continue

        if len(message) <= 4 or message[4:8] != b"RIFF":
            continue

        turn_id = struct.unpack_from("!I", message)[0]
        if turn_id != active_turn:
            continue

        if speech_starts != 1:
            result.status = f"question split into {speech_starts} speech starts"
            return

        if not source_end.done() or confirmed_end_at is None:
            result.status = "audio arrived before the question boundary was recorded"
            return

        if confirmed_end_at < source_end.result():
            result.status = "server ended the turn before the replay finished"
            return

        result.source_end_to_first_audio_ms = round(
            (received_at - source_end.result()) * 1000, 1
        )
        result.speech_end_event_to_first_audio_ms = round(
            (received_at - confirmed_end_at) * 1000, 1
        )
        return

    result.status = "connection closed before an audio clip arrived"


async def run_trial(base_url: str, image: bytes, samples: np.ndarray, run: int) -> Result:
    result = Result(run)
    session_id = str(uuid4())
    loop = asyncio.get_running_loop()
    source_end = loop.create_future()

    try:
        async with asyncio.timeout(30):
            async with connect(f"{base_url}/ws/video?session_id={session_id}") as video:
                await video.send(image)
                acknowledgement = await video.recv()
                if not isinstance(acknowledgement, str) or '"buffer_size"' not in acknowledgement:
                    result.status = "server did not retain the test image"
                    return result

                async with connect(f"{base_url}/ws?session_id={session_id}") as audio:
                    sender = asyncio.create_task(send_question(audio, samples, source_end))
                    try:
                        await collect_result(audio, source_end, result)
                    finally:
                        sender.cancel()
                        await asyncio.gather(sender, return_exceptions=True)
    except (TimeoutError, OSError, WebSocketException) as error:
        result.status = str(error) or "timed out waiting for first audio"

    return result


async def benchmark(args: argparse.Namespace) -> list[Result]:
    image = make_image(args.image, args.width)
    samples = make_question_samples(args.voice, args.question)
    base_url = args.url.rstrip("/")
    print(f"Question: {args.question}")
    print(f"Image: {args.image.name} | width limit {args.width} | JPEG {len(image)} bytes")
    print("Run 0 is a warm-up. Timings use the test client's monotonic clock.")

    results: list[Result] = []
    for run in range(args.runs + 1):
        result = await run_trial(base_url, image, samples, run)
        print(
            f"Run {run}: audio end → first WAV {result.source_end_to_first_audio_ms} ms | "
            f"speech-end event → first WAV {result.speech_end_event_to_first_audio_ms} ms | "
            f"{result.status} | {result.route} ({result.scene_check}) | {result.transcript} | {result.first_phrase}"
        )
        if run > 0:
            results.append(result)

    successful = [
        result.source_end_to_first_audio_ms for result in results
        if result.source_end_to_first_audio_ms is not None
    ]
    print(f"Completed measured trials: {len(successful)}/{len(results)}")
    if successful:
        print(
            f"Audio end → first WAV: median {median(successful):.1f} ms, "
            f"range {min(successful):.1f}–{max(successful):.1f} ms"
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Book-cover photo")
    parser.add_argument("--width", type=int, choices=[320, 640, 960], default=320)
    parser.add_argument("--voice", type=Path, default=DEFAULT_VOICE, help="Piper ONNX voice")
    parser.add_argument("--question", default="Which exams is this book for?")
    parser.add_argument("--url", default="ws://127.0.0.1:8004")
    parser.add_argument("--runs", type=int, default=5, help="Measured trials after warm-up")
    parser.add_argument("--csv", type=Path, help="New path for the measured results")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.csv and args.csv.exists():
        parser.error("--csv must point to a new file")
    if not args.voice.is_file():
        parser.error(f"Piper voice file not found: {args.voice}")

    try:
        results = asyncio.run(benchmark(args))
        if args.csv:
            with args.csv.open("x", newline="", encoding="utf-8") as output:
                rows = [asdict(result) for result in results]
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f"CSV saved to {args.csv}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Benchmark could not run: {error}\n")


if __name__ == "__main__":
    main()

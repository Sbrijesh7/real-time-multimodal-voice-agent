"""Compare fixed and adaptive camera sampling against the same three scenes."""

import argparse
import asyncio
import csv
import json
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps
from websockets import connect
from websockets.exceptions import WebSocketException


FAST_INTERVAL = 0.5
SLOW_INTERVAL = 1.0
SCENE_SECONDS = 6.0


@dataclass
class VideoResult:
    mode: str
    duration_s: float
    frames_sent: int
    frames_kept: int
    jpeg_bytes_sent: int
    first_switch_kept_ms: float | None
    second_switch_kept_ms: float | None


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def jpeg_bytes(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="JPEG", quality=70)
    return output.getvalue()


def make_scenes(first_path: Path, second_path: Path | None) -> tuple[bytes, bytes, bytes]:
    first = load_rgb(first_path)
    size = (320, max(1, round(320 * first.height / first.width)))
    first = first.resize(size, Image.Resampling.LANCZOS)
    if second_path is None:
        second = ImageOps.invert(first)
    else:
        second = ImageOps.fit(load_rgb(second_path), size, Image.Resampling.LANCZOS)

    first_jpeg = jpeg_bytes(first)
    return first_jpeg, jpeg_bytes(second), first_jpeg


async def run_video_trial(
    base_url: str,
    scenes: tuple[bytes, bytes, bytes],
    adaptive: bool,
    scene_seconds: float,
) -> VideoResult:
    loop = asyncio.get_running_loop()
    duration = scene_seconds * len(scenes)
    mode = "adaptive" if adaptive else "fixed"
    result = VideoResult(mode, duration, 0, 0, 0, None, None)
    retained_at: list[float | None] = [None] * len(scenes)
    url = f"{base_url}/ws/video?session_id={uuid4()}"

    async with asyncio.timeout(duration + 15):
        async with connect(url) as socket:
            started_at = loop.time()
            while (elapsed := loop.time() - started_at) < duration:
                scene = int(elapsed / scene_seconds)
                jpeg = scenes[scene]
                await socket.send(jpeg)
                result.frames_sent += 1
                result.jpeg_bytes_sent += len(jpeg)

                reply = json.loads(await socket.recv())
                if not isinstance(reply.get("kept"), bool) or not isinstance(
                    reply.get("changed"), bool
                ):
                    raise ValueError(f"Unexpected video acknowledgement: {reply}")

                if reply["kept"]:
                    result.frames_kept += 1
                    if retained_at[scene] is None:
                        scene_started_at = started_at + scene * scene_seconds
                        retained_at[scene] = round(
                            (loop.time() - scene_started_at) * 1000, 1
                        )

                interval = (
                    SLOW_INTERVAL if adaptive and not reply["changed"] else FAST_INTERVAL
                )
                remaining = duration - (loop.time() - started_at)
                await asyncio.sleep(max(0, min(interval, remaining)))

    result.first_switch_kept_ms = retained_at[1]
    result.second_switch_kept_ms = retained_at[2]
    return result


def print_result(result: VideoResult) -> None:
    switches = (result.first_switch_kept_ms, result.second_switch_kept_ms)
    switch_summary = ", ".join(
        f"{delay:.1f} ms" if delay is not None else "missed" for delay in switches
    )
    buffered_percent = 100 * result.frames_kept / result.frames_sent
    print(
        f"{result.mode}: {result.frames_sent} sent, {result.frames_kept} kept "
        f"({buffered_percent:.1f}%), {result.jpeg_bytes_sent:,} JPEG bytes uploaded"
    )
    print(f"  First retained frame after each scene switch: {switch_summary}")


async def benchmark(args: argparse.Namespace) -> list[VideoResult]:
    scenes = make_scenes(args.image, args.second_image)
    base_url = args.url.rstrip("/")
    description = args.second_image.name if args.second_image else "synthetic inverted image"
    print(f"Scenes: {args.image.name} → {description} → {args.image.name}")
    print(f"Each run lasts {3 * SCENE_SECONDS:.0f} seconds, with two scene switches.")

    print("Running fixed 500 ms sampling…", flush=True)
    fixed = await run_video_trial(base_url, scenes, adaptive=False, scene_seconds=SCENE_SECONDS)
    print_result(fixed)

    print("Running adaptive 500/1,000 ms sampling…", flush=True)
    adaptive = await run_video_trial(base_url, scenes, adaptive=True, scene_seconds=SCENE_SECONDS)
    print_result(adaptive)

    frames_saved = 100 * (1 - adaptive.frames_sent / fixed.frames_sent)
    bytes_saved = 100 * (1 - adaptive.jpeg_bytes_sent / fixed.jpeg_bytes_sent)
    print(f"Adaptive reduction versus fixed: {frames_saved:.1f}% frames, {bytes_saved:.1f}% JPEG bytes.")
    return [fixed, adaptive]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="First scene photo")
    parser.add_argument("--second-image", type=Path, help="Optional second scene photo")
    parser.add_argument("--url", default="ws://127.0.0.1:8001")
    parser.add_argument("--csv", type=Path, help="New path for the comparison CSV")
    args = parser.parse_args()
    if args.csv and args.csv.exists():
        parser.error("--csv must point to a new file")

    try:
        results = asyncio.run(benchmark(args))
        if args.csv:
            rows = [asdict(result) for result in results]
            with args.csv.open("x", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f"CSV saved to {args.csv}")
    except (OSError, ValueError, TimeoutError, WebSocketException) as error:
        parser.exit(1, f"Video benchmark failed: {error or 'server timed out'}\n")


if __name__ == "__main__":
    main()

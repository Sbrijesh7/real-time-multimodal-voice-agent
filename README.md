# Real-time multimodal voice agent

A real-time multimodal voice agent designed to process continuous audio and video streams, maintain conversational context, and support natural interruptions through barge-in detection. The FastAPI server combines WebRTC VAD, faster-whisper, Gemini and Piper. The browser captures the camera and microphone and plays streamed WAV clips.

**Measured on a repeated book-title question** — 2 of 5 trials delivered the first audio clip within 500 ms. Median latency was 1,673.2 ms. See [the evaluation report](REPORT.md) for the route breakdown, video experiment and limitations.

## Local setup

Use Python 3.12, uv, Chrome, a microphone and a camera. The development machine was an Apple Silicon Mac. Run these commands from the repository root. Internet access is required for setup and Gemini requests.

```sh
uv sync --frozen --python 3.12
cp -n .env.example .env
uv run python setup_models.py
```

Enter your own Gemini API key in the local .env file. Keep it out of source control. The default model is gemini-3.5-flash-lite. Set VOICE_MODEL to override it if needed and record any changes when benchmarking. The app loads tiny.en from the local cache and expects the Lessac medium English Piper model and configuration alongside visual_agent.py. The setup helper downloads these once. Review the voice model's license before redistribution.

```sh
uv run --env-file .env uvicorn visual_agent:app --host 127.0.0.1 --port 8005
```

Open [the demo](http://127.0.0.1:8005/demo), click Start session and allow camera and microphone access. Wear headphones to reduce echo. Hold an object still, ask about its appearance, then try a follow-up. Click Stop when done. Stop the server with Ctrl+C. Use one server worker because session state lives in memory.

Camera frames may be sent to Gemini as soon as both streams are active, before you speak. Gemini can also receive transcripts and recent conversation text. Use non-sensitive objects. Speech recognition and speech synthesis run locally. API requests may incur charges, including speculative requests. This local demo has no public authentication layer.

## Reproduce measurements

Keep the server running. In another terminal run the following commands. Use a fresh CSV filename for each repetition.

```sh
uv run python evaluate.py --url ws://127.0.0.1:8005 --image book.jpg --question "What is the title of this book?" --runs 5 --csv replay.csv
uv run python video_benchmark.py --url ws://127.0.0.1:8005 --image book.jpg --csv sampling.csv
```

The first script uses a synthetic utterance and a fresh session for each trial. Run 0 warms up the pipeline and is excluded. Read source_end_to_first_audio_ms for the end-to-end replay metric. Check first_phrase for relevance and compare scene_check with route. An ok status means the client received audio. Review answer correctness separately.

To check interruption, open Chrome DevTools Console, ask for a description, and speak again during playback. Record the estimated onset-to-stop time and verify that the interrupted audio stays silent. The browser estimate excludes physical output latency.

## Files

- visual_agent.py serves the app, handles both WebSockets and manages each turn.
- index.html and pcm-worklet.js capture media and schedule playback.
- evaluate.py and video_benchmark.py run the two replay experiments.
- results contains recorded measurements. REPORT.md explains the experiments.

# Real-time multimodal voice agent
## Engineering and evaluation report

The prototype handles simultaneous webcam and microphone input, answers visual questions aloud and accepts interruptions. Its main performance constraint is the time needed to obtain usable visual facts. In the final five-run replay, the two turns with a ready title both met the 500 ms target. The other three needed a fresh model response. **Overall, the latency target was missed in three of five trials.**

## Architecture and trade-offs

1. **Ingestion and speech detection.** The browser sends 20 ms of 16 kHz mono PCM per 640-byte message. Separate audio and video WebSockets share a session identifier. WebRTC VAD mode 3 requires five consecutive speech frames to start and fifteen quiet frames to finish. A ten-frame buffer preserves the beginning of speech. Short pauses can still split an utterance, and environmental noise can trigger false starts.
2. **Visual context.** The server compares 32 × 24 grayscale thumbnails. A mean absolute difference of at least 8 signals a change. A two-second refresh keeps static views available. The server retains up to six frames. The browser samples at 500 ms after a change and 1,000 ms otherwise. A scene identifier helps reject stale answers. Small changes, especially text or color changes, may escape this brightness-based test.
3. **Concurrent inference.** The server begins structured Gemini analysis when both streams become active. It starts CPU Whisper transcription after two quiet frames and discards speculative work when speech resumes. It checks the current scene again at the confirmed endpoint. A narrow question matcher can use an extracted fact immediately. If the requested field is missing, Gemini receives the image, transcript and up to three completed exchanges. If analysis is pending, the live request and scene analysis can overlap. The first usable result wins. This reduces waiting at the cost of possible extra API requests.
4. **Speech output and interruption.** A bounded queue connects streamed text to Piper. Dedicated thread pools isolate recognition and synthesis from the receive loop. Each WAV clip carries a turn identifier. New speech cancels the response task and tells the browser to stop playback and reject stale clips. Cancellation cannot guarantee that a running CPU operation or remote provider computation stops immediately.

## Final replay

A local client replayed the same synthetic question, “What is the title of this book?”, with a 320-pixel-wide image of *The Book of Great Books*. Each trial used a new connection. One warm-up was excluded. The client used a monotonic clock from the end of the trimmed source utterance to receipt of the first complete WAV message. This includes endpoint detection and excludes speaker playback. The browser's speech-end event timer starts later.

| Run | Scene check | Route | Source end to WAV (ms) | Event to WAV (ms) |
|---:|---|---|---:|---:|
| 1 | matched_title | Scene | 457.4 | 101.7 |
| 2 | matched_title | Scene | 409.4 | 54.0 |
| 3 | missing_title | Live | 1,673.2 | 1,318.0 |
| 4 | missing_title | Live | 2,419.9 | 2,064.7 |
| 5 | missing_title | Live | 2,129.0 | 1,773.9 |

All five transcripts matched the question. All five first phrases contained the correct main title. Full responses and subtitle accuracy were not scored. The median was **1,673.2 ms**, the fastest result was **409.4 ms**, and the target hit rate was **40%**. The median gap between the two timers was 355.2 ms. This leaves roughly 145 ms after endpoint notification to meet the target.

The earlier diagnostic build achieved one sub-500 ms trial and a 1,572.9 ms median on the same question. Structured extraction increased the observed hit count to two but the median rose by 100.3 ms. Five trials per build on one image cannot establish a general speedup. The final build was selected for its handling of late scene results and the higher observed target hit count. The earlier and final measurements are provided separately.

## Supporting experiments

**Video sampling.** In an earlier 18-second test per mode, fixed sampling sent 36 frames totaling 508,968 JPEG bytes. Adaptive sampling sent 20 frames totaling 282,760 bytes, a 44.4% reduction. Each run retained nine frames over time and captured both scene switches. Adaptive detection took 549.6 and 87.6 ms versus 81.1 and 157.2 ms with fixed sampling. The first switch was 468.5 ms slower. This measures JPEG traffic. Model token usage, CPU savings and semantic accuracy require separate measurements.

**Interruption.** Earlier browser measurements included 101 ms and 134 ms from estimated microphone onset to issuing the playback stop command. Both observations were below 150 ms. These readings do not establish physical audio cessation or upstream cancellation within 150 ms. No complete distribution was recorded.

## Future Improvements

Further evaluation will focus on diverse objects, lighting conditions, speakers and conversational pauses to assess the robustness of the system.
Potential improvements include integrating local OCR for text extraction, optimising voice activity detection, reducing dependency on remote inference and improving the reliability of proactive visual analysis.

Additional benchmarking will evaluate transcription accuracy, false speech activation, visual grounding accuracy and end-to-end interruption latency.

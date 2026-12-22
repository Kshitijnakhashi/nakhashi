# nakhashi

Audio data processing library for **TTS, STT, STS, and Text-to-Music** pipelines — native in-process PCM processing (no FFmpeg CLI wrapper) with sample-exact chunking, 22-char UUID renaming, and audio auditing.

## Installation

```bash
pip install nakhashi
```

Native formats supported out of the box via `libsndfile`: **WAV, FLAC, MP3, OGG (Vorbis/Opus), AIFF, CAF, W64**.

For additional container formats (`.m4a`, `.aac`, `.mp4`, `.webm`), install the optional in-process decoder extra:

```bash
pip install "nakhashi[all-formats]"
```

To install directly from GitHub or for local development:

```bash
pip install git+https://github.com/Kshitijnakhashi/nakhashi.git
# or locally:
pip install -e ".[dev]"
```

## Functions

### 1. `chunker`

Split audio by duration bounds (default `2s` to `6m`), silence pauses, fixed windows, or explicit timestamps with microsecond-level padding and anti-click fading.

```python
from nakhashi import chunker

# Auto silence-aware chunking (2s to 6m)
chunks = chunker("podcast.wav", output_dir="chunks/", min_duration=2.0, max_duration=360.0)

# Timestamp-wise chunking with 500 µs padding and 2 ms fade
chunks = chunker(
    "session.flac",
    output_dir="clips/",
    timestamps="0:00-0:15|intro, 0:20-1:05|speaker_2",
    pad_before_us=500,
    pad_after_us=500,
    fade_us=2000,
)
```

```bash
nakhashi chunker podcast.wav --min 2s --max 6m -o chunks/
nakhashi chunker session.wav -t "0:00-0:15|intro, 0:20-1:05|main" --pad-before-us 500 --pad-after-us 500 -o clips/
nakhashi chunker session.wav --timestamps-file cuts.csv -o clips/
```

---

### 2. `Name_UUID`

Rename a single file or all files in a directory to unique **22-character alphanumeric** UUIDs (Base62-encoded 128-bit UUIDv4), preserving extensions and writing a `uuid_mapping.json` log.

```python
from nakhashi import Name_UUID

renamed = Name_UUID("chunks/")
# e.g. chunks/clip_001.wav -> chunks/4kP9xM2qR7vN0wL8sT3bHj.wav
```

```bash
nakhashi Name_UUID chunks/
nakhashi Name_UUID chunks/ --audio-only --recursive --dry-run
```

---

### 3. `AudioAudit` (Format + HealthCheck in One Line)

Inspect an audio file (or folder) for channel count (**Mono / Stereo / dual-mono**), sample rate, bit depth, **clipping %**, **silence %**, **estimated SNR (dB)**, **true effective sample rate (upsample check)**, and health status — printed in one clean line.

```python
from nakhashi import AudioAudit

info = AudioAudit("path/audio.wav")
# Prints: Mono_channel-24khz-24bit | clip=0.00% | silence=12.4% | snr=28.5dB | eff_sr=24khz | status=OK
```

```bash
nakhashi AudioAudit path/audio.wav
# Output: Mono_channel-24khz-24bit | clip=0.00% | silence=12.4% | snr=28.5dB | eff_sr=24khz | status=OK

nakhashi AudioAudit chunks/ --recursive
nakhashi AudioAudit path/audio.wav --fast   # header-only: Mono_channel-24khz-24bit
```

---

### 4. `musicdetector` (FFT + ZCR + BPM Detector)

Detect music in audio frames using **FFT spectral centroid**, **zero crossing rate (ZCR)**, and **onset-strength autocorrelation BPM/rhythm detection** (also catches bass-heavy or mellow music with steady beats). Prints `music detected` (with estimated BPM when rhythmic beats are found).

```python
from nakhashi import musicdetector, detect_bpm

res = musicdetector("clip.wav", centroid_threshold=1500.0, zcr_threshold=0.08)
# Prints: music detected (120.0 BPM)
print(res.bpm, res.tempo_confidence, res.beat_times_sec, res.detection_reason)

# Or estimate BPM directly:
tempo = detect_bpm("track.wav")
```

```bash
nakhashi musicdetector clip.wav
nakhashi musicdetector clip.wav --centroid-threshold 1500 --zcr-threshold 0.08 --details
nakhashi musicdetector folder/ --recursive --json
```

---

### 5. `manmay` (Silence-Sense VAD)

Voice Activity Detection using frame-wise **Short-Time Energy (STE)** and **Zero Crossing Rate (ZCR)** to separate speech from silence and return active voice segments (directly composable with `chunker`).

```python
from nakhashi import manmay, chunker

vad = manmay("podcast.wav")
for seg in vad.voice_segments:
    print(seg.start_sec, seg.end_sec, seg.mean_energy_db, seg.mean_zcr)

# Pipe detected voice segments directly into chunker!
chunker("podcast.wav", output_dir="voice_clips/", timestamps=vad.to_timestamps(), pad_before_us=500, pad_after_us=500)
```

```bash
nakhashi manmay podcast.wav
nakhashi manmay podcast.wav --min-speech-ms 200 --min-silence-ms 300 --json
```

---

### 6. `DataStats` (Dataset Stats, Dedup, Hallucination Guard & STS Turn Analyzer)

Inspect an audio dataset folder or manifest (`.csv`, `.json`, `.jsonl`) for total hours, duration distribution, sample-rate/channel/format mismatches, missing files / empty transcripts, exact & near-duplicate clips, TTS/STT hallucination flags (CPS outliers, repetition loops, silence-heavy transcripts), and STS multi-speaker turn-taking / overlap / context windows.

```python
from nakhashi import DataStats

report = DataStats("dataset_dir/", manifest="metadata.csv", turns="diarization.json")
print(report.total_hours, report.mismatches, report.exact_duplicates, report.hallucinations)
```

```bash
nakhashi DataStats dataset_dir/
nakhashi DataStats dataset_dir/ --manifest metadata.csv --turns diarization.json
nakhashi DataStats metadata.csv --audio-dir audio/ --json
```

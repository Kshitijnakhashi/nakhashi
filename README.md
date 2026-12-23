# nakhashi

[![PyPI version](https://img.shields.io/pypi/v/nakhashi.svg)](https://pypi.org/project/nakhashi/)
[![Python versions](https://img.shields.io/pypi/pyversions/nakhashi.svg)](https://pypi.org/project/nakhashi/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/Kshitijnakhashi/nakhashi/blob/main/LICENSE)

**Zero-FFmpeg Python library & CLI for preparing, auditing, matching, mixing, and splitting speech and music datasets.**

Nakhashi turns raw recordings into clean, training-ready datasets for **text-to-speech (TTS)**, **speech-to-text (STT)**, **speech-to-speech (STS)**, and **text-to-music** pipelines. Everything runs in-process on **NumPy + SoundFile** with no FFmpeg CLI wrapper and no mandatory pretrained model downloads.

## Why nakhashi?

- **In-process, zero FFmpeg CLI overhead:** Direct PCM I/O via `libsndfile` (WAV, FLAC, MP3, OGG/Opus, AIFF, CAF, W64) plus optional PyAV for `.m4a`/`.aac`/`.mp4`/`.webm`.
- **Built for real dataset pain points:** Lossless audio↔transcript pairing (`matcher`), paralinguistic `[laugh]` & SSML tag counting (`DataTags`), leakage-free train/val/test splitting (`dataset_split`), and resumable checkpointed batch runs (`batch_process`).
- **Transparent, local algorithms:** Feature logic is implemented natively in Python/NumPy without hidden cloud calls or forced model downloads (`speech_pitch` optionally uses local `librosa.pyin` via `nakhashi[pitch]`).
- **Python API + CLI for every tool:** Every function works both in Python scripts (returning structured dataclasses with `.to_dict()`) and from the terminal with `--json` output.

> Detection and quality checks use signal-based heuristics. Their scores and flags help you choose what to review; evaluate settings on representative recordings.

## Installation

```bash
pip install nakhashi
```

Optional extras:

```bash
pip install "nakhashi[all-formats]"  # adds PyAV for .m4a, .aac, .mp4, .webm
pip install "nakhashi[pitch]"        # adds librosa 0.11.x for speech_pitch (pYIN F0)
pip install -e ".[dev]"              # local checkout + pytest
```

> **Ubuntu 24.04+ / Debian 12+ / WSL note:** If `pip` reports `externally-managed-environment` (PEP 668), install inside a virtual environment (`python3 -m venv .venv && source .venv/bin/activate && pip install nakhashi`) or as a standalone CLI with `pipx install nakhashi`.

## 30-Second Quickstart

```bash
# 1. Verify lossless audio (.wav/.flac) matches transcripts (.txt/.csv/.json)
nakhashi matcher audio/ transcripts/

# 2. Count [laugh], [clear-throat], [yawn] & SSML <break>/<prosody> tags
nakhashi DataTags transcripts/

# 3. Audit clipping, silence, SNR, and effective sample rate across a folder
nakhashi AudioAudit audio/ --recursive

# 4. Split long audio on silence pauses with microsecond padding & anti-click fades
nakhashi chunker podcast.wav --min 2s --max 15s --pad-before-us 500 --fade-us 2000 -o chunks/

# 5. Create leakage-free train / validation / test manifests
nakhashi dataset-split chunks/ -o splits/ --train 0.8 --validation 0.1 --test 0.1
```

## Quick Reference (All Functions)

| Function | CLI Command | What it solves |
|---|---|---|
| [`chunker`](#1-chunker) | `nakhashi chunker` | Split audio by silence pauses, fixed windows, or timestamps (with µs padding & fades) |
| [`enhance_speech`](#speech-enhancement-before-chunking-optional) | `nakhashi enhance-speech` | Native NumPy spectral-gating noise reduction without resampling or trimming |
| [`Name_UUID`](#2-name_uuid) | `nakhashi Name_UUID` | Rename files to unique 22-char Base62 UUIDs with `uuid_mapping.json` |
| [`AudioAudit`](#3-audioaudit-recording-quality-at-a-glance) | `nakhashi AudioAudit` | One-line channel, sample rate, bit depth, clipping, silence, SNR & upsample audit |
| [`musicdetector`](#4-musicdetector-music-and-tempo-estimates) | `nakhashi musicdetector` | Detect music & estimate BPM using FFT spectral centroid, ZCR & onset rhythm |
| [`manmay`](#5-manmay-speech-activity-detection) | `nakhashi manmay` | Adaptive silence-sense Voice Activity Detection (STE + ZCR), composable with `chunker` |
| [`DataStats`](#6-datastats-dataset-statistics-and-review-flags) | `nakhashi DataStats` | Dataset hours, spec mismatches, exact/near dedup, hallucination guard & STS turn analysis |
| [`dataset_split`](#7-dataset_split-group-aware-dataset-partitions) | `nakhashi dataset-split` | Reproducible train/val/test splits keeping source tracks & duplicates together |
| [`beat_chunker`](#8-beat_chunker-music-boundaries-with-explicit-fallback) | `nakhashi beat-chunker` | Duration-bounded music clips aligned to detected beats or supplied downbeats |
| [`caption_audit`](#9-caption_audit-evidence-for-human-review) | `nakhashi caption-audit` | Windowed audio–caption consistency and vocal/instrumental claim checks |
| [`batch_process`](#10-batch_process-resumable-independent-file-processing) | `nakhashi batch` | Resumable audit → enhance → chunk batch runner with durable checkpoints & locks |
| [`review_report`](#11-review_report-offline-searchable-html) | `nakhashi review-report` | Searchable, offline static HTML review report from saved checkpoints/manifests |
| [`speech_pitch`](#12-speech_pitch-per-channel-f0-musical-note-and-octave) | `nakhashi speech-pitch` | Per-channel F0 contour, musical note & octave via optional `librosa.pyin` (`nakhashi[pitch]`) |
| [`split_channels`](#13-split_channels-recorded-channels-to-mono-files) | `nakhashi split-channels` | Export each recorded channel to lossless mono without mixing or processing |
| [`matcher`](#14-matcher-lossless-audio--transcript-pairing) | `nakhashi matcher` | Verify lossless `.wav`/`.flac` ↔ `.txt`/`.json`/`.csv` pairing, empty transcripts & duplicate stems |
| [`merger`](#15-merger-two-track-audio-mixer) | `nakhashi merger` | Mix two audio tracks (inverse of stem separation) with per-track dB/volume & clip guard |
| [`DataTags`](#16-datatags-paralinguistic--ssml-tag-counter) | `nakhashi DataTags` | Count `[laugh]`, `[clear-throat]`, `[yawn]` & SSML tags (totals, types & per-tag counts) |

## Functions

### 1. `chunker`

Turn long recordings into clips using silence pauses, fixed windows, or explicit
timestamps. Set duration bounds (default `2s` to `6m`), add context around each cut,
and apply short fades to soften clip edges. Boundaries are resolved to audio
samples; padding and fade settings accept microseconds.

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

Example terminal output:

```text
Created 3 chunk(s) (total 35.600s, 48000 Hz):

   #       Start         End   Duration    Samples  Output / Label
------------------------------------------------------------------
   1   00:00.000   00:13.650    13.650s     655200  chunks/podcast_001.wav
   2   00:13.650   00:23.490     9.840s     472320  chunks/podcast_002.wav
   3   00:23.490   00:35.600    12.110s     581280  chunks/podcast_003.wav
```

---

### Speech enhancement before chunking (optional)

`enhance_speech` uses spectral gating implemented locally with NumPy FFTs,
smoothed power masks, and overlap/add reconstruction. It reduces background
noise without resampling, trimming, or
changing channel count. This is noise reduction, not speech reconstruction or
speaker separation. Listen to representative recordings: strong suppression can
affect quiet speech. No GPU or model download is required.

```python
from nakhashi import enhance_speech, chunker

# Return AudioData, optionally saving a separate WAV or FLAC file.
cleaned = enhance_speech("recording.wav", "cleaned.wav", strength=0.6)
chunks = chunker(cleaned, output_dir="clean_chunks/")

# Find boundaries using enhanced audio and export samples from the original.
chunks = chunker("recording.wav", output_dir="chunks/", enhance=True)

# Find boundaries and export chunks using enhanced audio.
chunks = chunker(
    "recording.wav", output_dir="clean_chunks/",
    enhance=True, enhance_strength=0.6, enhance_output=True,
)
```

Strength ranges from `0` (no processing) to `1` (full suppression). The default
adapts the noise estimate over time. Use `stationary=True` for steady noise, or
provide a noise-only `noise_profile` with matching sample rate and channels to
enable stationary processing. Standalone enhancement rejects existing output
files. Chunk manifests record whether enhancement was enabled and exported.

```bash
nakhashi enhance-speech recording.wav -o cleaned.wav --strength 0.6
nakhashi enhance-speech recording.wav -o cleaned.flac --noise-profile room_noise.wav
nakhashi chunker recording.wav --enhance --enhance-output --max 30s -o clean_chunks/
```

Example terminal output:

```text
Enhanced 5.170s (48000 Hz, 1 channel(s)) -> cleaned.wav
```

---

### 2. `Name_UUID`

Give files consistent identifiers when combining recordings from different
sources. Rename a file or directory of files to **22-character alphanumeric**
names generated from UUIDv4, preserving extensions and recording the old and new
names in `uuid_mapping.json`.

```python
from nakhashi import Name_UUID

renamed = Name_UUID("chunks/")
# e.g. chunks/clip_001.wav -> chunks/4kP9xM2qR7vN0wL8sT3bHj.wav
```

```bash
nakhashi Name_UUID chunks/
nakhashi Name_UUID chunks/ --audio-only --recursive --dry-run
```

Example terminal output:

```text
Renamed 3 file(s):

  podcast_001.wav  ->  4kP9xM2qR7vN0wL8sT3bHj.wav
  podcast_002.wav  ->  1j7RO9JtmIpWfVu1M8ERGA.wav
  podcast_003.wav  ->  7aEerZraAYmodQkE9Ngzz8.wav
```

---

### 3. `AudioAudit` (Recording quality at a glance)

Check a recording or folder before adding it to your dataset. Get channel layout,
sample rate, available bit-depth information, clipping and silence estimates,
estimated signal-to-noise ratio (SNR), and a quality status in a compact summary.
An effective sample-rate estimate flags possible upsampling for review; it does
not establish a recording's original sample rate.

```python
from nakhashi import AudioAudit

info = AudioAudit("path/audio.wav")
# Prints: Mono_channel-24khz-24bit | clip=0.00% | silence=12.4% | snr=28.5dB | eff_sr=24khz | status=OK
```

```bash
nakhashi AudioAudit path/audio.wav
nakhashi AudioAudit chunks/ --recursive
nakhashi AudioAudit path/audio.wav --fast   # header-only: Mono_channel-24khz-24bit
```

Example terminal output:

```text
speech_001.wav: Mono_channel-24khz-24bit | clip=0.00% | silence=12.4% | snr=28.5dB | eff_sr=24khz | status=OK
clipped_002.mp3: Mono_channel-44.1khz-lossy | clip=11.94%(hard) | silence=0.0% | snr=26.2dB | eff_sr=31.95khz(upsampled) | status=WARN(clipping,upsampled)
silent_003.wav: Mono_channel-24khz-16bit | clip=0.00% | silence=100.0% | snr=0.0dB | eff_sr=N/A | status=WARN(silent)
```

---

### 4. `musicdetector` (Music and tempo estimates)

Flag likely music regions and estimate tempo when a rhythmic pattern is found.
The detector combines spectral centroid, zero crossing rate (ZCR), and
onset-strength autocorrelation. It returns detected regions, estimated beats per
minute (BPM), and detection reasons. These signal-based checks can mistake other
sounds for music or miss music with weak rhythmic cues; tune thresholds for your data.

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

Example terminal output (`--details`):

```text
music detected (120.0 BPM)
  [track_120bpm.flac] reason=spectral_zcr+rhythm_bpm | bpm=120.0 BPM (conf=1.00, beats=19) | centroid(mean=1934.3Hz, max=4210.5Hz) | zcr(mean=0.0557, max=0.1420) | music_frames=312/498 (62.7%)
```

---

### 5. `manmay` (Speech activity detection)

Locate likely speech regions before cutting clips. This native voice activity
detector (VAD) uses short-time energy and zero crossing rate to identify activity
and return segment timestamps you can pass directly to `chunker`. It does not
identify speakers, and background sounds can affect its decisions.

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

Example terminal output:

```text
[podcast.wav] 2 active voice segment(s) | speech=6.27s (78.4%) | silence=1.73s (21.6%) | energy_thresh=-45.0dB
  #01     0.280s ->    3.315s ( 3.035s)  STE= -20.1dB  ZCR=0.0162
  #02     4.480s ->    7.715s ( 3.235s)  STE= -20.2dB  ZCR=0.0162
```

---

### 6. `DataStats` (Dataset statistics and review flags)

Understand what is in a dataset before training. Inspect a folder or CSV, JSON,
or JSONL manifest for total audio hours, clip durations, inconsistent formats,
missing files, empty transcripts, and exact or possible near-duplicate recordings.
Transcript checks flag unusual character rates, repetition, and text paired with
mostly silent audio for review; they do not verify transcription accuracy or
prove a model hallucinated. With supplied speaker-turn annotations, `DataStats`
also summarizes turn-taking, overlaps, and conversation context windows.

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

Example terminal output:

```text
=== nakhashi DataStats: dataset_dir ===
Files: 299/299 valid | Total: 0.663 hrs (2386.9s)
Duration: min=0.73s | mean=7.98s | median=6.35s | p95=20.69s | max=50.48s
Buckets: <2s=32, 2-10s=189, 10-30s=74, 30s-6m=4, >6m=0
Specs: SR=[44100Hz:119, 48000Hz:180] | CH=[1ch:299] | FMT=[WAV:299]
Mismatches: mixed_sample_rates([44100, 48000])
Manifest (metadata.csv): 299 rows | missing_audio=0 | orphan_audio=0 | empty_transcripts=0
Dedup: exact_groups=1 | near_duplicate_pairs=0
Hallucination Guard: 2 suspect pair(s)
  - clip_042.wav (4.00s, 10.5 cps): repetition_loop
  - clip_099.wav (3.00s, 17.7 cps): silence_heavy(100.0%)
STS Turns: 4 turns (2 speakers) | gap(mean=-400ms, med=-400ms) | overlaps=2 (backchannels=0, interruptions=2, 9.4% time) | context_windows=1
```

---

### 7. `dataset_split` (Group-aware dataset partitions)

Keep originals, all chunks from the same track, exact duplicates, and detected
near-duplicates in the same partition. Relationships are transitive: if A is
related to B and B to C, all three stay together. Allocation is reproducible for
a fixed seed and approximates requested ratios by audio duration. Large groups
can prevent exact ratios or leave evaluation partitions empty; the report says so.

```python
from nakhashi import dataset_split

report = dataset_split("dataset/", "splits/", train=0.8, validation=0.1, test=0.1)
print(report.counts, report.actual_ratios, report.warnings)
```

Inputs can be folders, CSV/JSON/JSONL manifests, or Python record dictionaries.
Records use `path`, with `source` for an original audio path and `source_id`,
`track_id`, or `group_id` for shared identities. Captions and custom fields are
retained. Folder scans discover `manifest.json` and `metadata.csv/.json/.jsonl`
recursively and include audio files not referenced by those manifests.

Chunk manifests now include absolute clip/source paths and per-clip source IDs.
Supply `chunker(..., source_id="track-123")` for in-memory audio or variants of
one track. Provide known duplicate links with
`duplicate_pairs=[("a.wav", "b.wav")]` when using another detector.

Exact duplicate checks always run. Acoustic matching is approximate and can miss
cropped/altered recordings or group unrelated clips. Source lineage is the primary
protection; the function cannot guarantee that unknown related material is absent.
Use `detect_near_duplicates=False` to disable acoustic matching. Audio is never
moved or copied. New `train.json`, `validation.json`, `test.json`, and
`split_report.json` files record groups, reasons, durations and known relationship
crossings. Existing report files are rejected.

```bash
nakhashi dataset-split metadata.csv -o splits/ --seed 42 --json
nakhashi dataset-split dataset/ --no-near-duplicates --train 0.9 --validation 0.1 --test 0
```

Example terminal output:

```text
Split 21 clips in 20 groups: {'train': 10, 'validation': 5, 'test': 6}
```

*(Writes `splits/train.json`, `splits/validation.json`, `splits/test.json`, and `splits/split_report.json` with `known_relation_crossings: 0`.)*

### 8. `beat_chunker` (Music boundaries with explicit fallback)

```python
from nakhashi import beat_chunker

report = beat_chunker("song.wav", "music_clips/", min_duration=5, max_duration=15)
for item in report.chunks:
    print(item.chunk.path, item.confidence, item.fallback_reason)
```

The native onset/BPM detector supplies candidate beats. A duration-constrained
planner chooses a complete partition with internal boundaries on those beats.
It preserves the first and last sample even when the recording edges are off-beat.
Each result records whether its start/end is aligned. Rhythmic confidence is an
uncalibrated detector score, not a probability that a boundary is correct.

Weak rhythm or incompatible boundary spacing uses a fixed-length fallback with
an explicit reason. Choose `fallback="error"` to reject it. Impossible duration
bounds (including a recording shorter than the minimum) always raise; no content
is silently discarded. Output directories must be empty.
Exports default to WAV; FLAC is also supported to retain exact sample durations.

Bar alignment requires actual downbeat timestamps, not every fourth estimated beat:

```python
report = beat_chunker(
    "song.wav", "bar_clips/", min_duration=4, max_duration=12,
    alignment="bar", downbeats=[0, 2, 4, 6, 8, 10, 12],
)
```

Supplied downbeats have unknown confidence (`None`). This function does not
estimate downbeats or song sections, and does not denoise music.

```bash
nakhashi beat-chunker song.wav --min 5s --max 15s -o music_clips/ --json
nakhashi beat-chunker song.wav --alignment bar --downbeats-file downbeats.json --dry-run
```

Example terminal output:

```text
Created 3 music chunks (estimated_beats)
```

*(If rhythm is unclear: `Created 2 music chunks (fixed_fallback)` + `Fallback: rhythm_unclear`.)*

### 9. `caption_audit` (Evidence for human review)

This feature uses native signal checks. It checks silence-related descriptions
and returns timestamped evidence. General semantic matching and singing detection
are explicitly unavailable without a caller-supplied, locally implemented scorer.
The library does not include or download pretrained models. Silero VAD, Demucs,
CLAP, and noisereduce are not feature backends.

```python
from nakhashi import caption_audit

report = caption_audit("intro.wav", "A song with singing vocals")
print(report.status, report.confidence, report.reasons)
for evidence in report.evidence:
    print(evidence.start_sec, evidence.end_sec, evidence.caption_similarity)
```

Windows default to 10 seconds and include the tail. Source files remain unchanged.
A custom scorer callable can return three cosine similarities for the supplied
caption, singing reference, and instrumental reference. Without it, similarity
values are `None` and unsupported semantic claims remain `uncertain`.

Results are `review`, `uncertain`, or `supported`, with timestamped evidence and
raw cosine scores. Low similarity or silent windows request review. Explicit vocal
claims can be flagged when every window favors the contrary reference. Mixed
descriptions such as an instrumental intro followed by singing are not treated as
a claim that vocals must be present/absent everywhere. This is a review aid: scores
and confidence are **uncalibrated**, and thresholds need evaluation on your data.
Captions are never automatically rewritten or removed.

```bash
nakhashi caption-audit intro.wav "A song with singing vocals" --json
nakhashi caption-audit metadata.csv -o caption_report.json
```

Example terminal output:

```text
intro.wav: uncertain | confidence=0.00 (uncalibrated) | no review flags
silent_clip.wav: review | confidence=1.00 (uncalibrated) | silent_audio_windows
speech_clip.wav: review | confidence=1.00 (uncalibrated) | silence_claim_contradicted
```

Batch manifests use a `caption`, `description`, or `text` field for every clip.
Reports reject existing destinations. All three new commands also accept their
Python names with underscores, such as `nakhashi dataset_split metadata.csv`.

---

### 10. `batch_process` (Resumable independent-file processing)

Audit recordings, optionally enhance speech, and chunk them sequentially. Batch
processing reuses the single-file functions, with no UUID renaming or new runtime
dependencies. Enhancement is native NumPy spectral gating, not a third-party
feature wrapper. The existing optional PyAV decoder remains available for formats
that need it; no decoder/model dependencies are installed automatically.

```python
from nakhashi import batch_process

result = batch_process(
    "recordings/", "batch_job/",
    audit=True, enhance=False, chunk=True,
    chunk_options={"mode": "silence", "min_duration": 2, "max_duration": 30},
    report=True,
)
print(result.counts, result.exit_code, result.report_path)

# Use exactly the same settings when resuming. Retry unchanged failed files too.
result = batch_process(
    "recordings/", "batch_job/",
    chunk_options={"mode": "silence", "min_duration": 2, "max_duration": 30},
    retry_failed=True, report=True,
)

# An explicit file list and a read-only plan are supported.
plan = batch_process(["one/voice.wav", "two/voice.wav"], "another_job/", dry_run=True)
print(plan.actions)
```

`audit_options`, `enhancement_options`, and `chunk_options` accept JSON-compatible
options from their corresponding APIs. Batch-owned paths, printing, naming,
manifests, and nested enhancement switches cannot be overridden through these
options. Effective defaults are saved alongside supplied settings. Captions can
be supplied with `captions={"recordings/one.wav": "A supplied description"}`;
they are labeled as source captions when inherited by chunks, never invented.

#### Checkpoints, fingerprints and recovery

- `batch_job/batch_state.json` is a schema-versioned checkpoint containing a job
  identity, library/pipeline versions, source identities, effective settings,
  attempts, all four file states (`pending`, `running`, `completed`, `failed`),
  output inventories, review thresholds, and exception messages/tracebacks.
- A source identity is SHA-256 of its canonical absolute path (case-normalized
  on Windows), so identical basenames in different directories do not collide.
  **Validity uses full-file SHA-256 plus byte size**, for sources and every
  generated output. Modification times are recorded but are not the validity
  criterion; merely touching a file does not force reprocessing.
- Settings and referenced timestamp/noise-profile files are fingerprinted too.
  Changed input contents, effective configuration/library version, missing or
  changed output bytes, and invalid ownership inventories schedule a new attempt
  with an explanation in `result.actions` and the checkpoint.
- Valid completed work is skipped. Interrupted `running` files and `pending`
  files are eligible automatically. Unchanged failed files are retained until
  `retry_failed=True`; changed input/settings make them eligible automatically.
- File-level failures do not stop other files. Ctrl+C saves the active file as
  pending and returns an interrupted summary. A hard crash can leave it running;
  the next invocation retries it. A crash after publication but before checkpoint
  commit may repeat that uncommitted file, safely in a new generation.
- Each transition uses a sibling temporary checkpoint, flush/fsync, and atomic
  replacement. An OS advisory lock permits one writer per job; it releases on
  process exit, so stale lock-file contents do not block recovery.

#### Output protection and publication

The replacement policy is **immutable generations**. Audio exports and per-file
manifests go under `artifacts/<source-id>/run-000001/`, then `run-000002/`, etc.
Existing audio is never overwritten, including when input/configuration changes.
Unexpected occupied destinations fail that attempt; a retry chooses the next
generation. Checkpoint replacement is automatic only for a recognized batch job.

Processing writes to `.staging/` first. Expected media, readable headers, JSON,
and hashes are checked; files are flushed before the generation directory is
published by a same-filesystem rename. Only then is completion committed. A
partial file/staging directory never counts as completed work. Interrupted staging
directories and superseded/uncommitted generations are retained for inspection;
cleanup is manual. Never delete a generation still referenced by a checkpoint.

Directory discovery excludes the current output tree and recognized batch-job
directories, including their reports/staging/audio. Explicit generated inputs are
rejected. Files omitted from a later selection remain in job history; result
counts describe the current selection and the review report includes job history.

Dry runs read settings/fingerprints and explain process/skip decisions without
creating directories, outputs, lock files, or checkpoints. They do not execute the
audio operations. Review-only threshold/caption changes can rebuild reports
without changing audio processing; older generation manifests remain immutable.

```bash
nakhashi batch recordings/ -o batch_job/ --min 2s --max 30s --report --json
nakhashi batch recordings/ -o batch_job/ --min 2s --max 30s --retry-failed --report --json
nakhashi batch one.wav two.wav -o batch_job/ --enhance --enhance-strength 0.5 --json
nakhashi batch recordings/ -o batch_job/ --dry-run --json
```

For repeatable runs, store settings in JSON and reuse the same file:

```json
{
  "audit": true,
  "enhance": false,
  "chunk": true,
  "audit_options": {"health_check": true},
  "chunk_options": {"mode": "silence", "min_duration": 2, "max_duration": 30}
}
```

```bash
nakhashi batch recordings/ -o batch_job/ --config processing.json --report --json
```

Example terminal output (progress on stderr, summary JSON on stdout):

```text
[completed] recordings/clip_001.wav: new_file
[skipped] recordings/clip_002.wav: unchanged_valid_outputs
{
  "job_id": "9e089205...",
  "exit_code": 0,
  "processed": 1,
  "skipped": 1,
  "counts": {"completed": 2, "failed": 0, "pending": 0, "running": 0},
  "report_path": "batch_job/reviews/review-000001.html"
}
```

`--captions captions.json` accepts a JSON source-path-to-caption mapping; relative
keys resolve beside that JSON file. `--no-audit`, `--no-chunk`, `--no-recursive`,
and `--thresholds review_thresholds.json` are also available. Progress always goes
to stderr. With `--json`, stdout contains only the summary JSON.

Exit codes: **0** success/read-only plan, **2** file/report partial failure,
**130** interruption, **1** configuration/checkpoint/runtime setup error.
Argparse also uses its conventional code 2 for invalid command syntax.

### 11. `review_report` (Offline searchable HTML)

Generate or rebuild reports from saved batch checkpoints, chunk manifests,
CSV/JSON/JSONL metadata, or Python record dictionaries. This step only reads saved
metrics and checks file existence; it never decodes, audits, enhances, chunks, or
semantically scores audio.

```python
from nakhashi import review_report, ReviewThresholds

report = review_report(
    "batch_job/", "batch_job/review.html",
    thresholds=ReviewThresholds(clipping_pct=0.5, silence_pct=90, min_snr_db=18),
)
print(report.path, report.counts, report.warnings)

# Rebuild after a resumed batch. Replacement is explicit and owner-checked.
review_report("batch_job/", "batch_job/review.html", replace=True)

# Existing manifests can be combined without processing their audio.
review_report(["clips/manifest.json", "metadata.csv"], "dataset_review.html")
```

```bash
nakhashi review-report batch_job/ -o batch_job/review.html --json
nakhashi review-report batch_job/ -o batch_job/review.html --replace --json
nakhashi review-report clips/manifest.json metadata.csv -o dataset_review.html
```

Example terminal output:

```json
{
  "path": "batch_job/review.html",
  "counts": {"completed": 5, "failed": 0, "sources": 5, "clips": 5, "quality_flags": 2, "missing_media": 0},
  "warnings": []
}
```

The report shows totals/outcomes, searchable/filterable clips and failed files,
supplied captions, source timestamps/provenance, errors, missing-output warnings,
and available metrics with units. Processing failures and quality flags are
separate categories. Heuristic clipping, silence, SNR and effective sample rate
are labeled estimates; missing values display **Unavailable**, never zero.
Imported manifests without a processing status are labeled `saved`; the report
does not claim that a batch processed them successfully.
Thresholds are recorded in the HTML. Reports can only apply thresholds to metrics
already saved; old chunk-only manifests cannot supply absent health measurements.

`ReviewThresholds` defaults are clipping ≥0.5%, silence ≥95%, estimated SNR <15 dB,
minimum duration 0 seconds, and flags for estimated upsampling/dual mono. Threshold
JSON accepts the dataclass field names (`clipping_pct`, `silence_pct`, `min_snr_db`,
`min_duration_sec`, `flag_upsampled`, `flag_dual_mono`). No captions are generated.

HTML/CSS/JavaScript are local with no CDN or server requirement. Text is escaped;
search/filter logic never evaluates captions, filenames, or errors as HTML.
Audio is linked externally using relative URL-encoded paths, including spaces,
Unicode and Windows path separators. Nothing autoplays, and audio files are not
embedded into the HTML. Common browser formats receive playback controls and a
file link; other formats and codec failures explain how to open the linked file.
Different Windows drives cannot have relative links: move the report onto the
media drive. Missing media is reported rather than fabricated.

Keep the relative HTML/media layout when copying a report. Generated-media links
can be rebuilt after moving an entire job directory; original source files may
still need their original layout. A batch's `report=True` creates a new versioned
HTML file under `reviews/` each time. Standalone report rebuilding requires
`replace=True`/`--replace` and a matching generator/source owner marker. Other HTML
files are protected. New reports publish atomically without replacing occupied
paths; checkpoint/report replacement uses atomic sibling-file publication.

Limitations: sequential processing only; full hashing adds resume I/O; each
single-file operation may load a complete recording into memory; stale generations
are not automatically deleted. Atomic rename/fsync and advisory lock guarantees
depend on the local filesystem. Prefer local NTFS/POSIX storage over network
shares. Reports detect missing paths, not new acoustic problems or every browser
codec limitation. Base dependencies remain NumPy and SoundFile.

---

### 12. `speech_pitch` (Per-channel F0, musical note and octave)

Install the opt-in local pYIN backend:

```bash
pip install "nakhashi[pitch]"
# From a checkout, including the test runner:
pip install -e ".[dev,pitch]"
```

This explicitly requested backend uses **`librosa.pyin`**, not a pretrained model
or remote service. Librosa 0.11.x is ISC licensed; attribution is recorded in
`THIRD_PARTY_NOTICES.md`. Its numerical dependencies are optional. Importing
nakhashi, splitting channels, and using the other base APIs do not import or
require librosa. First pYIN use may take longer while Numba initializes/compiles.

```python
from nakhashi import speech_pitch, frequency_to_note

result = speech_pitch("speech.wav")  # every channel independently
for channel in result.channels:
    print(channel.channel_index, channel.summary.status, channel.summary.median_f0_hz)
    for frame in channel.frames:
        print(frame.timestamp_sec, frame.f0_hz, frame.note, frame.octave,
              frame.voiced, frame.voicing_probability, frame.accepted)

right = speech_pitch("stereo.wav", channel="right", fmin=70, fmax=500)
assert frequency_to_note(220).label == "A3"
assert frequency_to_note(440).label == "A4"
```

Paths and `AudioData` are supported. Floating-point samples may be shaped
`(frames, channels)` or one-dimensional mono. Non-finite samples, raw integer PCM,
complex arrays, invalid channel axes, and non-positive/non-integer sample rates
are rejected with an explanation. No mixing, resampling, normalization, denoising,
or waveform modification occurs. Multi-channel audio is analyzed one channel at a
time. `channel=None`/`"all"` selects every channel; integers are **zero-based**;
`"left"`/`"right"` require stereo.

#### Timing, validation and acceptance

- Defaults: **65–500 Hz**, **80 ms frames**, **10 ms hops**, A4=440 Hz,
  `min_voicing_probability=0.5`, `silence_db=-60`, and at least **3 accepted
  frames** for a summary. The 80 ms frame supports low speech fundamentals more
  reliably than the initially tested 50 ms setting; this is not a speech-accuracy
  guarantee. Limits may need adjustment for individual voices or singing.
- `frame_length`/`hop_length` in samples override `frame_ms`/`hop_ms`. Effective
  lengths/timing are recorded. Require `0 < fmin < fmax <= sample_rate/2`, a frame
  containing strictly more than two periods of `fmin`, and a positive hop no
  greater than the frame length. Other numerical settings must be finite.
- Frames are **not padded** (`center=False`). `timestamp_sec` is the frame center
  `(start_sample + frame_length/2)/sample_rate`; `start_sec` and `end_sec` describe
  the actual full frame. A trailing fragment shorter than one hop is not analyzed;
  `configuration.unanalyzed_tail_samples` records it. Recordings shorter than a
  frame have no estimates rather than padded/fabricated ones.
- pYIN uses 0.1-semitone pitch bins. Its maximum transition rate is capped when a
  narrow requested frequency range would make the default transition window too
  wide. The effective rate is recorded in `configuration`.
- Acceptance requires a voiced backend decision, an in-range finite positive F0,
  sufficient voicing probability, and sufficient frame RMS. Rejected `f0_hz`, note,
  octave, and cents are `None`/JSON `null`. The voiced flag and available voicing
  probability are retained, together with rejection reasons. An invalid backend
  probability is unavailable (`null`), not zero.

**Voicing probability is the probability of voicing, not confidence that the
estimated F0 is correct.** It must not be interpreted as pitch accuracy.

#### Result fields and musical labels

`SpeechPitchResult` contains source/rate/frame/channel metadata, per-channel
results, backend/version, and effective configuration. Each `PitchFrame` has
timestamps, `f0_hz`, `note` (pitch class, e.g. `A`), `octave`, `note_label` in JSON
(e.g. `A3`), signed `cents`, `voiced`, `voicing_probability`, `accepted`, and
`rejection_reasons`. Set `include_cents=False`/`--no-cents` to omit cents values.
`to_dict()` is JSON-safe with `json.dumps(..., allow_nan=False)`.

Musical conversion uses 12-tone equal temperament and scientific pitch notation:
A4=440 Hz by default, 220 Hz=A3, and 440 Hz=A4. `tuning_hz` changes the A4
reference. Half-semitone ties round upward, including B/C octave boundaries;
cents describe displacement from the nearest note. These are **approximate
musical descriptions of speech frequency**, not claims that speech is singing.

Each `PitchSummary` reports median F0 over accepted frames and the **10th–90th
percentile** range (`range_percentiles` is configurable). It also gives the median
note/octave, voiced/accepted counts, and percentages whose denominator is **all
analyzed full frames in that channel**, not just voiced frames. With insufficient
accepted frames, status is `no_reliable_pitch` and median/range/note fields are
unavailable. Per-frame evidence remains. Empty/short audio has zero analyzed
frames and unavailable percentages, avoiding a misleading 0% denominator.

```bash
nakhashi speech-pitch speech.wav --json
nakhashi speech_pitch stereo.wav --channel right --fmin 70 --fmax 500
nakhashi speech-pitch speech.wav --frame-ms 100 --hop-ms 10 --tuning-hz 442 --no-cents
```

Example terminal output:

```text
Speech pitch: 48000 Hz input, A4=440 Hz; channels analyzed independently
  Mono [index 0]: median 192.00 Hz ~ G3; range P10-P90 162.60-198.30 Hz
    voiced 376/509; accepted 50/509 analyzed frames
Voicing probabilities describe voicing, not whether F0 is correct. Musical labels approximate speech frequency.
```

Missing dependencies produce an installation hint; backend failures identify the
channel, rate, timing, bounds, and original backend error. CLI errors/diagnostics
go to stderr, while `--json` stdout stays machine-readable. Exit codes are 0 on a
completed analysis (including `no_reliable_pitch`), 1 for errors, and 130 for
interruption. Pitch is not automatically added to AudioAudit, batch, or reports.

Limitations: pYIN targets one dominant periodic source per channel. Background
music, overlapping voices, noisy/quiet speech, creaky voice, rapid changes, and
octave ambiguity can produce missing or wrong estimates even when voiced and
accepted. Unpadded frames omit edge centers; the default summary minimum is a
usability rule, not a statistical reliability guarantee. No representative speech
fixtures were present in the repository; synthetic tests establish deterministic
correctness properties, not real-speech accuracy.

### 13. `split_channels` (Recorded channels to mono files)

```python
from nakhashi import split_channels, speech_pitch

outputs = split_channels("recording.wav", "mono/")
for output in outputs:
    print(output.label, output.channel_index, output.path, output.sample_values_preserved)
    pitch = speech_pitch(output)  # or speech_pitch(output.path); requires pitch extra

flac = split_channels("recording.wav", "flac_channels/", output_format="flac")
```

Stereo produces `recording_left.wav` and `recording_right.wav`, labeled
**Mono-left** and **Mono-right**, with source indices 0 and 1. Mono produces one
`recording_mono.wav`, never a duplicate left/right pair. More than two channels
are supported as `recording_channel_01.wav`, etc., in original order, with labels
`Mono-channel-1`, etc. Identical/silent channels are still exported separately.
In-memory `AudioData` requires `output_dir`; its default prefix is `audio`, and a
custom single filename stem can be supplied with `prefix=`.

Each `ChannelSplitResult` records its output/source path, channel index/label,
sample rate, frame count, duration, output format/subtype, original subtype,
`sample_values_preserved`, measured `max_abs_error`, and warnings. It implements
the filesystem path protocol so it can be passed directly to `speech_pitch` or
other path-accepting APIs. Empty/non-finite/invalid audio is rejected before writes.

#### Preservation and encoding

There is no channel averaging, resampling, normalization, trimming, fading, or
denoising. Rate, frame count, channel order and time alignment are checked. Outputs
are WAV (default) or FLAC. With no explicit subtype, a compatible lossless source
subtype is kept when it can exactly represent all decoded values. Otherwise WAV
uses `DOUBLE` for exact float64 storage. This avoids silently quantizing arbitrary
`AudioData` to the existing general writer's PCM_24 default.

FLAC supports integer PCM and may quantize float or higher-precision input.
Explicit `subtype="PCM_16"`/`"PCM_24"` can also change decoded values or clip values
outside that encoding's range. This is reported after a decoded round-trip check,
with the maximum absolute sample error; **bit-exact preservation is not promised
across incompatible formats/subtypes**. Invalid or lossy subtypes are rejected
before writing instead of silently falling back. Full source-file bytes and
container metadata are not copied; preservation refers to decoded channel samples.

#### File safety

All destinations are validated before any write. Existing files/directories,
including dangling output symlinks, are protected; source aliases are rejected.
There is no overwrite flag. Use another directory/prefix for repeated exports.
Two sources with identical basenames must use separate destinations or prefixes.

All mono files are first written into a private temporary directory inside the
destination filesystem. Headers and decoded samples are verified, files flushed,
then published using atomic no-overwrite operations where supported. A failed
operation removes only its own staged files and newly published files whose
identity still matches. Unrelated/concurrently replaced files are retained.
Publication of several files is not one atomic transaction: a reader may briefly
see the first channel before the rest; failures attempt rollback. Filesystem
permissions or locks can prevent cleanup, in which case temporary-file cleanup
warnings identify the operation's retained files. Prefer local NTFS/POSIX storage.

```bash
nakhashi split-channels recording.wav -o mono/ --json
nakhashi split_channels recording.wav -o mono_flac/ --format flac --subtype PCM_24
```

Example terminal output:

```text
Mono-left [index 0] -> mono/recording_left.wav | 48000 Hz | 235200 frames | PCM_24
Mono-right [index 1] -> mono/recording_right.wav | 48000 Hz | 235200 frames | PCM_24
```

Readable console output reports labels and paths. Encoding warnings and errors go
to stderr; structured JSON is stdout-only. Channel splitting uses the base
NumPy/SoundFile dependencies and works without the pitch extra. It separates
**recorded channels**, not speakers or instruments already mixed within a channel.

---

### 14. `matcher` (Lossless Audio ↔ Transcript Pairing)

Verify 1-to-1 pairing between lossless training audio (`.wav`, `.flac`) and
transcripts (`.txt`, `.json`, `.csv`, `.jsonl`) before training. Scans
recursively by default, works with relative or absolute paths, ignores file
extensions when matching stems, rejects non-lossless audio formats
(`formats not useful`), flags 0-byte or whitespace-only transcripts, and detects
duplicate filename stems across subfolders.

```python
from nakhashi import matcher

res = matcher("audio/", "transcript/")
# Or against a manifest CSV/JSON/JSONL file:
res = matcher("audio/", "transcript/selected_samples.csv")

# Access unpaired items or empty transcripts directly in Python to save however you want:
print(res.total_audio, res.total_transcripts, res.matched_count)
print(res.unpaired_audio, res.unpaired_transcripts, res.empty_transcripts)
```

```bash
nakhashi matcher audio/ transcript/
nakhashi matcher audio/ transcript/selected_samples.csv --json
nakhashi matcher audio/ transcript/ --by-relative-path
nakhashi matcher audio/ transcript/ --no-recursive --no-strict-formats
```

Example terminal output:

```text
=== nakhashi matcher ===
Audio:       audio
Transcripts: transcript/selected_samples.csv
Mode:        filename stem | recursive=True | allowed_formats=.wav, .flac
Totals:      audio=299 | transcripts=238 | matched=203
Unpaired:    audio=96 | transcripts=35 | empty_transcripts=1

Unpaired audio (96):
  audio/0KFQ6FTF6Y7oUChY.wav
  ...

Unpaired transcripts (35):
  missing_clip_01  (transcript/selected_samples.csv:row 14)

Empty / whitespace-only transcripts (1):
  clip_042  (transcript/selected_samples.csv:row 43) [whitespace_only]
```

If a non-lossless file (e.g., `.mp3` or `.ogg`) is present in `audio/`:

```text
Error: formats not useful: expected lossless .wav, .flac, found .mp3 in 1 file(s): audio/sample.mp3
```

When duplicate filename stems collide across subdirectories, `matcher` warns and
suggests either `--by-relative-path` (if audio/transcript folders mirror each
other) or assigning a **shared unique UUID** to each paired audio + transcript
together (avoiding independent `Name_UUID` runs that would assign different
random UUIDs and break pairings).

---

### 15. `merger` (Two-Track Audio Mixer)

Merge (mix) two audio tracks together — the inverse of stem separation — with
independent per-track decibel (`gain_a_db`, `gain_b_db`) or linear volume
(`volume_a`, `volume_b`) controls, length alignment (`longest`, `shortest`,
`first`, `second`), optional track-B start offset, automatic mono→stereo upmix
and sample-rate matching, and optional peak clipping protection.

```python
from nakhashi import merger

# Mix vocals at 0 dB with instrumental bed at -6 dB
res = merger("vocals.wav", "instrumental.wav", "mixed.wav", gain_a_db=0.0, gain_b_db=-6.0)

# Or use linear volume multipliers (0.0 = mute, 0.5 = 50%, 1.0 = 100%)
res = merger("speech.wav", "music.flac", "out.flac", volume_a=1.0, volume_b=0.25, length_mode="first")
```

```bash
nakhashi merger vocals.wav instrumental.wav -o mixed.wav --gain-a-db 0 --gain-b-db -6
nakhashi merger speech.wav bg.wav -o out.wav --volume-a 1.0 --volume-b 0.3 --length-mode first --json
```

Example terminal output:

```text
Merged 12.450s (48000 Hz, 2ch, peak=0.989 | clip_guard=-1.42dB) -> mixed.wav
  Warning: Mix peak (1.164) exceeded -0.10 dBFS; attenuated uniformly by -1.42 dB to prevent clipping.
```

---

### 16. `DataTags` (Paralinguistic & SSML Tag Counter)

Scan transcripts (`.txt`, `.csv`, `.json`, `.jsonl`, `.xml`, `.ssml` — single
file or directory recursively) to count bracketed paralinguistic/event tags
such as `[laugh]`, `[clear-throat]`, `[yawn]`, `[sigh]`, plus W3C/TTS **SSML
tags** (`<break>`, `<prosody>`, `<emphasis>`, `<say-as>`, `<phoneme>`,
`<mstts:express-as>`, etc.). Prints total tags, total unique tag types, and
per-tag instance counts directly to the terminal.

```python
from nakhashi import DataTags

report = DataTags("transcripts/")
print(report.total_tags, report.total_tag_types, report.tag_counts)
print(report.bracket_tag_counts, report.ssml_tag_counts)
```

```bash
nakhashi DataTags transcripts/
nakhashi tags metadata.csv --json
```

Example output:

```text
=== nakhashi DataTags: transcripts ===
Scanned:     4 file(s) (4 with tags) | 6 transcript(s) (5 with tags)
Total Tags:  16 (Bracketed: 8 | SSML: 8)
Tag Types:   10 (Bracketed: 4 | SSML: 6)

Bracketed Tags (4 types, 8 instances):
  [laugh]              3  ( 18.8%)
  [clear-throat]       2  ( 12.5%)
  [yawn]               2  ( 12.5%)
  [sigh]               1  (  6.2%)

SSML Tags (6 types, 8 instances):
  <break>              3  ( 18.8%)  e.g. <break time="500ms"/>
  <emphasis>           1  (  6.2%)  e.g. <emphasis level="strong">
  <prosody>            1  (  6.2%)  e.g. <prosody rate="slow">
```

---

## Authors & License

Created by **Kshitij Nakhashi** and **Manmay Nakhashi**. Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for notices covering the optional `pitch` extra (`librosa`).

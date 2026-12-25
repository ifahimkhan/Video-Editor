# Video Editor

[![CI](https://github.com/ifahimkhan/Video-Editor/actions/workflows/ci.yml/badge.svg)](https://github.com/ifahimkhan/Video-Editor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A desktop video editor for spoken-word videos (talks, podcasts, tutorials,
lectures and vlogs), built in Python on FFmpeg. It focuses on the edits that
eat the most time: cutting dead air, fixing the soundtrack and pulling out the
audio, all with a live waveform and exports that keep audio and video in sync.

It is built **one feature at a time**. The [roadmap](ROADMAP.md) and the
[issue tracker](https://github.com/ifahimkhan/Video-Editor/issues) list what's
coming next, from playback preview to automatic subtitles.

![The editor removing silence from a 21-minute recording: the waveform shows 226 cuts shaded red, and the stats read "Original 21:07 → 12:29, removed 8:37 (41%)"](silence_remover/docs/image2.png)

*Removing 226 silent parts (red) from a 21-minute recording: 41% of the
length is cut.*

> **About the name.** The project started as a silence remover, and the code
> still uses that name: the Python package and the command are
> `silence_remover`, and the window title is "Silence Remover". The commands
> below use these current names.

---

## Tools

| Tool | What it does | GUI | CLI |
|---|---|---|---|
| [**Silence removal**](#silence-removal) | Cuts pauses and dead air automatically, by loudness or by AI voice detection. Frame-accurate or lossless export. | **Export…** | `INPUT OUTPUT [options]` |
| [**Extract audio**](#extract-audio) | Saves a video's full soundtrack as an MP3. | **Export audio (MP3)…** | `--extract-audio` |
| [**Swap audio**](#swap-audio) | Replaces a video's soundtrack with another file, such as a cleaned-up recording. The picture is copied untouched. | **Swap audio…** | `--swap-audio AUDIO` |
| [**Remove echo**](#remove-echo) | Removes the doubled-voice echo you get when two microphones record you at once, and saves the cleaned audio. | **Remove echo…** | `--remove-echo` |
| [**Export transcript**](#export-transcript) | Writes down what is said as subtitles (SRT/VTT) or plain text, in its own language or translated to English, with faster-whisper. | **Export transcript…** | `--transcript` |
| [**Create reels**](#create-reels) | Finds the best 30–60 s moments of a tutorial and saves them as vertical Shorts/Reels that follow your face and your typing, with word-by-word captions. Optional Gemini AI picks the clips. | **Create reels…** | `--reels` / `--reel` |

Across all tools:

- **Interactive waveform:** zoom, pan and drag thresholds; cuts update live.
- **Instant preview:** each file is analyzed once, so every setting change
  shows immediately.
- **Background processing:** a progress bar and **Cancel** on every export;
  the window never freezes.
- **GUI and CLI:** every tool also works from the command line, for scripting
  and batch jobs.
- **Tested:** 343 automated tests, run on Windows and Linux in CI.

### Coming next

These are planned and tracked as issues, in rough order:

| Phase | Highlights |
|---|---|
| 1. Quick wins | Presets, drag and drop, remembered settings, more audio formats (WAV/M4A/FLAC), shortcuts |
| 2. Preview and editing | **Playback preview**, manual cut editing, undo/redo, export cut lists to Premiere/Resolve/Final Cut |
| 3. Audio quality | Noise reduction, loudness normalization, fades at cuts, shortening pauses instead of cutting |
| 4. Speed and scale | GPU encoding, export quality settings, a batch queue |
| 5. AI | Filler-word removal ("um", "uh"), automatic subtitles, editing by deleting transcript text |
| 6. Distribution | A standalone Windows installer with FFmpeg bundled, macOS support |

See [ROADMAP.md](ROADMAP.md) for the details of each feature.

---

## Quick start

### 1. Install FFmpeg (7 or newer)

FFmpeg does all decoding and encoding, and `ffmpeg` and `ffprobe` must be on
your `PATH`.

```bash
ffmpeg -version     # should print "ffmpeg version 7.x" or newer
```

On Windows, `winget install Gyan.FFmpeg` works, as do the builds from
<https://www.gyan.dev/ffmpeg/builds/>.

### 2. Install the Python dependencies (Python 3.10+)

```bash
git clone https://github.com/ifahimkhan/Video-Editor.git
cd Video-Editor
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

| Package | Needed for |
|---|---|
| `numpy` | audio analysis (required) |
| `PyQt6` | the desktop app |
| `pyqtgraph` | the interactive waveform (without it, the app uses a simpler static timeline) |
| `onnxruntime` | AI voice detection, and face tracking for reels (without it, only loudness detection is available and reels keep the webcam crop centred) |
| `faster-whisper` | Export transcript and Create reels (without it, those buttons are greyed out) |

The optional Gemini clip picker for reels needs no extra package: it calls
the Gemini API with Python's standard library. It only needs an API key in
`GEMINI_API_KEY`.
| `pytest`, `pytest-cov`, `ruff` | development: tests and lint |

### 3. Run it

```bash
python -m silence_remover                       # open the editor
python -m silence_remover talk.mp4 talk_cut.mp4 # or: remove silence from the command line
```

---

## Using the editor

![The editor's start screen: an empty timeline above the Detection, Threshold, Minimum silence, Softness and Export controls](silence_remover/docs/image.png)

Before you open a file, the interactive timeline shows a one-minute scale.
Drop a single local media file onto the editor, or click **Open video…** and pick a file (mp4, mkv, mov, avi,
webm, m4v, mp3, wav or m4a). The editor analyzes it once (a one-hour file
takes a few seconds) and draws its waveform. Every tool then works on that
file, and each export shows its progress and can be cancelled.

### Silence removal

1. **Tune the controls.** The waveform shows what will be kept and what will be
   cut, shaded red. The line below it sums it up, e.g.
   `Original 12:04 → 9:31   removed 2:33 (21%) in 87 cuts`.
2. **Pick an export mode** and click **Export…**.

#### Controls

| Control | What it does | Tips |
|---|---|---|
| **Detection** | *Loudness* cuts anything quieter than the threshold. *Voice* keeps only what the Silero VAD model recognizes as speech. | Use Voice when there's background noise or music. |
| **Threshold** (dB) | Loudness mode: audio quieter than this counts as silence. Range −70 to −10, default −35. | Quiet room: −40 to −35. Noisy room: −30 to −25. |
| **Voice sensitivity** (%) | Voice mode: how confident the model must be that audio is speech. Range 5–95, default 50. | Lower keeps more (soft or whispered speech); higher cuts more aggressively. |
| **Minimum silence** (ms) | Only pauses at least this long are cut. Range 50–5000, default 500. | 300–500 for tight edits; 800+ to keep a natural pace. |
| **Softness / padding** (ms) | Audio kept before and after each stretch of speech so words aren't clipped. Range 0–1000, default 150. | Raise it if word beginnings or endings sound chopped. |
| **Export** | *Precise* or *Fast lossless*; see [Export modes](#export-modes). | |

#### Waveform timeline

- **Light blue** shows the peak level. **Dark blue** shows the RMS loudness,
  which is what the threshold is compared against. The waveform uses a dB
  scale, so quiet passages stay visible.
- **Red shading** marks the parts that will be removed.
- **Orange dashed line:** the threshold. **Drag it** and the slider follows.
- **Yellow lane** (Voice mode only): speech probability over time, with its own
  draggable sensitivity line.
- **Mouse wheel** zooms the time axis and **dragging** pans it.

#### Detection modes

| | Loudness | Voice (Silero VAD) |
|---|---|---|
| Decides by | RMS level in dBFS | Neural speech probability |
| Background hum, music, fans | Kept if louder than the threshold | Removed |
| Very quiet or whispered speech | Cut if below the threshold | Usually kept |
| Extra analysis time | none | about 2 s per 15 min of audio |

Voice mode uses the bundled model `silence_remover/models/silero_vad_v6.onnx`.
To use a different copy, point the `SILENCE_REMOVER_VAD_MODEL` environment
variable at it. Only this exact Silero v6 export (the one shipped with
faster-whisper) is supported.

#### Export modes

| | Precise (default) | Fast lossless |
|---|---|---|
| How | One FFmpeg pass that re-encodes (H.264 CRF 18 + AAC 192k) | Stream copy, no re-encoding |
| Speed | Roughly as fast as your CPU encodes | Seconds, even for long files |
| Quality | Visually lossless re-encode | Bit-identical to the source |
| Cut accuracy | ~5 ms | Each kept part **starts on the previous keyframe** |
| Output format | MP4 or MKV | Same container as the source by default |

**Why lossless keeps a little extra.** Without re-encoding, video can only start
playing from a keyframe. Each kept part therefore begins at the keyframe just
before the speech: speech is never clipped, but some silence may remain. The
timeline previews exactly what lossless will keep, and the stats show the cost,
e.g. `(+1.2s kept to start on keyframes)`.

Phone and camera footage usually has a keyframe every 0.5–2 s, which works
well. Screen recordings often have only one every 10 s or more, so use
**Precise** for those.

### Extract audio

**Export audio (MP3)…** saves the video's complete original soundtrack as an
MP3 (192 kbps, with title/artist tags copied).

- It is a plain extraction: nothing is cut, and the silence settings have no
  effect.
- The button becomes available once a file has been analyzed.
- From the command line you can also pick the bitrate (64–320 kbps).

### Swap audio

**Swap audio…** replaces the video's soundtrack with another audio file, for
example a version cleaned up in a noise-removal tool. Pick the new audio (wav,
mp3, m4a, aac, flac, ogg or opus). If the timeline shows cuts, you're asked how
to export: **Keep full video** (only the audio changes, the default) or **Also
remove silence** (the cuts on the timeline are applied too). Then pick where to
save.

- The video stream is copied untouched (bit-identical, no quality loss); only
  the new audio is encoded (AAC 192 kbps, or Opus for `.webm`).
- The result always has the video's length. Shorter audio is padded with
  silence and longer audio is trimmed, with a warning when the two differ by
  more than half a second.
- With **Keep full video**, no silence is removed. From the command line,
  `--swap-audio` always keeps the full video.
- If the new audio is slightly out of sync, the command line's
  `--audio-offset` shifts it. A GUI control is planned
  ([#4](https://github.com/ifahimkhan/Video-Editor/issues/4)).

### Remove echo

When two inputs record your voice at once (for example a USB mic and a webcam
mic both enabled in the recorder), the second one adds a delayed copy of your
voice, usually 10–200 ms later, and you sound doubled or echoey.
**Remove echo…** finds that delay and subtracts the copy, then saves the audio
as MP3, WAV, FLAC or M4A.

- Nothing to set: the delay and the second mic's sound are measured
  automatically, every 10 seconds, so a delay that slowly drifts (two devices
  on slightly different clocks) is followed.
- Parts without echo are left untouched. A file with no echo at all is
  reported and nothing is written.
- It works on the audio track only. For a video, use **Swap audio…** afterwards
  to put the cleaned audio back on the picture.
- It removes the doubled voice, not room reverb or background noise. The
  second copy must be quieter than your direct voice; if it is about as loud,
  the echo is reduced rather than removed.

### Export transcript

**Export transcript…** writes down what is said in the file with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). Choose the
language first:

- **Original language:** the words as spoken (the language is detected
  automatically).
- **Translate to English:** speech in any language is written in English.

Then save as `.srt` or `.vtt` subtitles (with timings, ready for YouTube or a
video player) or `.txt` plain text.

- The whole file is transcribed; silence cuts are not applied. Whisper skips
  pauses and music by itself.
- The first run downloads the speech model (`medium`, about 1.5 GB). On the
  command line, `--whisper-model` picks a smaller, faster model or the more
  accurate `large-v3`.
- It runs on the CPU. With an NVIDIA GPU and CUDA installed, set `USE_GPU=1`
  before starting the app to use the GPU.

### Create reels

**Create reels…** turns a landscape tutorial (a screen recording with your
webcam overlaid in the bottom-right corner) into vertical short clips for
YouTube Shorts, Instagram Reels or TikTok.

1. **Choose the settings** on the left (every one has a tooltip):

   | Setting | Options |
   |---|---|
   | Layout | **Auto** (code while you type, your face otherwise), **Split** (typing on top, webcam below), **Speaker** (your face, full screen), **Code** (the typing area, full screen), **Fit** (whole video centred on a blurred background or black bars), **Centre crop** |
   | Shape | 9:16 (Shorts, Reels, TikTok), 1:1, 4:5 |
   | Clip length | shortest and longest clip, 30–60 s by default |
   | Number of clips | how many moments to find (1–10) |
   | Pick clips with | **Local scorer** (offline) or **Gemini AI** (sends the transcript to Google) |
   | Code zoom | 1.0–3.0×, bigger code text in Auto, Split and Code |
   | Captions | word-by-word captions, the spoken word highlighted; Bold, Box or Minimal style |
   | Title | the clip title at the top for the first 4 s |
   | Pauses | **off by default**: clips keep their natural pauses; tick it to cut pauses over 0.35 s |

2. **Find clips** transcribes the video, picks the best moments and finds
   your webcam. The transcript is saved in the output folder, so the next run
   (with other settings) skips it.
3. **Review** the list: untick clips you don't want, double-click a title to
   edit it. The preview shows the clip's frame with the webcam (green) and
   the crops (yellow).
   **Add your own clip** for a moment the AI missed: type its start and end
   (`85`, `1:25` or `1:02:05`, 1–180 s long) and an optional title, then
   click **Add clip**. It joins the list marked "manual". This works without
   Find clips too; Create reels then transcribes (for captions) or measures
   loudness (for pause cuts) only if those options are on.
4. **Create reels** saves `<name>_reel01.mp4`, `<name>_reel02.mp4`, … and a
   `reels.json` summary (times, titles, hooks, scores) in the output folder.

How the clips are chosen:

- A clip is always a run of **whole sentences**, so it never starts or ends
  mid-word.
- The **local scorer** prefers clips that are mostly speech, open with a
  hook (a question, "here's", "mistake", "secret"…), end on a full sentence,
  don't open with "and"/"so"/"but", are louder than usual, and sit near the
  middle of the length range.
- **Gemini** (`gemini-2.5-flash`, set `GEMINI_API_KEY`) reads the numbered
  sentences and returns sentence ranges with a title, an on-screen hook line
  and a score. Its answer is checked: too-long clips are trimmed by whole
  sentences, invalid or overlapping ones are dropped, and missing slots are
  filled by the local scorer. Without a key, or if the API fails, the local
  scorer is used.

How the framing works:

- **Webcam:** found once per video from your face in the bottom-right corner
  and the overlay's border.
- **Speaker:** the crop follows your face inside the webcam overlay.
- **Code:** the crop follows where the screen changes as you type. A blinking
  cursor is ignored, and a scroll or window switch makes it cut straight to
  the new content. The webcam corner is hidden in the code view.
- Small movements are ignored and big ones ease in at a capped speed, like a
  camera operator.

Notes:

- The speaker view enlarges the webcam overlay to fill the frame, so a small
  overlay looks soft. A bigger webcam overlay when recording helps; Auto and
  Split are less affected.
- Captions are drawn with Arial (libass, included in FFmpeg builds such as
  gyan.dev and BtbN).
- On the command line, `--reel` cuts one range you choose (`--start`/`--end`)
  and `--webcam X,Y,W,H` overrides the webcam position.

---

## Command line

```bash
python -m silence_remover                          # no arguments: open the editor
python -m silence_remover INPUT OUTPUT [options]   # remove silence, extract or swap audio, remove echo, transcribe, make reels
python -m silence_remover -h                       # list all options
```

Without `--extract-audio`, `--swap-audio`, `--remove-echo`, `--transcript`, `--reel` or
`--reels`, the command removes silence.

### Arguments

| Argument | Description |
|---|---|
| `INPUT` | Source video or audio file (mp4, mkv, mov, avi, webm, m4v, mp3, wav, m4a, …). |
| `OUTPUT` | File to write. The extension picks the container: `.mp4`/`.mkv` for video (use the source's extension with `--swap-audio`), `.mp3` for `--extract-audio`, `.mp3`/`.wav`/`.flac`/`.m4a` for `--remove-echo`, `.srt`/`.vtt`/`.txt` for `--transcript`, `.mp4` for `--reel`, and a **folder** for `--reels`. Required even with `--dry-run`, which never writes it (with `--reels --dry-run` the transcript cache is still saved there). |

### Options

| Option | Default | Allowed values | Description |
|---|---|---|---|
| `-h, --help` | | | Show the help text and exit. |
| **Silence removal** | | | |
| `--mode {loudness,voice}` | `loudness` | `loudness`, `voice` | Detection mode. `voice` uses Silero VAD and needs `onnxruntime`. |
| `-t, --threshold DB` | `-35` | −70 to −10 | Loudness mode: audio quieter than this (dBFS) is silence. |
| `-v, --vad-threshold P` | `0.5` | 0.05 to 0.95 | Voice mode: speech probability above which audio counts as speech. |
| `-m, --min-silence MS` | `500` | 50 to 5000 | Only pauses at least this long (ms) are cut. |
| `-p, --padding MS` | `150` | 0 to 1000 | Softness: audio kept (ms) before and after speech. |
| `--lossless` | off | | Fast export without re-encoding; each kept part starts on a keyframe. |
| `--dry-run` | off | | Analyze and print what would be cut; write nothing. |
| **Extract audio** | | | |
| `--extract-audio` | off | | Save INPUT's full audio track as MP3 to OUTPUT. No silence removal, so the silence-removal options are ignored. |
| `--mp3-bitrate KBPS` | `192` | 64, 96, 128, 160, 192, 256, 320 | MP3 bitrate for `--extract-audio`. |
| **Swap audio** | | | |
| `--swap-audio AUDIO` | | path to an audio file | Replace INPUT's soundtrack with AUDIO and save to OUTPUT. The video is copied untouched and no silence is removed, so the silence-removal options are ignored. |
| `--audio-offset MS` | `0` | −60000 to 60000 | With `--swap-audio`: shift the new audio later (positive) or earlier (negative). |
| **Remove echo** | | | |
| `--remove-echo` | off | | Remove the doubled-voice echo from INPUT's audio and save the audio to OUTPUT. Prints the delay found. No silence removal, so the silence-removal options are ignored. |
| **Export transcript** | | | |
| `--transcript` | off | | Write what is said in INPUT to OUTPUT (`.srt`, `.vtt` or `.txt`). Needs `faster-whisper`. No silence removal, so the silence-removal options are ignored. |
| `--translate` | off | | With `--transcript`: translate the speech to English. |
| `--whisper-model SIZE` | `medium` | `tiny`, `base`, `small`, `medium`, `large-v3` | With `--transcript`, `--reels` or `--reel --captions`: speech model. Larger is more accurate but slower; each is downloaded on first use. |
| **Reels** | | | |
| `--reels` | off | | Find the best moments of INPUT and save each as a reel in the OUTPUT folder, with a `reels.json` summary. Needs `faster-whisper`. With `--dry-run`, only lists the clips. |
| `--reel` | off | | Save one range of INPUT (`--start` to `--end`) as a reel to OUTPUT. |
| `--start TIME` / `--end TIME` | `0` / start + 60 | seconds, `m:ss`, `h:mm:ss` | With `--reel`: the range to cut. |
| `--clips N` | `3` | 1 to 10 | With `--reels`: how many clips. |
| `--min-length S` / `--max-length S` | `30` / `60` | 5 to 180 | With `--reels`: clip length limits. |
| `--ai {local,gemini}` | `local` | | With `--reels`: who picks the clips. `gemini` needs `GEMINI_API_KEY` and sends the transcript to Google. |
| `--gemini-model NAME` | `gemini-2.5-flash` | | With `--ai gemini` (or set `GEMINI_MODEL`). |
| `--layout NAME` | `auto` | `auto`, `split`, `speaker`, `code`, `fit-blur`, `fit-bars`, `static-crop` | How the video fills the vertical frame. |
| `--aspect RATIO` | `9:16` | `9:16`, `1:1`, `4:5` | Output frame shape. |
| `--code-zoom Z` | `1.0` | 1.0 to 3.0 | Zoom into the typing area (`auto`, `split`, `code`). |
| `--split-ratio R` | `0.6` | 0.3 to 0.8 | With `--layout split`: share of the height for the screen. |
| `--webcam X,Y,W,H` | found automatically | pixels | Webcam overlay position, if detection gets it wrong. |
| `--captions` | off | | Burn in word-by-word captions. |
| `--caption-style STYLE` | `bold` | `bold`, `box`, `minimal` | Look of the captions. |
| `--title-overlay` | off | | Show the clip title at the top for the first 4 s. |
| `--title TEXT` | | | With `--reel --title-overlay`: the title. (`--reels` uses each clip's own title.) |
| `--remove-silence` | off | | Cut pauses inside each reel. Without it, clips keep their pauses. |

`-t` only applies in loudness mode and `-v` only in voice mode; the other
silence-removal options apply to both. `--extract-audio`, `--swap-audio`,
`--remove-echo`, `--transcript`, `--reel` and `--reels` are separate jobs and can't
be combined.

### Examples

```bash
# Silence removal with the defaults: loudness mode, -35 dB, 500 ms, 150 ms padding
python -m silence_remover talk.mp4 talk_cut.mp4

# Report what would be cut, without writing anything
python -m silence_remover lecture.mp4 out.mp4 --dry-run

# Quiet room: stricter threshold, keep more around words
python -m silence_remover podcast.mp4 podcast_cut.mp4 -t -40 -p 250

# Noisy recording: detect speech instead of loudness
python -m silence_remover vlog.mp4 vlog_cut.mp4 --mode voice -v 0.4

# Fast, lossless, with tighter pauses
python -m silence_remover interview.mov interview_cut.mov --lossless -m 300

# Everything at once
python -m silence_remover in.mp4 out.mp4 --mode voice -v 0.6 -m 400 -p 200 --lossless

# Extract the soundtrack as MP3 (default 192 kbps, or choose one)
python -m silence_remover lecture.mp4 lecture.mp3 --extract-audio
python -m silence_remover lecture.mp4 lecture.mp3 --extract-audio --mp3-bitrate 320

# Put the cleaned-up audio back on the video
python -m silence_remover talk.mp4 talk_clean.mp4 --swap-audio talk_clean.wav

# ...and shift it 120 ms later if it runs ahead of the picture
python -m silence_remover talk.mp4 talk_clean.mp4 --swap-audio talk_clean.wav --audio-offset 120

# Two mics recorded at once: remove the echo, then put the audio back on the video
python -m silence_remover talk.mp4 talk_no_echo.wav --remove-echo
python -m silence_remover talk.mp4 talk_fixed.mp4 --swap-audio talk_no_echo.wav

# Subtitles in the spoken language, or translated to English
python -m silence_remover talk.mp4 talk.srt --transcript
python -m silence_remover talk.mp4 talk_english.srt --transcript --translate

# Three vertical reels that follow your face and typing, with captions
python -m silence_remover talk.mp4 talk_reels --reels --layout auto --captions --title-overlay

# Let Gemini pick five clips; list them first without rendering (PowerShell)
$env:GEMINI_API_KEY = "<your key>"
python -m silence_remover talk.mp4 talk_reels --reels --ai gemini --clips 5 --dry-run

# One reel from a range you choose, pauses cut, code zoomed in
python -m silence_remover talk.mp4 tip.mp4 --reel --start 125 --end 170 --layout split --code-zoom 1.5 --remove-silence

# Batch a folder (PowerShell)
Get-ChildItem *.mp4 | ForEach-Object { python -m silence_remover $_ "cut_$($_.Name)" --lossless }
```

The exit code is `0` on success and `1` on errors. Errors include invalid
settings, a missing file, a file without the needed audio or video track,
everything being below the threshold, voice mode without `onnxruntime`,
`--transcript` or `--reels` without `faster-whisper`, and `--reels` when no part
of the video fits the clip length limits.
With `--remove-echo`, a file with no echo is also an error. An unknown
option, an out-of-list `--mp3-bitrate`, or combining two of
`--extract-audio`, `--swap-audio`, `--remove-echo`, `--transcript`, `--reel` and `--reels`
makes argparse print usage and exit with `2`.

---

## How it works

Every tool is a Qt-free module that builds FFmpeg commands; the GUI and the
CLI are thin layers on top. That keeps each tool unit-testable and makes new
features easy to add one at a time.

### Silence removal

```
input ──ffmpeg──▶ 16 kHz mono PCM stream
                    ├─▶ 10 ms RMS + peak levels (dBFS)      ─┐
                    └─▶ Silero VAD, 32 ms speech probability ─┤  analyzed once
                                                              ▼
            settings ─▶ silent runs ≥ min silence ─▶ keep = speech + padding
                                                              │
                          ┌───────────────────────────────────┴──────────────┐
                    Precise export                                   Lossless export
          one ffmpeg pass, select/aselect,               snap starts to keyframes, copy
          timestamps shifted by removed time,            each segment in parallel,
          filter graph loaded from a file                join with concat demuxer
```

- **Analysis** streams audio out of FFmpeg in chunks, so memory use stays low
  even on multi-hour files. The Silero model state is carried from chunk to
  chunk, so results match running the model on the whole file at once.
- **Detection** is a set of pure functions. It finds silent stretches, drops
  those shorter than the minimum, then pads the remaining speech and merges any
  overlaps. Voice mode first switches between speech and non-speech with
  hysteresis (Silero's recommended 0.15 gap, so words aren't split) and ignores
  speech shorter than 100 ms.
- **Precise export** shifts every frame's timestamp back by exactly the amount
  of silence removed before it. This keeps audio and video in sync, including
  variable-frame-rate phone video.
  - The filter graph goes in a file, so hundreds of cuts never hit the Windows
    command-line length limit.
  - Long sums are nested in balanced pairs, because FFmpeg's expression parser
    rejects a flat chain of more than 100 terms.
- **Lossless export** copies each segment separately rather than cutting inside
  a single concat script. The single-script approach trims by decode timestamp,
  which leaks B-frames from the next segment and puts frames out of order at
  every join.

### Audio tools

- **Extract audio** is one FFmpeg pass: first audio track → `libmp3lame`, with
  the source's tags copied.
- **Swap audio** maps the video stream from the original file (stream copy) and
  the audio from the new file. It pads the audio with `apad` and caps the
  output at the video's duration, so the result always matches the picture.
  An offset shifts the audio with `adelay` (later) or `atrim` (earlier).

### Remove echo

Two mics mixed together give `x = s + h ∗ s(t − D)`: the voice plus a delayed,
filtered copy. The tool undoes that in two streamed passes, so memory stays
low on long files.

```
pass 1, every 10 s window (48 kHz mono):
   cepstrum below 8 kHz ──▶ echo delay D and strength (peak ≥ 0.05 = echo)
   LPC pre-whitening ──▶ least squares ──▶ echo filter h, ±1.5 ms around D
   gain capped at 0.95 per frequency, so the inverse filter stays stable
   windows whose D jumps > 0.5 ms from their neighbours are dropped (pitch)

pass 2:  y[n] = x[n] − Σ h[k] · y[n − lag0 − k]   (h blended between windows)
         run in blocks of lag0 samples with FFT convolution ──▶ encoder
```

- **Why the cepstrum:** an echo multiplies the spectrum by a ripple whose
  period is 1/D; the log turns it into an additive term that shows up as a
  sharp peak at D.
- **Why pre-whitening:** speech is loud in the lows and quiet in the highs, so
  the raw least-squares system is badly conditioned. It also turns the voice's
  own pitch (which can repeat near the echo delay) into large filter errors.
  Flattening the spectrum first fixes most of that.
- **Why cap per frequency:** where the audio has no content (above an MP3's
  cut-off), least squares leaves the filter's gain unconstrained, often near 1.
  Scaling the whole filter down would weaken the cancellation where the voice
  is.

### Reels

```
video ──▶ faster-whisper (word timings, cached) ──▶ sentences
      ──▶ loudness profile ──────────────────────┐
sentences ──▶ every whole-sentence run that fits ─┴─▶ local score ─┐
          └─▶ Gemini (sentence index ranges, JSON) ──▶ checked ────┴─▶ best non-overlapping clips

once per video:  8 frames ──▶ YuNet face (bottom-right) + persistent border edges ──▶ webcam box

per clip, one decode at 5 fps:
   webcam area ──▶ YuNet ──▶ face centre        ┐
   screen      ──▶ frame differences ──▶ typing  ├─▶ dead-zone, eased, speed-limited crop paths
                   (cursor blink, webcam out)    ┘    + Auto shots (≥ 3 s each)

one ffmpeg pass:  crop x/y as piecewise-linear expressions ──▶ scale/vstack/overlay
                  ──▶ optional pause cuts (select/aselect) ──▶ captions (libass .ass)
```

- **Face detection** uses the YuNet ONNX model run by `onnxruntime`; the box
  decoding and NMS are done in numpy, so OpenCV isn't needed.
- **Typing detection** counts a pixel only when it differs from both of the
  two previous frames, which ignores a blinking cursor but not new text. A
  change over 15% of the screen is a scroll, a window switch or a cut.
- **Crop paths** are written into the filter script as balanced
  `if(lt(t,T),…)` trees over the 5 fps samples, interpolated linearly, so a
  3-minute clip stays about 10 levels deep.
- **Pause cuts** run after the tracked crop, so tracking keeps the original
  timeline; caption times are moved through the same cuts.
- **Captions:** one ASS event per word shows its line with that word
  highlighted. Lines break at pauses and sentence ends and shrink to fit.
  FFmpeg runs inside a temporary folder holding the `.ass` file, so no
  Windows path has to be escaped in the filter graph.

---

## Project layout

```
silence_remover/
  __main__.py      entry point: editor without arguments, CLI with them
  cli.py           command-line interface
  ffmpeg_tools.py  ffmpeg/ffprobe discovery, version check, media probing
  analysis.py      streaming decode → loudness, peak and speech-probability arrays
  vad.py           streaming Silero VAD wrapper (onnxruntime)
  segments.py      silence detection (pure functions)
  render.py        precise export (re-encode) with progress and cancel
  lossless.py      keyframe scan, snapping, stream-copy export
  audio_export.py  extract audio: full audio track to MP3
  swap_audio.py    swap audio: replace the soundtrack, video stream-copied
  echo_dsp.py      remove echo: detection and inverse filter (numpy only)
  echo_removal.py  remove echo: two streamed ffmpeg passes around echo_dsp
  transcript.py    export transcript: faster-whisper to SRT, VTT or text
  reels/           create reels
    settings.py         layouts, shapes, length limits (pure)
    layout.py           fit / crop / split filter graphs (pure)
    face_detect.py      YuNet face detector (onnxruntime + numpy)
    frames.py           ffmpeg frame pipe
    webcam.py           find the webcam overlay once per video
    activity.py         typing detection and focus (pure numpy)
    tracking.py         smooth camera moves (pure)
    framing.py          speaker/code crop paths, Auto shots (pure)
    analyze.py          one decode pass per clip: face + typing
    planner.py, motion.py  crops and shots -> ffmpeg expressions
    highlights.py       local clip scorer (pure)
    gemini_ranker.py    Gemini clip picker (REST, stdlib)
    captions.py         ASS captions and title overlay (pure)
    transcript_cache.py transcript with word timings, cached as JSON
    export.py           render one reel in one ffmpeg pass
    pipeline.py         transcribe -> pick -> render, reels.json
    preview.py          preview boxes for the GUI (pure)
    cli_args.py         --reel / --reels options
  models/
    silero_vad_v6.onnx
    face_detection_yunet_2023mar.onnx
  gui/
    main_window.py        window, tool buttons, controls, live preview
    waveform_timeline.py  pyqtgraph waveform with draggable thresholds
    waveform_data.py      plot math (numpy only, unit tested)
    timeline.py           fallback timeline when pyqtgraph is missing
    workers.py            QThread workers for analysis and every export
    reels_dialog.py       Create reels dialog: find, review, preview, create
    reels_settings_form.py, reels_workers.py, frame_preview.py
  docs/                   screenshots used in this README
tests/
  fixtures/speech.flac    short synthetic speech clip for VAD tests
  fixtures/face.jpg       public-domain portrait for face-detection tests
ROADMAP.md                planned features and how we add them
CONTRIBUTING.md           how to set up, code conventions, PR checklist
LICENSE                   MIT
THIRD_PARTY_NOTICES.md    licenses of bundled and required components
```

---

## Development

New features are added one at a time, each on its own branch with tests, a
pull request and green CI. [ROADMAP.md](ROADMAP.md) describes the workflow and
every planned feature, and each one has an
[issue](https://github.com/ifahimkhan/Video-Editor/issues) labelled
`enhancement`, with its phase and effort. The `good first issue` label marks
small starting points.

```bash
python -m pytest -q                            # 138 tests
python -m pytest -q --cov=silence_remover      # with coverage (~91%)
ruff check .                                   # lint (config in ruff.toml)
```

- The integration tests generate their own clips with FFmpeg and are skipped if
  FFmpeg is missing.
- CI (`.github/workflows/ci.yml`) runs lint plus the tests on Ubuntu (Python
  3.10, 3.12, 3.13) and Windows (3.12), with a static FFmpeg 9.0 build and an
  80% coverage gate.
- The GUI tests run offscreen (`QT_QPA_PLATFORM=offscreen`), so no display is
  needed.
- The tests cover, among others:
  - A/V sync after 60 cuts, and precise export with more than 100 cuts
  - Voice mode removing loud noise that Loudness mode keeps
  - Lossless output being bit-identical to the source and decoding without
    errors at every join
  - Swapped audio really replacing the soundtrack, with the picture untouched
  - Echo removal on real speech and synthetic voices: the delay found, the
    echo left after cleaning, a drifting delay, stability with a strong echo,
    and audio without echo left alone
  - The full threaded GUI flow for every tool

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `'ffmpeg' not found on PATH` | Install FFmpeg and reopen the terminal. |
| `FFmpeg 6 is too old` | Export needs FFmpeg 7+ (it uses `-/filter_complex <file>`). |
| `The selected file has no audio track` | The editor needs an audio track to analyze a file. For a silent video, only Swap audio can add a soundtrack, and that currently runs from the command line only. |
| Export transcript is greyed out | Install `faster-whisper` (`pip install faster-whisper`). |
| Voice option is greyed out | Install `onnxruntime` and check that `silence_remover/models/silero_vad_v6.onnx` exists. |
| Word beginnings or endings are clipped | Raise **Softness / padding**, or lower the threshold / voice sensitivity. |
| Background noise isn't removed | Switch to **Voice** detection. |
| Lossless keeps too much silence | The source has few keyframes (common for screen recordings); use **Precise**. |
| Lossless export fails with a muxer or codec error | The source codecs don't fit the chosen container; save with the source's own extension or `.mkv`. |
| Swapped audio is out of sync | Use `--audio-offset` (positive = later) on the command line. |
| Create reels is greyed out | Open a video file first, and install `faster-whisper`. |
| Reels crop the wrong area for the webcam | The webcam is searched for in the bottom-right corner. If yours is elsewhere or not found, pass its position with `--webcam X,Y,W,H` on the command line. |
| The speaker view looks soft | The webcam overlay is enlarged to fill the frame; record with a bigger overlay, or use Auto/Split. |
| Gemini was not used | `GEMINI_API_KEY` is not set, or the API failed; the reason is logged and the local scorer is used instead. |
| No reels found | No run of whole sentences fits the length limits; lower the shortest clip length. |
| `pip` fails with `CERTIFICATE_VERIFY_FAILED ... self-signed certificate` | Antivirus or a proxy is inspecting HTTPS. Export the Windows trusted roots into a PEM bundle and run `pip install --cert bundle.pem -r requirements.txt`. |

---

## Credits

- [FFmpeg](https://ffmpeg.org/) for decoding, filtering and encoding.
- [Silero VAD](https://github.com/snakers4/silero-vad) (MIT license). The
  bundled ONNX file is the v6 export distributed with
  [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT license).
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT license)
  and OpenAI's Whisper models (MIT license) for transcripts.
- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
  from the OpenCV model zoo (MIT license) for face detection in reels.
- [Google Gemini](https://ai.google.dev/) (optional) for picking reel clips.
- [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) and
  [pyqtgraph](https://www.pyqtgraph.org/) for the GUI.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for their licenses.

---

## Contributing

Contributions are very welcome, whether that's code, bug reports, testing on
your own videos, or ideas. Start with [CONTRIBUTING.md](CONTRIBUTING.md), then
pick an issue. Those labelled
[`good first issue`](https://github.com/ifahimkhan/Video-Editor/labels/good%20first%20issue)
are small and self-contained.

## License

[MIT](LICENSE) © 2026 ifahimkhan and Video Editor contributors. Bundled and
required third-party components keep their own licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

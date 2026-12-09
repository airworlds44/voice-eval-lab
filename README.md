# Voice Eval Lab

A reproducible CPU benchmark for speech recognition under controlled noise.
It compares Whisper Tiny.en and Base.en on 10 paired LibriSpeech utterances:
each utterance is transcribed in its original form and with additive noise.

## What happened

| Model | Quiet word error rate | Noise word error rate | Overall word error rate | Median latency, all clips |
| --- | ---: | ---: | ---: | ---: |
| Tiny.en | 9.6% | 21.6% | 15.6% | 413 ms |
| Base.en | 11.2% | 14.4% | 12.8% | 698 ms |

On this sample, Base made 9 fewer word edits on the noisy clips, but cost
about 285 ms more per clip at the median, and Tiny was slightly more
accurate on the quiet clips. These are exploratory results, not a model ranking:
all ten utterances come from one speaker, noise is synthetic, and model runs
were sequential rather than interleaved.

## Reproduce

Tested on Python 3.12, FFmpeg 7.1.5, and an AMD EPYC 9V74 Linux host.
CPU only, two threads per run. Fetching pinned weights and data downloads
about 225 MB. You need Bash, curl, and FFmpeg on your PATH.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m unittest -v
bash fetch_inputs.sh
python prepare_pairs.py inputs/librispeech.parquet inputs/cases
mkdir -p repro
python transcribe.py inputs/cases/manifest.csv --snapshot inputs/tiny.en-* --output repro/tiny.en
python transcribe.py inputs/cases/manifest.csv --snapshot inputs/base.en-* --output repro/base.en
```

The checked-in [Tiny report](tiny.en-report.json) and [Base report](base.en-report.json)
contain model and WAV hashes, settings, library versions, and observed metrics. Latency measures submission of a WAV through complete
transcript generation, including file decoding, excluding weights load and a
single warm-up. Latency varies across hardware and runs. To check just the
scorer without dependencies, run `python voice_eval.py fixture.csv`.
The fixture is hand-written and separate from the model results.

## Method and attribution

The source is the [pinned Hugging Face LibriSpeech dummy subset](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a),
derived from [LibriSpeech, CC BY 4.0](https://www.openslr.org/12).
This repo contains no audio, transcripts, weights or dataset archive. The
reproduction commands generate local predictions with reference text. Preparation selects the
first 10 non-silent clips between two and eight seconds in sorted clip-ID order,
decodes mono PCM at 16 kHz, and creates an additive, deterministic 10 dB SNR
Gaussian-noise counterpart. The paired signals receive the same gain when
peak limiting is needed. No evaluation thresholds were tuned on these clips.

The models are [Systran faster-whisper](https://github.com/SYSTRAN/faster-whisper)
conversions. Both use CPU int8, English, greedy decoding, no VAD and no
previous-text conditioning. Word error rate is micro-averaged edit distance
after Unicode normalization, case-folding and punctuation removal except
internal apostrophes. This tokenizer is intended for English.

OpenAI's assistant implemented, ran and documented this starter benchmark
with the repository owner's direction. The results above are from the
assistant-run benchmark, not an independent replication by the owner.

## Does the noisy result hold across more readers?

The original 10 clips came from one reader. This second run uses the first
2-to-8-second utterance by clip ID from each of the 40 readers in
[LibriSpeech test-clean](https://www.openslr.org/12/). It uses both pinned
models, the same settings, and matched quiet and 10 dB SNR noisy versions of
each clip. It alternates which model runs first and makes no latency claim.

| Condition | Tiny.en WER | Base.en WER | Base advantage |
| --- | ---: | ---: | ---: |
| Quiet | 5.91% | 5.70% | 0.21 percentage points |
| 10 dB SNR | 11.18% | 10.34% | 0.84 percentage points |

In the 160-decode run, Base made 49 edits to Tiny's 53 on the noisy clips
(474 reference words in each condition). The noisy gap was smaller than
the original pilot's 7.2 points. Base made fewer noisy edits for 11 readers,
tied for 20, and made more for 9. Dropping any one reader left the noisy
advantage between 0.22 and 1.50 points.

The [report](speaker-eval-report.json) includes per-clip edit counts and WAV hashes, but no audio or
transcripts. The leave-one-reader-out range shows how much the noisy WER
difference changes when any one reader is removed. It is a sensitivity check,
not a confidence interval. This still tests read English and synthetic noise,
not conversational speech or real rooms.

A separate [reader-bootstrap report](speaker-uncertainty-report.json) draws
20,000 samples of 40 readers with replacement. Each draw keeps the two models'
edit counts together and divides their total edit gap by the sampled reference
word count. The exploratory 95% percentile interval for Base.en's noisy WER
advantage is **-2.04 to +3.76 percentage points** (point estimate +0.84).
For quiet speech it is **-1.96 to +2.52 points** (point estimate +0.21).
Both intervals span zero. This sample does not clearly distinguish the models
on accuracy. The intervals describe resampling sensitivity for these readers,
not uncertainty across corpora, noise types, or model versions.
Replay without models or audio:

```sh
python speaker_uncertainty.py speaker-eval-report.json
```

```sh
curl -fL https://openslr.trmal.net/resources/12/test-clean.tar.gz -o inputs/test-clean.tar.gz
python speaker_eval.py inputs/test-clean.tar.gz inputs/tiny.en-* inputs/base.en-* --output my-speaker-eval.json
```

## A replication to try

Run both models on five matched pairs: a silent WAV and a synthetic noise-only
WAV at the same duration, for each of five fixed seeds. Keep decode settings the
same as the benchmark and record the seed, duration and noise level. Count the
fraction of clips with any emitted words and emitted words per minute for each
condition. Do not use word error rate for empty references. These controls test
whether the systems emit text without speech; they do not measure behavior on
real silence in deployed settings.

### Run the speech-free controls

After installing the dependencies and fetching the pinned models above:

```sh
python speech_free.py inputs/tiny.en-* inputs/base.en-* > my-controls.json
```

The script uses five paired durations from two to six seconds. Each pair
contains digital silence and seeded Gaussian noise at -30 dBFS RMS. It
reuses the benchmark's CPU int8 decode settings with VAD disabled. It reports
the fraction of clips with emitted words and the total words divided by
total audio minutes. It records no audio or predicted text in the report.

In an assistant-run check, Tiny.en emitted no words across all 10 controls.
Base.en emitted words on four of five silence clips (12 words per minute)
and all five noise clips (15 words per minute). See the [control report](speech-free-report.json).
This is a controlled probe, not a claim about every kind of silence or
about deployments with VAD enabled.

### Compare voice activity detection (VAD)

Repeat the same controls with faster-whisper's default VAD:

```sh
python speech_free.py inputs/tiny.en-* inputs/base.en-* --vad > my-controls-vad.json
```

On the same ten WAVs, with matching audio and model hashes, Base.en
went from emitting words on 9 of 10 controls with VAD off to 0 of 10
with VAD on. Tiny.en stayed at 0 of 10. See the
[VAD-on report](speech-free-vad-report.json). VAD can also remove quiet
speech. This experiment did not measure how often it does so, and leaves
the original benchmark defaults unchanged.

### Check what VAD does to faint speech

To complement the no-speech controls, compare Base.en with VAD on and
off using the original clean utterances and copies attenuated by 15 dB
and 30 dB:

```sh
python quiet_speech.py inputs/cases/manifest.csv inputs/base.en-* > my-quiet-speech.json
```

The script holds the waveform fixed within each VAD comparison and
alternates which setting runs first across utterances. It reports
micro-averaged word error rate and counts empty transcripts. An empty
transcript on a speech clip counts as a deletion of every reference word.
It uses one reader and digitally reduces gain without adding background
noise. It does not estimate how often VAD cuts speech in real rooms.

| Gain relative to original | VAD off WER | VAD on WER | Empty outputs |
| --- | ---: | ---: | ---: |
| 0 dB | 11.2% | 10.4% | 0 in either mode |
| -15 dB | 12.0% | 12.8% | 0 in either mode |
| -30 dB | 12.0% | 12.0% | 0 in either mode |

The 60-decode [report](quiet-speech-report.json) records paired waveform
hashes and per-clip edit counts, without audio or transcripts. VAD did
not drop a whole utterance on this sample. At -30 dB the two settings
had the same aggregate WER, which does not establish that every word
or clip was handled identically.

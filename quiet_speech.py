"""Compare VAD on matched LibriSpeech clips at 0, -15 and -30 dB gain."""
import argparse
import hashlib
import json
import struct
import tempfile
import wave
from importlib.metadata import version
from pathlib import Path

from transcribe import load_cases, measure
from voice_eval import distance, words

GAINS_DB = (0, -15, -30)


def attenuate(source, target, db):
    if db > 0:
        raise ValueError("gain must be nonpositive")
    with wave.open(str(source), "rb") as f:
        params = f.getparams()
        if (params.nchannels, params.sampwidth, params.framerate) != (1, 2, 16000):
            raise ValueError("expected 16 kHz mono PCM16")
        count = f.getnframes()
        samples = struct.unpack(f"<{count}h", f.readframes(count))
    factor = 10 ** (db / 20)
    with wave.open(str(target), "wb") as f:
        f.setparams(params)
        f.writeframes(struct.pack(f"<{count}h", *(round(x * factor) for x in samples)))


def summary(rows):
    groups = []
    for gain in GAINS_DB:
        for vad in (False, True):
            block = [r for r in rows if r["gain_db"] == gain and r["vad"] == vad]
            edits = sum(r["edits"] for r in block)
            ref = sum(r["reference_words"] for r in block)
            groups.append(dict(gain_db=gain, vad=vad, clips=len(block), word_edits=edits,
                               reference_words=ref, wer=edits / ref,
                               empty_outputs=sum(r["prediction_words"] == 0 for r in block)))
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("snapshot", type=Path)
    args = p.parse_args()
    if not (args.snapshot / "model.bin").is_file():
        p.error("provide a pinned local model snapshot")

    from faster_whisper import WhisperModel

    cases = [(case, ref, audio) for case, condition, ref, audio in load_cases(args.manifest)
             if condition == "quiet"]
    model = WhisperModel(str(args.snapshot.resolve()), device="cpu", compute_type="int8",
                         cpu_threads=2)
    measure(model, cases[0][2])
    rows = []
    with tempfile.TemporaryDirectory(prefix="quiet-speech-") as tmp:
        target = Path(tmp) / "input.wav"
        for index, (case, ref, audio) in enumerate(cases):
            reference = words(ref)
            for gain in GAINS_DB:
                attenuate(audio, target, gain)
                digest = hashlib.sha256(target.read_bytes()).hexdigest()
                # Alternate decode order within each gain across utterances.
                for vad in ((False, True) if index % 2 == 0 else (True, False)):
                    transcript, _ = measure(model, target, vad_filter=vad)
                    predicted = words(transcript)
                    rows.append(dict(case=case, gain_db=gain, vad=vad, audio_sha256=digest,
                                     reference_words=len(reference), prediction_words=len(predicted),
                                     edits=distance(reference, predicted)))
    with (args.snapshot / "model.bin").open("rb") as f:
        model_hash = hashlib.file_digest(f, "sha256").hexdigest()
    print(json.dumps(dict(snapshot=args.snapshot.name, model_sha256=model_hash,
                          device="cpu", compute_type="int8", threads=2,
                          language="en", beam_size=1, condition_on_previous_text=False,
                          package_versions={k: version(k) for k in ("faster-whisper", "ctranslate2", "av")},
                          groups=summary(rows), rows=rows), indent=2))


if __name__ == "__main__":
    main()

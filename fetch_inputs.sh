#!/usr/bin/env bash
set -euo pipefail
root="${1:-inputs}"
mkdir -p "$root"
download() {
  curl -fLsS --retry 2 --output "$2.part" "$1"
  mv "$2.part" "$2"
}
download 'https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet' "$root/librispeech.parquet"
for spec in tiny.en:0d3d19a32d3338f10357c0889762bd8d64bbdeba base.en:3d3d5dee26484f91867d81cb899cfcf72b96be6c; do
  model="${spec%:*}"
  revision="${spec#*:}"
  path="$root/$model-$revision"
  mkdir -p "$path"
  for file in config.json model.bin tokenizer.json vocabulary.txt; do
    download "https://huggingface.co/Systran/faster-whisper-$model/resolve/$revision/$file" "$path/$file"
  done
done

#!/usr/bin/env bash
set -euo pipefail

DUMPS_DIR="${1:-./dumps_48khz}"
if [[ ! -d "$DUMPS_DIR" && -d "./dumps" ]]; then
  DUMPS_DIR="./dumps"
fi

STEREO_FREQS=(40 50 60 80 100 150 200 300 400 800 1600 6000 12000)
MONO_FREQS=(100 12000)

# Executa comparar_audio.py para um par (dump RAM vs. referencia .txt) gerando o PNG correspondente.
# Entradas: $1 = caminho do dump .bin, $2 = caminho da referencia .txt, $3 = PNG de saida, $4 = modo (auto|stereo|mono).
# Saida: grava o grafico PNG em $3 quando ambos os arquivos de entrada existem, ou imprime aviso em stderr/stdout.
run_pair() {
  local dump_file="$1"
  local ref_file="$2"
  local out_file="$3"
  local mode="$4"

  if [[ -f "$dump_file" && -f "$ref_file" ]]; then
    python3 comparar_audio.py \
      "$dump_file" \
      "$ref_file" \
      -o "$out_file" \
      --mode "$mode" \
      --all-samples \
      --no-show
  else
    echo "[AVISO] Pulando $out_file (dump ou referência ausente)."
  fi
}

for freq in "${STEREO_FREQS[@]}"; do
  ref="./output/waveGenerator/audio_signal_${freq}_1.txt"
  for stage in bypass filtered; do
    dump="${DUMPS_DIR}/dump_${freq}hz_raw_${stage}.bin"
    out="./graphs/fr/${freq}hz_${stage}.png"
    run_pair "$dump" "$ref" "$out" auto
  done
done

for freq in "${MONO_FREQS[@]}"; do
  ref="./output/waveGenerator/audio_signal_${freq}_0.txt"
  for stage in bypass filtered; do
    dump="${DUMPS_DIR}/dump_${freq}hz_mono_raw_${stage}.bin"
    out="./graphs/fr/${freq}hz_mono_${stage}.png"
    run_pair "$dump" "$ref" "$out" auto
  done
done

python3 createAllGraphsFFT.py --dumps-dir "$DUMPS_DIR" --all-samples
python3 plot_bode.py --dumps-dir "$DUMPS_DIR" -o ./graphs/bode.png --no-show

report_args=(--dumps-dir "$DUMPS_DIR" --out-dir ./graphs --no-show)
if [[ -f "./dumps/dump_80hz_raw_filtered.bin" && "$DUMPS_DIR" != "./dumps" && "$DUMPS_DIR" != "dumps" ]]; then
  report_args+=(--legacy-dumps-dir ./dumps)
fi
python3 plot_report_figures.py "${report_args[@]}"

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

EXPECTED_BYTES = 3840  # 0x2000106C - 0x2000016C = 0x0F00 = 3840 bytes
FS = 96000.0  # Taxa de amostragem (96 kHz)


def parse_args():
  parser = argparse.ArgumentParser(
      description=(
          "Plota forma de onda e espectro de um dump RAW de áudio da RAM"
          " (3840 bytes)."
      )
  )
  parser.add_argument(
      "bin_file",
      type=Path,
      help=(
          "Caminho para o arquivo .bin exportado da RAM (ex.:"
          " dump_100hz_raw.bin)"
      ),
  )
  parser.add_argument(
      "-o",
      "--output",
      type=Path,
      default=None,
      help=(
          "Caminho da imagem PNG de saída (padrão: <nome_do_bin>_plot.png)"
      ),
  )
  parser.add_argument(
      "--no-show",
      action="store_true",
      help="Não abre a janela interativa do Matplotlib (apenas salva o PNG)",
  )
  return parser.parse_args()


def main():
  args = parse_args()
  bin_path: Path = args.bin_file

  if not bin_path.exists():
    raise FileNotFoundError(f"Arquivo não encontrado: {bin_path}")

  data = bin_path.read_bytes()
  if len(data) != EXPECTED_BYTES:
    print(
        f"[AVISO] Tamanho do arquivo: {len(data)} bytes "
        f"(esperado: {EXPECTED_BYTES} bytes para 0x2000016C..0x2000106C)."
    )

  # Lê uint16 little-endian e reinterpreta como int16 (PCM assinado)
  raw_u16 = np.frombuffer(data, dtype="<u2")
  samples_i16 = raw_u16.view("<i2")

  n_pairs = samples_i16.size // 2
  stereo = samples_i16[: n_pairs * 2].reshape(-1, 2)

  left = stereo[:, 0].astype(np.float64)
  right = stereo[:, 1].astype(np.float64)
  t_ms = (np.arange(n_pairs) / FS) * 1000.0

  rms_l = np.sqrt(np.mean(left**2))
  rms_r = np.sqrt(np.mean(right**2))
  lr_diff = np.max(np.abs(left - right))

  print(f"Arquivo: {bin_path} ({len(data)} bytes | {n_pairs} amostras/canal)")
  print(
      f"RMS L: {rms_l:.1f} | RMS R: {rms_r:.1f} | Maior diferença |L-R|:"
      f" {lr_diff:.0f}"
  )

  fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), constrained_layout=True)

  # 1. Forma de onda no tempo
  ax1.plot(t_ms, left, label="Canal L", linewidth=1.4, color="#1f77b4")
  ax1.plot(
      t_ms,
      right,
      label="Canal R",
      linestyle="--",
      alpha=0.85,
      linewidth=1.1,
      color="#ff7f0e",
  )
  ax1.set_title(f"{bin_path.name} (0x2000016C..0x2000106C) — Forma de Onda")
  ax1.set_xlabel("Tempo (ms)")
  ax1.set_ylabel("Amplitude (int16)")
  ax1.set_xlim(0, t_ms[-1])
  ax1.set_ylim(-33500, 33500)
  ax1.grid(True, linestyle="--", alpha=0.4)
  ax1.legend(loc="upper right")

  # 2. Espectro de magnitude (FFT) do canal L
  freqs = np.fft.rfftfreq(n_pairs, d=1.0 / FS)
  fft_mag = np.abs(np.fft.rfft(left))
  mag_db = 20.0 * np.log10(np.maximum(fft_mag, 1e-12))
  mag_db -= np.max(mag_db)

  ax2.plot(freqs, mag_db, linewidth=1.4, color="#d62728", label="Espectro L")
  ax2.axvline(
      400.0,
      color="#2ca02c",
      linestyle="--",
      linewidth=1.3,
      label="Corte 400 Hz",
  )
  ax2.set_title("Espectro Normalizado — Canal L (FFT)")
  ax2.set_xlabel("Frequência (Hz)")
  ax2.set_ylabel("Magnitude Relativa (dB)")
  ax2.set_xlim(0, min(15000, FS / 2))
  ax2.set_ylim(-80, 5)
  ax2.grid(True, linestyle="--", alpha=0.4)
  ax2.legend(loc="upper right")

  out_img = (
      args.output
      if args.output is not None
      else bin_path.with_name(f"{bin_path.stem}_plot.png")
  )
  plt.savefig(out_img, dpi=150)
  print(f"Gráfico salvo em '{out_img}'.")

  if not args.no_show:
    plt.show()


if __name__ == "__main__":
  main()
# # Detecção automática de modo (stereo/mono) e 1 período no tempo
# py comparar_audio.py dump_1600hz.bin audio_signal_1600_1.txt

# # Mostrando todas as amostras do buffer no domínio do tempo
# py comparar_audio.py dump_1600hz.bin audio_signal_1600_1.txt --all-samples

# # Forçando o modo explicitamente (--mode stereo ou --mode mono)
# py comparar_audio.py dump_1600hz.bin audio_signal_1600_1.txt --mode stereo --all-samples

import argparse
from pathlib import Path
import re
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

FS = 96000.0  # Taxa de amostragem padrão (Hz)


def load_dump_u16(file_path: Path) -> np.ndarray:
  data = file_path.read_bytes()
  if len(data) % 2 != 0:
    data = data[:-1]
  return np.frombuffer(data, dtype="<u2")


def load_hex_u16(file_path: Path) -> np.ndarray:
  text = file_path.read_text(encoding="utf-8", errors="replace")
  tokens = re.findall(r"0x[0-9a-fA-F]+", text)
  if not tokens:
    raise ValueError(f"Nenhum valor hexadecimal encontrado em '{file_path}'.")
  return np.array([int(tok, 16) & 0xFFFF for tok in tokens], dtype=np.uint16)


def detect_mode(u16: np.ndarray, requested_mode: str) -> str:
  if requested_mode in ("stereo", "mono"):
    return requested_mode
  if len(u16) >= 2 and u16[0] == u16[1]:
    return "stereo"
  return "mono"


def extract_left_channel(u16: np.ndarray, mode: str) -> np.ndarray:
  samples_i16 = u16.view("<i2").astype(np.float64)
  if mode == "stereo":
    n_pairs = len(samples_i16) // 2
    if n_pairs < 2:
      raise ValueError("Amostras insuficientes para modo estéreo.")
    return samples_i16[: n_pairs * 2].reshape(-1, 2)[:, 0]
  return samples_i16


def estimate_fundamental_freq(signal: np.ndarray, fs: float) -> float:
  x = signal - np.mean(signal)
  if np.max(np.abs(x)) < 1e-9:
    return 0.0

  n_fft = 1
  target = max(4096, len(x) * 8)
  while n_fft < target:
    n_fft <<= 1

  win = np.hanning(len(x))
  freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
  mag = np.abs(np.fft.rfft(x * win, n=n_fft))
  mag[0] = 0.0
  return float(freqs[int(np.argmax(mag))])


def compute_spectrum_db(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
  n = len(signal)
  x_ac = signal - np.mean(signal)
  win = np.hanning(n) if n > 1 else np.ones(n)
  win_sum = np.sum(win)
  if win_sum == 0:
    win_sum = 1.0

  n_fft = 1
  target = max(4096, n * 8)
  while n_fft < target:
    n_fft <<= 1

  freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
  mag = np.abs(np.fft.rfft(x_ac * win, n=n_fft)) / win_sum
  mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
  max_val = np.max(mag_db)
  if np.isfinite(max_val):
    mag_db = mag_db - max_val
  return freqs, mag_db


def format_freq(val, _):
  if val >= 1000:
    return f"{val / 1000:g}k"
  return f"{int(val)}"


def parse_args():
  parser = argparse.ArgumentParser(
      description=(
          "Compara sinal de referência (.txt hex) e dump da RAM do STM32"
          " (.bin) no tempo e no espectro semilog (20 Hz - 20 kHz)."
      )
  )
  parser.add_argument(
      "dump_file",
      type=Path,
      help="Caminho para o arquivo dump (.bin) exportado da memória do STM32",
  )
  parser.add_argument(
      "ref_file",
      type=Path,
      help="Caminho para o arquivo de referência audio_signal_XXXXXXX.txt",
  )
  parser.add_argument(
      "--all-samples",
      action="store_true",
      help="Exibe todas as amostras no domínio do tempo em vez de 1 período",
  )
  parser.add_argument(
      "--mode",
      choices=["auto", "stereo", "mono"],
      default="auto",
      help=(
          "Modo: 'auto' (compara 1º e 2º 16 bits), 'stereo' ou 'mono'"
          " (padrão: auto)"
      ),
  )
  parser.add_argument(
      "--fs",
      type=float,
      default=FS,
      help=f"Taxa de amostragem em Hz (padrão: {FS})",
  )
  parser.add_argument(
      "-o",
      "--output",
      type=Path,
      default=None,
      help="Caminho da imagem PNG de saída",
  )
  parser.add_argument(
      "--no-show",
      action="store_true",
      help="Salva o PNG sem abrir janela gráfica",
  )
  return parser.parse_args()


def main():
  args = parse_args()

  if not args.dump_file.exists():
    raise FileNotFoundError(f"Arquivo dump não encontrado: {args.dump_file}")
  if not args.ref_file.exists():
    raise FileNotFoundError(f"Arquivo de referência não encontrado: {args.ref_file}")

  ref_u16 = load_hex_u16(args.ref_file)
  dump_u16 = load_dump_u16(args.dump_file)

  mode_ref = detect_mode(ref_u16, args.mode)
  mode_dump = detect_mode(dump_u16, args.mode)

  ref_sig = extract_left_channel(ref_u16, mode_ref)
  dump_sig = extract_left_channel(dump_u16, mode_dump)

  # Para comparação direta no tempo, alinha ao menor comprimento comum
  n_cmp = min(len(ref_sig), len(dump_sig))
  if n_cmp == 0:
    raise ValueError("Sinais sem amostras válidas para comparação.")

  ref_cmp = ref_sig[:n_cmp]
  dump_cmp = dump_sig[:n_cmp]
  t_cmp_ms = (np.arange(n_cmp) / args.fs) * 1000.0

  f_fund = estimate_fundamental_freq(ref_cmp, args.fs)
  if f_fund <= 0:
    f_fund = estimate_fundamental_freq(dump_cmp, args.fs)

  if not args.all_samples and f_fund > 0:
    period_ms = (1.0 / f_fund) * 1000.0
    t_end_ms = min(period_ms, t_cmp_ms[-1])
  else:
    period_ms = (1.0 / f_fund) * 1000.0 if f_fund > 0 else t_cmp_ms[-1]
    t_end_ms = t_cmp_ms[-1]

  freqs_ref, db_ref = compute_spectrum_db(ref_sig, args.fs)
  freqs_dump, db_dump = compute_spectrum_db(dump_sig, args.fs)

  print(
      f"Referência: {args.ref_file.name} [{mode_ref.upper()}] ({len(ref_sig)} amostras/canal)"
  )
  print(
      f"Dump STM32: {args.dump_file.name} [{mode_dump.upper()}] ({len(dump_sig)} amostras/canal)"
  )
  if f_fund > 0:
    print(f"Frequência fundamental: {f_fund:.1f} Hz | Período: {period_ms:.4f} ms")

  fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.0), constrained_layout=True)

  # 1. Domínio do tempo: Entrada (Referência) vs Saída (Dump STM32)
  ax1.plot(
      t_cmp_ms,
      ref_cmp,
      linewidth=1.8,
      color="#1f77b4",
      label=f"Entrada ({args.ref_file.name})",
  )
  ax1.plot(
      t_cmp_ms,
      dump_cmp,
      linestyle="--",
      linewidth=1.6,
      color="#ff7f0e",
      label=f"Saída STM32 ({args.dump_file.name})",
  )

  time_label = (
      f"1 Período (~{period_ms:.3f} ms @ {f_fund:.0f} Hz)"
      if (not args.all_samples and f_fund > 0)
      else f"Buffer ({n_cmp} amostras)"
  )
  ax1.set_title(f"Comparação no Domínio do Tempo — {time_label}")
  ax1.set_xlabel("Tempo (ms)")
  ax1.set_ylabel("Amplitude (int16)")
  ax1.set_xlim(0.0, max(t_end_ms, t_cmp_ms[1] if n_cmp > 1 else 1.0))
  ax1.grid(True, linestyle="--", alpha=0.4)
  ax1.legend(loc="upper right")

  # 2. Espectro de frequências (Semilog 20 Hz a 20 kHz)
  ax2.semilogx(
      freqs_ref,
      db_ref,
      linewidth=1.8,
      color="#1f77b4",
      label="Espectro Entrada",
  )
  ax2.semilogx(
      freqs_dump,
      db_dump,
      linestyle="--",
      linewidth=1.6,
      color="#d62728",
      label="Espectro Saída STM32",
  )

  ax2.set_title(
      "Comparação do Espectro de Frequências Normalizado (Semilog, 20 Hz – 20 kHz)"
  )
  ax2.set_xlabel("Frequência (Hz)")
  ax2.set_ylabel("Magnitude Relativa (dB)")
  ax2.set_xlim(20.0, min(20000.0, args.fs / 2.0))
  ax2.set_ylim(-80, 5)

  ticks = [20, 50, 100, 200, 400, 1000, 1600, 2000, 5000, 10000, 20000]
  ticks = [t for t in ticks if t <= args.fs / 2.0]
  ax2.set_xticks(ticks)
  ax2.xaxis.set_major_formatter(FuncFormatter(format_freq))
  ax2.grid(True, which="both", linestyle="--", alpha=0.4)
  ax2.legend(loc="upper right")

  out_path = (
      args.output
      if args.output is not None
      else args.dump_file.with_name(f"{args.dump_file.stem}_vs_{args.ref_file.stem}.png")
  )
  plt.savefig(out_path, dpi=150)
  print(f"Gráfico salvo em: {out_path}")

  if not args.no_show:
    plt.show()


if __name__ == "__main__":
  main()
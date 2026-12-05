# # Detecção automática (compara os dois primeiros valores de 16 bits)
# py analise_hex.py audio_signal_1600_1.txt

# # Forçando modo mono ou stereo
# py analise_hex.py audio_signal_1600_1.txt --mode stereo
# py analise_hex.py audio_signal_100_1.txt --mode mono

# # Mostrando todas as amostras do arquivo no tempo em vez de 1 período
# py analise_hex.py audio_signal_1600_1.txt --all-samples

import argparse
from pathlib import Path
import re
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

FS = 96000.0  # Taxa de amostragem padrão (Hz)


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


def extract_channels(u16: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray | None]:
  samples_i16 = u16.view(np.int16).astype(np.float64)
  if mode == "stereo":
    n_pairs = len(samples_i16) // 2
    if n_pairs < 2:
      raise ValueError("Amostras insuficientes para modo estéreo.")
    stereo = samples_i16[: n_pairs * 2].reshape(-1, 2)
    return stereo[:, 0], stereo[:, 1]
  return samples_i16, None


def estimate_fundamental_freq(signal: np.ndarray, fs: float) -> float:
  x = signal - np.mean(signal)
  if np.max(np.abs(x)) < 1e-9:
    return 0.0

  # FFT com zero-padding para estimativa fina da frequência dominante
  n_fft = 1
  target = max(4096, len(x) * 8)
  while n_fft < target:
    n_fft <<= 1

  freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
  mag = np.abs(np.fft.rfft(x, n=n_fft))
  mag[0] = 0.0  # Ignora componente DC
  peak_idx = int(np.argmax(mag))
  f_est = float(freqs[peak_idx])

  # Refinamento por cruzamento por zero ascendente próximo à estimativa
  if f_est > 0:
    crossings = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    if len(crossings) >= 2:
      # Fração linear do cruzamento por zero
      frac = -x[crossings] / (x[crossings + 1] - x[crossings])
      t_cross = (crossings + frac) / fs
      periods = np.diff(t_cross)
      expected_period = 1.0 / f_est
      valid = periods[(periods > 0.5 * expected_period) & (periods < 1.8 * expected_period)]
      if len(valid) > 0:
        return float(1.0 / np.median(valid))

  return f_est


def format_freq(val, _):
  if val >= 1000:
    return f"{val / 1000:g}k"
  return f"{int(val)}"


def parse_args():
  parser = argparse.ArgumentParser(
      description=(
          "Gera gráfico no tempo (1 período da senóide) e espectro semilog"
          " (20 Hz - 20 kHz) para sinais hexadecimais mono ou estéreo."
      )
  )
  parser.add_argument(
      "input_file",
      type=Path,
      help="Arquivo .txt com valores hexadecimais (ex.: audio_signal_1600_1.txt)",
  )
  parser.add_argument(
      "--mode",
      choices=["auto", "stereo", "mono"],
      default="auto",
      help=(
          "Modo do sinal: 'auto' (compara 1º e 2º 16 bits), 'stereo' ou 'mono'"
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
      "--all-samples",
      action="store_true",
      help="Mostra todo o vetor no domínio do tempo em vez de focar em 1 período",
  )
  parser.add_argument(
      "-o",
      "--output",
      type=Path,
      default=None,
      help="Caminho da imagem PNG de saída (padrão: <arquivo>_analise.png)",
  )
  parser.add_argument(
      "--no-show",
      action="store_true",
      help="Salva o PNG sem abrir janela interativa",
  )
  return parser.parse_args()


def main():
  args = parse_args()
  if not args.input_file.exists():
    raise FileNotFoundError(f"Arquivo não encontrado: {args.input_file}")

  u16 = load_hex_u16(args.input_file)
  mode = detect_mode(u16, args.mode)
  left, right = extract_channels(u16, mode)

  n_samples = len(left)
  t_ms = (np.arange(n_samples) / args.fs) * 1000.0
  f_fund = estimate_fundamental_freq(left, args.fs)

  # Determina janela de tempo para 1 período completo da senóide
  if not args.all_samples and f_fund > 0:
    period_ms = (1.0 / f_fund) * 1000.0
    t_end_ms = min(period_ms, t_ms[-1])
  else:
    period_ms = (1.0 / f_fund) * 1000.0 if f_fund > 0 else t_ms[-1]
    t_end_ms = t_ms[-1]

  # FFT com zero-padding para espectro suave e nítido de 20 Hz a 20 kHz
  n_fft = 1
  target_fft = max(4096, n_samples * 8)
  while n_fft < target_fft:
    n_fft <<= 1

  freqs = np.fft.rfftfreq(n_fft, d=1.0 / args.fs)
  mag = np.abs(np.fft.rfft(left - np.mean(left), n=n_fft))
  mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
  mag_db -= np.max(mag_db)

  print(f"Arquivo: {args.input_file.name} | Modo detectado/usado: {mode.upper()}")
  print(f"Amostras por canal: {n_samples} @ {args.fs:.0f} Hz")
  if f_fund > 0:
    print(f"Frequência estimada: {f_fund:.1f} Hz | Período: {period_ms:.4f} ms")

  fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), constrained_layout=True)

  # 1. Domínio do tempo (1 período completo da senóide)
  ax1.plot(
      t_ms,
      left,
      marker="o",
      markersize=3.5,
      linewidth=1.6,
      color="#1f77b4",
      label="Canal L" if mode == "stereo" else "Sinal (Mono)",
  )
  if right is not None:
    ax1.plot(
        t_ms,
        right,
        linestyle="--",
        linewidth=1.2,
        alpha=0.85,
        color="#ff7f0e",
        label="Canal R",
    )

  time_desc = (
      f"1 Período (~{period_ms:.3f} ms @ {f_fund:.0f} Hz)"
      if (not args.all_samples and f_fund > 0)
      else "Buffer Completo"
  )
  ax1.set_title(
      f"{args.input_file.name} [{mode.upper()}] — Domínio do Tempo ({time_desc})"
  )
  ax1.set_xlabel("Tempo (ms)")
  ax1.set_ylabel("Amplitude (int16)")
  ax1.set_xlim(0.0, max(t_end_ms, t_ms[1] if n_samples > 1 else 1.0))
  ax1.set_ylim(-33500, 33500)
  ax1.grid(True, linestyle="--", alpha=0.4)
  ax1.legend(loc="upper right")

  # 2. Espectro de frequências semilog (20 Hz a 20 kHz)
  ax2.semilogx(
      freqs,
      mag_db,
      linewidth=1.6,
      color="#d62728",
      label="Espectro (FFT com zero-padding)",
  )
  if f_fund > 0:
    ax2.axvline(
        f_fund,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.2,
        label=f"Pico: {f_fund:.0f} Hz",
    )

  ax2.set_title(
      "Espectro de Frequências Normalizado (Semilog, 20 Hz – 20 kHz)"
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
      else args.input_file.with_name(f"{args.input_file.stem}_analise.png")
  )
  plt.savefig(out_path, dpi=150)
  print(f"Gráfico salvo em: {out_path}")

  if not args.no_show:
    plt.show()


if __name__ == "__main__":
  main()
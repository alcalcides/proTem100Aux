# # 1 período no tempo + espectro linear no estilo de 200 Hz para todos os sinais
# py createAllGraphsFFT.py

# # Buffer completo no tempo + espectro até 20 kHz em todos os sinais
# py createAllGraphsFFT.py --all-samples --fmax 20000

import argparse
from pathlib import Path
import re
import matplotlib.pyplot as plt
import numpy as np

FS = 96000.0  # Taxa de amostragem padrão (Hz)

# Casos: (freq, ref_suffix, mode)
DEFAULT_CASES = [
    ("100", "1", "stereo"),
    ("200", "1", "stereo"),
    ("400", "1", "stereo"),
    ("800", "1", "stereo"),
    ("1600", "1", "stereo"),
    ("6000", "1", "stereo"),
    ("12000", "1", "stereo"),
    ("12000", "0", "mono"),
]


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


def extract_channels(
    u16: np.ndarray, mode: str
) -> tuple[np.ndarray, np.ndarray | None]:
  samples_i16 = u16.view("<i2").astype(np.float64)
  if mode == "stereo":
    n_pairs = len(samples_i16) // 2
    if n_pairs < 2:
      raise ValueError("Amostras insuficientes para modo estéreo.")
    stereo = samples_i16[: n_pairs * 2].reshape(-1, 2)
    return stereo[:, 0], stereo[:, 1]
  return samples_i16, None


def estimate_freq_hz(signal: np.ndarray, fs: float) -> float:
  x = signal - np.mean(signal)
  if np.max(np.abs(x)) < 1e-9 or len(x) < 2:
    return 0.0
  freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
  mag = np.abs(np.fft.rfft(x))
  mag[0] = 0.0
  return float(freqs[int(np.argmax(mag))])


def compute_fft_linear(
    signal: np.ndarray, fs: float, ref_peak: float | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
  """FFT direta no tamanho do vetor (sem zero-padding), no estilo do gráfico de 200 Hz."""
  n = len(signal)
  x_ac = signal - np.mean(signal)
  freqs = np.fft.rfftfreq(n, d=1.0 / fs)
  mag = np.abs(np.fft.rfft(x_ac)) / max(n, 1)

  search = mag.copy()
  search[0] = 0.0
  peak_val = float(np.max(search)) if len(search) > 1 else 1.0
  denom = peak_val if ref_peak is None else max(ref_peak, 1e-12)
  denom = max(denom, 1e-12)

  mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12) / denom)
  return freqs, mag_db, peak_val


def generate_graph(
    dump_file: Path,
    ref_file: Path,
    out_file: Path,
    mode_arg: str = "auto",
    fs: float = FS,
    all_samples: bool = False,
    fmax: float | None = None,
    show: bool = False,
):
  if not dump_file.exists():
    raise FileNotFoundError(f"Arquivo dump não encontrado: {dump_file}")
  if not ref_file.exists():
    raise FileNotFoundError(f"Arquivo de referência não encontrado: {ref_file}")

  ref_u16 = load_hex_u16(ref_file)
  dump_u16 = load_dump_u16(dump_file)

  mode_ref = detect_mode(ref_u16, mode_arg)
  mode_dump = detect_mode(dump_u16, mode_arg)

  ref_l, ref_r = extract_channels(ref_u16, mode_ref)
  dump_l, dump_r = extract_channels(dump_u16, mode_dump)

  n_cmp = min(len(ref_l), len(dump_l))
  if n_cmp == 0:
    raise ValueError("Sinais sem amostras válidas.")

  ref_cmp = ref_l[:n_cmp]
  dump_cmp = dump_l[:n_cmp]
  t_cmp_ms = (np.arange(n_cmp) / fs) * 1000.0

  f_tone = estimate_freq_hz(ref_cmp, fs)
  if f_tone <= 0:
    f_tone = estimate_freq_hz(dump_cmp, fs)

  if not all_samples and f_tone > 0:
    period_ms = (1.0 / f_tone) * 1000.0
    t_end_ms = min(period_ms, t_cmp_ms[-1])
  else:
    t_end_ms = t_cmp_ms[-1]

  freqs_in, db_in, peak_in = compute_fft_linear(ref_cmp, fs)
  freqs_out, db_out, _ = compute_fft_linear(dump_cmp, fs, ref_peak=peak_in)

  # Limite superior do eixo de frequência: por padrão adapta à frequência do tom
  # (como ~5 kHz para 200 Hz, ou até Nyquist se f_tone for alta), podendo ser fixado via --fmax
  if fmax is not None:
    freq_lim = min(fmax, fs / 2.0)
  elif f_tone >= 8000:
    freq_lim = min(20000.0, fs / 2.0)
  elif f_tone >= 2000:
    freq_lim = max(5000.0, f_tone * 2.5)
  else:
    freq_lim = 5000.0

  out_file.parent.mkdir(parents=True, exist_ok=True)

  fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.0), constrained_layout=True)

  # Painel 1: Domínio do tempo
  ax1.plot(
      t_cmp_ms,
      ref_cmp,
      linewidth=1.6,
      color="#1f77b4",
      label="Entrada (Ref L)" if mode_dump == "stereo" else "Entrada (Ref)",
  )
  ax1.plot(
      t_cmp_ms,
      dump_cmp,
      linestyle="--",
      linewidth=1.4,
      color="#ff7f0e",
      label="Saída STM32 (Dump L)" if mode_dump == "stereo" else "Saída STM32",
  )
  if dump_r is not None and len(dump_r) >= n_cmp:
    ax1.plot(
        t_cmp_ms,
        dump_r[:n_cmp],
        linestyle=":",
        linewidth=1.2,
        alpha=0.85,
        color="#2ca02c",
        label="Saída STM32 (Dump R)",
    )

  time_desc = (
      f"1 Período (~{1000.0 / f_tone:.2f} ms @ {f_tone:.0f} Hz)"
      if (not all_samples and f_tone > 0)
      else f"Buffer Completo ({n_cmp} amostras)"
  )
  ax1.set_title(f"{dump_file.stem} [{mode_dump.upper()}] — Domínio do Tempo ({time_desc})")
  ax1.set_xlabel("Tempo (ms)")
  ax1.set_ylabel("Amplitude (int16)")
  ax1.set_xlim(0.0, max(t_end_ms, t_cmp_ms[1] if n_cmp > 1 else 1.0))
  ax1.grid(True, linestyle="--", alpha=0.4)
  ax1.legend(loc="upper right")

  # Painel 2: Espectro de Frequências Normalizado (Escala Linear)
  ax2.plot(
      freqs_in,
      db_in,
      linewidth=1.6,
      color="#1f77b4",
      label="Espectro Entrada (FFT)",
  )
  ax2.plot(
      freqs_out,
      db_out,
      linestyle="--",
      linewidth=1.5,
      color="#d62728",
      label="Espectro Saída STM32 (FFT)",
  )

  ax2.set_title("Espectro de Frequências Normalizado — Entrada vs. Saída")
  ax2.set_xlabel("Frequência (Hz)")
  ax2.set_ylabel("Magnitude Relativa (dB)")
  ax2.set_xlim(0.0, freq_lim)
  ax2.set_ylim(-80, 5)
  ax2.grid(True, linestyle="--", alpha=0.4)
  ax2.legend(loc="upper right")

  plt.savefig(out_file, dpi=150)
  print(f"[OK] {out_file} ({mode_dump.upper()}, f_pico ~ {f_tone:.0f} Hz)")

  if show:
    plt.show()
  plt.close(fig)


def parse_args():
  parser = argparse.ArgumentParser(
      description=(
          "Gera gráficos no estilo FFT linear para todos os sinais (ou para um"
          " par específico dump/ref)."
      )
  )
  parser.add_argument("dump_file", nargs="?", type=Path, default=None)
  parser.add_argument("ref_file", nargs="?", type=Path, default=None)
  parser.add_argument("--dumps-dir", type=Path, default=Path("./dumps"))
  parser.add_argument("--refs-dir", type=Path, default=Path("./output/waveGenerator"))
  parser.add_argument("--out-dir", type=Path, default=Path("./graphs"))
  parser.add_argument("-o", "--output", type=Path, default=None)
  parser.add_argument(
      "--mode",
      choices=["auto", "stereo", "mono"],
      default="auto",
      help="Modo: 'auto' (compara 1º e 2º 16 bits), 'stereo' ou 'mono'",
  )
  parser.add_argument("--fs", type=float, default=FS)
  parser.add_argument("--all-samples", action="store_true")
  parser.add_argument(
      "--fmax",
      type=float,
      default=None,
      help="Limite máximo do eixo de frequência em Hz (ex.: 5000 ou 20000)",
  )
  parser.add_argument("--show", action="store_true")
  return parser.parse_args()


def main():
  args = parse_args()

  if args.dump_file is not None or args.ref_file is not None:
    if args.dump_file is None or args.ref_file is None:
      raise ValueError("Informe tanto dump_file quanto ref_file.")
    out_file = (
        args.output
        if args.output is not None
        else args.out_dir / f"{args.dump_file.stem}_espectro.png"
    )
    generate_graph(
        dump_file=args.dump_file,
        ref_file=args.ref_file,
        out_file=out_file,
        mode_arg=args.mode,
        fs=args.fs,
        all_samples=args.all_samples,
        fmax=args.fmax,
        show=args.show,
    )
    return

  for freq, ref_suffix, default_mode in DEFAULT_CASES:
    ref_file = args.refs_dir / f"audio_signal_{freq}_{ref_suffix}.txt"
    prefix = f"{freq}hz_mono" if default_mode == "mono" else f"{freq}hz"
    mode_to_use = default_mode if args.mode == "auto" else args.mode

    for stage in ("bypass", "filtered"):
      dump_file = args.dumps_dir / f"dump_{prefix}_raw_{stage}.bin"
      out_file = args.out_dir / f"{prefix}_{stage}_espectro.png"
      generate_graph(
          dump_file=dump_file,
          ref_file=ref_file,
          out_file=out_file,
          mode_arg=mode_to_use,
          fs=args.fs,
          all_samples=args.all_samples,
          fmax=args.fmax,
          show=args.show,
      )


if __name__ == "__main__":
  main()
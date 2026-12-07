from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from numpy.typing import NDArray

FS = 48000.0


def load_hex_u16(file_path: Path) -> NDArray[np.uint16]:
    """Extrai valores hexadecimais 0xXXXX de um arquivo texto.

    Args:
        file_path: Caminho para o arquivo .txt gerado pelo waveGenerator.

    Returns:
        Vetor numpy uint16 com as amostras extraidas.
    """
    text = file_path.read_text(encoding="utf-8", errors="replace")
    tokens = re.findall(r"0x[0-9a-fA-F]+", text)
    if not tokens:
        raise ValueError(f"Nenhum valor hexadecimal encontrado em '{file_path}'.")
    return np.array([int(tok, 16) & 0xFFFF for tok in tokens], dtype=np.uint16)


def detect_mode(u16: NDArray[np.uint16], requested_mode: str) -> str:
    """Detecta se o sinal hexadecimal e estereo L/R intercalado ou mono.

    Args:
        u16: Vetor numpy uint16 das amostras.
        requested_mode: Modo solicitado pelo usuario ('auto', 'stereo' ou 'mono').

    Returns:
        Modo resolvido ('stereo' ou 'mono').
    """
    if requested_mode in ("stereo", "mono"):
        return requested_mode
    if len(u16) >= 2 and len(u16) % 2 == 0 and np.array_equal(u16[0::2], u16[1::2]):
        return "stereo"
    return "mono"


def extract_channels(
    u16: NDArray[np.uint16], mode: str
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Converte amostras uint16 para float64 assinado separando os canais L e R.

    Args:
        u16: Vetor numpy uint16 das amostras.
        mode: Formato do vetor ('stereo' ou 'mono').

    Returns:
        Tupla (canal_L, canal_R), sendo canal_R None em modo mono.
    """
    samples_i16 = u16.view(np.int16).astype(np.float64)
    if mode == "stereo":
        n_pairs = len(samples_i16) // 2
        if n_pairs < 2:
            raise ValueError("Amostras insuficientes para modo estéreo.")
        stereo = samples_i16[: n_pairs * 2].reshape(-1, 2)
        return stereo[:, 0], stereo[:, 1]
    return samples_i16, None


def estimate_fundamental_freq(signal: NDArray[np.float64], fs: float) -> float:
    """Estima a frequencia fundamental usando FFT e cruzamentos por zero.

    Args:
        signal: Vetor de amostras reais de um canal.
        fs: Taxa de amostragem em Hz.

    Returns:
        Frequencia fundamental estimada em Hz (ou 0.0 se sinal nulo).
    """
    x = signal - np.mean(signal)
    if len(x) < 2 or float(np.max(np.abs(x))) < 1e-9:
        return 0.0

    reps = max(16, (4096 + len(x) - 1) // len(x))
    tiled = np.tile(x, reps)
    n_fft = 1 << (max(8192, len(tiled) * 4) - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(tiled, n=n_fft))
    mag[0] = 0.0
    f_est = float(freqs[int(np.argmax(mag))])

    if f_est > 0.0:
        crossings = np.where((x[:-1] < 0.0) & (x[1:] >= 0.0))[0]
        if len(crossings) >= 2:
            frac = -x[crossings] / (x[crossings + 1] - x[crossings])
            t_cross = (crossings + frac) / fs
            periods = np.diff(t_cross)
            expected_period = 1.0 / f_est
            valid = periods[
                (periods > 0.5 * expected_period) & (periods < 1.8 * expected_period)
            ]
            if len(valid) > 0:
                return float(1.0 / np.median(valid))

    return f_est


def format_freq(val: float, _: object) -> str:
    """Formata rotulos de frequencia para o eixo semilog do grafico.

    Args:
        val: Frequencia em Hz.
        _: Posicao do tick ignorada pelo formatter do Matplotlib.

    Returns:
        Texto formatado (ex.: '100' ou '1.6k').
    """
    if val >= 1000.0:
        return f"{val / 1000.0:g}k"
    return f"{int(val)}"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos CLI do analisador de arquivos hexadecimais.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Namespace com arquivo de entrada, modo, fs, --all-samples, saida e --no-show.
    """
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
        help="Modo do sinal: 'auto', 'stereo' ou 'mono' (padrão: auto)",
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Plota forma de onda e espectro semilog de um vetor hexadecimal .txt.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Codigo de saida do processo (0 em sucesso).
    """
    args = parse_args(argv)
    if not args.input_file.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {args.input_file}")

    u16 = load_hex_u16(args.input_file)
    mode = detect_mode(u16, args.mode)
    left, right = extract_channels(u16, mode)

    n_samples = len(left)
    t_ms = (np.arange(n_samples) / args.fs) * 1000.0
    f_fund = estimate_fundamental_freq(left, args.fs)

    if not args.all_samples and f_fund > 0.0:
        period_ms = (1.0 / f_fund) * 1000.0
        t_end_ms = min(period_ms, float(t_ms[-1]))
    else:
        period_ms = (1.0 / f_fund) * 1000.0 if f_fund > 0.0 else float(t_ms[-1])
        t_end_ms = float(t_ms[-1])

    x_ac = left - np.mean(left)
    reps = max(16, (4096 + n_samples - 1) // n_samples)
    tiled = np.tile(x_ac, reps)
    win = np.hanning(len(tiled))
    win_sum = float(np.sum(win)) or 1.0
    n_fft = 1 << (max(8192, len(tiled) * 4) - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / args.fs)
    mag = np.abs(np.fft.rfft(tiled * win, n=n_fft)) / win_sum
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    mag_db -= float(np.max(mag_db))

    print(f"Arquivo: {args.input_file.name} | Modo detectado/usado: {mode.upper()}")
    print(f"Amostras por canal: {n_samples} @ {args.fs:.0f} Hz")
    if f_fund > 0.0:
        print(f"Frequência estimada: {f_fund:.1f} Hz | Período: {period_ms:.4f} ms")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), constrained_layout=True)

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
        if (not args.all_samples and f_fund > 0.0)
        else "Buffer Completo"
    )
    ax1.set_title(
        f"{args.input_file.name} [{mode.upper()}] — Domínio do Tempo ({time_desc})"
    )
    ax1.set_xlabel("Tempo (ms)")
    ax1.set_ylabel("Amplitude (int16)")
    ax1.set_xlim(0.0, max(t_end_ms, float(t_ms[1]) if n_samples > 1 else 1.0))
    ax1.set_ylim(-33500.0, 33500.0)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right")

    ax2.semilogx(
        freqs,
        mag_db,
        linewidth=1.6,
        color="#d62728",
        label="Espectro (FFT)",
    )
    if f_fund > 0.0:
        ax2.axvline(
            f_fund,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.2,
            label=f"Pico: {f_fund:.0f} Hz",
        )

    ax2.set_title("Espectro de Frequências Normalizado (Semilog, 20 Hz – 20 kHz)")
    ax2.set_xlabel("Frequência (Hz)")
    ax2.set_ylabel("Magnitude Relativa (dB)")
    ax2.set_xlim(20.0, min(20000.0, args.fs / 2.0))
    ax2.set_ylim(-80.0, 5.0)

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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"Gráfico salvo em: {out_path}")

    if not args.no_show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from plot_style import (
    COLOR_CUTOFF,
    COLOR_FILTERED,
    COLOR_MUTED,
    COLOR_PASSBAND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_TEXT,
    add_metrics_box,
    apply_publication_style,
    format_pt_number,
    style_axes,
)

FS = 48000.0
FC = 100.0
FULL_SCALE_PEAK = 32767.0 / 2.0


def detect_mode(u16: NDArray[np.uint16], requested_mode: str) -> str:
    """Detecta se o buffer esta em estereo L/R intercalado ou mono.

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
    """Extrai o canal esquerdo e, em modo estereo, o canal direito em escala int16.

    Args:
        u16: Vetor numpy uint16 das amostras lidas do arquivo.
        mode: Formato do buffer ('stereo' ou 'mono').

    Returns:
        Tupla (canal_L, canal_R), sendo canal_R None quando mode for 'mono'.
    """
    samples_i16 = u16.view("<i2").astype(np.float64)
    if mode == "stereo":
        n_pairs = len(samples_i16) // 2
        if n_pairs < 2:
            raise ValueError("Amostras insuficientes para modo estéreo.")
        stereo = samples_i16[: n_pairs * 2].reshape(-1, 2)
        return stereo[:, 0], stereo[:, 1]
    return samples_i16, None


def compute_dbfs_spectrum(
    signal: NDArray[np.float64], fs: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calcula o espectro em dBFS relativo ao fundo de escala senoidal de 16 bits.

    Args:
        signal: Vetor de amostras reais de um canal.
        fs: Taxa de amostragem em Hz.

    Returns:
        Tupla (freqs, mag_dbfs) com frequencias em Hz e magnitude em dBFS.
    """
    n_raw = len(signal)
    if n_raw == 0:
        raise ValueError("Sinal vazio para cálculo de espectro.")
    x_ac = signal - np.mean(signal)
    reps = max(16, (4096 + n_raw - 1) // n_raw)
    tiled = np.tile(x_ac, reps)
    n = len(tiled)
    win = np.hanning(n) if n > 1 else np.ones(n)
    win_sum = float(np.sum(win))
    if win_sum == 0.0:
        win_sum = 1.0
    n_fft = 1 << (max(8192, n * 4) - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(tiled * win, n=n_fft)) / win_sum
    mag_dbfs = 20.0 * np.log10(np.maximum(mag, 1e-12) / FULL_SCALE_PEAK)
    return freqs, mag_dbfs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos CLI do visualizador de dumps binarios da RAM.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Namespace com arquivo .bin, fs, fc, modo, tamanho esperado e caminho de saida.
    """
    parser = argparse.ArgumentParser(
        description="Plota forma de onda e espectro em dBFS de um dump RAW da RAM."
    )
    parser.add_argument(
        "bin_file",
        type=Path,
        help="Caminho para o arquivo .bin exportado da RAM",
    )
    parser.add_argument(
        "--fs",
        type=float,
        default=FS,
        help=f"Taxa de amostragem em Hz (padrão: {FS})",
    )
    parser.add_argument(
        "--fc",
        type=float,
        default=FC,
        help=f"Frequência de corte de referência em Hz (padrão: {FC})",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "stereo", "mono"],
        default="auto",
        help="Modo: 'auto', 'stereo' ou 'mono' (padrão: auto)",
    )
    parser.add_argument(
        "--expected-bytes",
        type=int,
        default=None,
        help="Tamanho esperado do arquivo em bytes (opcional)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Caminho da imagem PNG de saída (padrão: <nome_do_bin>_plot.png)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Não abre a janela interativa do Matplotlib (apenas salva o PNG)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Le o arquivo dump .bin, imprime estatisticas RMS e gera grafico temporal e em dBFS.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Codigo de saida do processo (0 em sucesso).
    """
    args = parse_args(argv)
    bin_path: Path = args.bin_file

    if not bin_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {bin_path}")

    apply_publication_style()

    data = bin_path.read_bytes()
    if args.expected_bytes is not None and len(data) != args.expected_bytes:
        print(
            f"[AVISO] Tamanho do arquivo: {len(data)} bytes "
            f"(esperado: {args.expected_bytes} bytes)."
        )
    if len(data) % 2 != 0:
        data = data[:-1]

    raw_u16 = np.frombuffer(data, dtype="<u2")
    mode = detect_mode(raw_u16, args.mode)
    left, right = extract_channels(raw_u16, mode)

    n_samples = len(left)
    t_ms = (np.arange(n_samples) / args.fs) * 1000.0
    rms_l = float(np.sqrt(np.mean(left**2)))
    peak_l = float(np.max(np.abs(left)))
    dc_l = float(np.mean(left))
    lr_diff: float | None = None

    print(
        f"Arquivo: {bin_path} ({len(data)} bytes | {n_samples} amostras/canal | {mode.upper()})"
    )
    if right is not None:
        rms_r = float(np.sqrt(np.mean(right**2)))
        lr_diff = float(np.max(np.abs(left - right)))
        print(
            f"RMS L: {rms_l:.1f} | RMS R: {rms_r:.1f} | Maior diferença |L-R|: {lr_diff:.0f}"
        )
    else:
        print(f"RMS (Mono): {rms_l:.1f}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 6.8), constrained_layout=True)
    style_axes(ax1)
    style_axes(ax2)

    ax1.axhline(0.0, color=COLOR_MUTED, linewidth=0.8, alpha=0.55)
    ax1.plot(
        t_ms,
        left,
        label="Canal L" if right is not None else "Sinal (Mono)",
        linewidth=1.8,
        color=COLOR_PRIMARY,
    )
    if right is not None and lr_diff is not None and lr_diff > 0.0:
        ax1.plot(
            t_ms,
            right,
            label="Canal R",
            linestyle="--",
            alpha=0.88,
            linewidth=1.3,
            color=COLOR_SECONDARY,
        )
    ax1.set_title(f"{bin_path.name} [{mode.upper()}] — Forma de Onda ({n_samples} quadros)")
    ax1.set_xlabel("Tempo (ms)")
    ax1.set_ylabel("Amplitude (int16)")
    ax1.set_xlim(0.0, float(t_ms[-1]) if n_samples > 1 else 1.0)
    ax1.set_ylim(-35500.0, 35500.0)
    ax1.legend(loc="upper right", fontsize=8.6)

    freqs, mag_dbfs = compute_dbfs_spectrum(left, args.fs)
    f_lim = min(15000.0, args.fs / 2.0)
    if args.fc <= f_lim:
        ax2.axvspan(0.0, args.fc, color=COLOR_PASSBAND, alpha=0.55, zorder=0)
        ax2.axvline(
            args.fc,
            color=COLOR_CUTOFF,
            linestyle="--",
            linewidth=1.3,
            zorder=2,
            label=f"Corte {args.fc:g} Hz",
        )
    ax2.plot(
        freqs,
        mag_dbfs,
        linewidth=1.8,
        color=COLOR_FILTERED,
        zorder=3,
        label="Espectro (dBFS)",
    )
    ax2.set_title("Espectro de Magnitude (dBFS relativo ao fundo de escala 16 bits)")
    ax2.set_xlabel("Frequência (Hz)")
    ax2.set_ylabel("Magnitude (dBFS)")
    ax2.set_xlim(0.0, f_lim)
    ax2.set_ylim(-108.0, 6.0)
    ax2.legend(loc="upper right", fontsize=8.6)

    badge_lines = [
        f"RMS: {rms_l:,.1f} LSB | Pico: {peak_l:,.0f} LSB".replace(",", "."),
        f"Offset DC: {format_pt_number(dc_l, 2, signed=True)} LSB",
    ]
    if lr_diff is not None:
        badge_lines.append(
            "Paridade L = R (Δmáx = 0 LSB)"
            if lr_diff == 0.0
            else f"Diferença |L−R| máx: {lr_diff:.0f} LSB"
        )
    add_metrics_box(ax2, "\n".join(badge_lines), x=0.985, y=0.73, ha="right", va="top")

    fig.suptitle(
        f"Inspeção Direta de Buffer da SRAM — {bin_path.stem}",
        fontsize=12.8,
        fontweight="bold",
        color=COLOR_TEXT,
    )

    out_img = (
        args.output
        if args.output is not None
        else bin_path.with_name(f"{bin_path.stem}_plot.png")
    )
    out_img.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_img, dpi=200)
    print(f"Gráfico salvo em '{out_img}'.")

    if not args.no_show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from numpy.typing import NDArray

from plot_style import (
    COLOR_CUTOFF,
    COLOR_FILTERED,
    COLOR_MUTED,
    COLOR_PASSBAND,
    COLOR_PRIMARY,
    COLOR_TEXT,
    add_metrics_box,
    apply_publication_style,
    format_freq_hz,
    format_pt_number,
    style_axes,
)

FS = 48000.0
FC = 100.0


def load_dump_u16(file_path: Path) -> NDArray[np.uint16]:
    """Carrega um arquivo binario dump (.bin) da RAM em palavras uint16 little-endian.

    Args:
        file_path: Caminho para o arquivo binario exportado da RAM do STM32.

    Returns:
        Vetor numpy uint16 com os dados lidos do arquivo.
    """
    data = file_path.read_bytes()
    if len(data) % 2 != 0:
        data = data[:-1]
    return np.frombuffer(data, dtype="<u2")


def load_hex_u16(file_path: Path) -> NDArray[np.uint16]:
    """Extrai valores hexadecimais 0xXXXX de um arquivo texto de referencia.

    Args:
        file_path: Caminho para o arquivo .txt contendo o vetor hexadecimal.

    Returns:
        Vetor numpy uint16 com as amostras extraidas.
    """
    text = file_path.read_text(encoding="utf-8", errors="replace")
    tokens = re.findall(r"0x[0-9a-fA-F]+", text)
    if not tokens:
        raise ValueError(f"Nenhum valor hexadecimal encontrado em '{file_path}'.")
    return np.array([int(tok, 16) & 0xFFFF for tok in tokens], dtype=np.uint16)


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


def extract_left_channel(u16: NDArray[np.uint16], mode: str) -> NDArray[np.float64]:
    """Converte amostras uint16 para PCM assinado float64 e extrai o canal esquerdo.

    Args:
        u16: Vetor numpy uint16 das amostras.
        mode: Formato dos dados ('stereo' ou 'mono').

    Returns:
        Vetor numpy float64 com o sinal de um canal em escala int16.
    """
    samples_i16 = u16.view("<i2").astype(np.float64)
    if mode == "stereo":
        n_pairs = len(samples_i16) // 2
        if n_pairs < 2:
            raise ValueError("Amostras insuficientes para modo estéreo.")
        return samples_i16[: n_pairs * 2].reshape(-1, 2)[:, 0]
    return samples_i16


def estimate_fundamental_freq(signal: NDArray[np.float64], fs: float) -> float:
    """Estima a frequencia fundamental de um sinal periodico com interpolacao parabolica.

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
    n_fft = 1 << (max(16384, len(tiled) * 4) - 1).bit_length()
    win = np.hanning(len(tiled))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(tiled * win, n=n_fft))
    mag[0] = 0.0
    idx = int(np.argmax(mag))
    delta = 0.0
    if 1 <= idx < len(mag) - 1 and mag[idx] > 0.0:
        alpha = math.log(max(float(mag[idx - 1]), 1e-12))
        beta = math.log(max(float(mag[idx]), 1e-12))
        gamma = math.log(max(float(mag[idx + 1]), 1e-12))
        denom = alpha - 2.0 * beta + gamma
        if abs(denom) > 1e-12:
            delta = 0.5 * (alpha - gamma) / denom
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.0
    return float(freqs[idx]) + delta * df


def compute_spectrum_db(
    signal: NDArray[np.float64],
    fs: float,
    ref_peak: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Calcula o espectro em dB com repeticao periodica e janela de Hann.

    Args:
        signal: Vetor de amostras reais de um canal.
        fs: Taxa de amostragem em Hz.
        ref_peak: Pico de magnitude linear de referencia; None normaliza pelo proprio pico.

    Returns:
        Tupla (freqs, mag_db, peak_val) com frequencias em Hz, espectro em dB e pico linear.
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
    peak_val = float(np.max(mag)) if len(mag) > 0 else 1.0
    denom = peak_val if ref_peak is None else ref_peak
    denom = max(denom, 1e-12)
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12) / denom)
    return freqs, mag_db, peak_val


def format_freq(val: float, pos: object) -> str:
    """Formata rotulos de frequencia para o eixo logaritmico dos graficos.

    Args:
        val: Valor da frequencia em Hz.
        pos: Posicao do tick ignorada (assinatura exigida pelo Matplotlib).

    Returns:
        Texto formatado (ex.: '100' ou '1.6k').
    """
    return format_freq_hz(val, pos)


def _compute_pair_stats(
    ref_cmp: NDArray[np.float64],
    dump_cmp: NDArray[np.float64],
    f_fund: float,
    fs: float,
) -> tuple[float | None, float | None, float, float]:
    """Calcula ganho, fase e RMS AC entre os vetores de entrada e saida alinhados.

    Args:
        ref_cmp: Amostras do sinal de referencia.
        dump_cmp: Amostras do dump capturado da SRAM.
        f_fund: Frequencia fundamental em Hz.
        fs: Taxa de amostragem em Hz.

    Returns:
        Tupla (ganho_db, fase_graus, rms_entrada, rms_saida).
    """
    x = ref_cmp - np.mean(ref_cmp)
    y = dump_cmp - np.mean(dump_cmp)
    rms_in = float(np.sqrt(np.mean(x**2)))
    rms_out = float(np.sqrt(np.mean(y**2)))

    if f_fund <= 0.0:
        return None, None, rms_in, rms_out

    basis = np.exp(-2j * math.pi * f_fund * np.arange(len(x)) / fs)
    c_in = complex(np.sum(x * basis))
    c_out = complex(np.sum(y * basis))
    mag_in = abs(c_in)
    mag_out = abs(c_out)
    if mag_in <= 1e-12:
        return None, None, rms_in, rms_out

    gain_db = 20.0 * math.log10(max(mag_out, 1e-12) / mag_in)
    if mag_out > 1e-12:
        ratio = c_out / c_in
        raw_phase = math.degrees(math.atan2(ratio.imag, ratio.real))
        phase_deg = raw_phase - 360.0 if raw_phase > 170.0 else raw_phase
    else:
        phase_deg = -180.0
    return gain_db, phase_deg, rms_in, rms_out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos CLI do comparador de audio tempo/espectro.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Namespace com caminhos de dump/referencia, modo, fs, opcoes de plotagem e saida.
    """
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
        help="Modo: 'auto' (compara canais L/R em todo o buffer), 'stereo' ou 'mono'",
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Carrega referencia e dump, gera os graficos de tempo e espectro relativo e salva em PNG.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Codigo de saida do processo (0 em sucesso).
    """
    args = parse_args(argv)

    if not args.dump_file.exists():
        raise FileNotFoundError(f"Arquivo dump não encontrado: {args.dump_file}")
    if not args.ref_file.exists():
        raise FileNotFoundError(
            f"Arquivo de referência não encontrado: {args.ref_file}"
        )

    apply_publication_style()

    ref_u16 = load_hex_u16(args.ref_file)
    dump_u16 = load_dump_u16(args.dump_file)

    mode_ref = detect_mode(ref_u16, args.mode)
    mode_dump = detect_mode(dump_u16, args.mode)

    ref_sig = extract_left_channel(ref_u16, mode_ref)
    dump_sig = extract_left_channel(dump_u16, mode_dump)

    n_cmp = min(len(ref_sig), len(dump_sig))
    if n_cmp == 0:
        raise ValueError("Sinais sem amostras válidas para comparação.")

    ref_cmp = ref_sig[:n_cmp]
    dump_cmp = dump_sig[:n_cmp]
    t_cmp_ms = (np.arange(n_cmp) / args.fs) * 1000.0

    f_fund = estimate_fundamental_freq(ref_cmp, args.fs)
    if f_fund <= 0.0:
        f_fund = estimate_fundamental_freq(dump_cmp, args.fs)

    if not args.all_samples and f_fund > 0.0:
        period_ms = (1.0 / f_fund) * 1000.0
        t_end_ms = min(period_ms, float(t_cmp_ms[-1]))
    else:
        period_ms = (1.0 / f_fund) * 1000.0 if f_fund > 0.0 else float(t_cmp_ms[-1])
        t_end_ms = float(t_cmp_ms[-1])

    freqs_ref, db_ref, peak_ref = compute_spectrum_db(ref_sig, args.fs)
    freqs_dump, db_dump, _ = compute_spectrum_db(dump_sig, args.fs, ref_peak=peak_ref)
    gain_db, phase_deg, rms_in, rms_out = _compute_pair_stats(
        ref_cmp, dump_cmp, f_fund, args.fs
    )

    is_filtered = "filtered" in args.dump_file.stem.lower()
    out_color = COLOR_FILTERED if is_filtered else COLOR_CUTOFF
    stage_label = "Filtrado" if is_filtered else "Bypass"

    print(
        f"Referência: {args.ref_file.name} [{mode_ref.upper()}] ({len(ref_sig)} amostras/canal)"
    )
    print(
        f"Dump STM32: {args.dump_file.name} [{mode_dump.upper()}] ({len(dump_sig)} amostras/canal)"
    )
    if f_fund > 0.0:
        print(f"Frequência fundamental: {f_fund:.1f} Hz | Período: {period_ms:.4f} ms")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), constrained_layout=True)
    style_axes(ax1)
    style_axes(ax2, minor_grid=True)

    ax1.axhline(0.0, color=COLOR_MUTED, linewidth=0.8, alpha=0.55)
    ax1.plot(
        t_cmp_ms,
        ref_cmp,
        linewidth=1.8,
        alpha=0.85,
        color=COLOR_PRIMARY,
        label=f"Entrada ({args.ref_file.name})",
    )
    ax1.plot(
        t_cmp_ms,
        dump_cmp,
        linestyle="--" if not is_filtered else "-",
        linewidth=2.0,
        color=out_color,
        label=f"Saída STM32 {stage_label} ({args.dump_file.name})",
    )

    time_label = (
        f"1 Período (~{period_ms:.3f} ms @ {f_fund:.0f} Hz)"
        if (not args.all_samples and f_fund > 0.0)
        else f"Buffer ({n_cmp} amostras · {t_end_ms:.2f} ms)"
    )
    ax1.set_title(f"Comparação no Domínio do Tempo — {time_label}")
    ax1.set_xlabel("Tempo (ms)")
    ax1.set_ylabel("Amplitude (int16)")
    ax1.set_xlim(0.0, max(t_end_ms, float(t_cmp_ms[1]) if n_cmp > 1 else 1.0))
    ax1.set_ylim(-35500.0, 35500.0)
    ax1.legend(loc="upper right", fontsize=8.6)

    f_high = min(20000.0, args.fs / 2.0)
    if FC <= f_high:
        ax2.axvspan(20.0, FC, color=COLOR_PASSBAND, alpha=0.55, zorder=0)
        ax2.axvline(
            FC,
            color=COLOR_CUTOFF,
            linestyle="--",
            linewidth=1.3,
            zorder=2,
            label=f"Corte fc = {FC:g} Hz",
        )

    ax2.semilogx(
        freqs_ref,
        db_ref,
        linewidth=1.9,
        color=COLOR_PRIMARY,
        zorder=3,
        label="Espectro Entrada",
    )
    ax2.semilogx(
        freqs_dump,
        db_dump,
        linestyle="--" if not is_filtered else "-",
        linewidth=1.9,
        color=out_color,
        zorder=4,
        label=f"Espectro Saída STM32 ({stage_label})",
    )

    peak_out_db = float(np.max(db_dump))
    y_min = max(min(-85.0, float(np.floor((peak_out_db - 12.0) / 10.0) * 10.0)), -115.0)
    ax2.set_title(
        "Comparação do Espectro de Frequências Relativo à Entrada (Semilog, 20 Hz – 20 kHz)"
    )
    ax2.set_xlabel("Frequência (Hz)")
    ax2.set_ylabel("Magnitude Relativa à Entrada (dB)")
    ax2.set_xlim(20.0, f_high)
    ax2.set_ylim(y_min, 8.0)

    ticks = [20, 50, 100, 200, 400, 1000, 1600, 2000, 5000, 10000, 20000]
    ticks = [t for t in ticks if t <= args.fs / 2.0]
    ax2.set_xticks(ticks)
    ax2.xaxis.set_major_formatter(FuncFormatter(format_freq))

    stat_lines: list[str] = []
    if gain_db is not None and phase_deg is not None:
        stat_lines.append(
            f"Ganho: {format_pt_number(gain_db, 2, signed=True)} dB | Fase: {format_pt_number(phase_deg, 1)}°"
        )
    stat_lines.append(f"RMS: {rms_in:,.0f} -> {rms_out:,.0f} LSB".replace(",", "."))
    place_left = f_fund > 300.0
    add_metrics_box(
        ax2,
        "\n".join(stat_lines),
        x=0.015 if place_left else 0.985,
        y=0.95,
        ha="left" if place_left else "right",
        va="top",
    )
    ax2.legend(
        loc="upper left" if place_left else "upper right",
        bbox_to_anchor=(0.015 if place_left else 0.985, 0.74),
        fontsize=8.5,
    )

    fig.suptitle(
        f"Comparação Entrada vs. STM32 — {args.dump_file.stem}",
        fontsize=12.8,
        fontweight="bold",
        color=COLOR_TEXT,
    )

    out_path = (
        args.output
        if args.output is not None
        else args.dump_file.with_name(
            f"{args.dump_file.stem}_vs_{args.ref_file.stem}.png"
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    print(f"Gráfico salvo em: {out_path}")

    if not args.no_show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

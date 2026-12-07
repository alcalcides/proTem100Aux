from __future__ import annotations

import argparse
import math
import re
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

DEFAULT_CASES: tuple[tuple[str, str, str], ...] = (
    ("40", "1", "stereo"),
    ("50", "1", "stereo"),
    ("60", "1", "stereo"),
    ("80", "1", "stereo"),
    ("100", "1", "stereo"),
    ("150", "1", "stereo"),
    ("200", "1", "stereo"),
    ("300", "1", "stereo"),
    ("400", "1", "stereo"),
    ("800", "1", "stereo"),
    ("1600", "1", "stereo"),
    ("6000", "1", "stereo"),
    ("12000", "1", "stereo"),
    ("100", "0", "mono"),
    ("12000", "0", "mono"),
)


def load_dump_u16(file_path: Path) -> NDArray[np.uint16]:
    """Carrega um dump binario (.bin) da RAM em palavras uint16 little-endian.

    Args:
        file_path: Caminho para o arquivo binario exportado do STM32.

    Returns:
        Vetor numpy uint16 com os dados lidos.
    """
    data = file_path.read_bytes()
    if len(data) % 2 != 0:
        data = data[:-1]
    return np.frombuffer(data, dtype="<u2")


def load_hex_u16(file_path: Path) -> NDArray[np.uint16]:
    """Extrai valores hexadecimais 0xXXXX de um arquivo texto de referencia.

    Args:
        file_path: Caminho para o arquivo audio_signal_*.txt.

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
        requested_mode: Modo solicitado ('auto', 'stereo' ou 'mono').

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
    """Extrai canal L (e R se estereo) convertendo amostras para float64 assinado.

    Args:
        u16: Vetor numpy uint16 das amostras.
        mode: Formato do vetor ('stereo' ou 'mono').

    Returns:
        Tupla (canal_L, canal_R), sendo canal_R None quando mono.
    """
    samples_i16 = u16.view("<i2").astype(np.float64)
    if mode == "stereo":
        n_pairs = len(samples_i16) // 2
        if n_pairs < 2:
            raise ValueError("Amostras insuficientes para modo estéreo.")
        stereo = samples_i16[: n_pairs * 2].reshape(-1, 2)
        return stereo[:, 0], stereo[:, 1]
    return samples_i16, None


def estimate_freq_hz(signal: NDArray[np.float64], fs: float) -> float:
    """Estima a frequencia dominante do sinal por FFT com interpolacao parabolica.

    Args:
        signal: Vetor de amostras reais de um canal.
        fs: Taxa de amostragem em Hz.

    Returns:
        Frequencia de pico em Hz (ou 0.0 se sinal nulo).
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


def compute_fft_linear(
    signal: NDArray[np.float64], fs: float, ref_peak: float | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Calcula o espectro FFT em dB com repeticao periodica e janela de Hann.

    Args:
        signal: Vetor de amostras reais de um canal.
        fs: Taxa de amostragem em Hz.
        ref_peak: Pico linear de referencia; None normaliza pelo maximo da propria FFT.

    Returns:
        Tupla (freqs, mag_db, peak_val) com eixo em Hz, magnitude em dB e pico linear.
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

    search = mag.copy()
    search[0] = 0.0
    peak_val = float(np.max(search)) if len(search) > 1 else 1.0
    denom = peak_val if ref_peak is None else max(ref_peak, 1e-12)
    denom = max(denom, 1e-12)

    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12) / denom)
    return freqs, mag_db, peak_val


def _compute_adaptive_freq_limit(
    f_tone: float, fs: float, fmax: float | None
) -> float:
    """Define o limite superior ideal do eixo de frequencias de acordo com o tom.

    Args:
        f_tone: Frequencia fundamental estimada em Hz.
        fs: Taxa de amostragem em Hz.
        fmax: Limite explicito informado pelo usuario, ou None para automatico.

    Returns:
        Limite superior do eixo X do espectro em Hz.
    """
    nyquist = fs / 2.0
    if fmax is not None:
        return min(fmax, nyquist)
    if f_tone <= 0.0:
        return min(5000.0, nyquist)
    f_ref = float(round(f_tone)) if f_tone >= 10.0 else f_tone
    if f_ref <= 250.0:
        return min(max(600.0, f_ref * 6.0), nyquist)
    if f_ref < 2000.0:
        return min(max(3000.0, f_ref * 4.0), nyquist)
    return min(max(12000.0, f_ref * 1.8), nyquist)


def _compute_tone_metrics(
    ref_sig: NDArray[np.float64],
    dump_sig: NDArray[np.float64],
    f_tone: float,
    fs: float,
) -> tuple[float | None, float | None, float, float]:
    """Calcula ganho, defasagem e valores RMS AC do par referencia vs. dump.

    Args:
        ref_sig: Amostras do sinal de referencia (entrada).
        dump_sig: Amostras do sinal capturado na SRAM (saida).
        f_tone: Frequencia fundamental em Hz.
        fs: Taxa de amostragem em Hz.

    Returns:
        Tupla (ganho_db, fase_graus, rms_entrada, rms_saida).
    """
    x = ref_sig - np.mean(ref_sig)
    y = dump_sig - np.mean(dump_sig)
    rms_in = float(np.sqrt(np.mean(x**2)))
    rms_out = float(np.sqrt(np.mean(y**2)))

    if f_tone <= 0.0:
        return None, None, rms_in, rms_out

    basis = np.exp(-2j * math.pi * f_tone * np.arange(len(x)) / fs)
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


def generate_graph(
    dump_file: Path,
    ref_file: Path,
    out_file: Path,
    mode_arg: str = "auto",
    fs: float = FS,
    all_samples: bool = False,
    fmax: float | None = None,
    show: bool = False,
) -> None:
    """Gera e salva um grafico PNG comparando tempo e espectro FFT linear de um par dump/ref.

    Args:
        dump_file: Caminho para o dump .bin exportado da SRAM.
        ref_file: Caminho para o arquivo hexadecimal .txt de referencia.
        out_file: Caminho de saida da imagem PNG.
        mode_arg: Modo de leitura ('auto', 'stereo' ou 'mono').
        fs: Taxa de amostragem em Hz.
        all_samples: Se True, exibe todo o buffer no eixo do tempo.
        fmax: Limite superior opcional do eixo de frequencia em Hz.
        show: Se True, exibe a janela grafica interativa do Matplotlib.

    Returns:
        None.
    """
    if not dump_file.exists():
        raise FileNotFoundError(f"Arquivo dump não encontrado: {dump_file}")
    if not ref_file.exists():
        raise FileNotFoundError(f"Arquivo de referência não encontrado: {ref_file}")

    apply_publication_style()

    ref_u16 = load_hex_u16(ref_file)
    dump_u16 = load_dump_u16(dump_file)

    mode_ref = detect_mode(ref_u16, mode_arg)
    ref_l, _ = extract_channels(ref_u16, mode_ref)

    if mode_arg in ("stereo", "mono"):
        mode_dump = mode_arg
    elif (
        len(dump_u16) == 2 * len(ref_l)
        and len(dump_u16) >= 4
        and np.array_equal(dump_u16[0::2], dump_u16[1::2])
    ):
        mode_dump = "stereo"
    elif len(dump_u16) == len(ref_l):
        mode_dump = "mono"
    else:
        mode_dump = detect_mode(dump_u16, mode_arg)

    dump_l, dump_r = extract_channels(dump_u16, mode_dump)

    n_cmp = min(len(ref_l), len(dump_l))
    if n_cmp == 0:
        raise ValueError("Sinais sem amostras válidas.")

    ref_cmp = ref_l[:n_cmp]
    dump_cmp = dump_l[:n_cmp]
    t_cmp_ms = (np.arange(n_cmp) / fs) * 1000.0

    f_tone = estimate_freq_hz(ref_cmp, fs)
    if f_tone <= 0.0:
        f_tone = estimate_freq_hz(dump_cmp, fs)

    if not all_samples and f_tone > 0.0:
        period_ms = (1.0 / f_tone) * 1000.0
        t_end_ms = min(period_ms, float(t_cmp_ms[-1]))
    else:
        t_end_ms = float(t_cmp_ms[-1])

    freqs_in, db_in, peak_in = compute_fft_linear(ref_cmp, fs)
    freqs_out, db_out, _ = compute_fft_linear(dump_cmp, fs, ref_peak=peak_in)
    freq_lim = _compute_adaptive_freq_limit(f_tone, fs, fmax)

    is_filtered = "filtered" in dump_file.stem.lower()
    out_color = COLOR_FILTERED if is_filtered else COLOR_CUTOFF
    stage_label = "Filtrado" if is_filtered else "Bypass"

    gain_db, phase_deg, rms_in, rms_out = _compute_tone_metrics(
        ref_cmp, dump_cmp, f_tone, fs
    )
    lr_diff = (
        float(np.max(np.abs(dump_cmp - dump_r[:n_cmp])))
        if dump_r is not None and len(dump_r) >= n_cmp
        else None
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), constrained_layout=True)
    style_axes(ax1)
    style_axes(ax2)

    ax1.axhline(0.0, color=COLOR_MUTED, linewidth=0.8, alpha=0.55)
    ax1.plot(
        t_cmp_ms,
        ref_cmp,
        linewidth=1.8,
        alpha=0.85,
        color=COLOR_PRIMARY,
        label="Entrada (Ref L)" if mode_dump == "stereo" else "Entrada (Ref)",
    )
    ax1.plot(
        t_cmp_ms,
        dump_cmp,
        linestyle="--" if not is_filtered else "-",
        linewidth=2.0,
        color=out_color,
        label=f"Saída STM32 {stage_label} (L)"
        if mode_dump == "stereo"
        else f"Saída STM32 {stage_label}",
    )
    if lr_diff is not None and lr_diff > 0.0 and dump_r is not None:
        ax1.plot(
            t_cmp_ms,
            dump_r[:n_cmp],
            linestyle=":",
            linewidth=1.4,
            alpha=0.9,
            color=COLOR_SECONDARY,
            label="Saída STM32 (Canal R)",
        )

    time_desc = (
        f"1 Período (~{1000.0 / f_tone:.2f} ms @ {f_tone:.0f} Hz)"
        if (not all_samples and f_tone > 0.0)
        else f"Buffer Completo ({n_cmp} amostras · {t_end_ms:.2f} ms)"
    )
    ax1.set_title(
        f"{dump_file.stem} [{mode_dump.upper()}] — Domínio do Tempo ({time_desc})"
    )
    ax1.set_xlabel("Tempo (ms)")
    ax1.set_ylabel("Amplitude (int16)")
    ax1.set_xlim(0.0, max(t_end_ms, float(t_cmp_ms[1]) if n_cmp > 1 else 1.0))
    ax1.set_ylim(-35500.0, 35500.0)
    ax1.legend(loc="upper right", fontsize=8.6)

    if FC <= freq_lim:
        ax2.axvspan(0.0, FC, color=COLOR_PASSBAND, alpha=0.55, zorder=0)
        ax2.axvline(
            FC,
            color=COLOR_CUTOFF,
            linestyle="--",
            linewidth=1.3,
            zorder=2,
            label=f"Corte fc = {FC:g} Hz",
        )

    ax2.plot(
        freqs_in,
        db_in,
        linewidth=1.9,
        color=COLOR_PRIMARY,
        zorder=3,
        label="Espectro Entrada (FFT)",
    )
    ax2.plot(
        freqs_out,
        db_out,
        linestyle="--" if not is_filtered else "-",
        linewidth=1.9,
        color=out_color,
        zorder=4,
        label=f"Espectro Saída {stage_label} (FFT)",
    )

    peak_out_db = float(np.max(db_out[1:])) if len(db_out) > 1 else 0.0
    y_min = max(min(-85.0, float(np.floor((peak_out_db - 12.0) / 10.0) * 10.0)), -115.0)
    ax2.set_title(
        f"Espectro de Frequências Normalizado — Entrada vs. Saída (0 – {freq_lim:g} Hz)"
    )
    ax2.set_xlabel("Frequência (Hz)")
    ax2.set_ylabel("Magnitude Relativa (dB)")
    ax2.set_xlim(0.0, freq_lim)
    ax2.set_ylim(y_min, 8.0)

    lines: list[str] = []
    if gain_db is not None and phase_deg is not None:
        lines.append(
            f"Ganho: {format_pt_number(gain_db, 2, signed=True)} dB | Fase: {format_pt_number(phase_deg, 1)}°"
        )
    lines.append(f"RMS: {rms_in:,.0f} -> {rms_out:,.0f} LSB".replace(",", "."))
    if lr_diff is not None:
        if lr_diff == 0.0:
            lines.append("Paridade L = R (Δmáx = 0 LSB)")
        else:
            lines.append(f"Diferença |L−R| máx: {lr_diff:.0f} LSB")
    badge_text = "\n".join(lines)

    peak_on_right = f_tone > freq_lim * 0.45
    badge_x = 0.015 if peak_on_right else 0.985
    badge_ha = "left" if peak_on_right else "right"
    legend_loc = "upper left" if peak_on_right else "upper right"
    add_metrics_box(ax2, badge_text, x=badge_x, y=0.95, ha=badge_ha, va="top")

    ax2.legend(
        loc=legend_loc,
        bbox_to_anchor=(0.015 if peak_on_right else 0.985, 0.72),
        fontsize=8.5,
    )

    fig.suptitle(
        f"Análise Temporal e Espectral — {f_tone:.0f} Hz ({stage_label}, fs = {fs / 1000.0:g} kHz)",
        fontsize=12.8,
        fontweight="bold",
        color=COLOR_TEXT,
    )

    plt.savefig(out_file, dpi=200)
    print(f"[OK] {out_file} ({mode_dump.upper()}, f_pico ~ {f_tone:.0f} Hz)")

    if show:
        plt.show()
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos CLI do gerador de graficos FFT em lote ou unitario.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Namespace com caminhos de entrada/saida, modo, fs, --all-samples e --fmax.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Gera gráficos no estilo FFT linear para todos os sinais (ou para um"
            " par específico dump/ref)."
        )
    )
    parser.add_argument("dump_file", nargs="?", type=Path, default=None)
    parser.add_argument("ref_file", nargs="?", type=Path, default=None)
    parser.add_argument("--dumps-dir", type=Path, default=Path("./dumps_48khz"))
    parser.add_argument("--refs-dir", type=Path, default=Path("./output/waveGenerator"))
    parser.add_argument("--out-dir", type=Path, default=Path("./graphs"))
    parser.add_argument("-o", "--output", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=["auto", "stereo", "mono"],
        default="auto",
        help="Modo: 'auto', 'stereo' ou 'mono'",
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Executa a geracao de graficos FFT para um par especifico ou para a grade de 15 tons.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Codigo de saida do processo (0 em sucesso).
    """
    args = parse_args(argv)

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
        return 0

    generated = 0
    for freq, ref_suffix, default_mode in DEFAULT_CASES:
        ref_file = args.refs_dir / f"audio_signal_{freq}_{ref_suffix}.txt"
        prefix = f"{freq}hz_mono" if default_mode == "mono" else f"{freq}hz"
        mode_to_use = args.mode

        for stage in ("bypass", "filtered"):
            dump_file = args.dumps_dir / f"dump_{prefix}_raw_{stage}.bin"
            if not dump_file.exists() or not ref_file.exists():
                print(
                    f"[AVISO] Pulando {prefix} ({stage}): arquivo ausente "
                    f"({dump_file.name} / {ref_file.name})."
                )
                continue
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
            generated += 1

    print(f"Total de gráficos gerados: {generated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

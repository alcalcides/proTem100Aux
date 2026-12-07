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
    """Estima a frequencia fundamental de um sinal periodico por pico de FFT.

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
    win = np.hanning(len(tiled))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(tiled * win, n=n_fft))
    mag[0] = 0.0
    return float(freqs[int(np.argmax(mag))])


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


def format_freq(val: float, _: object) -> str:
    """Formata rotulos de frequencia para o eixo logaritmico dos graficos.

    Args:
        val: Valor da frequencia em Hz.
        _: Posicao do tick ignorada (assinatura exigida pelo Matplotlib).

    Returns:
        Texto formatado (ex.: '100' ou '1.6k').
    """
    if val >= 1000.0:
        return f"{val / 1000.0:g}k"
    return f"{int(val)}"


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

    print(
        f"Referência: {args.ref_file.name} [{mode_ref.upper()}] ({len(ref_sig)} amostras/canal)"
    )
    print(
        f"Dump STM32: {args.dump_file.name} [{mode_dump.upper()}] ({len(dump_sig)} amostras/canal)"
    )
    if f_fund > 0.0:
        print(f"Frequência fundamental: {f_fund:.1f} Hz | Período: {period_ms:.4f} ms")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.0), constrained_layout=True)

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
        if (not args.all_samples and f_fund > 0.0)
        else f"Buffer ({n_cmp} amostras)"
    )
    ax1.set_title(f"Comparação no Domínio do Tempo — {time_label}")
    ax1.set_xlabel("Tempo (ms)")
    ax1.set_ylabel("Amplitude (int16)")
    ax1.set_xlim(0.0, max(t_end_ms, float(t_cmp_ms[1]) if n_cmp > 1 else 1.0))
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right")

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

    peak_out_db = float(np.max(db_dump))
    y_min = max(min(-80.0, float(np.floor((peak_out_db - 10.0) / 10.0) * 10.0)), -110.0)
    ax2.set_title(
        "Comparação do Espectro de Frequências Relativo à Entrada (Semilog, 20 Hz – 20 kHz)"
    )
    ax2.set_xlabel("Frequência (Hz)")
    ax2.set_ylabel("Magnitude Relativa à Entrada (dB)")
    ax2.set_xlim(20.0, min(20000.0, args.fs / 2.0))
    ax2.set_ylim(y_min, 5.0)

    ticks = [20, 50, 100, 200, 400, 1000, 1600, 2000, 5000, 10000, 20000]
    ticks = [t for t in ticks if t <= args.fs / 2.0]
    ax2.set_xticks(ticks)
    ax2.xaxis.set_major_formatter(FuncFormatter(format_freq))
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right")

    out_path = (
        args.output
        if args.output is not None
        else args.dump_file.with_name(
            f"{args.dump_file.stem}_vs_{args.ref_file.stem}.png"
        )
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

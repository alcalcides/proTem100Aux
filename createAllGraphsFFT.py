from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

FS = 48000.0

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
    """Estima a frequencia dominante do sinal pela FFT discreta.

    Args:
        signal: Vetor de amostras reais de um canal.
        fs: Taxa de amostragem em Hz.

    Returns:
        Frequencia de pico em Hz (ou 0.0 se sinal nulo).
    """
    x = signal - np.mean(signal)
    if len(x) < 2 or float(np.max(np.abs(x))) < 1e-9:
        return 0.0
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    mag = np.abs(np.fft.rfft(x))
    mag[0] = 0.0
    return float(freqs[int(np.argmax(mag))])


def compute_fft_linear(
    signal: NDArray[np.float64], fs: float, ref_peak: float | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Calcula o espectro FFT linear em escala relativa (dB) sem janelamento adicional.

    Args:
        signal: Vetor de amostras reais de um canal.
        fs: Taxa de amostragem em Hz.
        ref_peak: Pico linear de referencia; None normaliza pelo maximo da propria FFT.

    Returns:
        Tupla (freqs, mag_db, peak_val) com eixo em Hz, magnitude em dB e pico linear.
    """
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

    if fmax is not None:
        freq_lim = min(fmax, fs / 2.0)
    elif f_tone >= 8000.0:
        freq_lim = min(20000.0, fs / 2.0)
    elif f_tone >= 2000.0:
        freq_lim = max(5000.0, f_tone * 2.5)
    else:
        freq_lim = 5000.0

    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.0), constrained_layout=True)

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
        if (not all_samples and f_tone > 0.0)
        else f"Buffer Completo ({n_cmp} amostras)"
    )
    ax1.set_title(
        f"{dump_file.stem} [{mode_dump.upper()}] — Domínio do Tempo ({time_desc})"
    )
    ax1.set_xlabel("Tempo (ms)")
    ax1.set_ylabel("Amplitude (int16)")
    ax1.set_xlim(0.0, max(t_end_ms, float(t_cmp_ms[1]) if n_cmp > 1 else 1.0))
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right")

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

    peak_out_db = float(np.max(db_out[1:])) if len(db_out) > 1 else 0.0
    y_min = max(min(-80.0, float(np.floor((peak_out_db - 10.0) / 10.0) * 10.0)), -110.0)
    ax2.set_title("Espectro de Frequências Normalizado — Entrada vs. Saída")
    ax2.set_xlabel("Frequência (Hz)")
    ax2.set_ylabel("Magnitude Relativa (dB)")
    ax2.set_xlim(0.0, freq_lim)
    ax2.set_ylim(y_min, 5.0)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right")

    plt.savefig(out_file, dpi=150)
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
    parser.add_argument("--dumps-dir", type=Path, default=Path("./dumps"))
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

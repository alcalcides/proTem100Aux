from __future__ import annotations

import argparse
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from numpy.typing import NDArray

DEFAULT_FS = 48000.0
DEFAULT_FC = 100.0
DEFAULT_ORDER = 2
DUMP_BYPASS_PATTERN = re.compile(r"^dump_(\d+)hz(?:_(mono))?_raw_bypass\.bin$")


@dataclass(frozen=True, slots=True)
class BodeMeasurement:
    freq_hz: float
    mode: str
    samples_per_channel: int
    dft_gain_db: float
    ac_rms_gain_db: float
    theory_gain_db: float

    @property
    def dft_error_db(self) -> float:
        return self.dft_gain_db - self.theory_gain_db


def load_dump_u16(file_path: Path) -> NDArray[np.uint16]:
    data = file_path.read_bytes()
    if len(data) % 2 != 0:
        data = data[:-1]
    return np.frombuffer(data, dtype="<u2")


def detect_mode(u16: NDArray[np.uint16], requested_mode: str) -> str:
    if requested_mode in ("stereo", "mono"):
        return requested_mode
    if len(u16) >= 2 and len(u16) % 2 == 0 and np.array_equal(u16[0::2], u16[1::2]):
        return "stereo"
    return "mono"


def _resolve_dump_mode(
    u16: NDArray[np.uint16], requested_mode: str, expected_cycle: int | None
) -> str:
    if requested_mode in ("stereo", "mono"):
        return requested_mode
    if expected_cycle is not None:
        if (
            len(u16) == 2 * expected_cycle
            and len(u16) >= 4
            and np.array_equal(u16[0::2], u16[1::2])
        ):
            return "stereo"
        if len(u16) == expected_cycle:
            return "mono"
    return detect_mode(u16, "auto")


def extract_left_channel(u16: NDArray[np.uint16], mode: str) -> NDArray[np.float64]:
    samples_i16 = u16.view("<i2").astype(np.float64)
    if mode == "stereo":
        n_pairs = len(samples_i16) // 2
        if n_pairs < 2:
            raise ValueError("Amostras insuficientes para modo estéreo.")
        return samples_i16[: n_pairs * 2].reshape(-1, 2)[:, 0]
    return samples_i16


def butterworth_biquads(
    fc: float, fs: float, order: int
) -> list[tuple[float, float, float, float, float]]:
    if fc <= 0.0 or fs <= 0.0 or fc >= fs / 2.0:
        raise ValueError("Frequência de corte deve estar entre 0 e fs/2.")
    if order < 1 or (order > 1 and order % 2 != 0):
        raise ValueError("Ordem suportada: 1 ou inteiros pares positivos.")

    k = math.tan(math.pi * fc / fs)
    if order == 1:
        norm = 1.0 / (1.0 + k)
        b0 = k * norm
        return [(b0, b0, 0.0, (k - 1.0) * norm, 0.0)]

    biquads: list[tuple[float, float, float, float, float]] = []
    n_sections = order // 2
    for idx in range(n_sections):
        angle = (2 * idx + 1) * math.pi / (2 * order)
        q = 1.0 / (2.0 * math.cos(angle))
        norm = 1.0 / (1.0 + k / q + k * k)
        b0 = k * k * norm
        b1 = 2.0 * b0
        b2 = b0
        a1 = 2.0 * (k * k - 1.0) * norm
        a2 = (1.0 - k / q + k * k) * norm
        biquads.append((b0, b1, b2, a1, a2))
    return biquads


def butterworth_response_db(
    freqs_hz: NDArray[np.float64] | float,
    fc: float = DEFAULT_FC,
    fs: float = DEFAULT_FS,
    order: int = DEFAULT_ORDER,
) -> NDArray[np.float64]:
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    w = 2.0 * math.pi * freqs / fs
    z_inv = np.exp(-1j * w)
    z_inv2 = z_inv * z_inv
    h = np.ones_like(z_inv, dtype=np.complex128)
    for b0, b1, b2, a1, a2 in butterworth_biquads(fc, fs, order):
        num = b0 + b1 * z_inv + b2 * z_inv2
        den = 1.0 + a1 * z_inv + a2 * z_inv2
        h *= num / den
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))


def discover_dump_pairs(dumps_dir: Path) -> list[tuple[int, str, Path, Path]]:
    pairs: list[tuple[int, str, Path, Path]] = []
    if not dumps_dir.exists():
        return pairs

    for bypass_path in sorted(dumps_dir.glob("dump_*_raw_bypass.bin")):
        match = DUMP_BYPASS_PATTERN.match(bypass_path.name)
        if match is None:
            continue
        freq = int(match.group(1))
        mode = "mono" if match.group(2) == "mono" else "stereo"
        filtered_name = bypass_path.name.replace("_raw_bypass.bin", "_raw_filtered.bin")
        filtered_path = dumps_dir / filtered_name
        if not filtered_path.exists():
            print(
                f"[AVISO] Par filtrado ausente para '{bypass_path.name}'; pulando.",
                file=sys.stderr,
            )
            continue
        pairs.append((freq, mode, bypass_path, filtered_path))

    pairs.sort(key=lambda item: (item[0], 0 if item[1] == "stereo" else 1))
    return pairs


def measure_pair_gain_db(
    bypass_file: Path,
    filtered_file: Path,
    freq_hz: float,
    fs: float = DEFAULT_FS,
    requested_mode: str = "auto",
) -> tuple[float, float, int]:
    bypass_u16 = load_dump_u16(bypass_file)
    filtered_u16 = load_dump_u16(filtered_file)

    expected_cycle = round(fs / freq_hz)
    is_integer_cycle = abs((fs / freq_hz) - expected_cycle) < 1e-6
    cycle_hint = expected_cycle if is_integer_cycle else None

    mode_in = _resolve_dump_mode(bypass_u16, requested_mode, cycle_hint)
    mode_out = _resolve_dump_mode(filtered_u16, requested_mode, cycle_hint)

    sig_in = extract_left_channel(bypass_u16, mode_in)
    sig_out = extract_left_channel(filtered_u16, mode_out)

    if is_integer_cycle:
        if len(sig_in) < expected_cycle or len(sig_out) < expected_cycle:
            raise ValueError(
                f"Dump truncado para {freq_hz:g} Hz: "
                f"bypass={len(sig_in)}, filtered={len(sig_out)}, esperado>={expected_cycle}."
            )
        n_samples = expected_cycle
    else:
        n_samples = min(len(sig_in), len(sig_out))
        if n_samples < 4:
            raise ValueError(f"Amostras insuficientes para {freq_hz:g} Hz.")

    x = sig_in[:n_samples] - np.mean(sig_in[:n_samples])
    y = sig_out[:n_samples] - np.mean(sig_out[:n_samples])

    basis = np.exp(-2j * math.pi * freq_hz * np.arange(n_samples) / fs)
    mag_in = float(np.abs(np.sum(x * basis)))
    mag_out = float(np.abs(np.sum(y * basis)))
    if mag_in <= 1e-12:
        raise ValueError(f"Sinal de entrada nulo em {freq_hz:g} Hz.")

    dft_gain_db = 20.0 * math.log10(max(mag_out, 1e-12) / mag_in)

    rms_in = float(np.sqrt(np.mean(x**2)))
    rms_out = float(np.sqrt(np.mean(y**2)))
    ac_rms_gain_db = 20.0 * math.log10(max(rms_out, 1e-12) / max(rms_in, 1e-12))

    return dft_gain_db, ac_rms_gain_db, n_samples


def evaluate_bode(
    dumps_dir: Path,
    fs: float = DEFAULT_FS,
    fc: float = DEFAULT_FC,
    order: int = DEFAULT_ORDER,
) -> list[BodeMeasurement]:
    measurements: list[BodeMeasurement] = []
    for freq, mode, bypass_path, filtered_path in discover_dump_pairs(dumps_dir):
        if freq >= fs / 2.0:
            continue
        try:
            dft_db, rms_db, n_samples = measure_pair_gain_db(
                bypass_path,
                filtered_path,
                float(freq),
                fs=fs,
                requested_mode="auto",
            )
        except ValueError as err:
            print(f"[AVISO] Pulando {bypass_path.name}: {err}", file=sys.stderr)
            continue

        theory_db = float(
            butterworth_response_db(float(freq), fc=fc, fs=fs, order=order)
        )
        measurements.append(
            BodeMeasurement(
                freq_hz=float(freq),
                mode=mode,
                samples_per_channel=n_samples,
                dft_gain_db=dft_db,
                ac_rms_gain_db=rms_db,
                theory_gain_db=theory_db,
            )
        )
    return measurements


def format_freq(val: float, _: object) -> str:
    if val >= 1000.0:
        return f"{val / 1000.0:g}k"
    return f"{int(val)}"


def plot_bode(
    measurements: Sequence[BodeMeasurement],
    out_file: Path,
    fs: float = DEFAULT_FS,
    fc: float = DEFAULT_FC,
    order: int = DEFAULT_ORDER,
    show: bool = False,
) -> None:
    if not measurements:
        raise ValueError("Nenhuma medição válida encontrada para plotar Bode.")

    f_min = min(20.0, min(m.freq_hz for m in measurements) * 0.8)
    f_max = fs / 2.0
    freq_grid = np.geomspace(f_min, f_max, 1000)
    theory_curve = butterworth_response_db(freq_grid, fc=fc, fs=fs, order=order)

    stereo_points = [m for m in measurements if m.mode == "stereo"]
    mono_points = [m for m in measurements if m.mode == "mono"]

    fig, ax = plt.subplots(figsize=(11.0, 6.2), constrained_layout=True)

    ax.semilogx(
        freq_grid,
        theory_curve,
        linewidth=2.0,
        color="#1f77b4",
        label=f"Teórico Butterworth {order}ª ordem (fc = {fc:g} Hz)",
    )

    if stereo_points:
        ax.semilogx(
            [m.freq_hz for m in stereo_points],
            [m.dft_gain_db for m in stereo_points],
            "o",
            markersize=7,
            color="#d62728",
            label="Medido STM32 (Estéreo, DFT)",
        )
    if mono_points:
        ax.semilogx(
            [m.freq_hz for m in mono_points],
            [m.dft_gain_db for m in mono_points],
            "s",
            markersize=7,
            color="#ff7f0e",
            label="Medido STM32 (Mono, DFT)",
        )

    ax.axvline(
        fc,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.3,
        label=f"Corte fc = {fc:g} Hz",
    )
    ax.axhline(
        -3.0103,
        color="#7f7f7f",
        linestyle=":",
        linewidth=1.2,
        label="Referência -3,01 dB",
    )

    min_meas_db = min(m.dft_gain_db for m in measurements)
    y_min = max(min(-60.0, float(np.floor((min_meas_db - 6.0) / 10.0) * 10.0)), -105.0)

    ax.set_title(
        f"Resposta em Frequência (Bode) — Butterworth {order}ª Ordem @ fs = {fs / 1000.0:g} kHz"
    )
    ax.set_xlabel("Frequência (Hz)")
    ax.set_ylabel("Ganho (dB)")
    ax.set_xlim(f_min, f_max)
    ax.set_ylim(y_min, 5.0)

    ticks = [
        20,
        40,
        60,
        100,
        150,
        200,
        300,
        400,
        800,
        1600,
        3000,
        6000,
        12000,
        20000,
    ]
    ticks = [t for t in ticks if f_min <= t <= f_max]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(format_freq))
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=150)
    print(f"Gráfico de Bode salvo em: {out_file}")

    if show:
        plt.show()
    plt.close(fig)


def print_measurements_table(measurements: Sequence[BodeMeasurement]) -> None:
    print(
        f"{'Freq (Hz)':>9} | {'Modo':<6} | {'N':>5} | {'DFT (dB)':>9} | "
        f"{'RMS (dB)':>9} | {'Teórico (dB)':>12} | {'Erro (dB)':>9}"
    )
    print("-" * 76)
    for m in measurements:
        print(
            f"{m.freq_hz:9.0f} | {m.mode:<6} | {m.samples_per_channel:5d} | "
            f"{m.dft_gain_db:9.2f} | {m.ac_rms_gain_db:9.2f} | "
            f"{m.theory_gain_db:12.2f} | {m.dft_error_db:+9.2f}"
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera gráfico de Bode comparando dumps bypass/filtered com Butterworth teórico."
    )
    parser.add_argument("--dumps-dir", type=Path, default=Path("./dumps"))
    parser.add_argument("--fs", type=float, default=DEFAULT_FS)
    parser.add_argument("--fc", type=float, default=DEFAULT_FC)
    parser.add_argument("--order", type=int, default=DEFAULT_ORDER)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("./graphs/bode_butterworth_100hz.png"),
    )
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    measurements = evaluate_bode(
        args.dumps_dir, fs=args.fs, fc=args.fc, order=args.order
    )
    if not measurements:
        print(
            f"Erro: nenhum par de dumps válido encontrado em '{args.dumps_dir}'.",
            file=sys.stderr,
        )
        return 1

    print_measurements_table(measurements)
    plot_bode(
        measurements,
        out_file=args.output,
        fs=args.fs,
        fc=args.fc,
        order=args.order,
        show=not args.no_show,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

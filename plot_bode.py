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
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter
from numpy.typing import NDArray

from plot_style import (
    COLOR_CUTOFF,
    COLOR_FILTERED,
    COLOR_MUTED,
    COLOR_PASSBAND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_STOPBAND,
    COLOR_TEXT,
    add_metrics_box,
    apply_publication_style,
    format_freq_hz,
    format_pt_number,
    style_axes,
)

DEFAULT_FS = 48000.0
DEFAULT_FC = 100.0
DEFAULT_ORDER = 2
DUMP_BYPASS_PATTERN = re.compile(r"^dump_(\d+)hz(?:_(mono))?_raw_bypass\.bin$")


@dataclass(frozen=True, slots=True)
class PairMetrics:
    """Metricas medidas para um par de dumps bypass/filtered em uma frequencia."""

    dft_gain_db: float
    ac_rms_gain_db: float
    samples_per_channel: int
    phase_deg: float
    thd_db: float | None
    dc_offset_lsb: float
    lr_max_diff_lsb: float
    peak_in_lsb: float
    peak_out_lsb: float


@dataclass(frozen=True, slots=True)
class BodeMeasurement:
    """Registro imutavel com magnitude, fase, distorcao e referencia teorica."""

    freq_hz: float
    mode: str
    samples_per_channel: int
    dft_gain_db: float
    ac_rms_gain_db: float
    theory_gain_db: float
    phase_deg: float = 0.0
    theory_phase_deg: float = 0.0
    thd_db: float | None = None
    dc_offset_lsb: float = 0.0
    lr_max_diff_lsb: float = 0.0
    peak_in_lsb: float = 0.0
    peak_out_lsb: float = 0.0

    @property
    def dft_error_db(self) -> float:
        """Retorna a diferenca entre o ganho medido por DFT e o teorico em dB.

        Returns:
            Erro dft_gain_db - theory_gain_db em dB.
        """
        return self.dft_gain_db - self.theory_gain_db

    @property
    def phase_error_deg(self) -> float:
        """Retorna o erro de fase com menor distancia angular no intervalo [-180, 180].

        Returns:
            Erro phase_deg - theory_phase_deg ajustado para [-180, 180] graus.
        """
        return ((self.phase_deg - self.theory_phase_deg + 180.0) % 360.0) - 180.0

    @property
    def power_ratio_pct(self) -> float:
        """Converte o ganho em dB para porcentagem de potencia transmitida.

        Returns:
            Razao de potencia P_out / P_in em percentual (%).
        """
        return 100.0 * math.pow(10.0, self.dft_gain_db / 10.0)


def load_dump_u16(file_path: Path) -> NDArray[np.uint16]:
    """Carrega um arquivo dump (.bin) da RAM em palavras uint16 little-endian.

    Args:
        file_path: Caminho para o arquivo binario .bin.

    Returns:
        Vetor numpy uint16 com o conteudo do buffer.
    """
    data = file_path.read_bytes()
    if len(data) % 2 != 0:
        data = data[:-1]
    return np.frombuffer(data, dtype="<u2")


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


def _resolve_dump_mode(
    u16: NDArray[np.uint16], requested_mode: str, expected_cycle: int | None
) -> str:
    """Resolve o layout real (estereo L/R ou mono legado) usando o comprimento de ciclo.

    Args:
        u16: Vetor numpy uint16 do dump analisado.
        requested_mode: Modo explicito ('stereo', 'mono') ou 'auto'.
        expected_cycle: Quantidade esperada de quadros de 1 ciclo, se inteira.

    Returns:
        Layout resolvido ('stereo' ou 'mono') para extracao do canal esquerdo.
    """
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
    """Converte amostras uint16 para PCM assinado float64 e extrai o canal esquerdo.

    Args:
        u16: Vetor numpy uint16 das amostras.
        mode: Layout do buffer ('stereo' ou 'mono').

    Returns:
        Vetor numpy float64 de um canal.
    """
    samples_i16 = u16.view("<i2").astype(np.float64)
    if mode == "stereo":
        n_pairs = len(samples_i16) // 2
        if n_pairs < 2:
            raise ValueError("Amostras insuficientes para modo estéreo.")
        return samples_i16[: n_pairs * 2].reshape(-1, 2)[:, 0]
    return samples_i16


def _extract_stereo_max_diff(
    u16: NDArray[np.uint16], mode: str, n_samples: int
) -> float:
    """Calcula a maior diferenca absoluta entre canais L e R em um buffer estereo.

    Args:
        u16: Vetor numpy uint16 do dump.
        mode: Layout resolvido ('stereo' ou 'mono').
        n_samples: Quantidade de quadros considerados na comparacao.

    Returns:
        Maximo de |L - R| em LSB, ou 0.0 se mono.
    """
    if mode != "stereo":
        return 0.0
    samples_i16 = u16.view("<i2").astype(np.float64)
    n_pairs = min(len(samples_i16) // 2, n_samples)
    if n_pairs < 1:
        return 0.0
    stereo = samples_i16[: n_pairs * 2].reshape(-1, 2)
    return float(np.max(np.abs(stereo[:, 0] - stereo[:, 1])))


def butterworth_biquads(
    fc: float, fs: float, order: int
) -> list[tuple[float, float, float, float, float]]:
    """Calcula secoes biquad IIR Butterworth via transformada bilinear com pre-distorcao.

    Args:
        fc: Frequencia de corte em Hz.
        fs: Taxa de amostragem em Hz.
        order: Ordem do filtro (1 ou inteiro par positivo).

    Returns:
        Lista de tuplas (b0, b1, b2, a1, a2) para cada secao de 2a ordem em cascata.
    """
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


def butterworth_transfer(
    freqs_hz: NDArray[np.float64] | float,
    fc: float = DEFAULT_FC,
    fs: float = DEFAULT_FS,
    order: int = DEFAULT_ORDER,
) -> NDArray[np.complex128]:
    """Avalia a funcao de transferencia complexa discreta H(e^jw) do filtro Butterworth.

    Args:
        freqs_hz: Frequencia escalar ou vetor de frequencias em Hz.
        fc: Frequencia de corte em Hz.
        fs: Taxa de amostragem em Hz.
        order: Ordem do filtro Butterworth.

    Returns:
        Vetor numpy complexo com os valores de H(e^jw).
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    w = 2.0 * math.pi * freqs / fs
    z_inv = np.exp(-1j * w)
    z_inv2 = z_inv * z_inv
    h = np.ones_like(z_inv, dtype=np.complex128)
    for b0, b1, b2, a1, a2 in butterworth_biquads(fc, fs, order):
        num = b0 + b1 * z_inv + b2 * z_inv2
        den = 1.0 + a1 * z_inv + a2 * z_inv2
        h *= num / den
    return h


def butterworth_response_db(
    freqs_hz: NDArray[np.float64] | float,
    fc: float = DEFAULT_FC,
    fs: float = DEFAULT_FS,
    order: int = DEFAULT_ORDER,
) -> NDArray[np.float64]:
    """Avalia a magnitude em dB da funcao de transferencia discreta H(e^jw) do filtro.

    Args:
        freqs_hz: Frequencia escalar ou vetor de frequencias em Hz.
        fc: Frequencia de corte em Hz.
        fs: Taxa de amostragem em Hz.
        order: Ordem do filtro Butterworth.

    Returns:
        Vetor numpy com o ganho teorico |H(f)| em dB.
    """
    h = butterworth_transfer(freqs_hz, fc=fc, fs=fs, order=order)
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))


def butterworth_phase_deg(
    freqs_hz: NDArray[np.float64] | float,
    fc: float = DEFAULT_FC,
    fs: float = DEFAULT_FS,
    order: int = DEFAULT_ORDER,
) -> NDArray[np.float64]:
    """Avalia a resposta de fase continua em graus do filtro Butterworth discreto.

    Args:
        freqs_hz: Frequencia escalar ou vetor de frequencias em Hz.
        fc: Frequencia de corte em Hz.
        fs: Taxa de amostragem em Hz.
        order: Ordem do filtro Butterworth.

    Returns:
        Vetor numpy com a fase teorica desenrolada em graus.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    w = 2.0 * math.pi * freqs / fs
    z_inv = np.exp(-1j * w)
    z_inv2 = z_inv * z_inv
    total_rad = np.zeros_like(freqs, dtype=np.float64)
    for b0, b1, b2, a1, a2 in butterworth_biquads(fc, fs, order):
        num = b0 + b1 * z_inv + b2 * z_inv2
        den = 1.0 + a1 * z_inv + a2 * z_inv2
        section_angle = np.angle(num / den)
        section_angle = np.where(
            section_angle > 1e-9, section_angle - 2.0 * math.pi, section_angle
        )
        total_rad += section_angle
    return np.degrees(total_rad)


def discover_dump_pairs(dumps_dir: Path) -> list[tuple[int, str, Path, Path]]:
    """Localiza e ordena os pares dump_*_raw_bypass.bin / _raw_filtered.bin no diretorio.

    Args:
        dumps_dir: Diretorio contendo os arquivos binarios exportados da RAM.

    Returns:
        Lista ordenada de tuplas (freq_hz, modo, caminho_bypass, caminho_filtered).
    """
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


def measure_pair_metrics(
    bypass_file: Path,
    filtered_file: Path,
    freq_hz: float,
    fs: float = DEFAULT_FS,
    requested_mode: str = "auto",
) -> PairMetrics:
    """Mede ganho, fase, THD, offset DC e diferenca L/R de um par bypass/filtered.

    Args:
        bypass_file: Caminho para o dump em bypass.
        filtered_file: Caminho para o dump filtrado.
        freq_hz: Frequencia nominal do tom em Hz.
        fs: Taxa de amostragem em Hz.
        requested_mode: Modo de decodificacao ('auto', 'stereo' ou 'mono').

    Returns:
        Objeto PairMetrics com todas as metricas extraidas do par de dumps.
    """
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

    seg_in = sig_in[:n_samples]
    seg_out = sig_out[:n_samples]
    x = seg_in - np.mean(seg_in)
    y = seg_out - np.mean(seg_out)

    basis = np.exp(-2j * math.pi * freq_hz * np.arange(n_samples) / fs)
    c_in = complex(np.sum(x * basis))
    c_out = complex(np.sum(y * basis))
    mag_in = abs(c_in)
    mag_out = abs(c_out)
    if mag_in <= 1e-12:
        raise ValueError(f"Sinal de entrada nulo em {freq_hz:g} Hz.")

    dft_gain_db = 20.0 * math.log10(max(mag_out, 1e-12) / mag_in)

    rms_in = float(np.sqrt(np.mean(x**2)))
    rms_out = float(np.sqrt(np.mean(y**2)))
    ac_rms_gain_db = 20.0 * math.log10(max(rms_out, 1e-12) / max(rms_in, 1e-12))

    if mag_out > 1e-12:
        ratio = c_out / c_in
        raw_phase = math.degrees(math.atan2(ratio.imag, ratio.real))
        phase_deg = raw_phase - 360.0 if raw_phase > 170.0 else raw_phase
    else:
        phase_deg = -180.0

    thd_db: float | None = None
    if is_integer_cycle and n_samples >= 8:
        spec = np.abs(np.fft.rfft(y))
        if len(spec) >= 3:
            fund_power = float(spec[1] ** 2)
            harm_power = float(np.sum(spec[2:] ** 2))
            if fund_power > 1e-12:
                thd_db = 10.0 * math.log10(max(harm_power, 1e-24) / fund_power)

    dc_offset_lsb = float(np.mean(seg_out))
    lr_max_diff_lsb = _extract_stereo_max_diff(filtered_u16, mode_out, n_samples)
    peak_in_lsb = float(np.max(np.abs(seg_in)))
    peak_out_lsb = float(np.max(np.abs(seg_out)))

    return PairMetrics(
        dft_gain_db=dft_gain_db,
        ac_rms_gain_db=ac_rms_gain_db,
        samples_per_channel=n_samples,
        phase_deg=phase_deg,
        thd_db=thd_db,
        dc_offset_lsb=dc_offset_lsb,
        lr_max_diff_lsb=lr_max_diff_lsb,
        peak_in_lsb=peak_in_lsb,
        peak_out_lsb=peak_out_lsb,
    )


def measure_pair_gain_db(
    bypass_file: Path,
    filtered_file: Path,
    freq_hz: float,
    fs: float = DEFAULT_FS,
    requested_mode: str = "auto",
) -> tuple[float, float, int]:
    """Mede o ganho do filtro comparando o par bypass/filtered por DFT exata e RMS AC.

    Args:
        bypass_file: Caminho para o dump em bypass.
        filtered_file: Caminho para o dump filtrado.
        freq_hz: Frequencia nominal do tom em Hz.
        fs: Taxa de amostragem em Hz.
        requested_mode: Modo de decodificacao ('auto', 'stereo' ou 'mono').

    Returns:
        Tupla (dft_gain_db, ac_rms_gain_db, n_samples) por canal avaliado.
    """
    metrics = measure_pair_metrics(
        bypass_file,
        filtered_file,
        freq_hz,
        fs=fs,
        requested_mode=requested_mode,
    )
    return metrics.dft_gain_db, metrics.ac_rms_gain_db, metrics.samples_per_channel


def evaluate_bode(
    dumps_dir: Path,
    fs: float = DEFAULT_FS,
    fc: float = DEFAULT_FC,
    order: int = DEFAULT_ORDER,
) -> list[BodeMeasurement]:
    """Executa a medicao completa de ganho e fase para todos os pares validos.

    Args:
        dumps_dir: Diretorio com os arquivos dump_*.bin.
        fs: Taxa de amostragem em Hz.
        fc: Frequencia de corte do filtro Butterworth em Hz.
        order: Ordem do filtro Butterworth.

    Returns:
        Lista de objetos BodeMeasurement para cada par valido abaixo de fs/2.
    """
    measurements: list[BodeMeasurement] = []
    for freq, mode, bypass_path, filtered_path in discover_dump_pairs(dumps_dir):
        if freq >= fs / 2.0:
            continue
        try:
            metrics = measure_pair_metrics(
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
        theory_phase = float(
            butterworth_phase_deg(float(freq), fc=fc, fs=fs, order=order)
        )
        measurements.append(
            BodeMeasurement(
                freq_hz=float(freq),
                mode=mode,
                samples_per_channel=metrics.samples_per_channel,
                dft_gain_db=metrics.dft_gain_db,
                ac_rms_gain_db=metrics.ac_rms_gain_db,
                theory_gain_db=theory_db,
                phase_deg=metrics.phase_deg,
                theory_phase_deg=theory_phase,
                thd_db=metrics.thd_db,
                dc_offset_lsb=metrics.dc_offset_lsb,
                lr_max_diff_lsb=metrics.lr_max_diff_lsb,
                peak_in_lsb=metrics.peak_in_lsb,
                peak_out_lsb=metrics.peak_out_lsb,
            )
        )
    return measurements


def format_freq(val: float, pos: object) -> str:
    """Formata rotulos de frequencia para o eixo logaritmico do diagrama de Bode.

    Args:
        val: Frequencia em Hz.
        pos: Posicao do tick ignorada pelo Matplotlib.

    Returns:
        String formatada (ex.: '100' ou '1.6k').
    """
    return format_freq_hz(val, pos)


def _format_point_freq(freq_hz: float) -> str:
    """Formata a frequencia para anotacoes textuais dentro dos graficos.

    Args:
        freq_hz: Frequencia em Hz.

    Returns:
        Texto formatado (ex.: '100 Hz', '1,6 kHz', '12 kHz').
    """
    if freq_hz >= 1000.0:
        val_str = f"{freq_hz / 1000.0:g}".replace(".", ",")
        return f"{val_str} kHz"
    return f"{round(freq_hz)} Hz"


def _annotate_bode_points(
    ax_mag: Axes,
    ax_phase: Axes,
    measurements: Sequence[BodeMeasurement],
    f_max: float,
) -> None:
    """Posiciona rotulos de ganho e fase sobre os pontos medidos evitando colisoes.

    Args:
        ax_mag: Eixo superior de magnitude do diagrama de Bode.
        ax_phase: Eixo inferior de fase do diagrama de Bode.
        measurements: Lista ordenada de medicoes por frequencia.
        f_max: Limite superior de frequencia exibido no eixo X em Hz.

    Returns:
        None.
    """
    n_pts = len(measurements)
    dense = n_pts > 8
    mag_low_offsets = [(-10, -24), (-16, -34), (16, 14), (18, 6)]
    phase_low_offsets = [(14, 12), (-20, -18), (16, 12), (16, 8)]

    low_idx = 0
    for idx, m in enumerate(measurements):
        if dense and idx % 2 == 1 and m.freq_hz not in (100.0, 6000.0, 12000.0):
            continue

        mag_label = f"{_format_point_freq(m.freq_hz)}\n{format_pt_number(m.dft_gain_db, 2)} dB"
        if m.peak_out_lsb <= 2.0:
            mag_label = f"{mag_label} (1 LSB)"

        if m.freq_hz >= f_max * 0.45:
            mag_offset = (-14, -10)
            mag_ha = "right"
        elif m.freq_hz >= 1000.0:
            mag_offset = (-14, -16) if m.dft_gain_db < -60.0 else (12, 10)
            mag_ha = "right" if m.dft_gain_db < -60.0 else "left"
        elif m.freq_hz <= 250.0:
            mag_offset = mag_low_offsets[low_idx % len(mag_low_offsets)]
            mag_ha = "right" if mag_offset[0] < 0 else "left"
        else:
            mag_offset = (14, 10) if idx % 2 == 0 else (-14, -18)
            mag_ha = "left" if mag_offset[0] > 0 else "right"

        ax_mag.annotate(
            mag_label,
            xy=(m.freq_hz, m.dft_gain_db),
            xytext=mag_offset,
            textcoords="offset points",
            ha=mag_ha,
            va="center",
            fontsize=8.0,
            color=COLOR_TEXT,
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "#FFFFFF",
                "edgecolor": "none",
                "alpha": 0.86,
            },
            arrowprops={"arrowstyle": "-", "color": COLOR_MUTED, "lw": 0.75},
            zorder=7,
        )

        phase_label = f"{format_pt_number(m.phase_deg, 1)}°"
        if m.freq_hz >= f_max * 0.45:
            ph_offset = (-14, 15)
            ph_ha = "right"
        elif m.freq_hz >= 1000.0:
            ph_offset = (0, 15)
            ph_ha = "center"
        elif m.freq_hz <= 250.0:
            ph_offset = phase_low_offsets[low_idx % len(phase_low_offsets)]
            ph_ha = "right" if ph_offset[0] < 0 else "left"
            low_idx += 1
        else:
            ph_offset = (14, 10)
            ph_ha = "left"

        ax_phase.annotate(
            phase_label,
            xy=(m.freq_hz, m.phase_deg),
            xytext=ph_offset,
            textcoords="offset points",
            ha=ph_ha,
            va="center",
            fontsize=8.0,
            color=COLOR_TEXT,
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "#FFFFFF",
                "edgecolor": "none",
                "alpha": 0.86,
            },
            arrowprops={"arrowstyle": "-", "color": COLOR_MUTED, "lw": 0.75},
            zorder=7,
        )


def plot_bode(
    measurements: Sequence[BodeMeasurement],
    out_file: Path,
    fs: float = DEFAULT_FS,
    fc: float = DEFAULT_FC,
    order: int = DEFAULT_ORDER,
    show: bool = False,
) -> None:
    """Plota o diagrama de Bode completo (Magnitude e Fase) comparando hardware e teoria.

    Args:
        measurements: Sequencia de medicoes obtidas por evaluate_bode().
        out_file: Caminho de destino da imagem PNG.
        fs: Taxa de amostragem em Hz.
        fc: Frequencia de corte em Hz.
        order: Ordem do filtro Butterworth.
        show: Se True, exibe a janela grafica interativa do Matplotlib.

    Returns:
        None.
    """
    if not measurements:
        raise ValueError("Nenhuma medição válida encontrada para plotar Bode.")

    apply_publication_style()

    f_min = min(20.0, min(m.freq_hz for m in measurements) * 0.8)
    f_max = fs / 2.0
    freq_grid = np.geomspace(f_min, f_max, 1200)
    theory_mag = butterworth_response_db(freq_grid, fc=fc, fs=fs, order=order)
    theory_phase = butterworth_phase_deg(freq_grid, fc=fc, fs=fs, order=order)

    stereo_points = [m for m in measurements if m.mode == "stereo"]
    mono_points = [m for m in measurements if m.mode == "mono"]

    fig, (ax_mag, ax_phase) = plt.subplots(
        2,
        1,
        figsize=(11.5, 7.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0]},
        constrained_layout=True,
    )

    for ax in (ax_mag, ax_phase):
        style_axes(ax, minor_grid=True)
        ax.axvspan(f_min, fc, color=COLOR_PASSBAND, alpha=0.55, zorder=0)
        ax.axvspan(fc, f_max, color=COLOR_STOPBAND, alpha=0.45, zorder=0)
        ax.axvline(
            fc,
            color=COLOR_CUTOFF,
            linestyle="--",
            linewidth=1.4,
            zorder=2,
            label=f"Corte fc = {fc:g} Hz",
        )

    ax_mag.semilogx(
        freq_grid,
        theory_mag,
        linewidth=2.3,
        color=COLOR_PRIMARY,
        zorder=3,
        label=f"Teórico Butterworth {order}ª ordem (fc = {fc:g} Hz)",
    )
    if stereo_points:
        ax_mag.semilogx(
            [m.freq_hz for m in stereo_points],
            [m.dft_gain_db for m in stereo_points],
            linestyle="none",
            marker="o",
            markersize=8.5,
            color=COLOR_FILTERED,
            markeredgecolor="#FFFFFF",
            markeredgewidth=1.4,
            zorder=5,
            label="Medido STM32 (Estéreo, DFT)",
        )
    if mono_points:
        ax_mag.semilogx(
            [m.freq_hz for m in mono_points],
            [m.dft_gain_db for m in mono_points],
            linestyle="none",
            marker="s",
            markersize=8.0,
            color=COLOR_SECONDARY,
            markeredgecolor="#FFFFFF",
            markeredgewidth=1.4,
            zorder=5,
            label="Medido STM32 (Mono, DFT)",
        )

    ax_mag.axhline(
        -3.0103,
        color=COLOR_MUTED,
        linestyle=":",
        linewidth=1.2,
        zorder=2,
        label="Meia potência (-3,01 dB)",
    )
    ax_mag.plot(
        fc,
        -3.0103,
        marker="+",
        markersize=10.0,
        markeredgewidth=1.6,
        color=COLOR_CUTOFF,
        zorder=4,
    )

    min_meas_db = min(m.dft_gain_db for m in measurements)
    y_min = max(min(-60.0, float(np.floor((min_meas_db - 12.0) / 10.0) * 10.0)), -108.0)
    y_max = 15.0
    ax_mag.set_ylim(y_min, y_max)
    ax_mag.set_ylabel("Magnitude |H(f)| (dB)")
    ax_mag.text(
        math.sqrt(f_min * fc),
        y_max - 3.0,
        "Faixa de passagem\n(Subgraves)",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_CUTOFF,
        zorder=4,
    )
    ax_mag.text(
        600.0,
        y_max - 3.0,
        f"Faixa de atenuação (-{order * 6} dB/oitava)",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_FILTERED,
        zorder=4,
    )

    slope_freq = min(max(fc * 8.0, 600.0), f_max * 0.25)
    slope_y = float(butterworth_response_db(slope_freq, fc=fc, fs=fs, order=order))
    ax_mag.annotate(
        f"-{order * 20} dB/década\n(-{order * 6} dB/oitava)",
        xy=(slope_freq, slope_y),
        xytext=(slope_freq * 1.45, min(slope_y + 16.0, -8.0)),
        fontsize=8.3,
        color=COLOR_PRIMARY,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": COLOR_PRIMARY, "lw": 1.0},
        zorder=6,
    )

    non_floor = [m for m in measurements if m.peak_out_lsb > 2.0]
    if non_floor:
        max_mag_err = max(abs(m.dft_error_db) for m in non_floor)
        max_phase_err = max(abs(m.phase_error_deg) for m in non_floor)
        mag_scope = f"≤ {int(max(m.freq_hz for m in non_floor))} Hz"
    else:
        max_mag_err = max(abs(m.dft_error_db) for m in measurements)
        max_phase_err = max(abs(m.phase_error_deg) for m in measurements)
        mag_scope = "todas as freq."

    low_band = [m for m in non_floor if m.freq_hz <= max(fc * 4.0, 400.0)]
    if low_band and any(m.freq_hz > max(fc * 4.0, 400.0) for m in non_floor):
        low_phase_err = max(abs(m.phase_error_deg) for m in low_band)
        low_limit = round(max(m.freq_hz for m in low_band))
        phase_line = (
            f"Erro máx. fase (≤ {low_limit} Hz): {format_pt_number(low_phase_err, 2)}°"
        )
    else:
        phase_line = (
            f"Erro máx. fase ({mag_scope}): {format_pt_number(max_phase_err, 2)}°"
        )

    summary_text = (
        f"Topologia: Biquad Butterworth {order}ª ordem\n"
        f"Amostragem real I2S: {fs / 1000.0:.2f} kHz | PCM 16 bits\n"
        f"Erro máx. magnitude ({mag_scope}): {format_pt_number(max_mag_err, 2)} dB\n"
        f"{phase_line}"
    )
    add_metrics_box(ax_mag, summary_text, x=0.015, y=0.04, ha="left", va="bottom")
    ax_mag.legend(loc="upper right", fontsize=8.4)

    ax_phase.semilogx(
        freq_grid,
        theory_phase,
        linewidth=2.2,
        color=COLOR_PRIMARY,
        zorder=3,
        label="Fase teórica Butterworth",
    )
    if stereo_points:
        ax_phase.semilogx(
            [m.freq_hz for m in stereo_points],
            [m.phase_deg for m in stereo_points],
            linestyle="none",
            marker="o",
            markersize=8.2,
            color=COLOR_FILTERED,
            markeredgecolor="#FFFFFF",
            markeredgewidth=1.4,
            zorder=5,
            label="Fase medida STM32 (Estéreo)",
        )
    if mono_points:
        ax_phase.semilogx(
            [m.freq_hz for m in mono_points],
            [m.phase_deg for m in mono_points],
            linestyle="none",
            marker="s",
            markersize=7.8,
            color=COLOR_SECONDARY,
            markeredgecolor="#FFFFFF",
            markeredgewidth=1.4,
            zorder=5,
            label="Fase medida STM32 (Mono)",
        )
    ax_phase.axhline(
        -90.0,
        color=COLOR_MUTED,
        linestyle=":",
        linewidth=1.2,
        zorder=2,
        label="Defasagem de corte (-90°)",
    )
    ax_phase.plot(
        fc,
        -90.0,
        marker="+",
        markersize=10.0,
        markeredgewidth=1.6,
        color=COLOR_CUTOFF,
        zorder=4,
    )
    ax_phase.set_ylim(-198.0, 14.0)
    ax_phase.set_yticks([0.0, -45.0, -90.0, -135.0, -180.0])
    ax_phase.yaxis.set_major_formatter(
        FuncFormatter(lambda val, _: f"{round(val)}°")
    )
    ax_phase.set_xlabel("Frequência (Hz)")
    ax_phase.set_ylabel("Fase ∠H(f) (graus)")
    ax_phase.legend(loc="upper right", fontsize=8.4)

    _annotate_bode_points(ax_mag, ax_phase, measurements, f_max)

    ax_phase.set_xlim(f_min, f_max)
    ticks = [
        20,
        40,
        50,
        80,
        100,
        150,
        200,
        400,
        800,
        1600,
        3000,
        6000,
        12000,
        20000,
    ]
    ticks = [t for t in ticks if f_min <= t <= f_max]
    ax_phase.set_xticks(ticks)
    ax_phase.xaxis.set_major_formatter(FuncFormatter(format_freq))

    fig.suptitle(
        f"Diagrama de Bode — Filtro Passa-Baixas Butterworth {order}ª Ordem (fc = {fc:g} Hz)",
        fontsize=13.5,
        fontweight="bold",
        color=COLOR_TEXT,
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=220)
    print(f"Gráfico de Bode salvo em: {out_file}")

    if show:
        plt.show()
    plt.close(fig)


def print_measurements_table(measurements: Sequence[BodeMeasurement]) -> None:
    """Imprime tabela comparativa com ganho, fase, THD e potencia transmitida.

    Args:
        measurements: Sequencia de medicoes a exibir na saida padrao.

    Returns:
        None.
    """
    print(
        f"{'Freq (Hz)':>9} | {'Modo':<6} | {'N':>5} | {'DFT (dB)':>9} | "
        f"{'Teór (dB)':>9} | {'Erro (dB)':>9} | {'Fase (°)':>9} | "
        f"{'Erro (°)':>8} | {'Pot (%)':>8}"
    )
    print("-" * 94)
    for m in measurements:
        print(
            f"{m.freq_hz:9.0f} | {m.mode:<6} | {m.samples_per_channel:5d} | "
            f"{m.dft_gain_db:9.2f} | {m.theory_gain_db:9.2f} | "
            f"{m.dft_error_db:+9.2f} | {m.phase_deg:9.2f} | "
            f"{m.phase_error_deg:+8.2f} | {m.power_ratio_pct:8.3f}"
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos CLI do gerador do diagrama de Bode.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Namespace com --dumps-dir, --fs, --fc, --order, --output e --no-show.
    """
    parser = argparse.ArgumentParser(
        description="Gera gráfico de Bode comparando dumps bypass/filtered com Butterworth teórico."
    )
    parser.add_argument("--dumps-dir", type=Path, default=Path("./dumps_48khz"))
    parser.add_argument("--fs", type=float, default=DEFAULT_FS)
    parser.add_argument("--fc", type=float, default=DEFAULT_FC)
    parser.add_argument("--order", type=int, default=DEFAULT_ORDER)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("./graphs/bode.png"),
    )
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Avalia os pares de dumps, imprime a tabela comparativa e salva o grafico de Bode.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Codigo de saida do processo (0 em sucesso, 1 se nenhum par valido existir).
    """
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

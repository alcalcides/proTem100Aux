from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.layout_engine import ConstrainedLayoutEngine

from plot_bode import (
    DEFAULT_FC,
    DEFAULT_FS,
    DEFAULT_ORDER,
    BodeMeasurement,
    _resolve_dump_mode,
    discover_dump_pairs,
    evaluate_bode,
    extract_left_channel,
    load_dump_u16,
)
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
    format_pt_number,
    style_axes,
)


def _format_freq_title(freq_hz: float) -> str:
    """Formata uma frequencia em Hz ou kHz para titulos e eixos de barras.

    Args:
        freq_hz: Frequencia em Hz.

    Returns:
        Texto formatado (ex.: '100 Hz', '6 kHz').
    """
    if freq_hz >= 1000.0:
        val_str = f"{freq_hz / 1000.0:g}".replace(".", ",")
        return f"{val_str} kHz"
    return f"{round(freq_hz)} Hz"


def _format_freq_tick_compact(freq_hz: float) -> str:
    """Formata uma frequencia de forma compacta para categorias no eixo de barras.

    Args:
        freq_hz: Frequencia em Hz.

    Returns:
        Rotulo curto (ex.: '100 Hz', '6 kHz').
    """
    return _format_freq_title(freq_hz)


def plot_time_grid(
    dumps_dir: Path,
    measurements: Sequence[BodeMeasurement],
    out_file: Path,
    *,
    fs: float = DEFAULT_FS,
    fc: float = DEFAULT_FC,
    show: bool = False,
) -> None:
    """Gera painel multi-frequencia no tempo mostrando 2 ciclos continuos do DMA.

    Args:
        dumps_dir: Diretorio contendo os pares dump_*_raw_bypass/filtered.bin.
        measurements: Lista de medicoes validas retornadas por evaluate_bode().
        out_file: Caminho de destino do arquivo PNG.
        fs: Taxa de amostragem em Hz.
        fc: Frequencia de corte de referencia em Hz.
        show: Se True, exibe a figura interativa ao finalizar.

    Returns:
        None.
    """
    if not measurements:
        raise ValueError("Nenhuma medição disponível para gerar o painel temporal.")

    apply_publication_style()

    pair_map: dict[tuple[int, str], tuple[Path, Path]] = {
        (freq, mode): (bypass_p, filtered_p)
        for freq, mode, bypass_p, filtered_p in discover_dump_pairs(dumps_dir)
    }

    items: list[tuple[BodeMeasurement, Path, Path]] = []
    for m in measurements:
        key = (round(m.freq_hz), m.mode)
        if key in pair_map:
            items.append((m, pair_map[key][0], pair_map[key][1]))

    if not items:
        raise ValueError("Pares de dumps ausentes ao montar painel temporal.")

    n_items = len(items)
    ncols = 2 if n_items == 4 else min(3, n_items)
    nrows = math.ceil(n_items / ncols)
    fig, axes_grid = plt.subplots(
        nrows,
        ncols,
        figsize=(4.5 * ncols, 3.8 * nrows + 0.6),
        squeeze=False,
        constrained_layout=True,
    )

    legend_handles = []
    legend_labels = []

    for idx, (m, bypass_path, filtered_path) in enumerate(items):
        row, col = divmod(idx, ncols)
        ax: Axes = axes_grid[row][col]
        style_axes(ax)

        expected_cycle = round(fs / m.freq_hz)
        is_integer_cycle = abs((fs / m.freq_hz) - expected_cycle) < 1e-6
        cycle_hint = expected_cycle if is_integer_cycle else None

        bypass_u16 = load_dump_u16(bypass_path)
        filtered_u16 = load_dump_u16(filtered_path)
        mode_in = _resolve_dump_mode(bypass_u16, m.mode, cycle_hint)
        mode_out = _resolve_dump_mode(filtered_u16, m.mode, cycle_hint)

        seg_in = extract_left_channel(bypass_u16, mode_in)[: m.samples_per_channel]
        seg_out = extract_left_channel(filtered_u16, mode_out)[: m.samples_per_channel]

        in_2x = np.concatenate([seg_in, seg_in])
        out_2x = np.concatenate([seg_out, seg_out])
        t_ms = (np.arange(len(in_2x)) / fs) * 1000.0
        t_splice_ms = (m.samples_per_channel / fs) * 1000.0
        show_markers = m.samples_per_channel <= 24

        ax.axhline(0.0, color=COLOR_MUTED, linewidth=0.75, alpha=0.55)
        h_in = ax.plot(
            t_ms,
            in_2x,
            linewidth=1.5,
            alpha=0.65,
            color=COLOR_PRIMARY,
            marker="o" if show_markers else None,
            markersize=3.2,
            label="Entrada (Bypass)",
        )[0]
        h_out = ax.plot(
            t_ms,
            out_2x,
            linewidth=2.1,
            color=COLOR_FILTERED,
            marker="o" if show_markers else None,
            markersize=3.2,
            zorder=4,
            label="Saída STM32 (Butterworth)",
        )[0]
        h_splice = ax.axvline(
            t_splice_ms,
            color=COLOR_CUTOFF,
            linestyle="--",
            linewidth=1.25,
            zorder=3,
            label="Emenda circular DMA (t = T)",
        )

        if idx == 0:
            legend_handles = [h_in, h_out, h_splice]
            legend_labels = [
                "Entrada (Bypass)",
                "Saída STM32 (Butterworth)",
                "Emenda circular DMA (t = T)",
            ]

        is_fc = abs(m.freq_hz - fc) < 0.5
        fc_suffix = " (fc)" if is_fc else ""
        period_ms = (1.0 / m.freq_hz) * 1000.0
        ax.set_title(
            f"{_format_freq_title(m.freq_hz)}{fc_suffix} — T = {format_pt_number(period_ms, 2)} ms",
            fontsize=10.5,
        )
        ax.set_xlim(0.0, float(t_ms[-1]) if len(t_ms) > 1 else 1.0)
        ax.set_ylim(-36000.0, 49500.0)
        ax.set_yticks([-30000.0, -15000.0, 0.0, 15000.0, 30000.0])

        peak_str = f"{round(m.peak_out_lsb):,}".replace(",", ".")
        badge = (
            f"Ganho: {format_pt_number(m.dft_gain_db, 2)} dB | "
            f"Fase: {format_pt_number(m.phase_deg, 1)}°\n"
            f"Pico saída: {peak_str} LSB"
        )
        add_metrics_box(ax, badge, x=0.5, y=0.97, ha="center", va="top", fontsize=7.9)

        if row == nrows - 1:
            ax.set_xlabel("Tempo (ms)")
        if col == 0:
            ax.set_ylabel("Amplitude (int16)")

    for empty_idx in range(n_items, nrows * ncols):
        row, col = divmod(empty_idx, ncols)
        axes_grid[row][col].set_visible(False)

    fig.suptitle(
        f"Formas de Onda no STM32 — 2 Ciclos Contínuos no Buffer DMA (fs = {fs / 1000.0:g} kHz)",
        fontsize=13.5,
        fontweight="bold",
        color=COLOR_TEXT,
        y=0.985,
    )
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=3,
            frameon=True,
            fontsize=9.0,
        )
    layout_engine = fig.get_layout_engine()
    if isinstance(layout_engine, ConstrainedLayoutEngine):
        layout_engine.set(rect=(0.0, 0.0, 1.0, 0.89))

    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=220)
    print(f"Painel temporal salvo em: {out_file}")
    if show:
        plt.show()
    plt.close(fig)


def plot_power_bars(
    measurements: Sequence[BodeMeasurement],
    out_file: Path,
    *,
    fc: float = DEFAULT_FC,
    show: bool = False,
) -> None:
    """Gera comparativo de potencia sonora transmitida (%) e ganho (dB) por frequencia.

    Args:
        measurements: Sequencia de medicoes obtidas por evaluate_bode().
        out_file: Caminho de destino da imagem PNG.
        fc: Frequencia de corte em Hz para diferenciacao visual das faixas.
        show: Se True, exibe a janela grafica interativa do Matplotlib.

    Returns:
        None.
    """
    if not measurements:
        raise ValueError("Nenhuma medição disponível para gráfico de potência.")

    apply_publication_style()

    labels = [_format_freq_tick_compact(m.freq_hz) for m in measurements]
    x_pos = np.arange(len(measurements), dtype=np.float64)
    meas_power = np.array([m.power_ratio_pct for m in measurements], dtype=np.float64)
    theory_power = np.array(
        [100.0 * math.pow(10.0, m.theory_gain_db / 10.0) for m in measurements],
        dtype=np.float64,
    )

    bar_colors = []
    for m in measurements:
        if abs(m.freq_hz - fc) <= 1.0:
            bar_colors.append(COLOR_SECONDARY)
        elif m.freq_hz < fc:
            bar_colors.append(COLOR_CUTOFF)
        else:
            bar_colors.append(COLOR_FILTERED)

    fig, (ax_pwr, ax_db) = plt.subplots(
        1, 2, figsize=(13.4, 5.8), constrained_layout=True
    )
    style_axes(ax_pwr)
    style_axes(ax_db)

    bars = ax_pwr.bar(
        x_pos,
        meas_power,
        width=0.58,
        color=bar_colors,
        edgecolor="#FFFFFF",
        linewidth=1.0,
        zorder=3,
        label="Potência transmitida STM32 (%)",
    )
    ax_pwr.scatter(
        x_pos,
        theory_power,
        color=COLOR_PRIMARY,
        edgecolor="#FFFFFF",
        linewidth=1.2,
        s=62,
        zorder=5,
        label="Butterworth teórico (%)",
    )
    ax_pwr.axhline(
        50.0,
        color=COLOR_MUTED,
        linestyle="--",
        linewidth=1.3,
        zorder=2,
        label="Meia potência (50% = -3,01 dB em fc)",
    )

    for bar, pwr in zip(bars, meas_power, strict=True):
        label = (
            "<0,001%"
            if pwr < 0.01
            else f"{format_pt_number(pwr, 1)}%"
        )
        ax_pwr.text(
            bar.get_x() + bar.get_width() / 2.0,
            pwr + 2.2,
            label,
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=COLOR_TEXT,
        )

    ax_pwr.set_title("Potência Sonora Transmitida (P_out / P_in)")
    ax_pwr.set_xticks(x_pos)
    ax_pwr.set_xticklabels(labels)
    ax_pwr.set_xlabel("Frequência do tom de entrada")
    ax_pwr.set_ylabel("Potência transmitida (%)")
    ax_pwr.set_ylim(0.0, 118.0)
    ax_pwr.legend(loc="upper right", fontsize=8.5)

    y_pos = np.arange(len(measurements), dtype=np.float64)
    height = 0.36
    meas_db = np.array([m.dft_gain_db for m in measurements], dtype=np.float64)
    theory_db = np.array([m.theory_gain_db for m in measurements], dtype=np.float64)

    ax_db.barh(
        y_pos + height / 2.0,
        meas_db,
        height=height,
        color=COLOR_FILTERED,
        edgecolor="#FFFFFF",
        linewidth=0.8,
        zorder=3,
        label="Medido STM32 (dB)",
    )
    ax_db.barh(
        y_pos - height / 2.0,
        theory_db,
        height=height,
        color=COLOR_PRIMARY,
        alpha=0.85,
        edgecolor="#FFFFFF",
        linewidth=0.8,
        zorder=3,
        label="Teórico Butterworth (dB)",
    )
    ax_db.axvline(0.0, color=COLOR_TEXT, linewidth=0.9, zorder=4)
    ax_db.axvline(
        -3.0103,
        color=COLOR_CUTOFF,
        linestyle=":",
        linewidth=1.2,
        zorder=2,
        label="Referência -3,01 dB",
    )

    min_db = min(float(np.min(meas_db)), float(np.min(theory_db)))
    x_left = min(-25.0, float(np.floor((min_db - 44.0) / 10.0) * 10.0))
    for idx, (m_val, t_val) in enumerate(zip(meas_db, theory_db, strict=True)):
        anchor_x = min(m_val, t_val, -1.0) - 2.0
        txt = (
            f"{format_pt_number(m_val, 2)} dB "
            f"(teór. {format_pt_number(t_val, 2)})"
        )
        ax_db.text(
            anchor_x,
            float(y_pos[idx]),
            txt,
            ha="right",
            va="center",
            fontsize=8.1,
            color=COLOR_TEXT,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "#FFFFFF",
                "edgecolor": "none",
                "alpha": 0.85,
            },
            zorder=5,
        )

    ax_db.set_title("Ganho Medido no STM32 vs. Teórico (dB)")
    ax_db.set_yticks(y_pos)
    ax_db.set_yticklabels(labels)
    ax_db.invert_yaxis()
    ax_db.set_xlim(x_left, 8.0)
    ax_db.set_xlabel("Ganho (dB)")
    ax_db.legend(loc="upper left", fontsize=8.4)

    fig.suptitle(
        f"Eficácia do Crossover Subwoofer (fc = {fc:g} Hz) — Retenção de Graves vs. Rejeição de Agudos",
        fontsize=13.2,
        fontweight="bold",
        color=COLOR_TEXT,
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=220)
    print(f"Gráfico de potência salvo em: {out_file}")
    if show:
        plt.show()
    plt.close(fig)


def plot_validation_dashboard(
    measurements: Sequence[BodeMeasurement],
    out_file: Path,
    *,
    fs: float = DEFAULT_FS,
    fc: float = DEFAULT_FC,
    show: bool = False,
) -> None:
    """Gera dashboard 2x2 de precisao numerica, THD, fase e integridade na SRAM.

    Args:
        measurements: Sequencia de medicoes obtidas por evaluate_bode().
        out_file: Caminho de destino da imagem PNG.
        fs: Taxa de amostragem em Hz.
        fc: Frequencia de corte em Hz.
        show: Se True, exibe a janela grafica interativa do Matplotlib.

    Returns:
        None.
    """
    if not measurements:
        raise ValueError("Nenhuma medição disponível para o dashboard de validação.")

    apply_publication_style()

    labels = [_format_freq_tick_compact(m.freq_hz) for m in measurements]
    x_pos = np.arange(len(measurements), dtype=np.float64)
    mag_err = np.array([m.dft_error_db for m in measurements], dtype=np.float64)
    phase_err = np.array([m.phase_error_deg for m in measurements], dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8), constrained_layout=True)
    ax_mag, ax_ph = axes[0][0], axes[0][1]
    ax_thd, ax_tbl = axes[1][0], axes[1][1]

    for ax in (ax_mag, ax_ph, ax_thd):
        style_axes(ax)

    mag_colors = [
        COLOR_CUTOFF if abs(e) <= 0.1 else COLOR_SECONDARY for e in mag_err
    ]
    ax_mag.axhspan(-0.1, 0.1, color=COLOR_PASSBAND, alpha=0.65, zorder=0)
    ax_mag.axhline(0.0, color=COLOR_PRIMARY, linewidth=1.0, zorder=2)
    ax_mag.bar(
        x_pos,
        mag_err,
        width=0.52,
        color=mag_colors,
        edgecolor="#FFFFFF",
        linewidth=0.9,
        zorder=3,
    )
    mag_min = min(-0.5, float(np.min(mag_err)) - 0.85)
    mag_max = max(0.55, float(np.max(mag_err)) + 0.45)
    ax_mag.set_ylim(mag_min, mag_max)
    for idx, (m, err) in enumerate(zip(measurements, mag_err, strict=True)):
        va = "bottom" if err >= 0.0 else "top"
        dy = 0.06 if err >= 0.0 else -0.07
        txt = f"{format_pt_number(err, 2, signed=True)} dB"
        if m.peak_out_lsb <= 2.0 and err < -0.5:
            txt = f"{txt}\n(piso ±1 LSB)"
        ax_mag.text(
            float(x_pos[idx]),
            err + dy,
            txt,
            ha="center",
            va=va,
            fontsize=8.0,
            fontweight="bold",
            color=COLOR_TEXT,
        )
    ax_mag.set_title("(A) Erro de Magnitude (Medido − Teórico)")
    ax_mag.set_xticks(x_pos)
    ax_mag.set_xticklabels(labels)
    ax_mag.set_ylabel("Erro de ganho (dB)")

    ph_colors = [
        COLOR_CUTOFF if abs(e) <= 0.1 else COLOR_SECONDARY for e in phase_err
    ]
    ax_ph.axhspan(-0.1, 0.1, color=COLOR_PASSBAND, alpha=0.65, zorder=0)
    ax_ph.axhline(0.0, color=COLOR_PRIMARY, linewidth=1.0, zorder=2)
    ax_ph.bar(
        x_pos,
        phase_err,
        width=0.52,
        color=ph_colors,
        edgecolor="#FFFFFF",
        linewidth=0.9,
        zorder=3,
    )
    ph_min = min(-0.5, float(np.min(phase_err)) - 0.35)
    ph_max = max(0.45, float(np.max(phase_err)) + 0.35)
    ax_ph.set_ylim(ph_min, ph_max)
    for idx, err in enumerate(phase_err):
        va = "bottom" if err >= 0.0 else "top"
        dy = 0.04 if err >= 0.0 else -0.04
        ax_ph.text(
            float(x_pos[idx]),
            err + dy,
            f"{format_pt_number(err, 2, signed=True)}°",
            ha="center",
            va=va,
            fontsize=8.0,
            fontweight="bold",
            color=COLOR_TEXT,
        )
    ax_ph.set_title("(B) Erro de Fase (Medido − Teórico)")
    ax_ph.set_xticks(x_pos)
    ax_ph.set_xticklabels(labels)
    ax_ph.set_ylabel("Erro de fase (graus)")

    thd_vals = [m.thd_db for m in measurements]
    valid_thd_x = [float(x_pos[i]) for i, val in enumerate(thd_vals) if val is not None]
    valid_thd_y = [val for val in thd_vals if val is not None]
    valid_thd_colors = [
        COLOR_CUTOFF if val < -60.0 else COLOR_SECONDARY for val in valid_thd_y
    ]

    quant_floor_16bit = -(6.02 * 16.0 + 1.76)
    ax_thd.axhline(
        quant_floor_16bit,
        color=COLOR_PRIMARY,
        linestyle="--",
        linewidth=1.3,
        zorder=2,
        label=f"Piso teórico PCM 16 bits ({format_pt_number(quant_floor_16bit, 1)} dB)",
    )
    if valid_thd_y:
        ax_thd.bar(
            valid_thd_x,
            valid_thd_y,
            width=0.52,
            color=valid_thd_colors,
            edgecolor="#FFFFFF",
            linewidth=0.9,
            zorder=3,
            label="THD medida na saída filtrada",
        )
    for i, (m, val) in enumerate(zip(measurements, thd_vals, strict=True)):
        if val is None:
            ax_thd.text(
                float(x_pos[i]),
                -45.0,
                f"N = {m.samples_per_channel}\npico {m.peak_out_lsb:.0f} LSB",
                ha="center",
                va="center",
                fontsize=7.9,
                color=COLOR_MUTED,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "#F8FAFC",
                    "edgecolor": "#CBD5E1",
                },
            )
        else:
            inside_bar = val <= -60.0
            note = f"{format_pt_number(val, 1)} dB"
            if val > -60.0:
                note = f"{note}\n(pico {m.peak_out_lsb:.0f} LSB)"
            ax_thd.text(
                float(x_pos[i]),
                val + 2.2 if inside_bar else val - 2.5,
                note,
                ha="center",
                va="bottom" if inside_bar else "top",
                fontsize=7.9,
                fontweight="bold",
                color="#FFFFFF" if inside_bar else COLOR_TEXT,
                zorder=5,
            )

    ax_thd.set_title("(C) Distorção Harmônica Total (THD) vs. Piso 16 bits")
    ax_thd.set_xticks(x_pos)
    ax_thd.set_xticklabels(labels)
    ax_thd.set_ylim(-108.0, 0.0)
    ax_thd.set_ylabel("THD (dB)")
    ax_thd.legend(loc="upper right", fontsize=8.3)

    ax_tbl.axis("off")
    ax_tbl.set_title("(D) Integridade e Métricas dos Buffers na SRAM", pad=8)

    col_labels = [
        "Freq",
        "N/ch",
        "Pico Out",
        "DC (LSB)",
        "|L−R|",
        "ΔGanho",
        "ΔFase",
    ]
    rows: list[list[str]] = []
    for m in measurements:
        rows.append(
            [
                _format_freq_tick_compact(m.freq_hz),
                f"{m.samples_per_channel}",
                f"{round(m.peak_out_lsb):,}".replace(",", "."),
                f"{format_pt_number(m.dc_offset_lsb, 2, signed=True)}",
                f"{round(m.lr_max_diff_lsb)}",
                f"{format_pt_number(m.dft_error_db, 2, signed=True)} dB",
                f"{format_pt_number(m.phase_error_deg, 2, signed=True)}°",
            ]
        )

    table = ax_tbl.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.4)
    table.scale(1.0, 1.75)

    for (r_idx, _c_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.7)
        if r_idx == 0:
            cell.set_facecolor(COLOR_PRIMARY)
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        elif r_idx % 2 == 1:
            cell.set_facecolor("#FFFFFF")
            cell.set_text_props(color=COLOR_TEXT)
        else:
            cell.set_facecolor("#F8FAFC")
            cell.set_text_props(color=COLOR_TEXT)

    fig.suptitle(
        f"Validação Numérica do Firmware no STM32F407 (Butterworth {fc:g} Hz @ {fs / 1000.0:g} kHz)",
        fontsize=13.5,
        fontweight="bold",
        color=COLOR_TEXT,
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=220)
    print(f"Dashboard de validação salvo em: {out_file}")
    if show:
        plt.show()
    plt.close(fig)


def plot_dma_continuity_comparison(
    legacy_filtered: Path,
    current_filtered: Path,
    out_file: Path,
    *,
    show: bool = False,
) -> None:
    """Compara continuidade na emenda do buffer DMA entre firmware legado e atual em 80 Hz.

    Args:
        legacy_filtered: Caminho do dump filtrado legado em 80 Hz.
        current_filtered: Caminho do dump filtrado atual (48 kHz) em 80 Hz.
        out_file: Caminho de destino da imagem PNG.
        show: Se True, exibe a janela grafica interativa do Matplotlib.

    Returns:
        None.
    """
    if not legacy_filtered.exists():
        raise FileNotFoundError(f"Dump legado não encontrado: {legacy_filtered}")
    if not current_filtered.exists():
        raise FileNotFoundError(f"Dump atual não encontrado: {current_filtered}")

    apply_publication_style()

    leg_u16 = load_dump_u16(legacy_filtered)
    cur_u16 = load_dump_u16(current_filtered)

    leg_mode = _resolve_dump_mode(leg_u16, "auto", 600)
    cur_mode = _resolve_dump_mode(cur_u16, "auto", 600)

    leg_sig = extract_left_channel(leg_u16, leg_mode)
    cur_sig = extract_left_channel(cur_u16, cur_mode)

    leg_2x = np.concatenate([leg_sig, leg_sig])
    cur_2x = np.concatenate([cur_sig, cur_sig])

    n_leg = len(leg_sig)
    n_cur = len(cur_sig)
    x_leg = np.arange(len(leg_2x))
    x_cur = np.arange(len(cur_2x))

    leg_jump = abs(float(leg_sig[0] - leg_sig[-1]))
    leg_dc = float(np.mean(leg_sig))
    cur_jump = abs(float(cur_sig[0] - cur_sig[-1]))
    cur_dc = float(np.mean(cur_sig))
    cur_step_max = float(np.max(np.abs(np.diff(cur_sig))))

    fig, (ax_leg, ax_cur) = plt.subplots(
        2, 1, figsize=(11.6, 7.2), sharex=True, constrained_layout=True
    )

    for ax in (ax_leg, ax_cur):
        style_axes(ax)
        ax.axhline(0.0, color=COLOR_MUTED, linewidth=0.85, alpha=0.6)
        ax.set_ylim(-35500.0, 44500.0)
        ax.set_yticks([-30000.0, -15000.0, 0.0, 15000.0, 30000.0])

    ax_leg.axvspan(0.0, float(n_leg - 1), color=COLOR_STOPBAND, alpha=0.35, zorder=0)
    ax_leg.plot(
        x_leg,
        leg_2x,
        linewidth=2.0,
        color=COLOR_SECONDARY,
        zorder=3,
        label="Saída DMA repetida (2× buffer)",
    )
    ax_leg.axhline(
        leg_dc,
        color=COLOR_MUTED,
        linestyle=":",
        linewidth=1.2,
        label=f"Nível DC elevado ({round(leg_dc):,} LSB)".replace(",", "."),
    )
    ax_leg.axvline(n_leg, color=COLOR_FILTERED, linestyle="--", linewidth=1.3, zorder=4)
    ax_leg.annotate(
        f"Descontinuidade na emenda\nΔ = {round(leg_jump):,} LSB".replace(",", "."),
        xy=(n_leg, float(leg_2x[n_leg])),
        xytext=(n_leg + 45, 22000.0),
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_FILTERED,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "#FFFFFF",
            "edgecolor": COLOR_FILTERED,
            "linewidth": 0.9,
        },
        arrowprops={"arrowstyle": "->", "color": COLOR_FILTERED, "lw": 1.3},
        zorder=6,
    )
    ax_leg.set_title(
        "Antes (80 Hz legado) — 1ª Ordem (fc = 400 Hz), Meia-Onda Truncada sem Warm-Up",
        fontsize=10.3,
    )
    ax_leg.set_ylabel("Amplitude (int16)")
    ax_leg.legend(loc="lower right", fontsize=8.5)

    ax_cur.axvspan(0.0, float(n_cur - 1), color=COLOR_PASSBAND, alpha=0.45, zorder=0)
    ax_cur.plot(
        x_cur,
        cur_2x,
        linewidth=2.1,
        color=COLOR_PRIMARY,
        zorder=3,
        label="Saída DMA repetida (2× buffer · regime permanente)",
    )
    ax_cur.axvline(n_cur, color=COLOR_CUTOFF, linestyle="--", linewidth=1.3, zorder=4)
    ax_cur.annotate(
        f"Transição contínua na emenda\nΔ = {round(cur_jump)} LSB (passo máx. = {round(cur_step_max)} LSB)",
        xy=(n_cur, float(cur_2x[n_cur])),
        xytext=(n_cur + 45, -10000.0),
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_CUTOFF,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "#FFFFFF",
            "edgecolor": COLOR_CUTOFF,
            "linewidth": 0.9,
        },
        arrowprops={"arrowstyle": "->", "color": COLOR_CUTOFF, "lw": 1.3},
        zorder=6,
    )
    min_cur_str = f"{round(float(np.min(cur_sig))):,}".replace(",", ".")
    max_cur_str = f"{round(float(np.max(cur_sig))):,}".replace(",", ".")
    add_metrics_box(
        ax_cur,
        f"Offset DC: {format_pt_number(cur_dc, 2, signed=True)} LSB | "
        f"Excursão simétrica: [{min_cur_str}; +{max_cur_str}]",
        x=0.985,
        y=0.97,
        ha="right",
        va="top",
        fontsize=8.4,
    )
    ax_cur.set_title(
        "Depois (80 Hz @ 48 kHz) — Butterworth 2ª Ordem (fc = 100 Hz), Ciclo Completo com Warm-Up",
        fontsize=10.3,
    )
    ax_cur.set_xlabel("Índice da amostra na reprodução circular DMA (2 repetições · emenda no quadro 600)")
    ax_cur.set_ylabel("Amplitude (int16)")
    ax_cur.set_xlim(0, max(len(leg_2x), len(cur_2x)) - 1)
    ax_cur.legend(loc="upper left", fontsize=8.4)

    fig.suptitle(
        "Evolução do Firmware — Eliminação de Transitório e Salto na Emenda Circular DMA (80 Hz)",
        fontsize=13.2,
        fontweight="bold",
        color=COLOR_TEXT,
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=220)
    print(f"Comparação DMA antes/depois salva em: {out_file}")
    if show:
        plt.show()
    plt.close(fig)


def generate_report_figures(
    dumps_dir: Path,
    out_dir: Path,
    *,
    legacy_dumps_dir: Path | None = None,
    fs: float = DEFAULT_FS,
    fc: float = DEFAULT_FC,
    order: int = DEFAULT_ORDER,
    show: bool = False,
) -> list[Path]:
    """Gera todo o conjunto de figuras complementares de relatorio a partir dos dumps.

    Args:
        dumps_dir: Diretorio com os dumps atuais (48 kHz).
        out_dir: Diretorio de saida onde as imagens PNG serao gravadas.
        legacy_dumps_dir: Diretorio opcional com dumps legados para comparacao antes/depois.
        fs: Taxa de amostragem em Hz.
        fc: Frequencia de corte em Hz.
        order: Ordem do filtro Butterworth.
        show: Se True, exibe as janelas graficas interativas.

    Returns:
        Lista de caminhos dos arquivos PNG gerados com sucesso.
    """
    measurements = evaluate_bode(dumps_dir, fs=fs, fc=fc, order=order)
    if not measurements:
        raise ValueError(f"Nenhum par válido encontrado em '{dumps_dir}'.")

    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    time_grid_path = out_dir / "painel_tempo_frequencias.png"
    plot_time_grid(
        dumps_dir, measurements, time_grid_path, fs=fs, fc=fc, show=show
    )
    generated.append(time_grid_path)

    power_bars_path = out_dir / "potencia_subwoofer_barras.png"
    plot_power_bars(measurements, power_bars_path, fc=fc, show=show)
    generated.append(power_bars_path)

    dashboard_path = out_dir / "validacao_precisao_stm32.png"
    plot_validation_dashboard(
        measurements, dashboard_path, fs=fs, fc=fc, show=show
    )
    generated.append(dashboard_path)

    if legacy_dumps_dir is not None:
        legacy_80 = legacy_dumps_dir / "dump_80hz_raw_filtered.bin"
        current_80 = dumps_dir / "dump_80hz_raw_filtered.bin"
        if legacy_80.exists() and current_80.exists():
            dma_cmp_path = out_dir / "evolucao_firmware_dma.png"
            plot_dma_continuity_comparison(
                legacy_80, current_80, dma_cmp_path, show=show
            )
            generated.append(dma_cmp_path)

    return generated


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos CLI do gerador de figuras de relatorio.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Namespace com --dumps-dir, --legacy-dumps-dir, --out-dir, --fs, --fc, --order e --no-show.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Gera figuras complementares de relatório (painel temporal, potência,"
            " dashboard numérico e continuidade DMA) a partir dos dumps da RAM."
        )
    )
    parser.add_argument("--dumps-dir", type=Path, default=Path("./dumps_48khz"))
    parser.add_argument("--legacy-dumps-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("./graphs"))
    parser.add_argument("--fs", type=float, default=DEFAULT_FS)
    parser.add_argument("--fc", type=float, default=DEFAULT_FC)
    parser.add_argument("--order", type=int, default=DEFAULT_ORDER)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Executa a geracao das figuras complementares a partir da linha de comando.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Codigo de saida do processo (0 em sucesso, 1 em erro de entrada).
    """
    args = parse_args(argv)
    try:
        generated = generate_report_figures(
            args.dumps_dir,
            args.out_dir,
            legacy_dumps_dir=args.legacy_dumps_dir,
            fs=args.fs,
            fc=args.fc,
            order=args.order,
            show=not args.no_show,
        )
    except ValueError as err:
        print(f"Erro: {err}", file=sys.stderr)
        return 1

    print(f"Total de figuras de relatório geradas: {len(generated)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

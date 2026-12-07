from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

COLOR_PRIMARY = "#1B3A5C"
COLOR_FILTERED = "#D62828"
COLOR_CUTOFF = "#2A9D8F"
COLOR_SECONDARY = "#E76F51"
COLOR_TEXT = "#1E293B"
COLOR_MUTED = "#64748B"
COLOR_GRID = "#CBD5E1"
COLOR_PASSBAND = "#E6F4F1"
COLOR_STOPBAND = "#FDECEC"
COLOR_BADGE_BG = "#F8FAFC"
COLOR_BADGE_EDGE = "#CBD5E1"


def apply_publication_style() -> None:
    """Configura os parametros globais do Matplotlib com identidade visual limpa.

    Returns:
        None.
    """
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": COLOR_TEXT,
            "axes.labelsize": 10.0,
            "axes.labelweight": "normal",
            "axes.labelcolor": COLOR_TEXT,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "xtick.color": COLOR_TEXT,
            "ytick.color": COLOR_TEXT,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": COLOR_BADGE_EDGE,
            "legend.facecolor": "#FFFFFF",
            "savefig.dpi": 220,
            "savefig.facecolor": "#FFFFFF",
        }
    )


def style_axes(ax: Axes, *, minor_grid: bool = False) -> None:
    """Aplica estilo visual consistente de spines, ticks e grade a um eixo.

    Args:
        ax: Instancia de Axes do Matplotlib a estilizar.
        minor_grid: Se True, exibe grade secundaria suave alem da principal.

    Returns:
        None.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.tick_params(colors=COLOR_TEXT, which="both")
    ax.grid(
        True,
        which="major",
        linestyle="--",
        linewidth=0.7,
        color=COLOR_GRID,
        alpha=0.55,
    )
    if minor_grid:
        ax.grid(
            True,
            which="minor",
            linestyle=":",
            linewidth=0.55,
            color=COLOR_GRID,
            alpha=0.22,
        )


def format_freq_hz(val: float, _: object) -> str:
    """Formata rotulos de frequencia para eixos lineares ou logaritmicos.

    Args:
        val: Frequencia em Hz.
        _: Posicao do tick ignorada pelo Matplotlib.

    Returns:
        Texto formatado (ex.: '100', '1.6k', '12k').
    """
    if val >= 1000.0:
        return f"{val / 1000.0:g}k"
    return f"{round(val)}"


def format_pt_number(value: float, decimals: int = 2, signed: bool = False) -> str:
    """Formata numero decimal no padrao brasileiro com virgula como separador.

    Args:
        value: Valor numerico a formatar.
        decimals: Quantidade de casas decimais.
        signed: Se True, inclui sinal '+' explicito para valores nao negativos.

    Returns:
        Representacao textual com virgula decimal.
    """
    spec = f"+.{decimals}f" if signed else f".{decimals}f"
    text = format(value, spec)
    return text.replace(".", ",")


def add_metrics_box(
    ax: Axes,
    text: str,
    x: float,
    y: float,
    ha: str = "left",
    va: str = "top",
    fontsize: float = 8.6,
) -> None:
    """Desenha uma caixa arredondada informativa sobre o grafico em coordenadas do eixo.

    Args:
        ax: Instancia de Axes onde a caixa sera posicionada.
        text: Conteudo textual da caixa de metricas.
        x: Posicao horizontal normalizada (0 a 1) no sistema do eixo.
        y: Posicao vertical normalizada (0 a 1) no sistema do eixo.
        ha: Alinhamento horizontal ('left', 'center' ou 'right').
        va: Alinhamento vertical ('top', 'center' ou 'bottom').
        fontsize: Tamanho da fonte do texto.

    Returns:
        None.
    """
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=COLOR_TEXT,
        zorder=6,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": COLOR_BADGE_BG,
            "edgecolor": COLOR_BADGE_EDGE,
            "linewidth": 0.9,
            "alpha": 0.95,
        },
    )

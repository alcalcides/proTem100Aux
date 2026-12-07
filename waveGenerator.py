from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

SAMPLE_RATE = 48000
AMPLITUDE = 32767
OUTPUT_FOLDER = Path("output/waveGenerator")
OUTPUT_FILE = "audio_signal"

DEFAULT_BATCH_SIGNALS: tuple[tuple[int, bool], ...] = (
    (40, True),
    (50, True),
    (60, True),
    (80, True),
    (100, True),
    (150, True),
    (200, True),
    (300, True),
    (400, True),
    (800, True),
    (1600, True),
    (6000, True),
    (12000, True),
    (100, False),
    (12000, False),
)


def generate_signal(
    frequency: int, stereo: bool, sample_rate: int = SAMPLE_RATE
) -> list[int]:
    """Gera 1 ciclo fechado de senoide de 16 bits para o tom informado.

    Args:
        frequency: Frequencia do tom em Hz (divisora exata de sample_rate).
        stereo: True para intercalar quadros L/R identicos; False para mono.
        sample_rate: Taxa de amostragem em Hz.

    Returns:
        Lista de amostras PCM de 16 bits representadas como inteiros uint16.
    """
    if sample_rate <= 0:
        raise ValueError("A taxa de amostragem deve ser positiva.")
    if frequency <= 0 or sample_rate % frequency != 0:
        raise ValueError(
            "A frequência deve ser positiva e dividir exatamente a taxa de amostragem."
        )

    samples_per_cycle = sample_rate // frequency
    values: list[int] = []

    for i in range(samples_per_cycle):
        angle = 2.0 * math.pi * i / samples_per_cycle
        sample = round(AMPLITUDE * math.sin(angle))
        value = sample & 0xFFFF

        if stereo:
            values.extend([value, value])
        else:
            values.append(value)

    return values


def save_signal(values: Sequence[int], filename: Path) -> None:
    """Grava um vetor PCM de 16 bits em arquivo texto hexadecimal formatado em C.

    Args:
        values: Sequencia de amostras uint16 a serializar.
        filename: Caminho do arquivo de saida (.txt).

    Returns:
        None.
    """
    filename.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["{"]
    for idx in range(0, len(values), 8):
        chunk = values[idx : idx + 8]
        formatted = ", ".join(f"0x{value:04X}" for value in chunk)
        if idx + 8 < len(values):
            formatted += ","
        lines.append(formatted)
    lines.append("}")
    filename.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_signal_file(
    frequency: int, stereo: bool, sample_rate: int, output_dir: Path
) -> Path:
    """Gera o vetor de senoide, salva em disco e registra um resumo no terminal.

    Args:
        frequency: Frequencia do tom em Hz.
        stereo: True para saida estereo intercalada; False para mono.
        sample_rate: Taxa de amostragem em Hz.
        output_dir: Diretorio de destino do arquivo .txt.

    Returns:
        Caminho do arquivo .txt gerado.
    """
    mode = 1 if stereo else 0
    values = generate_signal(frequency, stereo, sample_rate=sample_rate)
    out_path = output_dir / f"{OUTPUT_FILE}_{frequency}_{mode}.txt"
    save_signal(values, out_path)
    print(
        f"Arquivo gerado: {out_path} | {frequency} Hz | "
        f"{'Stereo' if stereo else 'Mono'} | {len(values)} elementos ({len(values) * 2} bytes)"
    )
    return out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos de linha de comando do gerador de ondas.

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Namespace com frequencia, modo, taxa de amostragem, diretorio e flag --all.
    """
    parser = argparse.ArgumentParser(
        description="Gera vetores hexadecimais de senoide de 16 bits para STM32."
    )
    parser.add_argument("--freq", type=int, default=None, help="Frequência do tom (Hz)")
    parser.add_argument(
        "--mode",
        type=int,
        choices=(0, 1),
        default=None,
        help="Modo do sinal: 1=stereo, 0=mono",
    )
    parser.add_argument(
        "--fs",
        type=int,
        default=SAMPLE_RATE,
        help=f"Taxa de amostragem em Hz (padrão: {SAMPLE_RATE})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_FOLDER,
        help=f"Diretório de saída (padrão: {OUTPUT_FOLDER})",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Gera toda a grade padrão de tons em 48 kHz",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Executa o fluxo principal do gerador (em lote, por CLI ou interativo).

    Args:
        argv: Lista opcional de argumentos CLI; None utiliza sys.argv.

    Returns:
        Codigo de saida do processo (0 em sucesso, 1 em erro de entrada).
    """
    args = parse_args(argv)

    try:
        if args.all:
            for frequency, stereo in DEFAULT_BATCH_SIGNALS:
                write_signal_file(frequency, stereo, args.fs, args.output_dir)
            return 0

        if args.freq is not None:
            mode = 1 if args.mode is None else args.mode
            write_signal_file(args.freq, mode == 1, args.fs, args.output_dir)
            return 0

        if args.mode is not None:
            raise ValueError("Informe --freq ao especificar --mode.")

        frequency = int(input("Frequência (Hz): "))
        mode = int(input("Modo (1=stereo, 0=mono): "))
        if mode not in (0, 1):
            raise ValueError("O modo deve ser 1 (stereo) ou 0 (mono).")
        write_signal_file(frequency, mode == 1, args.fs, args.output_dir)
        return 0
    except ValueError as error:
        print(f"Erro: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

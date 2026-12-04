import math
import sys

SAMPLE_RATE = 96000
AMPLITUDE = 32767
OUTPUT_FOLDER = "output/waveGenerator/"
OUTPUT_FILE = "audio_signal"


def generate_signal(frequency, stereo):
    if frequency <= 0 or SAMPLE_RATE % frequency != 0:
        raise ValueError(
            "A frequência deve ser positiva e dividir "
            "exatamente a taxa de amostragem."
        )

    samples_per_cycle = SAMPLE_RATE // frequency

    values = []

    for i in range(samples_per_cycle):
        angle = 2 * math.pi * i / samples_per_cycle

        # Amostra senoidal com amplitude de 16 bits
        sample = round(AMPLITUDE * math.sin(angle))

        # Conversão para complemento de dois (uint16_t)
        value = sample & 0xFFFF

        if stereo:
            values.extend([value, value])
        else:
            values.append(value)

    return values


def save_signal(values, filename):
    with open(filename, "w", encoding="utf-8") as file:
        file.write("{\n")

        for i, value in enumerate(values):
            file.write(f"0x{value:04X}")

            if i < len(values) - 1:
                file.write(", ")

            # Quebra de linha a cada 8 valores
            if (i + 1) % 8 == 0:
                file.write("\n")

        if len(values) % 8 != 0:
            file.write("\n")

        file.write("}\n")


def main():
    try:
        frequency = int(input("Frequência (Hz): "))
        mode = int(input("Modo (1=stereo, 0=mono): "))

        if mode not in (0, 1):
            raise ValueError("O modo deve ser 1 (stereo) ou 0 (mono).")

        values = generate_signal(frequency, mode == 1)

        save_signal(values, f"{OUTPUT_FOLDER}{OUTPUT_FILE}_{frequency}_{mode}.txt")

        print(f"\nArquivo gerado: {OUTPUT_FILE}")
        print(f"Frequência: {frequency} Hz")
        print(f"Modo: {'Stereo' if mode else 'Mono'}")
        print(f"Quantidade de elementos: {len(values)}")
        print(f"Tamanho: {len(values) * 2} bytes")

    except ValueError as error:
        print(f"Erro: {error}")


if __name__ == "__main__":
    main()

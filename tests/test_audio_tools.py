from __future__ import annotations

import math
import re
import struct
import sys
from pathlib import Path
from typing import Protocol

import matplotlib
import numpy as np
import pytest
from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

matplotlib.use("Agg")


class DetectModeFn(Protocol):
    def __call__(self, u16: NDArray[np.uint16], requested_mode: str) -> str: ...


def simulate_butterworth_2nd_100hz_48khz(
    mono_samples: NDArray[np.float64],
) -> NDArray[np.float64]:
    fs = 48000.0
    fc = 100.0
    q = 1.0 / math.sqrt(2.0)
    k = math.tan(math.pi * fc / fs)
    norm = 1.0 / (1.0 + k / q + k * k)
    b0 = k * k * norm
    b1 = 2.0 * b0
    b2 = b0
    a1 = 2.0 * (k * k - 1.0) * norm
    a2 = (1.0 - k / q + k * k) * norm

    n = len(mono_samples)
    warmup_cycles = max(1, (2400 + n - 1) // n)
    z1 = 0.0
    z2 = 0.0

    for _ in range(warmup_cycles):
        for x in mono_samples:
            y = b0 * float(x) + z1
            z1 = b1 * float(x) - a1 * y + z2
            z2 = b2 * float(x) - a2 * y

    out = np.empty(n, dtype=np.float64)
    for idx, x in enumerate(mono_samples):
        y = b0 * float(x) + z1
        z1 = b1 * float(x) - a1 * y + z2
        z2 = b2 * float(x) - a2 * y
        clamped = max(-32768, min(32767, round(y)))
        out[idx] = float(clamped)
    return out


def write_stereo_bin(path: Path, mono_samples: NDArray[np.float64]) -> None:
    i16 = mono_samples.astype(np.int16)
    interleaved = np.repeat(i16, 2)
    path.write_bytes(interleaved.astype("<i2").tobytes())


def test_wave_generator_generates_exact_48khz_sine_values() -> None:
    import waveGenerator

    stereo_vals = waveGenerator.generate_signal(100, stereo=True, sample_rate=48000)
    mono_vals = waveGenerator.generate_signal(100, stereo=False, sample_rate=48000)

    assert len(stereo_vals) == 960
    assert len(mono_vals) == 480
    for idx in range(480):
        expected = round(32767 * math.sin(2.0 * math.pi * idx / 480)) & 0xFFFF
        assert mono_vals[idx] == expected
        assert stereo_vals[2 * idx] == expected
        assert stereo_vals[2 * idx + 1] == expected


@pytest.mark.parametrize(
    ("freq", "sample_rate"),
    [
        (0, 48000),
        (-100, 48000),
        (441, 48000),
        (100, 0),
    ],
)
def test_wave_generator_rejects_invalid_inputs(freq: int, sample_rate: int) -> None:
    import waveGenerator

    with pytest.raises(ValueError):
        waveGenerator.generate_signal(freq, stereo=True, sample_rate=sample_rate)


def test_generated_wave_files_match_firmware_c_arrays() -> None:
    import waveGenerator

    c_path = (
        REPO_ROOT.parent
        / "proTem100/STM32CubeIDE/Application/User/Core/audio_signals.c"
    )
    c_arrays: dict[str, list[int]] = {}
    if c_path.exists():
        c_text = c_path.read_text(encoding="utf-8")
        for match in re.finditer(
            r"const\s+uint16_t\s+(\w+)\[[^\]]+\]\s*=\s*\{([^}]+)\}",
            c_text,
            re.DOTALL,
        ):
            c_arrays[match.group(1)] = [
                int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]+", match.group(2))
            ]

    for freq, stereo in waveGenerator.DEFAULT_BATCH_SIGNALS:
        mode = 1 if stereo else 0
        txt_path = REPO_ROOT / f"output/waveGenerator/audio_signal_{freq}_{mode}.txt"
        assert txt_path.exists()
        actual = [
            int(tok, 16)
            for tok in re.findall(
                r"0x[0-9a-fA-F]+", txt_path.read_text(encoding="utf-8")
            )
        ]
        expected = waveGenerator.generate_signal(freq, stereo=stereo, sample_rate=48000)
        assert actual == expected
        if c_arrays:
            c_name = (
                f"audio_tone_{freq}hz_flash"
                if stereo
                else f"audio_tone_{freq}hz_mono_flash"
            )
            assert actual == c_arrays[c_name]


@pytest.mark.parametrize(
    "module_name",
    [
        "comparar_audio",
        "plot_dump",
        "plot_hex_signal",
        "createAllGraphsFFT",
        "plot_bode",
    ],
)
def test_detect_mode_distinguishes_stereo_and_mono_with_leading_zeros(
    module_name: str,
) -> None:
    mod = __import__(module_name)
    detect_fn: DetectModeFn = mod.detect_mode

    stereo_u16 = np.array([100, 100, 200, 200], dtype=np.uint16)
    mono_leading_zeros = np.array([0, 0, 100, 200], dtype=np.uint16)
    mono_distinct = np.array([0, 591, 1411, 1966], dtype=np.uint16)

    assert detect_fn(stereo_u16, "auto") == "stereo"
    assert detect_fn(mono_leading_zeros, "auto") == "mono"
    assert detect_fn(mono_distinct, "auto") == "mono"
    assert detect_fn(stereo_u16, "mono") == "mono"
    assert detect_fn(mono_distinct, "stereo") == "stereo"


def test_comparar_audio_preserves_relative_attenuation_at_200hz() -> None:
    import comparar_audio

    n_samples = 240
    ref = np.round(32767.0 * np.sin(2.0 * math.pi * np.arange(n_samples) / n_samples))
    filtered = simulate_butterworth_2nd_100hz_48khz(ref)

    freqs_ref, db_ref, peak_ref = comparar_audio.compute_spectrum_db(ref, 48000.0)
    freqs_out, db_out, _ = comparar_audio.compute_spectrum_db(
        filtered, 48000.0, ref_peak=peak_ref
    )

    idx_ref = int(np.argmin(np.abs(freqs_ref - 200.0)))
    idx_out = int(np.argmin(np.abs(freqs_out - 200.0)))
    assert abs(float(db_ref[idx_ref])) < 0.01
    assert abs(float(db_out[idx_out]) - (-12.305)) < 0.05


def test_plot_bode_matches_butterworth_across_13_frequencies_and_writes_png(
    tmp_path: Path,
) -> None:
    import plot_bode

    dumps_dir = tmp_path / "dumps"
    dumps_dir.mkdir()
    freqs = [40, 50, 60, 80, 100, 150, 200, 300, 400, 800, 1600, 6000, 12000]

    for freq in freqs:
        n_samples = 48000 // freq
        bypass = np.round(
            32767.0 * np.sin(2.0 * math.pi * np.arange(n_samples) / n_samples)
        )
        filtered = simulate_butterworth_2nd_100hz_48khz(bypass)
        write_stereo_bin(dumps_dir / f"dump_{freq}hz_raw_bypass.bin", bypass)
        write_stereo_bin(dumps_dir / f"dump_{freq}hz_raw_filtered.bin", filtered)

    measurements = plot_bode.evaluate_bode(dumps_dir, fs=48000.0, fc=100.0, order=2)
    assert [int(m.freq_hz) for m in measurements] == freqs

    by_freq = {int(m.freq_hz): m for m in measurements}
    for freq in freqs:
        if freq <= 1600:
            assert abs(by_freq[freq].dft_error_db) < 0.05
    assert abs(by_freq[100].dft_gain_db - (-3.01)) < 0.05
    assert abs(by_freq[200].dft_gain_db - (-12.31)) < 0.05

    out_png = tmp_path / "graphs/bode.png"
    plot_bode.plot_bode(measurements, out_file=out_png, fs=48000.0, fc=100.0, order=2)
    assert out_png.exists()
    assert out_png.stat().st_size > 1000


def test_plot_bode_skips_truncated_dump_without_crashing(tmp_path: Path) -> None:
    import plot_bode

    dumps_dir = tmp_path / "dumps"
    dumps_dir.mkdir()

    n_100 = 480
    bypass_100 = np.round(32767.0 * np.sin(2.0 * math.pi * np.arange(n_100) / n_100))
    filtered_100 = simulate_butterworth_2nd_100hz_48khz(bypass_100)
    write_stereo_bin(dumps_dir / "dump_100hz_raw_bypass.bin", bypass_100)
    write_stereo_bin(dumps_dir / "dump_100hz_raw_filtered.bin", filtered_100)

    truncated_80 = np.zeros(400, dtype=np.float64)
    write_stereo_bin(dumps_dir / "dump_80hz_raw_bypass.bin", truncated_80)
    write_stereo_bin(dumps_dir / "dump_80hz_raw_filtered.bin", truncated_80)

    measurements = plot_bode.evaluate_bode(dumps_dir, fs=48000.0, fc=100.0, order=2)
    assert [int(m.freq_hz) for m in measurements] == [100]


def test_create_all_graphs_fft_and_plot_dump_end_to_end(tmp_path: Path) -> None:
    import createAllGraphsFFT
    import plot_dump
    import waveGenerator

    n_samples = 240
    bypass = np.round(
        32767.0 * np.sin(2.0 * math.pi * np.arange(n_samples) / n_samples)
    )
    filtered = simulate_butterworth_2nd_100hz_48khz(bypass)

    dump_path = tmp_path / "dump_200hz_raw_filtered.bin"
    write_stereo_bin(dump_path, filtered)

    ref_path = tmp_path / "audio_signal_200_1.txt"
    vals = waveGenerator.generate_signal(200, stereo=True, sample_rate=48000)
    waveGenerator.save_signal(vals, ref_path)

    fft_png = tmp_path / "fft_200hz.png"
    createAllGraphsFFT.generate_graph(
        dump_file=dump_path,
        ref_file=ref_path,
        out_file=fft_png,
        fs=48000.0,
        all_samples=True,
        show=False,
    )
    assert fft_png.exists()
    assert fft_png.stat().st_size > 1000

    dump_png = tmp_path / "dump_200hz.png"
    rc = plot_dump.main(
        [
            str(dump_path),
            "--fs",
            "48000",
            "--fc",
            "100",
            "-o",
            str(dump_png),
            "--no-show",
        ]
    )
    assert rc == 0
    assert dump_png.exists()
    assert dump_png.stat().st_size > 1000

    raw_bytes = dump_path.read_bytes()
    assert len(struct.unpack(f"<{len(raw_bytes) // 2}h", raw_bytes)) == 480


def write_mono_bin(path: Path, mono_samples: NDArray[np.float64]) -> None:
    i16 = mono_samples.astype(np.int16)
    path.write_bytes(i16.astype("<i2").tobytes())


def test_plot_bode_and_batch_fft_handle_stm32_expanded_mono_dumps(
    tmp_path: Path,
) -> None:
    import comparar_audio
    import createAllGraphsFFT
    import plot_bode
    import waveGenerator

    expanded_dir = tmp_path / "expanded_dumps"
    expanded_dir.mkdir()
    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()
    graphs_dir = tmp_path / "graphs"

    bypass_100 = np.round(32767.0 * np.sin(2.0 * math.pi * np.arange(480) / 480))
    filtered_100 = simulate_butterworth_2nd_100hz_48khz(bypass_100)
    write_stereo_bin(expanded_dir / "dump_100hz_mono_raw_bypass.bin", bypass_100)
    write_stereo_bin(expanded_dir / "dump_100hz_mono_raw_filtered.bin", filtered_100)

    bypass_12k = np.round(32767.0 * np.sin(2.0 * math.pi * np.arange(4) / 4))
    filtered_12k_zeros = np.zeros(4, dtype=np.float64)
    write_stereo_bin(expanded_dir / "dump_12000hz_mono_raw_bypass.bin", bypass_12k)
    write_stereo_bin(
        expanded_dir / "dump_12000hz_mono_raw_filtered.bin", filtered_12k_zeros
    )

    measurements = plot_bode.evaluate_bode(
        expanded_dir, fs=48000.0, fc=100.0, order=2
    )
    assert [(int(m.freq_hz), m.mode) for m in measurements] == [
        (100, "mono"),
        (12000, "mono"),
    ]
    assert measurements[0].samples_per_channel == 480
    assert abs(measurements[0].dft_gain_db - (-3.01)) < 0.05
    assert measurements[1].samples_per_channel == 4
    assert measurements[1].dft_gain_db < -80.0

    legacy_dir = tmp_path / "legacy_dumps"
    legacy_dir.mkdir()
    write_mono_bin(legacy_dir / "dump_100hz_mono_raw_bypass.bin", bypass_100)
    write_mono_bin(legacy_dir / "dump_100hz_mono_raw_filtered.bin", filtered_100)
    write_mono_bin(legacy_dir / "dump_12000hz_mono_raw_bypass.bin", bypass_12k)
    write_mono_bin(
        legacy_dir / "dump_12000hz_mono_raw_filtered.bin", filtered_12k_zeros
    )

    legacy_measurements = plot_bode.evaluate_bode(
        legacy_dir, fs=48000.0, fc=100.0, order=2
    )
    assert [(int(m.freq_hz), m.mode) for m in legacy_measurements] == [
        (100, "mono"),
        (12000, "mono"),
    ]
    assert legacy_measurements[0].samples_per_channel == 480
    assert abs(legacy_measurements[0].dft_gain_db - (-3.01)) < 0.05
    assert legacy_measurements[1].samples_per_channel == 4

    for freq in (100, 12000):
        vals = waveGenerator.generate_signal(freq, stereo=False, sample_rate=48000)
        waveGenerator.save_signal(vals, refs_dir / f"audio_signal_{freq}_0.txt")

    rc_fft = createAllGraphsFFT.main(
        [
            "--dumps-dir",
            str(expanded_dir),
            "--refs-dir",
            str(refs_dir),
            "--out-dir",
            str(graphs_dir),
            "--fs",
            "48000",
            "--all-samples",
        ]
    )
    assert rc_fft == 0
    assert (graphs_dir / "100hz_mono_filtered_espectro.png").exists()
    assert (graphs_dir / "12000hz_mono_filtered_espectro.png").exists()

    cmp_png = tmp_path / "cmp_100_mono.png"
    rc_cmp = comparar_audio.main(
        [
            str(expanded_dir / "dump_100hz_mono_raw_filtered.bin"),
            str(refs_dir / "audio_signal_100_0.txt"),
            "--mode",
            "auto",
            "--fs",
            "48000",
            "--all-samples",
            "-o",
            str(cmp_png),
            "--no-show",
        ]
    )
    assert rc_cmp == 0
    assert cmp_png.exists()


def test_plot_bode_measures_phase_thd_and_power_ratio(tmp_path: Path) -> None:
    import plot_bode

    dumps_dir = tmp_path / "dumps"
    dumps_dir.mkdir()
    freqs = [40, 50, 60, 80, 100, 150, 200, 300, 400, 800, 1600, 6000, 12000]

    for freq in freqs:
        n_samples = 48000 // freq
        bypass = np.round(
            32767.0 * np.sin(2.0 * math.pi * np.arange(n_samples) / n_samples)
        )
        filtered = simulate_butterworth_2nd_100hz_48khz(bypass)
        write_stereo_bin(dumps_dir / f"dump_{freq}hz_raw_bypass.bin", bypass)
        write_stereo_bin(dumps_dir / f"dump_{freq}hz_raw_filtered.bin", filtered)

    measurements = plot_bode.evaluate_bode(dumps_dir, fs=48000.0, fc=100.0, order=2)
    by_freq = {round(m.freq_hz): m for m in measurements}

    assert abs(by_freq[100].phase_deg - (-90.0)) < 0.2
    for freq in freqs:
        if freq <= 1600:
            assert abs(by_freq[freq].phase_error_deg) < 0.2
    thd_100 = by_freq[100].thd_db
    assert thd_100 is not None
    assert thd_100 < -80.0
    assert by_freq[12000].thd_db is None
    assert abs(by_freq[100].power_ratio_pct - 50.0) < 0.6


def test_plot_report_figures_generates_all_pngs(tmp_path: Path) -> None:
    import plot_report_figures

    dumps_dir = tmp_path / "dumps"
    dumps_dir.mkdir()
    for freq in (50, 80, 100, 150, 6000, 12000):
        n_samples = 48000 // freq
        bypass = np.round(
            32767.0 * np.sin(2.0 * math.pi * np.arange(n_samples) / n_samples)
        )
        filtered = simulate_butterworth_2nd_100hz_48khz(bypass)
        write_stereo_bin(dumps_dir / f"dump_{freq}hz_raw_bypass.bin", bypass)
        write_stereo_bin(dumps_dir / f"dump_{freq}hz_raw_filtered.bin", filtered)

    out_no_legacy = tmp_path / "graphs_no_legacy"
    rc_1 = plot_report_figures.main(
        ["--dumps-dir", str(dumps_dir), "--out-dir", str(out_no_legacy), "--no-show"]
    )
    assert rc_1 == 0
    for name in (
        "painel_tempo_frequencias.png",
        "potencia_subwoofer_barras.png",
        "validacao_precisao_stm32.png",
    ):
        png_path = out_no_legacy / name
        assert png_path.exists()
        assert png_path.stat().st_size > 1000
    assert not (out_no_legacy / "evolucao_firmware_dma.png").exists()

    legacy_dir = tmp_path / "legacy_dumps"
    legacy_dir.mkdir()
    legacy_80 = np.round(32767.0 * np.sin(math.pi * np.arange(600) / 600))
    write_stereo_bin(legacy_dir / "dump_80hz_raw_filtered.bin", legacy_80)

    out_with_legacy = tmp_path / "graphs_with_legacy"
    rc_2 = plot_report_figures.main(
        [
            "--dumps-dir",
            str(dumps_dir),
            "--legacy-dumps-dir",
            str(legacy_dir),
            "--out-dir",
            str(out_with_legacy),
            "--no-show",
        ]
    )
    assert rc_2 == 0
    for name in (
        "painel_tempo_frequencias.png",
        "potencia_subwoofer_barras.png",
        "validacao_precisao_stm32.png",
        "evolucao_firmware_dma.png",
    ):
        png_path = out_with_legacy / name
        assert png_path.exists()
        assert png_path.stat().st_size > 1000


def test_real_48khz_dumps_integrity() -> None:
    import plot_bode

    real_dir = REPO_ROOT / "dumps_48khz"
    measurements = plot_bode.evaluate_bode(real_dir, fs=48000.0, fc=100.0, order=2)
    assert [round(m.freq_hz) for m in measurements] == [50, 80, 100, 150, 6000, 12000]
    for m in measurements:
        if m.freq_hz <= 6000.0:
            assert abs(m.dft_error_db) < 0.1
        if m.freq_hz <= 150.0:
            assert abs(m.phase_error_deg) < 0.1
        assert m.lr_max_diff_lsb == 0.0

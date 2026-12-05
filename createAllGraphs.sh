#!/bin/bash

py comparar_audio.py \
    ./dumps/dump_100hz_raw_bypass.bin \
    ./output/waveGenerator/audio_signal_100_1.txt \
    -o ./graphs/fr/100hz_bypass.png \
    --mode stereo --all-samples --no-show


py comparar_audio.py \
    ./dumps/dump_100hz_raw_filtered.bin \
    ./output/waveGenerator/audio_signal_100_1.txt \
    -o ./graphs/fr/100hz_filtered.png \
    --mode stereo --all-samples --no-show

py comparar_audio.py \
    ./dumps/dump_200hz_raw_bypass.bin \
    ./output/waveGenerator/audio_signal_200_1.txt \
    -o ./graphs/fr/200hz_bypass.png \
    --mode stereo --all-samples --no-show


py comparar_audio.py \
    ./dumps/dump_200hz_raw_filtered.bin \
    ./output/waveGenerator/audio_signal_200_1.txt \
    -o ./graphs/fr/200hz_filtered.png \
    --mode stereo --all-samples --no-show

py comparar_audio.py \
    ./dumps/dump_400hz_raw_bypass.bin \
    ./output/waveGenerator/audio_signal_400_1.txt \
    -o ./graphs/fr/400hz_bypass.png \
    --mode stereo --all-samples --no-show


py comparar_audio.py \
    ./dumps/dump_400hz_raw_filtered.bin \
    ./output/waveGenerator/audio_signal_400_1.txt \
    -o ./graphs/fr/400hz_filtered.png \
    --mode stereo --all-samples --no-show

py comparar_audio.py \
    ./dumps/dump_800hz_raw_bypass.bin \
    ./output/waveGenerator/audio_signal_800_1.txt \
    -o ./graphs/fr/800hz_bypass.png \
    --mode stereo --all-samples --no-show


py comparar_audio.py \
    ./dumps/dump_800hz_raw_filtered.bin \
    ./output/waveGenerator/audio_signal_800_1.txt \
    -o ./graphs/fr/800hz_filtered.png \
    --mode stereo --all-samples --no-show

py comparar_audio.py \
    ./dumps/dump_1600hz_raw_bypass.bin \
    ./output/waveGenerator/audio_signal_1600_1.txt \
    -o ./graphs/fr/1600hz_bypass.png \
    --mode stereo --all-samples --no-show


py comparar_audio.py \
    ./dumps/dump_1600hz_raw_filtered.bin \
    ./output/waveGenerator/audio_signal_1600_1.txt \
    -o ./graphs/fr/1600hz_filtered.png \
    --mode stereo --all-samples --no-show

py comparar_audio.py \
    ./dumps/dump_6000hz_raw_bypass.bin \
    ./output/waveGenerator/audio_signal_6000_1.txt \
    -o ./graphs/fr/6000hz_bypass.png \
    --mode stereo --all-samples --no-show


py comparar_audio.py \
    ./dumps/dump_6000hz_raw_filtered.bin \
    ./output/waveGenerator/audio_signal_6000_1.txt \
    -o ./graphs/fr/6000hz_filtered.png \
    --mode stereo --all-samples --no-show

py comparar_audio.py \
    ./dumps/dump_12000hz_raw_bypass.bin \
    ./output/waveGenerator/audio_signal_12000_1.txt \
    -o ./graphs/fr/12000hz_bypass.png \
    --mode stereo --all-samples --no-show


py comparar_audio.py \
    ./dumps/dump_12000hz_raw_filtered.bin \
    ./output/waveGenerator/audio_signal_12000_1.txt \
    -o ./graphs/fr/12000hz_filtered.png \
    --mode stereo --all-samples --no-show

py comparar_audio.py \
    ./dumps/dump_12000hz_mono_raw_bypass.bin \
    ./output/waveGenerator/audio_signal_12000_0.txt \
    -o ./graphs/fr/12000hz_mono_bypass.png \
    --mode mono --all-samples --no-show


py comparar_audio.py \
    ./dumps/dump_12000hz_mono_raw_filtered.bin \
    ./output/waveGenerator/audio_signal_12000_0.txt \
    -o ./graphs/fr/12000hz_mono_filtered.png \
    --mode mono --all-samples --no-show

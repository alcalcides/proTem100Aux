#!/bin/bash

py comparar_audio.py \
    ./dumps/dump_100hz_raw_bypass.bin \
    ./output/waveGenerator/audio_signal_100_1.txt \
    -o ./graphs/100hz_bypass.png \
    --mode stereo --all-samples --no-show \


py comparar_audio.py \
    ./dumps/dump_100hz_raw_filtered.bin \
    ./output/waveGenerator/audio_signal_100_1.txt \
    -o ./graphs/100hz_filtered.png \
    --mode stereo --all-samples --no-show \

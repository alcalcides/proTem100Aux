# Exporta exatamente o trecho ativo de audioBuffer da SRAM do STM32 para um arquivo binario .bin.
# Entrada ($arg0): caminho do arquivo de saida (ex.: dumps/dump_100hz_raw_bypass.bin); le os simbolos globais activeAudioLength e audioBuffer.
# Saida: arquivo binario contendo activeAudioLength * 2 bytes (PCM int16 little-endian).
define dump_audio
  if $argc != 1
    printf "Usage: dump_audio <output_file.bin>\n"
  else
    if activeAudioLength == 0
      printf "Error: activeAudioLength is 0\n"
    else
      dump binary memory $arg0 audioBuffer ((uint16_t *)audioBuffer + activeAudioLength)
      printf "Dumped %u half-words (%u bytes).\n", activeAudioLength, activeAudioLength * 2
    end
  end
end

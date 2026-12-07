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

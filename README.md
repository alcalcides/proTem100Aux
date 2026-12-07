# proTem100Aux

Ferramentas auxiliares em Python, Bash e GDB para geração de sinais de teste, extração automatizada de buffers da RAM do STM32 e validação gráfica (tempo, espectro FFT, diagrama de Bode com magnitude e fase e painéis comparativos) do firmware **[proTem100](https://github.com/alcalcides/proTem100)**.

---

## Arquivos principais

| Arquivo | Função |
|---|---|
| `waveGenerator.py` | Gera vetores senoidais hexadecimais de 16 bits (1 ciclo exato @ `48 kHz`) em `output/waveGenerator/` |
| `dump_ram.gdb` | Define o comando `dump_audio <arquivo.bin>` para o Console GDB da STM32CubeIDE usando os símbolos globais `audioBuffer` e `activeAudioLength` |
| `plot_style.py` | Identidade visual compartilhada (paleta, formatação numérica, spines e caixas de métricas) usada pelos geradores gráficos |
| `comparar_audio.py` | Compara dump `.bin` da RAM contra o sinal de referência `.txt` no tempo e no espectro relativo à entrada |
| `plot_dump.py` | Plota forma de onda e espectro em dBFS de um dump `.bin` isolado (mono ou estéreo) |
| `plot_hex_signal.py` | Visualiza um arquivo hexadecimal `.txt` no domínio do tempo e no espectro |
| `createAllGraphsFFT.py` | Gera gráficos em lote (tempo + FFT janelada com zoom adaptativo) para a grade padrão de 15 sinais em `48 kHz` |
| `plot_bode.py` | Calcula ganho (DFT e RMS AC), fase e THD sobre pares `bypass`/`filtered` e gera o diagrama de Bode (Magnitude + Fase) contra o Butterworth teórico |
| `plot_report_figures.py` | Gera figuras complementares de relatório (painel temporal `2×3`, potência sonora transmitida, dashboard numérico/THD/SRAM e comparação circular DMA) |
| `createAllGraphs.sh` | Script portátil (`bash` + `python3`) para gerar comparação, espectros FFT, Bode e figuras de relatório em lote |

---

## Uso rápido

1. **Gerar toda a grade de tons a 48 kHz** (`40 Hz` a `12 kHz` estéreo + `100 Hz` e `12 kHz` mono):

```bash
python3 waveGenerator.py --all
```

2. **Extrair `audioBuffer` da RAM durante o Debug na STM32CubeIDE** (no Console GDB):

```gdb
source /caminho/para/proTem100Aux/dump_ram.gdb
dump_audio dumps_48khz/dump_100hz_raw_bypass.bin
```

*(Após alternar o botão `B1` no hardware e pausar novamente, repita para `dump_100hz_raw_filtered.bin`. Os símbolos `audioBuffer`, `activeAudioLength` e `isFilterEnabled` têm visibilidade global no GDB em qualquer ponto de parada.)*

3. **Gerar espectros FFT, diagrama de Bode (Magnitude + Fase) e figuras complementares:**

```bash
bash createAllGraphs.sh ./dumps_48khz
python3 plot_bode.py --dumps-dir ./dumps_48khz -o ./graphs/bode.png --no-show
python3 createAllGraphsFFT.py --dumps-dir ./dumps_48khz --out-dir ./graphs --all-samples
python3 plot_report_figures.py --dumps-dir ./dumps_48khz --legacy-dumps-dir ./dumps --out-dir ./graphs --no-show
```

*(Os scripts `plot_bode.py`, `createAllGraphsFFT.py`, `plot_report_figures.py` e `createAllGraphs.sh` detectam automaticamente dumps de faixas mono expandidas em L/R pelo STM32 mantendo o rótulo `mono`, sem perder compatibilidade com dumps mono legados sem expansão.)*

4. **Executar os testes automatizados:**

```bash
pytest -v tests/
```

---

## Repositório relacionado

- Firmware STM32F407 Discovery + CS43L22: https://github.com/alcalcides/proTem100

# DACAN 0.43.5

The Linux x86-64 SM75 release uses a single executable for Haswell-class AVX2 and CPUs with the supported AVX-512 instruction sets. The engine selects the available kernels at startup. Set `DACAN_FORCE_ISA=avx2` to choose AVX2 explicitly. [Download the engine and verify the checksum](https://github.com/tirex999/DACAN/releases/tag/v0.43.5).

Один исполняемый файл для Linux x86-64 и NVIDIA SM75 выбирает поддерживаемые CPU-ядра на машинах с AVX2 и AVX-512. Для явного выбора AVX2 задайте `DACAN_FORCE_ISA=avx2`. [Скачать движок и посмотреть результаты проверки](https://github.com/tirex999/DACAN/releases/tag/v0.43.5).

# DACAN benchmarks / Замеры DACAN

[English project README](../README.md#measured-performance) · [Русская главная](../README.ru.md#замеры-скорости)

| Dataset / Набор | What it measures / Что измерено |
|---|---|
| **[Ice Lake: builds / сборки, 3 Dec](ice-lake-0.49/builds-2026-12-03.csv)** | 0.43.3 vs first and corrected 0.49: 71 cold requests, 48/56/64 physical cores, two 22 GiB RTX 2080 Ti GPUs. Сравнение сборок и ширины CPU-пула; для декода отдельный запрос. |
| **[Ice Lake: VM load / нагрузка ВМ, 4 Dec](ice-lake-0.49/coexistence-2026-12-04.csv)** | Installed 0.49, 14 cold requests. Shared vs separate physical cores, light vs busy VM; includes the repeat taken during generation. Штатный движок, сравнение раскладок и фактической загрузки ВМ, включая перепроверку фазы декода. |
| [X99 DDR3: inputs, outputs, timing](long-context/reference-results.csv) · [Swift on X99](long-context/x99-ddr3-swift-2026-11-30.csv) | Two RTX 2080 Ti cards on older CPUs. Это другие стенды, версии и модели. [Клиент и методика](long-context/README.ru.md). |
| Mixed GPUs · [EN](mixed-gpu/README.md) / [RU](mixed-gpu/README.ru.md) | Five GPU/RAM profiles with RTX 4090, RTX 5080 and CMP cards; includes answer checks. Пять конфигураций на одинаковых заданиях. |
| Blackwell · [EN](mixed-gpu/blackwell-sm120/README.md) / [RU](mixed-gpu/blackwell-sm120/README.ru.md) | Single 5080 and 4090 + 5080; compare the named modes, not just the card names. Замеры зависят от режима и длины запроса. |
| [Single RTX 4090 contributor report / независимый отчёт](https://github.com/tirex999/DACAN/issues/2) | Swift 1.5, 24 GB card. The report identifies the engine version but not its executable hash. |
| One-hour decode investigation on X99 · [EN](https://github.com/tirex999/DACAN/blob/f815fba3e9d1d67b8f8f526e8c2ec3385e86be61/benchmarks/decode/2026-12-01-two-2080-ti/README.md) / [RU](https://github.com/tirex999/DACAN/blob/f815fba3e9d1d67b8f8f526e8c2ec3385e86be61/benchmarks/decode/2026-12-01-two-2080-ti/README.ru.md) | Long responses, DDR3 channel throttling and repeat controls. Исторический отчёт из [PR #9](https://github.com/tirex999/DACAN/pull/9), ссылки закреплены за коммитом. |

### Reading the 0.49 data

Both CSVs use **one row per request**, not one row per hardware peak. `prefill_tok_s` and `decode_tok_s` are native rates for different phases. For decode comparisons, select rows whose measured phase is `decode` and match both input and output lengths. A ten-token marker response after 500K is a correctness check, not a sustained decode benchmark.

- **3 Dec:** `configuration` preserves the run label. Stock is 0.43.3, first/corrected are different builds of 0.49. `common` is the comparison profile, `wide` extends CPU participation, `guard` restores the earlier limit and `avx2` forces the fallback. The main README uses the four matched 64-core configurations. For the 8K table, select `measured_phase=prefill` and `server_path=dedicated HTTP`: each entry is the median of those two reads. The CSV retains an additional live control, which was not part of that pair. Each 500K cell has one complete read. Blank summary cells in earlier reports are not zero-speed results.
- **4 Dec:** original shared-core and VM-off runs used 64 inference cores; the physically separated runs used 34 for inference and 30 for a 60-vCPU VM. `vm_http_logical_cpus` measures the VM scope across the HTTP request, including queueing; `vm_read_logical_cpus` and `vm_decode_logical_cpus` count the VM’s vCPU threads only during observed reading and generation. A blank means **not measured**, not zero. `request_sha256` is the submitted JSON fingerprint when recorded. Compare it within this series; the earlier build harness has its own input fingerprint.

### Как читать данные 0.49

В обоих CSV одна строка — один реальный запрос. Чтение промпта и выдача ответа измерены нативным таймером раздельно. Для сравнения декода выбирайте строки `decode` с одинаковыми длинами входа и выхода. Короткий контрольный ответ после 500K не измеряет длительную генерацию.

- **3 декабря:** `stock` — контрольная 0.43.3, `first` и `corrected` — разные сборки 0.49. `common` — сопоставимый профиль, `wide` — расширенный диапазон участия CPU, `guard` — прежний порог, `avx2` — принудительный запасной путь. В таблице на главной отобраны четыре конфигурации с 64 ядрами. Для 8K взяты `measured_phase=prefill` и `server_path=dedicated HTTP`: медиана двух запросов. Дополнительный контроль через рабочий API сохранён в CSV, но в эту пару не входит. Для 500K на строку приходится один полный запрос.
- **4 декабря:** при общих ядрах и выключенной ВМ у движка было 64 ядра. При разделении у него 34 физических ядра, а у ВМ — 30 и 60 vCPU. Первая колонка загрузки ВМ охватывает весь HTTP-запрос, включая очередь; следующие две — только наблюдаемую фазу чтения или выдачи. Пустое поле означает «не измерено». Хеш запроса, если записан, позволяет проверить идентичность тела **внутри** этой серии.

For a new measurement, [use the benchmark client](long-context/benchmark.py) and record cold-cache and answer checks. Для своего теста сохраните фактические счётчики входа, кеша и выхода вместе со временем каждой фазы. The supplied long-context scenarios need not generate the exact document used in the published measurements.

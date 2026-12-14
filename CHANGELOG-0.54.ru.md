**`--batch` больше не роняет сервер на старте.** Конфиг с блоком `sampling` и `--batch` больше нуля давал `AttributeError: 'DacanEngine' object has no attribute 'sampling_defaults'` в `DacanEngine.__init__` (проверка дефолтного `logit_bias` при `--batch` читала атрибут, который был только у `Service`). Теперь `DacanEngine` принимает `sampling_defaults`, обычный старт и путь реплик передают его (из `sampling_defaults_from_config(cfg)`).

**Веб-интерфейс в репозитории теперь полный.** В дерево добавлен набор `serve/web/` со стенда: `monitor.css`, `telemetry.css`, `workspace.css`, `journal.js`, `inference.webp`, локализованные `monitor.html`/`monitor.js`, шрифты Outfit и новые `tokens.css`/`components.css`/`favicon.svg`. До этого `index.html` ссылался на файлы, которых в репозитории не было.

**Концы строк.** Все текстовые файлы репозитория переведены на LF (у 24 файлов в git был смешанный CRLF; живой каталог стенда и репозиторий расходились только концами строк).

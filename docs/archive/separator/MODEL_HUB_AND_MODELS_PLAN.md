# План развития моделей и Model Hub

Документ конкретизирует доработки каталога моделей, параметров архитектур и интерфейса **Model Hub** на базе текущего состояния репозитория (коммит `a4ea92c`), опираясь на [PLAN.md](PLAN.md) и [STEM_MODELS_PLAN.md](STEM_MODELS_PLAN.md).

## 0. Текущая база (уже реализовано)

- Загружается **320 моделей**: 3 курируемые модели `Demucs` ([builtin.json](../../../src/app/models/catalog/builtin.json)) и 317 поддерживаемых моделей `PyMSS` across 11 архитектур ([pymss_catalog.py](../../../src/app/models/catalog/pymss_catalog.py)).
- Работает базовый **Model Hub** в [model_selector.py](../../../src/app/gui/dialogs/model_selector.py): поиск, фильтр по категориям и `Installed only`, скачивание с отменой через `urllib.request`/`requests`, удаление кэша `artifact_store`, счётчик места на диске, панель деталей (`Stems`, `Presets`, `BackendState`, `WeightsState`, `DeviceCompatibility`), импорт и удаление локальных моделей.
- На уровне контрактов и worker уже поддержаны `typed_options` для всех архитектур ([options.py](../../../src/app/inference/options.py)), `precision` (`fp32`/`fp16`/`bf16` для Demucs), `derived_outputs_enabled` и [BenchmarkRecord](../../../src/app/models/contracts.py#L570-L580).

### Ключевые пробелы на сегодня

1. В `pymss` `model_catalog.json` (347 записей) отбрасываются `author`, `publish_date`, `notes` (5 моделей) и `target_instrument_override` (1 модель: `model_mel_band_roformer_ep_0_sdr_11.4805.ckpt`).
2. Поле `measured_min_vram_gb` равно `None` у всех 320 моделей — предупреждение о нехватке VRAM в Hub фактически не срабатывает.
3. В [main_window.py](../../../src/app/gui/main_window.py#L772-L780) для не-RoFormer архитектур скрыты ключевые настройки (`shifts`/`segment_sec` для `Demucs`, `window_size`/`aggression` для `VR`, `chunk_samples`/`overlap_steps` для `MDX23C`/`SCNet`/`Bandit`/`Apollo`), нет выбора `precision` и выбора сохраняемых стемов/`derived_outputs`.
4. В Model Hub нет курируемых рекомендаций («стартовый набор»), избранного, сортировки таблицы, проверки целостности по кнопке, применения выбранного пресета и живых бенчмарков.

### Что уже есть и переиспользуется (не делать заново)

- Автоочистка заброшенных `.partial` — `ArtifactStore.cleanup_orphan_partials()` ([artifacts.py](../../../src/app/inference/artifacts.py#L235)); кнопка в Hub должна вызывать её.
- `precision` уже входит в схему load-опций ([options.py](../../../src/app/inference/options.py#L98)) и проходит через `extract_load_options` → worker; UI нужно лишь передать значение в `model_options`.
- Проверка импортируемой модели в подпроцессе — `LocalModelStore._validate_in_subprocess` ([local_store.py](../../../src/app/models/local_store.py#L369)).
- Миграция legacy ID — `SettingsManager.migrate_selected_model` + `legacy_ids`.

---

## Этап M0 — Сквозные архитектурные решения (до M1)

**Цель:** принять решения, от которых зависят все последующие этапы, чтобы не инвалидировать кэш результатов и не ломать совместимость сохранённых данных.

### 0.1. Разделение «инференсных» и «отображаемых» данных модели
- **Проблема:** `ModelSpec.spec_digest()` = хэш от всего `to_dict()` ([contracts.py](../../../src/app/models/contracts.py#L865)), включая `device_support` и `measured_benchmarks`. `SKIP_IF_COMPATIBLE` сравнивает `manifest.spec_digest` ([audio_pipeline.py](../../../src/app/inference/audio_pipeline.py#L177)). Любая запись в spec оценок VRAM, тега Recommended, метаданных карточки или бенчмарков сменит digest у всех моделей и обнулит кэш результатов (а бенчмарки — после каждого прогона).
- **Решение:** ввести слой `ModelOverlay` / `ModelCatalogExtra` (хранится отдельно от `ModelSpec`, не участвует в `spec_digest`):
  - `author`, `publish_date`, `notes`, `recommended_tags`;
  - `estimated_min_vram_gb` + `vram_estimate_basis` (для какого пресета/chunk/batch/precision дана оценка);
  - ссылки на локальные `BenchmarkRecord` (хранилище из M4).
- В `ModelSpec` остаются только поля, влияющие на инференс (в т.ч. `target_instrument_override`).
- `measured_min_vram_gb` в `DeviceSupportSpec` не используется для оценок: туда (или в overlay) пишутся только реальные замеры из M4, с явным источником `estimate | measured`.
- Тест-регрессия: изменение overlay не меняет `spec_digest`; `spec_digest` всех 320 моделей до/после M1–M4 совпадает (кроме моделей с `target_instrument_override`).

### 0.2. Версионирование схемы
- `ModelSpec.from_dict` использует `reject_unknown_keys`: добавление полей в spec ломает чтение сохранённых `local_store` spec'ов старыми сборками и наоборот.
- Любое новое поле `ModelSpec` / `JobRequestSnapshot` (например `target_instrument_override`, `export_stems`) — только через повышение `schema_version` с явной миграцией v1→v2 при чтении и тестом на загрузку фикстуры v1.
- Overlay-файлы имеют собственную `overlay_version` и толерантное чтение (неизвестные ключи игнорируются с логом).

### 0.3. Настройки
- `SettingsManager.load` проверяет только `type(val) is type(def_val)`: для новых `list`/`dict` полей (`favorite_models`, `recent_models`, `arch_overrides`) нужна санитизация элементов (по аналогии с enum-полями), иначе битый `settings.json` протащит мусор в UI/воркер.
- ID в избранном/недавних при загрузке прогоняются через `legacy_ids`-миграцию; ID моделей, отсутствующих в каталоге, удаляются (или помечаются «недоступна»).
- `recent_models` ограничен по длине (например 10).

### 0.4. Локализация
- Каждая новая строка UI добавляется в `en` и `uk` ([i18n.py](../../../src/app/core/i18n.py)); `tests/test_i18n.py` проверяет совпадение полей — входит в критерии приёмки каждого этапа.

### 0.5. Конкурентный доступ к моделям
- Определить поведение Hub-операций (удаление кэша, Verify, повторное скачивание, редактирование локальной модели), когда модель используется активным/ожидающим заданием `QueueManager` или загружена в worker: блокировать кнопку с подсказкой либо брать файловый lock ([file_lock.py](../../../src/app/inference/file_lock.py)).
- Все сетевые операции Hub уважают `offline_mode` (кнопки скачивания недоступны, Verify/удаление работают).

---

## Этап M1 — Обогащение каталога, корректность `target_instrument_override` и VRAM-пороги

**Цель:** убрать потери метаданных из `model_catalog.json` и сделать диагностику совместимости реально информативной.

### Объём работ
1. **Прокидывание метаданных каталога в `ModelSpec` / `ModelMetadata` ([contracts.py](../../../src/app/models/contracts.py), [pymss_catalog.py](../../../src/app/models/catalog/pymss_catalog.py)):**
   - хранить `author`, `publish_date`, `notes`, `recommended_tags` в overlay (`ModelCatalogExtra`, см. M0.1) внутри [manager.py](../../../src/app/models/manager.py), а не в `ModelSpec`, чтобы не менять `spec_digest()`;
   - `ModelMetadata` для GUI собирается из `ModelSpec` + overlay.
2. **Поддержка `target_instrument_override` ([pymss_catalog.py](../../../src/app/models/catalog/pymss_catalog.py), [pymss_adapter.py](../../../src/app/inference/adapters/pymss_adapter.py)):**
   - передавать `target_instrument_override` из каталога (или YAML/контракта) в `MSSeparator(..., target_instrument_override=...)` при загрузке модели, если поле задано;
   - `target_instrument_override` — инференсное поле: оно входит в `ModelSpec` и `spec_digest` (через повышение `schema_version`, см. M0.2) и влияет на `stems` модели (проверить, что список стемов после override совпадает с фактическим выводом `MSSeparator`).
3. **Реальные ориентировочные требования VRAM:**
   - задать консервативную таблицу ориентировочного минимума VRAM (по архитектуре и параметрам/размеру модели) в overlay как `estimated_min_vram_gb` + `vram_estimate_basis` (пресет по умолчанию: chunk/batch/precision), с явной пометкой «оценка» vs измеренный `BenchmarkRecord`;
   - при вычислении `DeviceCompatibility` сравнивать с `min(hardware.vram_gb, settings.vram_limit)` (если `vram_limit > 0`), а не только с общим объёмом GPU ([model_selector.py](../../../src/app/gui/dialogs/model_selector.py#L517));
   - в тексте предупреждения указывать, для каких параметров дана оценка, и подсказку (уменьшить chunk/batch, включить FP16);
   - приоритет источников: измеренный бенчмарк на этом GPU (M4) > оценка.
4. **Курируемые рекомендации («Recommended»):**
   - выделить проверенные топ-модели по основным задачам (Vocals, Instrumental, Karaoke, 6-Stem, De-Reverb, De-Bleed/Denoise, Restoration) в отдельный маркер/тег overlay;
   - хранить список как данные (`recommended.json` рядом с каталогом), а не в коде; зафиксировать критерии отбора (SDR/отзывы сообщества/ручная проверка на эталонных треках) и ответственного за обновление;
   - при отсутствии рекомендованной модели в каталоге (удалена/переименована в PyMSS) — тихо пропускать с логом, тест на это.
5. **Оценка расширения `Demucs` в `builtin.json`:**
   - проверить остальные модели семейства `htdemucs` (`htdemucs_mmi` и др. из `demucs-infer`), при наличии стабильных URL/SHA-256 и совместимой лицензии весов — добавить в [builtin.json](../../../src/app/models/catalog/builtin.json).

### Критерии приёмки M1
- В `ModelDetails` отображаются `author`, `publish_date`, `notes` (где они есть в каталоге PyMSS) и метка рекомендаций.
- На 4 GB GPU минимум для тяжёлых RoFormer/HTDemucs срабатывает `DeviceCompatibility.INSUFFICIENT_VRAM_WARNING`.
- Тест загрузки модели с `target_instrument_override` подтверждает проброс параметра в `MSSeparator` и корректное совпадение стемов.
- Регрессионный тест: `spec_digest` всех моделей без `target_instrument_override` не изменился после M1 (кэш результатов пользователей не инвалидируется).
- Unit-тесты: разбор метаданных из `model_catalog.json`, расчёт `DeviceCompatibility` с учётом `vram_limit`, загрузка `recommended.json` с отсутствующими ID.
- Тест миграции: spec'и `local_store` формата v1 читаются после повышения `schema_version`.
- Новые строки есть в `en` и `uk`, `test_i18n.py` зелёный.

---

## Этап M2 — Прокачка UX и обслуживания в Model Hub

**Цель:** сделать выбор среди 320+ моделей быстрым и безопасным, а управление кэшем — полным.

### Объём работ
1. **Расширенная фильтрация, сортировка и избранное ([model_selector.py](../../../src/app/gui/dialogs/model_selector.py), [settings.py](../../../src/app/storage/settings.py)):**
   - дополнительные фильтры в шапке Hub: **Архитектура** (`All`, `bs_roformer`, `mel_band_roformer`, `htdemucs*`, `vr`, `scnet`, `mdx23c`, `apollo`, `bandit*`) и быстрый переключатель **Recommended** / **Favorites**;
   - сортировка колонок таблицы (`Name`, `Arch`, `Category`, `Size`, `Installed`) по клику на заголовок;
   - сохранение списка `favorite_models: list[str]` и `recent_models: list[str]` в `settings.json` с кнопкой ★ в Hub (санитизация, миграция legacy ID и удаление отсутствующих — см. M0.3);
   - сохранение последнего состояния фильтров/сортировки Hub между открытиями (опционально).
2. **Контроль целостности и пакетные операции ([artifacts.py](../../../src/app/inference/artifacts.py), [manager.py](../../../src/app/models/manager.py), [model_selector.py](../../../src/app/gui/dialogs/model_selector.py)):**
   - кнопка **Verify Integrity (SHA-256)** для выбранной установленной модели в фоновом потоке (переиспользуя `inspect_storage_detail(..., verify_sha256=True)`) с прогрессом по байтам и отменой (файлы весов бывают по несколько GB);
   - определение статусов: `OK` — все артефакты с известным SHA-256 совпали; `CORRUPTED` — несовпадение хэша/размера; `PARTIAL` — отсутствует часть артефактов; `UNVERIFIABLE` — артефакт без SHA-256 (у YAML-конфигов PyMSS `sha256=None`, [pymss_catalog.py](../../../src/app/models/catalog/pymss_catalog.py#L346)), проверен только размер/наличие/парсинг YAML;
   - для `CORRUPTED`/`PARTIAL` — предложение «Удалить и скачать заново»;
   - кнопка очистки незавершённых `.partial` вызывает существующий `cleanup_orphan_partials()` и показывает освобождённый объём; дополнительно — очистка «осиротевших» каталогов кэша моделей, которых больше нет в каталоге (после обновления PyMSS/смены ревизии) с подтверждением;
   - очередь последовательного скачивания нескольких моделей прямо из Hub (переиспользуя существующий одиночный загрузчик + `queue.Queue`), с отменой отдельного элемента и всей очереди; поведение при закрытии Hub во время загрузки (продолжать в фоне или отменять — зафиксировать).
3. **Надёжность загрузок:**
   - проверка свободного места на диске (`shutil.disk_usage`) перед стартом с учётом размера всей очереди;
   - докачка прерванной загрузки через HTTP `Range` (если зеркало поддерживает) вместо скачивания с нуля;
   - явный выбор/автопереключение зеркала (`HuggingFace` / `ModelScope`) при ошибке, с отображением используемого зеркала;
   - понятные ошибки сети/прокси/таймаута; уважение `offline_mode`.
4. **Локальный импорт и редактирование ([local_store.py](../../../src/app/models/local_store.py), [model_selector.py](../../../src/app/gui/dialogs/model_selector.py)):**
   - автоподстановка соседнего `<weights>.yaml`/`.yml` при выборе файла весов в `LocalModelImportDialog`;
   - кнопка **Match PyMSS Config...** (подбор кандидатов конфига из каталога PyMSS по архитектуре/размерности, если у пользователя только `.ckpt`/`.safetensors`); выбранный кандидат обязательно проходит проверку совпадения ключей и форм `state_dict` через `_validate_in_subprocess` — молча подставлять конфиг без проверки нельзя;
   - редактирование названия и описаний локальной модели без повторного импорта (описательные поля — в overlay, чтобы не менять `spec_digest`).

### Критерии приёмки M2
- Сортировка, фильтры по архитектуре/избранному/рекомендациям, проверка SHA-256 и очередь загрузок покрыты GUI/unit-тестами.
- `SettingsManager` корректно сохраняет/читает `favorite_models` и `recent_models` без ломки старых `settings.json`; битые значения (не список, не строки) отбрасываются.
- Verify корректно различает `OK` / `CORRUPTED` / `PARTIAL` / `UNVERIFIABLE` (тесты с подменённым файлом и с отсутствующим конфигом) и отменяется без зависания UI.
- Удаление/Verify модели, занятой активным заданием, заблокировано или безопасно (тест).
- Нехватка места на диске отклоняет загрузку до старта; прерванная загрузка докачивается.
- Match PyMSS Config отклоняет конфиг с несовпадающими формами `state_dict`.
- Новые строки есть в `en` и `uk`.

---

## Этап M3 — Полное управление параметрами моделей, точностью и стемами

**Цель:** убрать скрытые дефолты не-RoFormer семейств и дать пользователю контроль над тем, *как* и *что* сохраняется.

### Объём работ
1. **Динамические параметры под выбранную архитектуру ([main_window.py](../../../src/app/gui/main_window.py), [settings.py](../../../src/app/storage/settings.py), [job_builder.py](../../../src/app/inference/job_builder.py)):**
   - вместо отключения полей для не-RoFormer моделей переключать компактный блок параметров под активный `spec.parameter_schema`:
     - **RoFormer / Conformer:** `chunk_preset`, `roformer_overlap`, `batch_size`, `tta`;
     - **Demucs (`htdemucs*`):** `shifts` (`0..10`), `segment_sec` (`2.0..7.8`), `demucs_overlap` (`0.05..0.75`), `seed` (пусто = случайный);
     - **VR:** `window_size` (`320` / `512` / `1024`), `aggression` (`0..100`), `batch_size`, `tta`;
     - **MDX23C / SCNet / Bandit / Apollo:** `chunk_samples` (Auto/Native или число), `overlap_steps`, `batch_size`, `tta`.
   - сохранение последних выбранных переопределений в `AppSettings` как `arch_overrides: dict[str, dict[str, ...]]` с ключом по **архитектуре** (опционально — `model_overrides` по `model_id` поверх них), чтобы переключение моделей не сбрасывало настройки;
   - при загрузке каждое значение валидируется через `validate_model_options` выбранного spec; невалидные/устаревшие ключи отбрасываются с логом, а не ломают постановку задания;
   - кнопка «Сбросить к значениям модели/пресета».
2. **Применение пресета модели (перенесено из M2, т.к. до M3 главное окно не показывает параметры не-RoFormer архитектур):**
   - выпадающий выбор пресета модели (`Fast` / `Balanced` / `Quality`) в Hub рядом с `Select` и в главном окне; выбор пресета заполняет блок параметров из п.1;
   - ручное изменение параметра после выбора пресета переключает отображение в `Custom`.
3. **Выбор точности (`precision`) в UI:**
   - выпадающий список `Precision`: `Auto`, `FP16`, `FP32`, `BF16` (фильтруется по возможностям выбранного backend/устройства, для `pymss_engine` `BF16` явно недоступен, а на CPU доступен только `Auto`/`FP32`);
   - передача выбранного `precision` из UI в `model_options` (ключ уже есть в load-схеме, [options.py](../../../src/app/inference/options.py#L98)) → `extract_load_options` → worker; в `result_compat_digest` попадает **разрешённая** точность (после `Auto`), что уже так в [audio_pipeline.py](../../../src/app/inference/audio_pipeline.py#L301) — покрыть тестом;
   - если устройство сменилось и сохранённая точность недоступна — откат к `Auto` с уведомлением.
4. **Выбор сохраняемых стемов и `derived_outputs`:**
   - отображение переключателей на карточке модели / в настройках экспорта:
     - какие `derived_outputs` включить (`derived_outputs_enabled`, например включать/отключать автоматический `instrumental`);
     - фильтрация сохраняемых стемов (`export_stems`), чтобы на 6-стемной модели можно было экспортировать только выбранные стемы без лишних файлов на диске.
   - **разделить «вычислить» и «сохранить»:** стем, нужный как источник включённого `derived_output`, всё равно вычисляется и используется, даже если он не экспортируется; UI показывает это явно;
   - `export_stems` — новое поле `JobRequestSnapshot` (через `schema_version`, M0.2): обновить сериализацию снапшота, валидацию (подмножество `spec.stems`, не пустое вместе с derived), `compute_result_compat_digest`, `PublishManifest` и `recover_published_job_result` ([job_builder.py](../../../src/app/inference/job_builder.py#L227));
   - решить семантику `SKIP_IF_COMPATIBLE`: результат с большим набором стемов можно ли считать совместимым с запросом на подмножество (рекомендуется: нет, строгое равенство — проще и предсказуемо).

### Критерии приёмки M3
- Изменение `window_size`/`aggression` для VR, `shifts`/`segment_sec` для Demucs, `precision` и `derived_outputs_enabled` из UI доходит до `JobRequestSnapshot`, `BackendAdapter` и `manifest.json`.
- При `SKIP_IF_COMPATIBLE` изменение `precision` или набора сохраняемых стемов даёт новый `result_compat_digest` и не возвращает несовместимый кэш.
- Отключение экспорта `vocals` при включённом derived `instrumental` даёт корректный `instrumental` и не создаёт файл `vocals`.
- Снапшоты/манифесты предыдущей версии схемы читаются (тест миграции); битые `arch_overrides` в `settings.json` не ломают запуск.
- Новые строки есть в `en` и `uk`.

---

## Этап M4 — Model Benchmark (замеры скорости и VRAM в реальном runtime)

**Цель:** заполнить пустой сейчас блок `BenchmarkRecord` реальными замерами на железе пользователя ([PLAN.md §5, §10](PLAN.md#L271-L283)).

### Объём работ
1. **Телеметрия пиковой VRAM и времени в worker ([worker_process.py](../../../src/app/inference/worker_process.py), [contracts.py](../../../src/app/models/contracts.py)):**
   - сброс `torch.cuda.reset_peak_memory_stats()` и чтение `max_memory_allocated()` **и** `max_memory_reserved()` вокруг `separate()` (allocated занижает реальный пик — кэш аллокатора тоже занимает VRAM); при наличии `pynvml` — дополнительно пик по NVML;
   - замер выполняется в том процессе, где реально работает torch (worker / внешний runtime PyMSS), а не в GUI-процессе;
   - раздельные метрики `load_time_sec` (загрузка модели) и `processing_time_sec` (только `separate()`); на CPU — пиковый RSS процесса вместо VRAM;
   - передача метрик в `JobResult` (новые поля → обновление протокола worker'а и тестов `test_protocol.py`).
2. **Расширение `BenchmarkRecord` ([contracts.py](../../../src/app/models/contracts.py#L543)):**
   - текущих полей недостаточно для сравнения замеров; добавить: `model_id`, `spec_digest`, `gpu_name`, `driver_version`, `torch_version`, `app_version`, `created_at`, `load_time_sec`, `peak_vram_reserved_gb`, `peak_ram_gb`, `chunk`/`overlap`/иные ключевые `model_options`;
   - замер, снятый на другом GPU/драйвере/версии torch, показывается как «чужой» или не используется для `DeviceCompatibility`.
3. **Benchmark Runner и UI-окно сравнения:**
   - выбор 1 тестового аудиофрагмента (или обрезка первых `N` секунд, например 15–30с) и 2–4 моделей для последовательного прогона на одних настройках;
   - прогрев: перед замером — короткий прогон (или отбрасывание первого чанка), чтобы не учитывать инициализацию cuDNN/компиляцию;
   - задания бенчмарка идут через `QueueManager` с принудительно отключённым `SKIP_IF_COMPATIBLE`, вывод — во временную папку (удаляется после прогона, если пользователь не попросил сохранить), чтобы не возвращать кэш и не засорять выходную папку;
   - между моделями — `unload()` + `torch.cuda.empty_cache()` и проверка, что VRAM вернулась к базовому уровню (иначе предупреждение об утечке);
   - OOM во время бенчмарка — не падение, а запись «не помещается при этих параметрах» в результат;
   - единая сравнительная таблица: модель, архитектура, устройство/precision, время загрузки, время обработки, ускорение к длине аудио (`x realtime`), пик VRAM (`GB`), размер вывода + быстрая кнопка открыть папку результатов;
   - локальное хранение `BenchmarkRecord` в отдельном файле/каталоге (не в `ModelSpec.measured_benchmarks`, см. M0.1 — иначе каждый прогон меняет `spec_digest`) и отображение их в карточке Model Hub; измеренный пик VRAM приоритетнее оценки из M1 при расчёте `DeviceCompatibility`.

### Критерии приёмки M4
- Последовательный бенчмарк 2+ моделей на одном файле проходит через `QueueManager` без утечек VRAM между моделями (`unload()` / `empty_cache()`), корректно сохраняет `BenchmarkRecord` и отображает реальные замеры в Model Hub.
- Сохранение бенчмарка не меняет `spec_digest` модели и не инвалидирует кэш результатов (тест).
- Бенчмарк не возвращает результат из кэша `SKIP_IF_COMPATIBLE` и не пишет в пользовательскую выходную папку.
- OOM одной модели не прерывает бенчмарк остальных.
- Новые строки есть в `en` и `uk`.

---

## Явные границы (Non-goals для этого плана)

- **Audio Preview / A/B Stem Mixer** и добавление библиотеки воспроизведения (`sounddevice` / WASAPI) выносятся в следующий отдельный этап после `M1–M4` (или при желании вставляются параллельно после `M2`).
- **AI Audio Lab (BPM/Key/Audio-to-MIDI)**, многодорожечный **Audio Editor**, **Piano Roll** и **VST3** из [PLAN.md](PLAN.md) в этот план не входят.

## Рекомендуемый порядок реализации

0. `M0` (overlay вне `spec_digest`, политика `schema_version` и миграций, санитизация настроек, правила конкурентного доступа) — блокирует все остальные этапы
1. `M1` (метаданные каталога + `target_instrument_override` + пороги VRAM + Recommended)
2. `M2` (фильтры/сортировка/избранное + Verify Integrity + надёжность загрузок + автоподбор YAML в локальном импорте)
3. `M3` (параметры всех архитектур + пресеты + `precision` + выбор стемов/`derived_outputs` в `MainWindow`)
4. `M4` (`Model Benchmark` с телеметрией VRAM и отображением замеров в Hub)

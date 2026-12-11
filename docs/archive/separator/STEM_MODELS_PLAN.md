# Архитектурная спецификация и план добавления новых моделей разделения стемов

Документ является технической спецификацией для реализации раздела **«1. Какие AI-модели можно добавить»** из [PLAN.md](PLAN.md#L7-L62) в репозитории `bs-roformer-infer-gui`.

Главная цель — зафиксировать однозначные контракты (схемы данных, жизненный цикл worker и отмены, аудиоконвейер, хранение артефактов, транзакционная публикация результатов) до начала рефакторинга и интеграции новых семейств моделей.

---

## 1. Порядок работ (от исследования и контрактов к вертикальному срезу)

Пустые заготовки адаптеров под все архитектуры заранее **не создаются**. Сначала контракты подтверждаются на двух существенно разных движках.

```text
Фаза 0: Исследование двух реальных backend (BS-RoFormer + Demucs) и PoC PyMSS
   │
   ▼
Фаза 1: Реализация и валидация строгих контрактов (схемы, аудио, IPC, артефакты)
   │
   ▼
Фаза 2: Стабилизация очереди, снимков задач и поколений WorkerClient (отмена/рестарт)
   │
   ▼
Фаза 3: Перенос инференса в универсальный адаптер и включение AudioPipeline + derived_outputs
   │
   ▼
Фаза 4: Вертикальный срез Demucs (каталог -> скачивание -> инференс -> публикация -> отмена)
   │
   ▼
Фаза 5: Консолидация на PyMSS 2.5.0 (удаление дублей bs-roformer-infer, полный каталог моделей/очистки, GUI и локальный импорт)
```

### Границы каждой фазы

- **Фаза 0 (можно начинать сразу)** — исследование `bs-roformer-infer` и `Demucs`, а также изолированный PoC `PyMSS`:
  - зафиксировать точные версии пакетов, лицензии, совместимость `torch`/`torchaudio` (`cu124` из [pyproject.toml](../../../pyproject.toml) vs `cu128` в документации PyMSS), `uv.lock`;
  - подтвердить работу тестовых скриптов во внешнем portable runtime ([paths.py](../../../src/app/core/paths.py#L74-L89) и [setup.iss](../../../installer/setup.iss#L9)) на Windows вне репозитория (CUDA + CPU + offline-режим при предзагруженных весах);
  - подтвердить фактические параметры `Demucs` (допустимые значения `segment_sec`, длину и выравнивание выхода, нормализацию внутри модели).
- **Фаза 1** — перенос в код строгих моделей данных, валидаторов и IPC-протокола (`protocol_version = 1`).
- **Фаза 2** — переход `QueueManager` на неизменяемые снимки `JobRequestSnapshot`, перевод `WorkerClient` на монопольное владение `generation_id`, Job Object на Windows, handshake `READY`.
- **Фаза 3**:
  - **3a**: вынос `bs_roformer_infer` в `BackendAdapter` с сохранением текущего поведения 1:1 (включая отсутствие ресемплинга).
  - **3b**: явное включение `AudioPipeline` (ресемплинг, моно/стерео, проверка `length_tolerance_samples`, `derived_outputs`, транзакционная публикация).
- **Фаза 4** — полный вертикальный срез `Demucs` (`htdemucs` / `htdemucs_6s`) от выбора в каталоге до проверки в установленном дистрибутиве.
- **Фаза 5 (обновлённый объём после проверки `pymss 2.5.0`)**:
  - удаление дублирующей зависимости `bs-roformer-infer`, `BsRoformerAdapter` и отдельного `--registry`-подпроцесса;
  - единый универсальный `PyMSSAdapter` (`backend_id="pymss_engine"`, `pymss==2.5.0`) для всех поддерживаемых семейств PyMSS (`bs_roformer`, `mel_band_roformer`, `bs_roformer_hyperace`, `bs_conformer`, `mel_band_conformer`, `mdx23c`, `scnet`, `bandit`, `bandit_v2`, `apollo`, `vr`), при сохранении `DemucsAdapter` (`demucs-infer==4.4.0`) для `htdemucs`/`htdemucs_ft` (`BagOfModels`)/`htdemucs_6s` (`shifts`, дробный `segment_sec <= 7.8`, `seed`, `bf16`);
  - расширение каталога (345 моделей PyMSS с SHA-256: разделение стемов + De-Reverb / De-Echo / De-Bleed / Denoise / Apollo Restoration), обновлённый `ModelSelectorDialog` с поиском и фильтрами, динамические параметры в GUI, миграция `settings.json` и безопасный локальный импорт (`weights_only=True` + SHA-256).

---

## 2. Таблица ответственности компонентов

| Компонент | Модули | Ответственность (что делает) | Ограничения (чего делать НЕ должен) |
| --- | --- | --- | --- |
| **GUI / Диалоги** | `src/app/gui/main_window.py`, `dialogs/model_selector.py` | Показывает `ModelView` и `AvailabilityState`, валидирует форму, отправляет параметры в `JobPreparationService`, отображает `JobStatus`, `progress` и `JobResult`. | Не вычисляет SHA-256 и не читает аудио/веса в Tk-потоке, не меняет параметры уже созданных задач при смене выбора в UI. |
| **JobPreparationService** | `src/app/inference/job_builder.py` (новый) | В фоновом потоке (вне GUI-потока) валидирует `ModelSpec` и параметры, вычисляет `input_fingerprint`, `request_digest` (по заявленным параметрам) и собирает неизменяемый `JobRequestSnapshot`. | Не запускает инференс, не обращается к worker, не вычисляет `result_compat_digest` (который зависит от worker runtime), не блокирует Tkinter UI. |
| **SettingsManager** | `src/app/storage/settings.py` | Хранит глобальные настройки UI, политику конфликтов/экспорта, `offline_mode` и дефолтные параметры для новых задач; мигрирует устаревшие поля `settings.json` (в т.ч. `create_subfolder_per_track`). | Не используется `QueueManager` как источник параметров для уже поставленных задач. |
| **ModelManager / Catalog** | `src/app/models/manager.py`, `models/catalog/` | Собирает `ModelSpec` из провайдеров без загрузки весов и без обязательного импорта тяжёлых ML-пакетов; разрешает конфликты по строгим правилам; мигрирует legacy-ID. | Не загружает веса, не запускает инференс, не скрывает весь каталог при сбое одного backend-провайдера. |
| **QueueManager** | `src/app/inference/queue_manager.py` | Управляет очередью `Job` с неизменяемыми `JobRequestSnapshot`, проверяет `SessionKey`, фильтрует события по активному `generation_id` от `WorkerClient` и `job_id`; **при сбое или отмене** активной задачи соблюдает порядок `остановка/ожидание worker -> проверка target_dir/manifest.json -> единственный терминальный переход` (после обычного успеха worker и загруженная модель сохраняются для следующих задач). | Не изменяет `generation_id` (владелец — только `WorkerClient`), не мутирует снимок поставленной задачи, не выставляет терминальный статус при сбое/отмене до проверки `target_dir/manifest.json`. |
| **WorkerClient** | `src/app/inference/engine.py` | Единственный владелец `generation_id` и дочернего процесса worker; запускает процесс через `CREATE_SUSPENDED` -> Windows Job Object -> `ResumeThread`; ждёт `READY` без удержания блокировки чтения; извлекает callbacks под блокировкой и вызывает их вне блокировки; дожидается смерти старого процесса до запуска нового. | Не содержит логики моделей, не допускает двойного вызова callback (через ответ и через exit/stop). |
| **Worker Dispatcher** | `src/app/inference/worker_process.py` | Поддерживает одну активную сессию `SessionKey`, вызывает `ArtifactStore`, `AudioPipeline` и выбранный `BackendAdapter`, отправляет события с `generation_id`, `req_id`, `job_id`. | Не содержит ветвлений под конкретные модели и не удаляет файлы пользователя. |
| **ArtifactStore** | `src/app/inference/artifacts.py` | Проверяет path-safety (`model_id`, `revision`, `filename`), держит OS-блокировку скачивания, качает в `.partial`, проверяет `size_bytes` и `sha256`, атомарно фиксирует `.ready.json`, соблюдает `offline_mode`, проверяет legacy-кэш. | Не удаляет файлы `source == "local"`, не доверяет `mtime` вместо хеша. |
| **AudioPipeline** | `src/app/inference/audio_pipeline.py` | Декодирует вход, проверяет отпечаток входного файла, проверяет `NaN`/`Inf`, приводит каналы и частоту к контракту модели, валидирует длину выхода и выравнивает хвост в пределах допуска, считает `derived_outputs`, контролирует клиппинг, выполняет транзакционную публикацию директории с `manifest.json`. | Не знает архитектуру нейросетей и не вызывает загрузку весов. |
| **BackendAdapter** | `src/app/inference/adapters/` | Читает **переданные проверенные локальные пути** (`ResolvedArtifacts`), загружает веса для поддерживаемой `architecture`, выполняет нейросетевой инференс на CPU/CUDA, обращает свою внутреннюю нормализацию и возвращает `RawSeparationOutput`. | Не скачивает файлы из сети, не выбирает пути кэша, не делает ресемплинг под вход/экспорт, не пишет стемы на диск и не вычисляет `derived_outputs`. |

---

## 3. Строгие схемы данных, контракты и правила реестра

Все внешние/внутренние структуры проверяются строгими валидаторами при загрузке/десериализации. Неизвестные поля отклоняются (`extra = "forbid"`), несовместимая `schema_version` отклоняется явной ошибкой `UNSUPPORTED_SCHEMA_VERSION`.

Для неизменяемости в Python после создания снимка используется глубокая заморозка (`@dataclass(frozen=True, slots=True)`, `tuple`, `MappingProxyType` для словарей).

### 3.1. Идентификаторы, Enum и матрица совместимости

```python
class ModelSource(StrEnum):
    BUILTIN = "builtin"
    BACKEND_DYNAMIC = "backend_dynamic"
    LOCAL = "local"

class JobStatus(StrEnum):
    PENDING = "Pending"
    PREPARING = "Preparing"
    SEPARATING = "Separating"
    EXPORTING = "Exporting"
    FINISHED = "Finished"
    FAILED = "Failed"
    CANCELLED = "Cancelled"

class ConflictPolicy(StrEnum):
    NEW_RUN_DIR = "new_run_dir"                # Всегда новая детерминированная директория запуска
    SKIP_IF_COMPATIBLE = "skip_if_compatible"  # Пропуск только при совпадении result_compat_digest всего набора
    # Примечание: OVERWRITE_DIR исключён из v1 — требует отдельного WAL-журнала и механизма восстановления при сбое.

class ClippingPolicy(StrEnum):
    WARN_ONLY = "warn_only"              # Только предупреждение в JobResult.warnings
    LINEAR_ATTENUATE = "linear_attenuate"  # Общее линейное ослабление всех выходов (0.99 / max_peak)

class SampleRateMode(StrEnum):
    MODEL_NATIVE = "model_native"
    SOURCE = "source"
```

**Матрица `backend_id -> architectures`** (проверяется при загрузке каталога и перед инференсом):

```json
{
  "pymss_engine": [
    "bs_roformer",
    "mel_band_roformer",
    "bs_roformer_hyperace",
    "bs_conformer",
    "mel_band_conformer",
    "mdx23c",
    "scnet",
    "bandit",
    "bandit_v2",
    "apollo",
    "vr"
  ],
  "demucs_infer": ["htdemucs", "htdemucs_ft", "htdemucs_6s"]
}
```

> Примечание: после проверки `pymss==2.5.0` дублирующий движок `bs-roformer-infer` удалён в пользу единого `pymss_engine`, делегирующего загрузку архитектур и chunked OLA/TTA без дублирования логики инференса. `ArtifactStore`, `AudioPipeline`, строгий запрет `weights_only=False` для `local` и поколенческая отмена `WorkerClient` полностью остаются на стороне нашего приложения. `pymss` используется только как движок инференса и источник каталога с SHA-256 (сетевой загрузчик `pymss.model_download`, `catalog_remote` и `pymss.audio_io` не вызываются).

- Каждый `ModelSpec` фиксирует **один явный** `backend_id`. Автоматическая подмена backend при ошибке **запрещена**.
- **Канонический ключ загруженной сессии (`SessionKey`)**:
  `(model_id, revision, spec_digest, backend_id, resolved_device, vram_limit_gb, canonical_json_hash(resolved_load_options))`.
  Значение `"auto"` для устройства (`"auto"` -> `"cuda:0"` / `"cpu"`) и параметров загрузки разрешается **до** сравнения `SessionKey`.

---

### 3.2. Спецификация `ModelSpec` (структура и ненормативный пример)

Обязательные поля `ModelSpec`:
- `schema_version: int` (`1`)
- `id: str` (`^[a-z0-9][a-z0-9._-]{1,127}$`)
- `revision: str` (строгий `SemVer` `MAJOR.MINOR.PATCH`, либо детерминированный `dynamic-<hash>` для `backend_dynamic`, либо `local-<sha256_12>` для `local`; произвольные несравнимые строки запрещены)
- `name: str`
- `architecture: str`
- `backend_id: str`
- `source: ModelSource`
- `integrity_level: Literal["sha256", "size_only"]` (для `builtin` и `local` допустимо только `"sha256"`)
- `stems: tuple[str, ...]` (непустой, уникальные имена, каждое соответствует `^[a-zA-Z0-9_-]{1,64}$` и не является зарезервированным именем Windows)
- `derived_outputs: tuple[DerivedOutputSpec, ...]` (может быть пустым; имена не пересекаются с `stems`)
- `audio_contract: AudioContractSpec` (`native_sample_rate: int`, `canonical_channels: Literal[1, 2]`, `supported_channels: tuple[Literal["mono", "stereo"], ...]`, `stereo_to_mono_policy: Literal["average", "reject"]`, `length_tolerance_samples: int >= 0`)
- `device_support: DeviceSupportSpec` (`supports_cuda: bool`, `supports_cpu: bool`, `measured_min_vram_gb: float | None`)
- `parameter_schema: Mapping[str, ParameterFieldSpec]`
- `presets: tuple[ModelPresetSpec, ...]`
- `measured_benchmarks: tuple[BenchmarkRecord, ...]` (может быть `()`)
- `artifacts: tuple[ArtifactSpec, ...]` (непустой список; каждый артефакт содержит `role`, `filename`, `size_bytes`, `sha256: str | None`, `provider`, `urls`, `required`)
- `legacy_ids: tuple[str, ...]` (для миграции `settings.json`)

> **Примечание:** Пример `ModelSpec` ниже актуализирован по результатам **Фазы 0** (см. [PHASE0_FINDINGS.md](PHASE0_FINDINGS.md)): `segment_sec.max = 7.8` (проверено, что `>= 8.0` вызывает `RuntimeError` у `HTDemucs` с `use_train_segment=True`), реальный размер, SHA-256 и URL чекпоинта `5c90dfd2-34c22ccb.th`.

```json
{
  "schema_version": 1,
  "id": "demucs.htdemucs_6s",
  "revision": "1.0.0",
  "name": "HTDemucs 6S",
  "architecture": "htdemucs_6s",
  "backend_id": "demucs_infer",
  "source": "builtin",
  "integrity_level": "sha256",
  "stems": ["drums", "bass", "other", "vocals", "guitar", "piano"],
  "derived_outputs": [],
  "audio_contract": {
    "native_sample_rate": 44100,
    "canonical_channels": 2,
    "supported_channels": ["mono", "stereo"],
    "stereo_to_mono_policy": "average",
    "length_tolerance_samples": 0
  },
  "device_support": {
    "supports_cuda": true,
    "supports_cpu": true,
    "measured_min_vram_gb": null
  },
  "parameter_schema": {
    "segment_sec": {
      "type": "float",
      "unit": "seconds",
      "default": 7.8,
      "min": 2.0,
      "max": 7.8,
      "enum": null,
      "requires_reload": false
    },
    "demucs_overlap": {
      "type": "float",
      "unit": "ratio",
      "default": 0.25,
      "min": 0.05,
      "max": 0.75,
      "enum": null,
      "requires_reload": false
    },
    "shifts": {
      "type": "int",
      "unit": "count",
      "default": 1,
      "min": 0,
      "max": 10,
      "enum": null,
      "requires_reload": false
    }
  },
  "presets": [
    {
      "id": "fast",
      "label": "Fast",
      "options": { "segment_sec": 7.8, "demucs_overlap": 0.1, "shifts": 0 }
    },
    {
      "id": "balanced",
      "label": "Balanced",
      "options": { "segment_sec": 7.8, "demucs_overlap": 0.25, "shifts": 1 }
    },
    {
      "id": "quality",
      "label": "Quality",
      "options": { "segment_sec": 7.8, "demucs_overlap": 0.25, "shifts": 4 }
    }
  ],
  "measured_benchmarks": [],
  "artifacts": [
    {
      "role": "weights",
      "filename": "5c90dfd2-34c22ccb.th",
      "size_bytes": 54996327,
      "sha256": "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd",
      "provider": "direct_url",
      "urls": ["https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th"],
      "required": true
    }
  ],
  "legacy_ids": []
}
```

**Раздельные статусы доступности (`AvailabilityState`):**
- `weights_state`: `"present" | "missing" | "partial" | "corrupted"`
- `backend_state`: `"available" | "missing_dependency" | "incompatible_runtime"`
- `device_compatibility`: `"compatible" | "cpu_only" | "insufficient_vram_warning" | "incompatible"`
- `detail`: `str | null`

---

### 3.3. Схема параметров и типизированные `Options`

- JSON-словарь параметров используется только на границе сериализации. После валидации по `ModelSpec.parameter_schema` создаётся неизменяемый типизированный объект (`RoFormerOptions`, `DemucsOptions`, `Mdx23cOptions`, `ScNetOptions`, `OpenUnmixOptions`).
- Правила валидации:
  - неизвестный ключ -> ошибка `UNKNOWN_PARAMETER`;
  - неверный тип, выход за `[min, max]`, значение вне `enum` -> ошибка `INVALID_PARAMETER_VALUE`;
  - семантически разные параметры не делят одно имя: `roformer_overlap` (`int`, шаги перекрытия окна) отделён от `demucs_overlap` (`float`, доля перекрытия `0.05..0.75`); `chunk_preset` (`enum`) отделён от `segment_sec` (`float`, секунды).

---

### 3.4. Неизменяемый снимок задачи (`JobRequestSnapshot`) и `JobResult`

Чтобы обновление каталога, переключение выбора в UI или редактирование исходного/локального файла не искажали поставленную задачу:

**`JobRequestSnapshot` (создаётся в `JobPreparationService` вне GUI-потока; обязательные поля):**
- `schema_version: int` (`1`)
- `job_id: str` (UUID)
- `created_at: str` (ISO-8601 UTC)
- `input_file: str`
- `input_fingerprint: InputFingerprint` (`size_bytes: int`, `sha256: str`) — вычисляется `JobPreparationService` при подготовке снимка
- `model_spec_snapshot: ModelSpec` — **полный нормализованный `ModelSpec`** на момент постановки задачи + `spec_digest: str` (`sha256` канонического JSON `model_spec_snapshot`)
- `model_options: MappingProxyType[str, Any]` — провалидированные типизированные опции модели
- `derived_outputs_enabled: tuple[str, ...]` — только подмножество `model_spec_snapshot.derived_outputs[*].name`
- `device_policy: DevicePolicy` (`requested_device: InferenceDevice`, `vram_limit_gb: float`)
- `artifact_policy: ArtifactPolicy` (`offline_mode: bool`)
- `export_policy: ExportPolicy` (`format: AudioExportFormat`, `sample_rate_mode: SampleRateMode`, `conflict_policy: ConflictPolicy`, `clipping_policy: ClippingPolicy`)
- `output_policy: OutputPolicy` (`base_dir: str`, `safe_track_stem: str`, `target_dir: str`) — так как каждый запуск всегда публикуется в отдельную директорию, устаревшее поле `subfolder_per_track` (`create_subfolder_per_track` в `settings.json`) удаляется с явной миграцией в `SettingsManager.load()`. `safe_track_stem` санитизируется (удаление `/`, `\`, `..`, управляющих символов, защита от `CON`/`NUL` и т.п.) и ограничивается по длине (до 64 символов для защиты от `MAX_PATH`). `target_dir` фиксируется заранее как `<base_dir>/<safe_track_stem>__<job_id>` (полный UUID `job_id`; при неожиданном существовании пути публикация завершается ошибкой `PUBLISH_CONFLICT`).
- `request_digest: str` — SHA-256 канонического JSON **заявленных** параметров снимка (вычисляется `JobPreparationService` без обращения к worker):
  `(input_fingerprint, model_id, revision, spec_digest, model_options, sorted(derived_outputs_enabled), export_policy.format, export_policy.sample_rate_mode, export_policy.clipping_policy, audio_pipeline_version)`.
- **`result_compat_digest` (вычисляется только в worker!)**: перед проверкой `SKIP_IF_COMPATIBLE` и перед записью `manifest.json` worker сначала разрешает `"auto"`-параметры и устройство, получает фактические `resolved_device`, `precision` и `seed` (если backend использует случайность) и `backend_runtime_version`, и только затем вычисляет `result_compat_digest` как SHA-256 от `(input_fingerprint, model_id, revision, spec_digest, resolved_options, resolved_device, precision, seed, sorted(derived_outputs_enabled), export_policy.format, export_policy.sample_rate_mode, export_policy.clipping_policy, audio_pipeline_version, backend_runtime_version)`. Поля `job_id`, `created_at`, `base_dir`, `target_dir` в `result_compat_digest` **не входят**.

**Поведение при изменении файлов между постановкой и запуском:**
- Если `input_file` отсутствует -> `FAILED` (`INPUT_FILE_MISSING`).
- Чтобы исключить окно TOCTOU между проверкой и чтением, `AudioPipeline` открывает `input_file` **один раз**, считывает поток в буфер/память, проверяет `size_bytes` + `sha256` именно прочитанных байтов против `input_fingerprint` и декодирует **эти же прочитанные байты** (при несовпадении -> `FAILED` с `INPUT_FILE_MODIFIED`, без повторного открытия пути).
- Если `source == "local"` (`reference`-режим) и хеш файла весов/конфига изменился относительно `model_spec_snapshot.artifacts` -> `FAILED` (`LOCAL_ARTIFACT_MODIFIED`).

**`JobResult` (полная схема результата):**
- `job_id: str`
- `status: Literal["Finished"]`
- `output_dir: str` (финальная опубликованная или переиспользованная директория набора)
- `manifest_path: str` (`<output_dir>/manifest.json`)
- `resolved_device: str` (`"cuda:0"` | `"cpu"`)
- `resolved_options: dict[str, Any]` (в т.ч. разрешённые значения для `"auto"`)
- `source_sample_rate: int`
- `processing_sample_rate: int`
- `export_sample_rate: int`
- `attenuation_factor: float` (`1.0`, если ослабление не применялось)
- `skipped_existing: bool` (`true` только при `SKIP_IF_COMPATIBLE` и совпадении полного совместимого набора)
- `reused_from_job_id: str | None` (ID исходного запуска при `skipped_existing == True`, иначе `null`)
- `created_files: list[ExportedFileInfo]` (файлы, созданные текущей задачей; **пустой список `[]` при `skipped_existing == True`**)
- `existing_files: list[ExportedFileInfo]` (заполняется только при `skipped_existing == True` — ссылки на готовые файлы переиспользованного набора, иначе `[]`)
- `warnings: list[str]`

---

### 3.5. Реестр и разрешение конфликтов источников (без противоречий)

Три источника: `builtin`, `backend_dynamic`, `local`.

**Правила слияния:**
1. **`builtin` является авторитетным источником и никогда автоматически не перезаписывается внешней библиотекой (`backend_dynamic`).**
2. Модели из `backend_dynamic`:
   - если сопоставлены с существующей записью `builtin` (по `backend_id` + внутреннему ID/legacy_id) — их метаданные **не заменяют** `builtin`; они только подтверждают `backend_state="available"`;
   - если отсутствуют в `builtin` — регистрируются в отдельном пространстве имён `dynamic.<backend_id>.<raw_id>` с детерминированным `revision = "dynamic-<short_hash>"` (как отдельные экспериментальные записи или кандидаты на включение в `catalog.json`).
3. Модели `local` всегда получают пространство имён `local.<slug>-<short_sha256>` и `revision = "local-<short_sha256>"`.
4. **Изоляция ошибок backend**: сбой импорта или опроса провайдера `P` переводит только модели с `backend_id == P.backend_id` в `backend_state = "missing_dependency"` с сохранением причины, не скрывая модели остальных backend.
5. **Холодный старт**: GUI читает `catalog.json` и `custom_models.json` без импорта `torch` и без загрузки весов.

---

### 3.6. Интерфейс `BackendAdapter` (точные сигнатуры) и протокол IPC

```python
@dataclass(frozen=True, slots=True)
class RawSeparationOutput:
    stems: Mapping[str, np.ndarray]   # CPU float32, shape (N_out, C_model)
    actual_sample_rate: int

ProgressCallback = Callable[[str, float, str], None]  # (stage, progress_0_to_1, text)

class BackendAdapter(Protocol):
    backend_id: str
    supported_architectures: frozenset[str]

    def get_capabilities(self, spec: ModelSpec) -> ModelCapabilities: ...
    def validate(self, spec: ModelSpec, options: TypedOptions, artifacts: ResolvedArtifacts) -> None: ...
    def load(
        self,
        spec: ModelSpec,
        artifacts: ResolvedArtifacts,
        device: str,
        vram_limit_gb: float,
        load_options: TypedOptions,
        progress_cb: ProgressCallback,
    ) -> None: ...
    def separate(
        self,
        audio: np.ndarray,       # CPU float32, C-contiguous, (N_in, C_model), finite, native_sample_rate
        sample_rate: int,
        options: TypedOptions,
        progress_cb: ProgressCallback,
    ) -> RawSeparationOutput: ...
    def unload(self) -> None: ...
```

**Жизненный цикл `BackendAdapter` (состояния и обработка ошибок):**
- Внутренние состояния адаптера: `UNLOADED` | `READY` | `POISONED`.
- **Частичный `load()`**: при любом исключении внутри `load()` адаптер обязан в `except/finally` освободить уже выделенные ресурсы (`self.unload()`), оставаясь в состоянии `UNLOADED` (не оставляя обрывков в VRAM).
- **Ошибка / OOM в `separate()`**: при `CUDA OOM` или внутреннем сбое инференса адаптер переводится в `POISONED`; `WorkerDispatcher` сбрасывает `SessionKey`, вызывает `unload()` и `torch.cuda.empty_cache()` (а при критическом состоянии CUDA-контекста завершает сессию с `recoverable=false`, и `QueueManager` перезапускает worker-поколение). Повторное использование адаптера в состоянии `POISONED` запрещено.
- **Идемпотентность `unload()`**: повторный вызов `unload()`, а также вызов в состоянии `UNLOADED` или `POISONED`, гарантированно безопасен и не генерирует исключений.

**Единый конверт IPC (`protocol_version = 1`):** во всех командах, ответах и событиях используется единое имя поля `req_id` (убираем `id` vs `req_id`), `generation_id: int`, `job_id: str | None`:

```json
// Handshake сразу после старта worker (Worker -> GUI)
{
  "protocol_version": 1,
  "event": "ready",
  "generation_id": 3,
  "req_id": null,
  "job_id": null,
  "payload": {
    "available_backends": ["bs_roformer_infer", "demucs_native"],
    "unavailable_backends": { "pymss": "ModuleNotFoundError: No module named 'pymss'" }
  }
}

// Команда infer (GUI -> Worker)
{
  "protocol_version": 1,
  "req_id": "req-102",
  "generation_id": 3,
  "command": "infer",
  "job_id": "7f3c9c80-...",
  "snapshot": { "...": "JobRequestSnapshot" }
}

// Ответ (Worker -> GUI)
{
  "protocol_version": 1,
  "req_id": "req-102",
  "generation_id": 3,
  "job_id": "7f3c9c80-...",
  "status": "success",
  "data": { "...": "JobResult" },
  "error": null
}
```

При `status == "error"` возвращается объект `{"code": str, "message": str, "recoverable": bool}` (например `CUDA_OOM`, `CORRUPT_ARTIFACT`, `ARTIFACT_OFFLINE_MISSING`, `UNSUPPORTED_INPUT`, `STEM_SET_MISMATCH`, `OUTPUT_LENGTH_MISMATCH`, `LOCAL_ARTIFACT_MODIFIED`, `UNSAFE_CHECKPOINT_PICKLE`).

---

## 4. Аудиоконтракт и `derived_outputs`

### 4.1. Строгая граница между `AudioPipeline` и `BackendAdapter`

1. **Декодирование, чтение и каналы (`AudioPipeline`)**:
   - Открывает `input_file` **один раз**, считывает содержимое, проверяет `input_fingerprint` (`size_bytes`, `sha256`) именно на прочитанных байтах и декодирует их (`soundfile`, fallback на `ffmpeg`), запоминая `source_sr`, `original_channels`. Если `original_channels not in (1, 2)` -> `UNSUPPORTED_CHANNELS`.
   - Проверяет `np.isfinite(audio)` и `len(audio) > 0`; иначе `UNSUPPORTED_INPUT`.
   - При несовпадении каналов с `canonical_channels`:
     - `original_channels == 1` и `canonical_channels == 2`: дублирует канал в `(N, 2)` (`original_mono = True`);
     - `original_channels == 2` и `canonical_channels == 1`: применяет `audio_contract.stereo_to_mono_policy`: `"average"` -> `(L + R) * 0.5` в `(N, 1)`, `"reject"` -> `UNSUPPORTED_CHANNELS`.
   - Политика DC-смещения: в v1 принудительное удаление DC (high-pass фильтр) **не применяется**, чтобы не искажать фазу и низкочастотный спектр.
2. **Ресемплинг (`AudioPipeline` — единственный владелец)**:
   - Библиотека ресемплинга: **`soxr.resample(..., quality="HQ")`** (детерминированный CPU-алгоритм).
   - Если `source_sr != native_sample_rate`: ресемплирует один раз перед вызовом адаптера. Целевая длина при переходе `sr1 -> sr2` определяется алгоритмом `soxr` (`N_in = out.shape[0]`); при обратном ресемплинге `native_sample_rate -> source_sr` (если `sample_rate_mode == "source"`) выход выравнивается к `N_orig` с контролем допуска `<= 2` сэмпла (иначе ошибка).
3. **Исполнение (`BackendAdapter.separate`)**:
   - Получает `np.ndarray` (`float32`, C-contiguous, `(N_in, C_model)`, `native_sample_rate`).
   - **Нулевой вход vs вырожденная нормализация**:
     - если вход полностью нулевой (`max(abs(audio)) == 0.0`): адаптер безопасно возвращает нулевые массивы той же формы без `NaN`/`Inf`;
     - если вход ненулевой (`max(abs(audio)) > 0.0`), но с нулевой/вырожденной дисперсией (`std < 1e-12`, например постоянный DC-сигнал): адаптер **не имеет права делить на ноль** (`denom = max(std, eps)` или пропуск масштабирования на `std`) и **не приравнивает такой сигнал к тишине** с принудительным обнулением.
   - Внутреннюю нормализацию (например `(x - mean) / std`) адаптер обязан полностью обратить до возврата.
   - Возвращает `RawSeparationOutput`: допускается небольшое отклонение длины хвоста `abs(N_out - N_in) <= spec.audio_contract.length_tolerance_samples`.
4. **Проверка формы и выравнивание выхода (`AudioPipeline` после адаптера)**:
   - Проверяет точное совпадение ключей: `set(raw.stems.keys()) == set(spec.stems)` -> иначе `STEM_SET_MISMATCH`.
   - Для каждого массива в `raw.stems` проверяет: `isinstance(arr, np.ndarray)`, `arr.ndim == 2`, `arr.shape[1] == canonical_channels`, `arr.dtype == np.float32`, `np.isfinite(arr)` -> иначе `INVALID_MODEL_OUTPUT`; при не-C-contiguous памяти выполняет `np.ascontiguousarray(arr, dtype=np.float32)`.
   - Проверяет `raw.actual_sample_rate == native_sample_rate` -> иначе `INVALID_MODEL_OUTPUT`.
   - Проверяет `abs(N_out - N_in) <= length_tolerance_samples` -> иначе `OUTPUT_LENGTH_MISMATCH`.
   - Выравнивает только хвост (`pad` нулями в конце или `trim` конца до `N_in`) с логированием предупреждения, если `N_out != N_in`. **После этой границы длина всех стемов строго равна `N_in`.**
   - Примечание по фазе/сдвигу: допустимость хвостового pad/trim для каждой архитектуры подтверждается в Фазе 0/4 тестом временного выравнивания (не одной только длиной!).
5. **Сведение моно и контроль амплитуды (`AudioPipeline`)**:
   - После расчёта `derived_outputs` (и финального ресемплинга, если `sample_rate_mode == "source"`), при `original_mono == True` каналы сводятся в моно через `(L + R) * 0.5`.
   - Проверяется `max_peak = max(abs(x))` по **всем** выходным сигналам задачи (актуально для `WAV_16`, `WAV_24`, `FLAC` и `MP3_320`, а для `WAV_32_FLOAT` — как предупреждение для воспроизведения):
     - при `clipping_policy == "warn_only"` и `max_peak > 1.0`: пишется предупреждение в `JobResult.warnings`;
     - при `clipping_policy == "linear_attenuate"` и `max_peak > 1.0`: все выходы задачи умножаются на единый коэффициент `attenuation_factor = 0.99 / max_peak` (сохраняет линейные пропорции между стемами и `derived_outputs`), `attenuation_factor` фиксируется в `JobResult` и `manifest.json`.

---

### 4.2. Контракт `derived_outputs` (замена `residual`)

В `ModelSpec` описываются явные производные выходы:

```json
// Модель с целевым vocals
"stems": ["vocals"],
"derived_outputs": [
  { "name": "instrumental", "operation": "mixture_minus", "sources": ["vocals"], "default_enabled": true }
]

// Модель с целевым instrumental (отдельное неконфликтующее имя дополнения!)
"stems": ["instrumental"],
"derived_outputs": [
  { "name": "vocals_complement", "operation": "mixture_minus", "sources": ["instrumental"], "default_enabled": true }
]
```

**Инварианты:**
1. Множество `stems` и множество `derived_outputs[*].name` **не пересекаются**.
2. Все `sources` обязаны входить в `stems`.
3. Операция `mixture - sum(sources)` выполняется в `AudioPipeline` в `float32` **до** финального линейного ослабления/квантизации/MP3-кодирования над сигналами одинаковой сетки `N_in`, частоты `native_sample_rate` и громкостной шкалы.
4. Для `MP3_320` в спецификации и UI явно указывается, что lossy-кодирование не сохраняет точное равенство `mix - stem == residual` после декодирования MP3.

---

## 5. Машина состояний задачи, поколения Worker и гонка отмены

### 5.1. Переходы состояний задачи (`JobStatus`)

```text
                cancel()
  PENDING ────────────────────────► CANCELLED (terminal)
     │
     │ worker READY + SessionKey
     ▼
  PREPARING (артефакты + load) ───(error)──► FAILED (terminal)
     │                        └───(cancel)─► CANCELLED (terminal)
     ▼
  SEPARATING (separate) ──────────(error)──► FAILED (terminal)
     │                        └───(cancel)─► CANCELLED (terminal)
     ▼
  EXPORTING (до commit point) ────(error)──► FAILED (terminal)
     │                        └───(cancel)─► CANCELLED (terminal)
     │
  ═══ COMMIT POINT: атомарная публикация target_dir с manifest.json ═══
     │
     ▼ (после commit point отмена не откатывает результат)
  FINISHED (terminal, 100%, JobResult зафиксирован)
```

**Правило гонки отмены и публикации (приоритет зафиксированного результата):**
1. **Гарантированный путь проверки**: `QueueManager` всегда знает точный `target_dir = snapshot.output_policy.target_dir` заранее (`<base_dir>/<safe_track_stem>__<job_id>`, без угадывания суффиксов и без молчаливого переименования в worker).
2. **Строгий порядок завершения при любом сбое или отмене активной задачи (независимо от последнего полученного события этапа — `PREPARING`, `SEPARATING` или `EXPORTING`)**:
   worker мог опубликовать результат и упасть до того, как GUI обработал событие `EXPORTING`. Поэтому после `остановки и ожидания полного завершения worker` `QueueManager` **всегда** проверяет `target_dir/manifest.json` (существование, валидность схемы, совпадение `job_id`, наличие всех файлов результата `> 0` байт) и лишь затем выполняет **единственный терминальный переход** (`FINISHED` либо `CANCELLED`/`FAILED`).
   Синтетический callback `worker_stopped` **не имеет права** самостоятельно переводить задачу в `CANCELLED`/`FAILED` до выполнения этой проверки в `QueueManager`.
3. До **Commit Point** (запись идёт только в `<base_dir>/.staging-<job_id>/`) `target_dir` отсутствует: staging удаляется, задача переходит в `CANCELLED` (или `FAILED` при ошибке).
4. **Commit Point** — атомарное переименование `<staging_dir>` в `<target_dir>` (внутри которого уже лежит `manifest.json` с `job_id`). Если worker погиб или получил `cancel()` уже после переименования, проверка в п. 2 находит валидный `target_dir/manifest.json` и переводит задачу в `FINISHED` (восстановление `JobResult` по манифесту).
5. Каждая задача переходит в терминальное состояние (`FINISHED` / `FAILED` / `CANCELLED`) **ровно один раз**.
6. **Границы восстановления (Recovery Scope)**: гарантируется восстановление состояния активной задачи при падении или принудительном завершении **worker-процесса** в рамках текущей сессии GUI. Восстановление очереди после падения/перезапуска самого GUI-процесса требует персистентного журнала задач на диске (не входит в v1), а защита от внезапного отключения питания — дополнительных гарантий синхронизации записи на уровне ФС (`fsync`).

---

### 5.2. Владение `generation_id` и контракт `WorkerClient`

1. **Единственный владелец `generation_id` — `WorkerClient`**. `QueueManager` получает текущее `generation_id` от `WorkerClient`, но сам не инкрементирует и не меняет его.
2. **Монотонность и строгий порядок перезапуска**:
   - `start()` под `self._lock` проверяет, что старый процесс полностью завершён (и его Job Object закрыт), и только затем увеличивает `generation_id += 1` и запускает новый процесс с `--generation <id>`.
   - До запуска нового процесса не допускается одновременное существование двух активных worker-процессов.
3. **Windows Job Object (обязательно, без окна гонки)**:
   - Дочерний процесс worker создаётся приостановленным (`CREATE_SUSPENDED`), **до запуска исполнения** привязывается к Windows Job Object (`AssignProcessToJobObject` с `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), и только затем возобновляется через `ResumeThread`. При `stop()` (или падении GUI) закрытие handle Job Object гарантированно завершает `python.exe` и все дочерние процессы (`ffmpeg` / backend).
4. **Handshake `READY` без удержания блокировки чтения**:
   - Ожидание события `ready` (`protocol_version == 1`, совпадающий `generation_id`) в `start()` происходит через `threading.Event.wait(timeout=STARTUP_TIMEOUT_SEC)` **вне `self._lock`**, чтобы поток `_read_stdout` не блокировался при доставке `ready`.
   - При таймауте или падении до `ready` Job Object закрывается, `start()` дожидается смерти процесса и возвращает `WORKER_START_FAILED`. `QueueManager` переводит текущую задачу в `FAILED` и останавливает автозапуск очереди (никакого бесконечного цикла рестартов).
5. **Потокобезопасное извлечение callbacks и защита от двойного завершения**:
   - Потоки `_read_stdout(proc, gen_id)` и `_read_stderr(proc, gen_id)` работают только с локальной ссылкой `proc` и `gen_id`.
   - В `stop()` и `_on_process_exit(gen_id)`: под `self._lock` из `pending_requests` извлекаются (`pop`/копия + `clear()`) все незавершённые запросы, блокировка **освобождается**, и только вне `self._lock` вызываются их callbacks со статусом `"worker_stopped"`.
   - Поскольку запрос удаляется из `pending_requests` атомарно при первом срабатывании (ответ, `stop()` или падение), повторный вызов callback для одного `req_id` невозможен.
   - Синтетический ответ `"worker_stopped"` доставляется ожидающему запросу, даже если его `generation_id` уже помечен как устаревший (чтобы запрос не повис навсегда); при этом в `QueueManager` окончательное решение о статусе задачи (особенно в `EXPORTING`) принимается только после ожидания смерти worker и проверки публикации.

---

## 6. Жизненный цикл артефактов, локальный импорт и транзакционный экспорт

### 6.1. `ArtifactStore`: OS-блокировки, целостность и защита путей

1. **Защита путей**: `backend_id`, `model_id`, `revision`, `filename` проходят проверку `^[a-zA-Z0-9._-]+$` (запрет `..`, `/`, `\`, `:`), а целевой путь проверяется через `target.resolve().is_relative_to(managed_root.resolve())`.
2. **OS-блокировка скачивания**: вместо пассивного marker-файла используется блокировка уровня ОС (`msvcrt.locking` / эксклюзивный `CreateFileW` на `.download.lock`). При аварийном убийстве процесса ОС автоматически снимает блокировку — зависших lock-файлов не остаётся.
3. **Атомарная готовность многофайловой модели**:
   - Артефакты качаются в `<managed_root>/<backend_id>/<model_id>/<revision>/.partial/<filename>.part`.
   - Каждый файл проверяется по `size_bytes` и `sha256` (обязательно для `builtin` и `local`) и переносится через `os.replace`.
   - Только после проверки **всех** обязательных артефактов создаётся маркер `.ready.json` (тоже через `.partial` + `os.replace`). Модель считается готовой только при наличии валидного `.ready.json`.
4. **Аварийная уборка**: при инициализации `ArtifactStore` (и при открытии `QueueManager`) сканирует `.partial` и `.staging-*` директории и удаляет только те из них, для которых **удалось захватить эксклюзивную OS-блокировку** на соседнем lock-файле (`.partial.lock` рядом с `.partial/` и `.staging-<job_id>.lock` рядом с `.staging-<job_id>/`). Рабочий процесс на всё время записи обязан удерживать эту эксклюзивную OS-блокировку — это гарантирует, что второй запущенный экземпляр приложения не удалит активный staging или скачивание, а на Windows открытый дескриптор lock-файла не заблокирует `os.replace(staging_dir, target_dir)`.
5. **Legacy-кэш и `offline_mode`**:
   - При `offline_mode == True` любые сетевые обращения запрещены (`ARTIFACT_OFFLINE_MISSING`).
   - Файлы из старого кэша `~/.cache/bs-roformer-infer/` используются только после успешной проверки `size_bytes` + `sha256` из каталога (без автоматического удаления чужого/старого кэша при несовпадении).
   - Повреждённые файлы в управляемом `ArtifactStore` (`source == "builtin"`) удаляются и перекачиваются (если не `offline_mode`).

---

### 6.2. Безопасность импорта локальных моделей (`source == "local"`)

1. Автоматический fallback на `weights_only=False` (как в [worker_process.py](../../../src/app/inference/worker_process.py#L299-L303)) **полностью запрещён** для локальных моделей.
2. Допустимы только `.safetensors` либо `.ckpt`/`.pth`/`.pt`/`.th`, загружаемые **строго с `weights_only=True`** (при ошибке -> `UNSAFE_CHECKPOINT_PICKLE`).
3. Конфиги разбираются строго через `yaml.safe_load` / `json.load`.
4. Валидация совместимости `config + weights` выполняется в изолированном подпроцессе с таймаутом `15s` на CPU.
5. Политика хранения: `copy` (копирование в `%LOCALAPPDATA%\BSRoFormer Studio\custom_models\<id>\`) или `reference` (ссылка с записью SHA-256 всех файлов в `ModelSpec.artifacts`). Чтобы исключить окно TOCTOU между проверкой SHA-256 и открытием файла адаптером (в том числе изменение исходного файла во время самого копирования), в режиме `reference` `ArtifactStore` копирует байты во временный `.partial`-файл в `<managed_root>/local_verified_cache/<revision>/`, вычисляет SHA-256 **уже у скопированных байтов до публикации копии** и только при точном совпадении с `ModelSpec.artifacts` атомарно публикует её через `os.replace`, передавая в `BackendAdapter` путь **только к этой проверенной копии** (при несовпадении `.partial` удаляется и возвращается `LOCAL_ARTIFACT_MODIFIED`). **Исходные файлы пользователя никогда не удаляются автоматически.**

---

### 6.3. Транзакционная публикация директории результата

Пофайловый перенос и многошаговая перезапись директорий (`OVERWRITE_DIR`) **исключены из v1**. Каждый запуск публикует неизменяемую директорию результата атомарно:

1. **Staging на том же томе и OS-блокировка**: все стемы, `derived_outputs` и `manifest.json` (содержащий `job_id`, `request_digest`, `result_compat_digest`, `spec_digest`, `resolved_options`, `input_fingerprint`, `created_files`, `attenuation_factor`, `warnings`) пишутся внутри `<base_dir>/.staging-<job_id>/`. На всё время жизни `.staging-<job_id>/` worker удерживает эксклюзивную OS-блокировку на соседнем файле `<base_dir>/.staging-<job_id>.lock` (вне переименовываемой папки, чтобы не мешать `os.replace` на Windows и не оставлять lock внутри `target_dir`); после `os.replace` или удаления staging lock-файл закрывается и удаляется.
2. **Политика конфликтов на уровне всего набора (OS-блокировка `.publish.lock` в `base_dir`)**:
   - `NEW_RUN_DIR` (политика по умолчанию): целевая директория имеет заранее зафиксированное детерминированное имя `<safe_track_stem>__<job_id>` (полный UUID `job_id`, хранится в `snapshot.output_policy.target_dir`). Под `.publish.lock` проверяется отсутствие `target_dir` и выполняется единый атомарный `os.replace(staging_dir, target_dir)` (при неожиданном `FileExistsError` — явная ошибка `PUBLISH_CONFLICT` без скрытого переименования пути, чтобы `QueueManager` всегда знал точный `target_dir`). Существующие результаты никогда не затрагиваются и не перезаписываются.
   - `SKIP_IF_COMPATIBLE`: перед стартом инференса worker разрешает `"auto"`-параметры и устройство, фиксирует `precision`/`seed` (если применимо) и вычисляет `result_compat_digest` (с учётом `backend_runtime_version`), затем под `.publish.lock` проверяются манифесты существующих директорий в `base_dir`. Совместимым считается набор, у которого совпадает **`result_compat_digest`** и присутствуют все перечисленные в `manifest.json` файлы (> 0 байт).
     - Если совместимый набор найден — инференс не запускается; возвращается `JobResult` с текущим `job_id`, `skipped_existing = True`, `reused_from_job_id`, `created_files = []` и `existing_files = [...]`.
     - Если совместимого набора нет (в т.ч. есть только старый WAV при запросе MP3 или другое разрешение `auto`) — задача выполняется и публикуется атомарным `os.replace` в свою детерминированную директорию `snapshot.output_policy.target_dir` (`<safe_track_stem>__<job_id>`). Смешанные наборы полностью исключены.
3. Если ошибка или отмена случилась **до** `os.replace` в `target_dir` — удаляется только `.staging-<job_id>/`; существующие папки остаются нетронутыми.

---

## 7. Зависимости и установленный Windows runtime

Схема дистрибуции ([paths.py](../../../src/app/core/paths.py#L74-L89), [setup.iss](../../../installer/setup.iss#L9)): GUI (`.exe`) и AI runtime (`runtime/python.exe`) разделены.

1. По итогам Фазы 0 ([PHASE0_FINDINGS.md](PHASE0_FINDINGS.md)) в Фазе 4 добавлены `demucs-infer==4.4.0` + `soxr>=1.2.0` (`torch 2.6.0+cu124`). Перед Фазой 5 проведена сравнительная проверка `pymss==2.5.0` vs `pymss-core==0.1.18`: в `2.5.0` в `model_catalog.json` добавлены полные `sha256` для всех 345 моделей и пакет ставится без конфликтов с `torch 2.6.0+cu124`. В Фазе 5 `bs-roformer-infer` удаляется как дубль и заменяется на `pymss==2.5.0` (с его транзитивным деревом зависимостей для покрытия всех архитектур и моделей очистки/реставрации). Все зависимости фиксируются синхронно в [pyproject.toml](../../../pyproject.toml), [requirements.txt](../../../requirements.txt), `uv.lock` и манифесте `runtime-cu124.zip` ([setup.iss](../../../installer/setup.iss#L9)).
2. Конфликты `torch`/`torchaudio` (`cu124`) проверены в изолированном `uv.lock` в Фазе 0; при изменении [pyproject.toml](../../../pyproject.toml) в Фазе 4/5 повторяется `uv lock` и проверка в чистом runtime.
3. Каждая фаза с изменением runtime проверяется запуском собранного приложения на чистой Windows вне `.venv` репозитория (CUDA + CPU + `offline_mode`).

---

## 8. Критерии приёмки каждого этапа (Acceptance Criteria)

### Фаза 0 — Исследование и PoC
- В `uv.lock` зафиксированы совместимые версии для `bs-roformer-infer` и `demucs` (и решение по `pymss`).
- Подтверждён запуск обеих архитектур во внешнем portable runtime (CUDA + CPU + offline после предзагрузки весов).
- Зафиксированы фактические параметры `Demucs`, `sha256`, `size_bytes`, временное выравнивание и поведение на тишине.

### Фаза 1 — Контракты и схемы
Обязательные **позитивные** unit-тесты:
- валидация `ModelSpec` для `bs_roformer`, `htdemucs_6s` и `local`;
- десериализация `JobRequestSnapshot` с глубокой заморозкой вложенных структур;
- валидация `derived_outputs` без пересечений имён.

Обязательные **негативные** unit-тесты:
- отклонение неизвестного параметра (`UNKNOWN_PARAMETER`);
- выход числового параметра за `[min, max]` и неверный `enum`;
- отклонение несовместимой `schema_version`;
- отклонение `ModelSpec`, где имя в `derived_outputs` совпадает с именем в `stems`;
- отклонение path traversal (`..`, `/`, `\`, `CON`) в `filename` и именах стемов;
- проверка, что вложенные словари в `JobRequestSnapshot` не допускают мутации (`TypeError`).

Статические проверки: `.venv\Scripts\ruff check src/ tests/`, `.venv\Scripts\basedpyright` (strict), `.venv\Scripts\pytest`.

### Фаза 2 — Очередь, снимки и отмена worker
- **Изоляция снимка**: постановка `Job A` -> изменение модели и параметров в GUI -> запуск `Job A` выполняется со снимком `A`; подмена `input_file` между постановкой и запуском -> `FAILED` (`INPUT_FILE_MODIFIED`).
- **Гонка отмены**: `start(Job A)` -> `cancel(Job A)` -> `start(Job B)` -> доставка позднего события/ответа с `generation_id(A)` и `job_id(A)` не меняет состояние и результат `Job B`.
- **Чистота завершения**: при `stop()` завершаются все `pending_requests`, в ОС не остаётся дочерних процессов `worker`/`ffmpeg`, а отказ `READY`-handshake переводит задачу в `FAILED` без бесконечного цикла рестартов.

### Фаза 3 — Адаптер BS-RoFormer и `AudioPipeline`
- **Фаза 3a (перенос 1:1)**: на эталонном входе (`44.1 kHz`, stereo, фиксированное окружение, CPU `fp32`, фиксированный `seed`) выход совпадает с прежним `worker_process.py` с `max_abs_diff <= 1e-6`.
- **Фаза 3b (`AudioPipeline`)**:
  - корректные `sample_rate`, длительность и каналы для входов `44.1 kHz` и `48 kHz`, `mono` и `stereo`;
  - граничные входы: короткий сигнал (`0.5 s`), длина меньше 1 чанка, длина не кратная `hop_length`, полностью нулевой сигнал (нулевой выход без `NaN`/`Inf`) и **постоянный ненулевой DC-сигнал** (`std == 0`, но `max(|x|) > 0` — проверка отсутствия деления на ноль и отсутствия ложного обнуления как «тишины»);
  - **раздельные проверки `derived_outputs` и выравнивания `AudioPipeline`**:
    1. *Формула `derived_outputs`*: на фиксированном `mix` и заданном мок-выходе `y` проверяется совпадение `residual` с заранее вычисленным независимым ожидаемым массивом (`max_abs_diff <= 1e-6`), без использования тавтологии `y + residual == mix`;
    2. *Преобразования `AudioPipeline`*: мок-адаптер с заранее известным эталонным выходом (известные частота, амплитуда и фаза синусоиды/импульса) проверяет ресемплинг, моно/стерео, `pad/trim` хвоста и единый `linear_attenuate` (искусственно внесённый сдвиг/масштаб/перестановка каналов гарантированно ловится);
    3. *Временное выравнивание реального backend*: отдельный эталонный тест на реальной модели подтверждает отсутствие фазового/временного сдвига отсчётов относительно исходной сетки;
  - для модели с целевым выходом `instrumental` дополнение сохраняется как `vocals_complement` и не перезаписывает `instrumental`;
  - проверка совместимости `SKIP_IF_COMPATIBLE`: существующий WAV-набор **не** вызывает пропуск задачи на MP3, а совместимый набор с тем же `result_compat_digest` пропускается с корректным `JobResult` (`created_files == []`, заполненные `reused_from_job_id` и `existing_files`);
  - проверка аварийного завершения **во время публикации** (имитация при локально известном этапе как `EXPORTING`, так и ещё не обновлённом в GUI `SEPARATING`):
    - убийство до commit point -> целевой каталог не появляется/не изменён, `.staging-*` убран при восстановлении (но активный `.staging-*` другого запущенного процесса с удержанным `.staging-<job_id>.lock` не трогается);
    - убийство сразу после переименования в `target_dir` -> `QueueManager` дожидается смерти worker, проверяет `target_dir/manifest.json` независимо от последнего полученного события этапа и фиксирует `FINISHED` (а не `CANCELLED`/`FAILED`).

### Фаза 4 — Вертикальный срез Demucs (`htdemucs` / `htdemucs_6s`)
- Сквозной сценарий: выбор из каталога -> загрузка с OS-lock и проверкой `sha256` + `.ready.json` -> инференс 4/6 стемов -> публикация директории с `manifest.json` -> отмена на середине -> повторный запуск.
- Обработка `CUDA OOM`, обрыв загрузки (восстановление после `.partial`), повреждение управляемого кэша (ошибка хеша -> перекачивание), проверка установленного Windows runtime (CUDA + CPU + `offline_mode`).

### Фаза 5 — Консолидация на PyMSS, расширенный каталог, GUI и локальный импорт
- Дублирующий пакет `bs-roformer-infer` удалён; единый `PyMSSAdapter` (`pymss==2.5.0`) покрывает `bs_roformer`, `mel_band_roformer`, `mdx23c`, `scnet`, `bandit_v2`, `apollo`, `vr` с `TTA`/`batch_size`/`progress_callback`/отменой и явным отклонением `bf16`.
- Полный каталог (курируемый `builtin` + каталог PyMSS с `sha256`, включая De-Reverb / De-Bleed / Denoise / Apollo Restoration) работает на холодном старте без импорта `torch`/`pymss`; отказ одного провайдера не скрывает модели других backend.
- Обновлённый GUI: фильтрация по категориям/задачам и поиск в `ModelSelectorDialog`, управление `TTA`/параметрами/политиками экспорта без мутации снимков в очереди.
- Миграция старого `settings.json` (legacy `selected_model` через `legacy_ids`, удаление устаревшего `create_subfolder_per_track`) без сбоев.
- Локальный чекпоинт, требующий `weights_only=False`, отклоняется (`UNSAFE_CHECKPOINT_PICKLE`) без автофоллбэка и без удаления файла пользователя; модификация `reference`-файла после импорта фиксируется по SHA-256 и отклоняется (`LOCAL_ARTIFACT_MODIFIED`).
- Финальный прогон после последних правок: `uv lock --check --offline`, `.venv\Scripts\ruff check src/ tests/`, `.venv\Scripts\basedpyright`, `.venv\Scripts\pytest` и проверка собранного дистрибутива.

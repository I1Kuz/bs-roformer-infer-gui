# План развития: Audio Preview / Stem Mixer (`P0–P2`) и AI Audio Lab (`L1–L4`)

Документ детализирует следующие две очереди развития проекта после завершения `M0–M4` ([MODEL_HUB_AND_MODELS_PLAN.md](MODEL_HUB_AND_MODELS_PLAN.md)) и опирается на разделы 3, 5 и 8 файла [PLAN.md](PLAN.md).

---

## 0. Сквозные ограничения и контракты (общие для обеих фич)

Перед реализацией `P1` и `L1` фиксируются архитектурные правила, чтобы не сломать сборку `.exe`, кэш результатов и детерминизм:

1. **Граница Thin GUI ↔ External Runtime ([build_windows.bat](../../../build_windows.bat#L37-L49), [paths.py](../../../src/app/core/paths.py#L74-L130)):**
   - В собранный PyInstaller `.exe` сознательно **не входят** `numpy`, `scipy`, `soundfile`, `soxr`, `torch`, `pymss`, `demucs_infer`, `yaml`, `requests` (и для микшера туда же пойдёт `--exclude-module sounddevice`).
   - GUI-процесс отвечает только за Tkinter UI, передачу команд/путей и отображение облегчённых структур (прогресс, скаляры анализа, массив пиков waveform из 400–800 float'ов для `Canvas`).
   - Декодирование аудио, ресемплинг (`soxr`), DSP-анализ (`LUFS` / `BPM` / `Key` / `Silence`), реалтайм-воспроизведение и постобработка выполняются строго во внешнем `get_python_exe()` (`runtime\python.exe` в установленном бандле, `.venv\Scripts\python.exe` в разработке) с проверкой `is_usable_external_python()`.

2. **Изоляция `JobRequestSnapshot` и `PublishManifest` ([contracts.py](../../../src/app/inference/contracts.py#L837-L960)):**
   - Параметры прослушивания (громкость, Solo/Mute, A/B-режим, пропуск тишины в плеере) и результаты трек-анализа **не затрагивают** `ModelSpec.spec_digest()`, `request_digest` и `result_compat_digest`.
   - Сохранение кастомного микса из Stem Mixer или запуск цепочки/DSP пишет артефакты в отдельный каталог результата с собственным манифестом; исходный опубликованный результат `JobResult` не перезаписывается.

3. **Версионирование и санитизация:**
   - Новые персистентные структуры (`ChainSpec`, `AudioAnalysisReport`, `DspStageSpec`) получают собственные явные поля версии (`schema_version = 1` / `analysis_version = 1`) и `reject_unknown_keys` на входе IPC, но толерантное чтение кэша.
   - Новые поля настроек `SettingsManager` (`preview_master_volume`, `preview_level_match`, `lab_user_chains`, `lab_batch_by_stage`) проходят явную валидацию типов и диапазонов при загрузке `settings.json`.

4. **Локализация (`en` и `uk`):**
   - Все новые строки UI добавляются синхронно в `En` и `Uk` ([i18n.py](../../../src/app/core/i18n.py)) и проходят `tests/test_i18n.py`.

---

## Часть I — Audio Preview, A/B Comparison и Stem Mixer (`P0–P2`)

**Цель:** дать пользователю мгновенное прослушивание и точное сравнение `Original ↔ Result` и баланс стемов сразу после завершения задания — без ручного открытия папки и внешней DAW.

### Этап P0 — `audio_engine`: движок микшера и изолированный аудио-плеер

#### 1. Выбор аудио-бэкенда и зависимость
- Добавить `sounddevice>=0.5.0` (PortAudio WASAPI/DirectSound/MME) в `pyproject.toml` + обновить `uv.lock`.
- Добавить `--exclude-module sounddevice` в [build_windows.bat](../../../build_windows.bat).
- Реализовать абстракцию вывода `AudioOutputSink` с двумя реализациями:
  - `SoundDeviceSink` (основная, `float32` stereo callback stream, `blocksize=1024`, выбор устройства вывода или системное по умолчанию);
  - `WinmmWaveOutSink` (резервная через `ctypes.windll.winmm` в `PCM 16-bit`, если PortAudio-устройство недоступно или драйвер выдаёт ошибку открытия).

#### 2. Ядро микширования `StemMixerEngine` (`src/app/audio_engine/mixer.py`)
Выделяется в чистый модульный класс на `numpy`, тестируемый без звуковой карты:
- **Источники сессии (`MixerTrack`):**
  - `original` — исходный файл из `snapshot.input_file`;
  - `stems` — все стемы из `job.result.created_files` или `job.result.existing_files` (когда сработал `SKIP_IF_COMPATIBLE`);
  - `derived` — производные файлы (например, `instrumental`);
  - **Автоматический виртуальный `residual`:** если модель одно-стемная (например, `bs-roformer-resurrection-inst` или `mdx23c_d1581`) и пользователь не экспортировал `derived`, движок опционально рассчитывает разницу `Original - ActiveStem` в памяти для A/B-прослушивания остатка.
- **Выравнивание частоты дискретизации и длины (Sample-accurate sync):**
  - При `SampleRateMode.NATIVE` (например, исходник `48000 Hz`, стемы `44100 Hz`) все дорожки сессии приводятся к единому `playback_sr` (частоте экспорта или поддерживаемой частоте устройства, предпочтительно `44100`/`48000`) через `soxr.resample(..., quality="HQ")` один раз при загрузке сессии и выравниваются до единого `total_frames` паддингом нулями в конце.
  - Переключение `Original ↔ Stems` не меняет ни темп, ни высоту тона, ни текущую позицию воспроизведения `cursor_frame`.
- **Компенсация громкости `attenuation_factor` (Level-matched A/B):**
  - [audio_pipeline.py:439-445](../../../src/app/inference/audio_pipeline.py#L439-L445) при `ClippingPolicy.LINEAR_ATTENUATE` масштабирует все выходы на `attenuation_factor < 1.0`.
  - По умолчанию при `level_match=True` дорожка `original` воспроизводится с коэффициентом `attenuation_factor` из `manifest.json`, чтобы при сравнении A/B оригинал не казался искусственно громче ослабленных стемов. Переключатель «Equal Loudness / Level Match» доступен прямо в панели.
- **Логика `Solo / Mute`, `Gain` и `A/B`:**
  - Диапазон громкости каждого стема: `0.0 .. 1.5` (`0% .. 150%`, ~до `+3.5 dB`), master: `0.0 .. 1.0`.
  - Стандартная DAW-логика: если хотя бы у одного стема включён `solo=True`, звучат только соло-дорожки без `mute=True`; иначе звучат все дорожки с `mute=False`.
  - Режим **A/B (`ab_mode: "mix" | "original" | "stem:<name>"`)**:
    - `"mix"` играет сумму активных стемов по их текущим фейдерам и Solo/Mute (не сбрасывая настройки пользователя);
    - `"original"` играет только `Original` (с учётом `level_match`);
    - быстрый клик A/B переключает `"original" ↔ "mix"` с линейным кроссфейдом `8 ms` (~350 сэмплов) для устранения щелчков.
  - Защита от клиппинга на мастере: soft-clamp / `np.clip(-1.0, 1.0)` + флаг `clipped_recently` для индикатора в GUI.
- **Управление памятью на длинных треках:**
  - Заранее оценивать размер буферов: до суммарного порога (например `<= 512 MB` в `float32`) держать декодированные/ресемплированные массивы в RAM для мгновенного seek без задержек диска;
  - при превышении порога (длинные миксы + 6 стемов) переводить дорожки во временный unbuffered `raw float32` файл на диске с `np.memmap` (или потоковое чтение через `soundfile.SoundFile.seek`), с гарантированным удалением темп-буферов при закрытии сессии.

#### 3. Подпроцесс воспроизведения `player_process.py` + `AudioPlayerClient`
- Отдельный долгоживущий дочерний процесс во внешнем `runtime\python.exe` (аналогично `worker_process.py`, без захвата CUDA VRAM!).
- Контракт IPC по stdio (JSON lines, `generation_id` для изоляции устаревших событий):
  - Команды GUI → Player: `load_tracks`, `play`, `pause`, `stop`, `seek(sec)`, `set_ab(mode)`, `set_level_match(bool)`, `set_master(gain)`, `set_track(track_id, gain, mute, solo)`, `set_loop(enabled, start_sec, end_sec)`, `shutdown`.
  - События Player → GUI: `loaded(duration_sec, sample_rate, tracks, waveform_peaks, attenuation_factor)`, `telemetry(position_sec, playing, peak_left, peak_right, track_peaks, clipped)`, `ended`, `error(code, message)`.
- GUI опрашивает очередь событий раз в `30–50 ms` (только обновление ползунка/таймера/VU-индикаторов, 0 блокировки Tk).
- На `MainWindow.destroy()` / закрытии плеера клиент корректно шлёт `shutdown` и завершает процесс (включая Job Object на Windows).

---

### Этап P1 — Встроенный Preview / A/B & Stem Mixer UI и интеграция с очередью

1. **Интеграция с [queue_panel.py](../../../src/app/gui/widgets/queue_panel.py) и [main_window.py](../../../src/app/gui/main_window.py):**
   - В контекстном меню завершённой задачи ([queue_panel.py:186-188](../../../src/app/gui/widgets/queue_panel.py#L186-L188)) добавить пункты **«Прослушать / Stem Mixer» (`Listen / Stem Mixer`)** и **«Анализ трека (Audio Lab)»**.
   - Двойной клик по завершённой строке очереди открывает её в панели микшера (если раньше не назначено иное действие).
   - Кнопка быстрого открытия последней завершённой задачи в нижней панели или автоматическая подгрузка первого готового результата очереди (опционально/если плеер не играет другой трек).
   - Поддержка открытия **любой готовой папки вывода с `manifest.json`** (`Open Result Folder in Mixer...`).

2. **Виджет `StemMixerPanel` (`src/app/gui/widgets/stem_mixer_panel.py`):**
   - Компактная сворачиваемая док-панель в нижней части `MainWindow` (или открепляемое окно при желании; по умолчанию свёрнута, раскрывается при выборе готового трека):
   - **Транспорт и A/B-панель:**
     - Название трека, модель, `SR` и бейдж `Attenuated x0.84` (если применимо).
     - Кнопки `▶ Play / ⏸ Pause`, `⏹ Stop`, переход в начало, переключатель **`Loop [A–B]`** с маркерами начала/конца фрагмента.
     - Интерактивная шкала с **Waveform-профилем** (`tk.Canvas`, ~600 столбцов амплитуды; клик/перетаскивание = `seek`).
     - Крупная двухпозиционная кнопка **`A / B`** (`Original` vs `Stems Mix`) + горячая клавиша (например `Tab` в области плеера) и быстрые пилюли фильтрации (`Mix` | `Original` | быстрый solo на конкретный стем), плюс чекбокс `Level Match`.
     - Общий `Master` слайдер и индикатор клиппинга.
   - **Канальные полосы по стемам (динамически под 1–6+ стемов):**
     - Для каждого стема и включённого `derived_output`: имя, кнопки **`S` (Solo)** и **`M` (Mute)**, слайдер громкости `0%–150%`, двойной клик по слайдеру → `100%`, компактный индикатор пика уровня.
     - Предупреждение в UI при наличии warning о lossy MP3-смещении (если применимо).

---

### Этап P2 — Экспорт кастомного микса и A/B-сравнение моделей в Benchmark

1. **Экспорт пользовательского микса («Save Mix...»):**
   - Кнопка экспорта текущего баланса фейдеров/Solo/Mute в файл (`WAV 24-bit`, `WAV 32-float`, `FLAC 24-bit`, `MP3 320k`) с выбором пути или автоматическим именем `<track>__custom_mix.<ext>` в папке задачи.
   - Офлайн-рендеринг выполняется во внешнем runtime через ту же математику микширования (с `LINEAR_ATTENUATE` при перегрузе и отчётом пиков), исходные файлы и `manifest.json` не трогаются.

2. **A/B-сравнение моделей прямо из `BenchmarkDialog`:**
   - В [benchmark_dialog.py](../../../src/app/gui/dialogs/benchmark_dialog.py) добавить опцию **«Keep outputs for listening»** (по умолчанию выкл., чтобы не засорять диск).
   - Пока диалог открыт, пользователь может нажать **«Compare in A/B Player»** и быстро переключаться между `Original ↔ Модель 1 ↔ Модель 2` на одном и том же фрагменте и одних таймкодах (выгрузка временных папок — при закрытии диалога).

### Критерии приёмки аудиоплеера и микшера (`P0–P2`)
- В собранном frozen `.exe` микшер и плеер работают без `numpy`/`soundfile`/`sounddevice` в GUI-процессе.
- Unit-тесты `StemMixerEngine`: проверка правил `Solo`/`Mute`, сохранения пользовательских фейдеров при переключении `A/B`, линейного кроссфейда без NaN/щелчков, компенсации `attenuation_factor`, ресемплинга при несовпадении `source_sample_rate != export_sample_rate` (`SampleRateMode.NATIVE`), расчёта виртуального `residual` и экспорта кастомного микса.
- GUI-тесты `StemMixerPanel`: загрузка `JobResult` с `created_files` и с `existing_files` (`SKIP_IF_COMPATIBLE`), загрузка 6-стемной модели (`htdemucs_6s`) и 1-стемной модели.
- Интеграционный IPC-тест `AudioPlayerClient ↔ player_process` с загрузкой реального WAV/MP3, `seek`, `set_ab`, переключением треков без гонок поколений и чистым завершением процесса.

---

## Часть II — AI Audio Lab: анализ трека, DSP-утилиты и многошаговые цепочки (`L1–L4`)

**Цель:** объединить имеющиеся в Model Hub нейросетевые модели (`Vocals`, `De-Reverb`, `Denoise/De-Bleed`, `Apollo Restoration`) с быстрым DSP-анализом и постобработкой в единый конвейер без ручного перекладывания файлов между задачами.

### Этап L1 — Модуль анализа трека (`src/app/audio_lab/analyzer.py`)

Все вычисления выполняются в `get_python_exe()` поверх уже установленных `librosa`, `scipy`, `soundfile`, `soxr`, `numpy` (без GPU и без тяжёлых новых библиотек):

1. **Контракт `AudioAnalysisReport` (`analysis_version = 1`):**
   - `input_fingerprint` (`size_bytes`, `sha256`), `duration_sec`, `sample_rate`, `channels`.
   - **Динамика и громкость:**
     - Интегрированный **LUFS** (ITU-R BS.1770-4 K-weighted фильтр на `scipy.signal.lfilter` — бикуадные фильтры Stage 1 pre-filter + Stage 2 high-pass, скользящие окна `400 ms` с перекрытием 75%, абсолютный гейт `-70 LUFS` и относительный `-10 LU`);
     - `short_term_max_lufs` (3s окно), `lra_lu` (Loudness Range);
     - `rms_dbfs`, `sample_peak_dbfs`, **4x oversampled True Peak (`true_peak_dbtp`)**;
     - `clipped_samples` (счётчик `|x| >= 0.9999`), `dc_offset`.
   - **Темп и гармония:**
     - `bpm` (оценка + поправка на half/double-time в диапазоне `60..180`, если релевантна) и `bpm_confidence` (при низкой уверенности на шуме/речи UI помечает оценку как ориентировочную);
     - `musical_key` (24 класса major/minor по CQT chroma + профиль Krumhansl-Schmuckler), `camelot_key` (`1A..12B`), `key_confidence`.
   - **Тишина и структура:**
     - `leading_silence_sec`, `trailing_silence_sec` (при пороге, например `-50 dBFS`);
     - список внутренних пауз `silence_spans: list[tuple[float, float]]` (длительнее `min_silence_sec`).

2. **Дисковый кэш отчётов:**
   - `%LOCALAPPDATA%\BSRoFormer Studio\analysis_cache\<sha256[:16]>.json` с проверкой `analysis_version` и `input_fingerprint`, ограничением числа записей (например 500 последних) и толерантным чтением.

3. **GUI диагностики:**
   - Панель/карточка анализа с визуальной сводкой (LUFS / True Peak / BPM / Key / Camelot / Silence + бейджи предупреждений: перегрузка на входе, DC-смещение, длинная тишина в начале/конце) и быстрым переходом к DSP-фиксам из `L2`.

---

### Этап L2 — Классический DSP-процессор (`src/app/audio_lab/dsp.py`)

Чистый модуль преобразования аудио на CPU во внешнем runtime, совместимый с `AudioPipeline`-принципами (float32, NaN/Inf-guard, детерминизм, `manifest`):

1. **Операции (`DspOperation`):**
   - `trim_silence`: `threshold_db` (`-70..-20`), `pad_ms` (`0..2000`), `fade_ms` (`5..200`), режимы `leading_trailing` / `leading_only` / `trailing_only`. Защита: никогда не удаляет весь трек при ошибке порога (если всё ниже порога — ошибка `DSP_ALL_SILENT` / предупреждение без потери аудио).
   - `loudness_normalize`: `target_lufs` (`-24..-6`, по умолчанию `-14.0` или `-16.0`), `true_peak_ceiling_dbtp` (по умолчанию `-1.0`). Если линейное усиление до `target_lufs` превышает `true_peak_ceiling_dbtp`: режим `limit_to_ceiling` (пропорциональное снижение до потолка или soft lookahead peak limiter) либо строгий `cap_at_ceiling` без искажений.
   - `highpass_filter`: zero-phase (`sosfiltfilt`, Butterworth 2-го/4-го порядка), `cutoff_hz` (`20..200`, например 30 Hz от саб-гула или 80 Hz для голоса) + опция `remove_dc`.
   - `noise_gate`: плавный RMS-гейт с `threshold_db`, `attack_ms`, `release_ms`, `range_db` (максимальное подавление вместо жёсткого обрыва в 0).
2. **Контракт `DspStepSpec` и `dsp_digest`:**
   - Все параметры строго валидируются (типы, конечность float, диапазоны).
   - Вычисляется канонический digest операции + `scipy`/`soxr` версий для воспроизводимости.

---

### Этап L3 — Многошаговые цепочки: контракты и движок `ChainRunner`

#### 1. Спецификация цепочки (`src/app/inference/chains.py`)
- `ChainStep`:
  - `SeparateStep(step_id, model_id, stem_selector, raw_options, device_policy)` — `stem_selector` указывает, какой стем (или `derived_output`) пойдёт на вход следующему шагу;
  - `DspStep(step_id, operation, params)`.
- `ChainSpec(schema_version=1, id, name, description, steps, keep_intermediate: bool, export_format, clipping_policy, sample_rate_mode)`.
- **Жёсткая статическая валидация цепочки до старта (`validate_chain_spec`):**
  - проверка непустоты и уникальности `step_id`;
  - проверка каждого `SeparateStep`: `model_id` есть в `ModelManager`, `validate_model_options` проходит, `stem_selector` реально присутствует в `spec.stems` или `spec.derived_outputs`;
  - проверка совместимости цепочки в `offline_mode` (все веса локально присутствуют);
  - проверка, что финальный шаг порождает хотя бы один выходной файл.

#### 2. Встроенные пресеты цепочек (`src/app/models/catalog/chains.json`)
Пресеты хранятся как данные (при отсутствии конкретной модели в каталоге помечаются предупреждением и не падают при старте):
1. **`Clean Studio Vocal`:** `dynamic.pymss_engine.bs_roformer.model_bs_roformer_ep_317_sdr_12.9755` (`vocals`) → `dynamic.pymss_engine.mel_band_roformer.dereverb_mel_band_roformer_anvuew_sdr_19.1729` (`dry`) → `dynamic.pymss_engine.mel_band_roformer.denoise_mel_band_roformer_aufr33_sdr_27.9959` (`dry`) → `DSP: loudness_normalize (-16 LUFS, -1.0 dBTP)`.
2. **`Karaoke Clean Instrumental`:** `dynamic.pymss_engine.mel_band_roformer.model_mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956` / `dynamic.pymss_engine.bs_roformer.bs-roformer-resurrection-inst` → `dynamic.pymss_engine.mel_band_roformer.mel_band_roformer_denoise_debleed_gabox`.
3. **`Low-Quality MP3 / Demo Rescue`:** `dynamic.pymss_engine.apollo.apollo_lq_mp3_restoration` → `DSP: trim_silence + loudness_normalize (-14 LUFS)`.
4. **`Voice / Podcast Cleanup`:** `dynamic.pymss_engine.vr.uvr-denoise-lite` (`no_noise`) → `dynamic.pymss_engine.bs_roformer.dereverb_bs_roformer_anvuew_sdr_22.5050` (`dry`) → `DSP: highpass (80 Hz) + loudness_normalize (-16 LUFS)`.

#### 3. Движок исполнения `ChainRunner` (`src/app/inference/chain_runner.py`)
- **Промежуточные данные:** пишутся во внутреннюю папку `.chain_staging/<chain_run_id>/step_<idx>/` в **lossless `WAV 32-bit float`** (чтобы не накапливать квантизацию/MP3-артефакты между нейросетями!). Очищаются автоматически после успеха, если `keep_intermediate=False`.
- **Интеграция с очередью и отмена:**
  - каждый `SeparateStep` создаёт обычный `JobRequestSnapshot` через `JobPreparationService` и запускается на `QueueManager` (сохраняя изоляцию, `SessionKey`, watchdog/kill, восстановление после сбоя);
  - `DspStep` исполняется быстрым подпроцессом во внешнем `runtime\python.exe` с `cancel_event`;
  - отмена цепочки останавливает текущий шаг и не запускает последующие.
- **Пакетная оптимизация для папок (`batch_by_stage`):**
  - Вместо `Файл 1 (M1→M2→M3), Файл 2 (M1→M2→M3)` (6–9 перезагрузок VRAM) режим **`Stage-by-Stage`** прогоняет: все файлы через `M1` (одна загрузка модели) → все промежуточные результаты через `M2` → все через `M3`.
  - В сочетании с `SessionKey` [queue_manager.py:433](../../../src/app/inference/queue_manager.py#L433) это даёт кратное ускорение на больших папках.
- **Публикация итога цепочки:**
  - Записывается `chain_manifest.json` (ссылки на исходник, список шагов с digests, итоговые файлы, и при `keep_intermediate=True` — ссылки на промежуточные шаги для сравнения `Original ↔ Step 1 ↔ Final` прямо в `StemMixerPanel`!).

---

### Этап L4 — Интерфейс `AI Audio Lab`

1. **Переключение режимов в `MainWindow`:**
   - Вкладки в верхней части окна: **`Separate & Mix`** (текущий быстрый интерфейс разделения + встроенный Stem Mixer снизу) и **`AI Audio Lab`** (анализатор, DSP-утилиты и редактор цепочек). При простой работе пользователь видит привычный экран без перегрузки.
2. **Панель анализа и быстрых DSP-правок:**
   - Выбор файла (или переброс выбранного файла/результата из очереди);
   - Карточка метрик (`BPM`, `Key / Camelot`, `Integrated LUFS`, `True Peak`, `Clipping`, `Silence`) + кнопка анализа;
   - Мини-форма DSP (`Trim Silence`, `Normalize LUFS`, `High-pass Hz`, `Noise Gate`) с кнопкой `Apply & Open in Player`.
3. **Конструктор цепочек (`ChainBuilderPanel`):**
   - Выбор встроенного пресета цепочки или сборка с нуля (`+ Add AI Model Step`, `+ Add DSP Step`, `↑ / ↓`, выбор входного стема, редактирование параметров шага, кнопка сохранения пользовательского пресета в `AppSettings` / `user_chains.json`);
   - Блок проверки зависимостей цепочки: какие модели из шагов уже скачаны, а каких не хватает + кнопка **«Download Missing Models»** поверх существующей `DownloadQueue` (`M2`);
   - Переключатель `Keep intermediate steps`, выбор выходной папки и кнопка запуска цепочки (для одного файла или всей очереди/папки с `Stage-by-Stage`).

### Критерии приёмки AI Audio Lab (`L1–L4`)
- `AudioAnalysisReport`: unit-тесты на синтетических/эталонных синусоидах и клип-тестах (точная частота/BPM по клик-треку с известным BPM=120, тональность по аккордовому сигналу A minor, расчёт `-14 / -23 LUFS` в пределах BS.1770 допуска, точное детектирование leading/trailing тишины и True Peak).
- `dsp.py`: тесты `trim_silence`, `loudness_normalize` (в т.ч. ограничение True Peak `-1.0 dBTP` без клиппинга), `highpass` и отказ на полностью тихом входе без удаления файла.
- `ChainRunner`: e2e тест 2–3-шаговой цепочки (`Separate → DSP → Separate`) с реальным `QueueManager` и mock/реальным адаптером: `float32 WAV` между шагами, очистка `.chain_staging`, корректный порядок шагов в `Stage-by-Stage` на 2+ файлах, отмена посередине цепочки и откат при ошибке шага 2.
- Thin-GUI: запуск анализатора, DSP-утилит и `ChainRunner` внутри frozen `.exe` без `librosa`/`scipy`/`soundfile`/`numpy` в GUI-процессе.

---

## Рекомендуемый порядок реализации

1. **`P0`** (`audio_engine`: `StemMixerEngine`, `player_process`, `sounddevice` + WinMM fallback, исключение из PyInstaller)
2. **`P1`** (интеграция `StemMixerPanel` + `A/B` + `Solo/Mute` в `MainWindow` и `QueuePanel`)
3. **`P2`** (кастомный экспорт микса + waveform canvas + опциональный A/B для `BenchmarkDialog`)
4. **`L1`** (`AudioAnalysisReport`: `BPM`, `Key/Camelot`, `LUFS/TruePeak`, тишина + кэш + карточка анализа)
5. **`L2`** (DSP-операции `trim_silence`, `loudness_normalize`, `highpass`, `noise_gate`)
6. **`L3 + L4`** (`ChainSpec`, `chains.json`, `ChainRunner` с `Stage-by-Stage` и GUI `AI Audio Lab`)

---

## Согласованные решения

1. **Промежуточные файлы цепочек:** `Keep intermediate steps = Off` по умолчанию (`A/B` сравнивает `Original ↔ Final Output`; при включении в микшере доступны промежуточные шаги).
2. **Пакетный режим цепочек:** для папок по умолчанию используется `Stage-by-Stage` (минимизация перезагрузок моделей в VRAM).
3. **Аудиодрайвер плеера:** `sounddevice>=0.5.0` добавляется во внешний `runtime` (основной PortAudio/WASAPI), `WinMM` (`winmm.dll`) остаётся резервным бэкендом; в [build_windows.bat](../../../build_windows.bat) добавляется `--exclude-module sounddevice`.

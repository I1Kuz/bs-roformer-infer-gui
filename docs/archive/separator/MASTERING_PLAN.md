# План внедрения мастеринга в AI Audio Lab (`MASTERING_PLAN`)

**Цель:** добавить в приложение полноценный мастеринг-конвейер: базовый встроенный **Master DSP & Reference** движок (работает сразу «из коробки» без новых зависимостей) **плюс** модульную систему опциональных внешних AI/мастеринг-бэкендов (**Matchering 2.0**, **SonicMaster**, **AudioSR**), которые пользователь сам выбирает и устанавливает в один клик прямо из приложения.

---

## 1. Что уже есть в проекте и чего не хватает

### Уже доступно сейчас
- **AI-модели реставрации и чистки в каталоге PyMSS ([pymss_catalog.py](../../../src/app/models/catalog/pymss_catalog.py)):**
  - `dynamic.pymss_engine.bs_roformer.becruily_delimit` (`Restoration`, выходы: `de-limited`, `restored_audio_dynamics`) — снятие чрезмерного лимитирования и восстановление динамики пережатых треков перед повторным мастерингом;
  - `dynamic.pymss_engine.apollo.apollo_lq_mp3_restoration`, `apollo_model`, `apollo_model_v2`, `apollo_model_uni`, `model_apollo_vocals_ep_54` — восстановление спектра и артефактов MP3/сжатия;
  - модели `De-Reverb / Echo` (`dereverb_mel_band_roformer_anvuew_sdr_19.1729`, `dereverb_bs_roformer_anvuew_sdr_22.5050`) и `De-Bleed / Denoise` (`denoise_mel_band_roformer_aufr33_sdr_27.9959`).
- **Анализ громкости и динамики ([analyzer.py](../../../src/app/audio_lab/analyzer.py)):**
  - интегрированный LUFS (ITU-R BS.1770-4 с 48 kHz K-weighting и гейтами `-70 LUFS` / `-10 LU`), `short_term_max_lufs`, `lra_lu`, 4x oversampled `true_peak_dbtp`, `rms_dbfs`, `clipped_samples`, `dc_offset`, `BPM`, `Key/Camelot`, тишина.
- **CPU DSP и цепочки ([dsp.py](../../../src/app/audio_lab/dsp.py), [chains.py](../../../src/app/inference/chains.py), [chain_runner.py](../../../src/app/inference/chain_runner.py)):**
  - `trim_silence`, `loudness_normalize`, zero-phase `highpass`, `noise_gate`, `ChainSpec` / `ChainRunner` (`Stage-by-Stage`, `float32` промежуточные файлы) и A/B-микшер с `Level Match`.

### Пробелы для полноценного мастеринга
1. Нет мастер-обработки тонального баланса (**Stereo + Mid/Side EQ** и коррекции частотных перекосов).
2. Нет многополосной и однополосной динамической обработки (**Multiband Compressor**, **De-Esser**, **Bus Compressor**, **Soft-Clip / Tape Saturator**) и **4x oversampled Lookahead True-Peak Limiter** — сейчас `loudness_normalize` масштабирует только общим гейном без лимитера, поэтому динамичный трек невозможно довести до `-14` / `-9 LUFS` без упирания в потолок.
3. Нет управления стерео-полем (**Stereo Imager / Mid-Side + Mono Bass** ниже 90–140 Hz).
4. Нет **Reference Mastering** (автоподгонка спектральной кривой, стерео-ширины и громкости по референс-треку).
5. Нет **Stem Mastering** — у приложения уже есть AI-разделение стемов, но нет единой цепочки «разделить на 4 стема → индивидуально докрутить `vocals`/`drums`/`bass`/`other` → собрать на мастер-шину с лимитером».
6. Нет финальной подготовки дистрибутива: **TPDF Dithering** при понижении битности (`float32 → WAV 16-bit`), **Fade-in / Fade-out**, и **Target Delivery Profiles** (*Spotify/YouTube `-14 LUFS / -1 dBTP`*, *Apple Music `-16 LUFS / -1 dBTP`*, *Club `-9 LUFS / -1.5 dBTP`*, *EBU R128 `-23 LUFS`*) с предупреждением о запасе под lossy-кодеки (AAC/MP3 дают +0.5..+1.2 dBTP межсемпловых пиков).
7. Нет поддержки **VST3-плагинов** (через опциональный `pedalboard`) и внешних AI/Reference-движков (**Matchering 2.0**, **SonicMaster**, **AudioSR**, **`Diff-MST` / `dasp-pytorch`**).
8. Нет авто-рекомендаций цепочки (`Auto-Suggest`) и отдельного UI-блока мастеринга в WebView2 (`MIXER` / `LAB`).

---

## 2. Архитектурные ограничения и решения

1. **Thin GUI:** вся тяжёлая математика (`numpy`, `scipy`, `soxr`, `soundfile`, ML-веса) исполняется строго во внешнем `runtime` (`get_python_exe()`), без импорта в GUI-процессе (WebView2) и с `--exclude-module` в [build_windows.bat](../../../build_windows.bat).
2. **Модульность и осознанный выбор пользователем (Opt-In Addons):**
   - **Базовый стек (BSD/MIT, встроено «из коробки»):** собственный **Master DSP & Reference Engine** строится поверх уже установленных `scipy` + `numpy` + `soxr` (**0 новых обязательных зависимостей**, без GPL в базовой поставке).
   - **Опциональные модули мастеринга (`Optional Addons`):** **Matchering 2.0** (`matchering`, GPL-3.0), **SonicMaster** (`AMAAI-Lab/SonicMaster`) и **AudioSR** (`audiosr`) **не вшиваются принудительно** в базовый инсталлятор. Пользователь сам выбирает в **Settings / Models / Lab**, какие модули установить или удалить, видя перед установкой размер, требования к CPU/GPU и лицензию (включая пометку GPL-3.0 для `Matchering 2.0`).
   - Изоляция окружений (**важно для стабильности!**): тяжёлые внешние пакеты вроде `audiosr` или `sonic_master` часто требуют старых версий `numpy < 2` / специфичных `diffusers`, которые **сломали бы установленные `pymss` и `numpy==2.5.4`**, если ставить их в общий `runtime/`. Поэтому каждый конфликтующий аддон должен ставиться в **собственное изолированное под-окружение** `%LOCALAPPDATA%\BSRoFormer Studio\addons\<addon_id>` (через `uv venv` / `uv pip`), а не в базовый `runtime/`, с обязательным `--exclude-module` в [build_windows.bat](../../../build_windows.bat) (`matchering`, `pedalboard`, `audiosr`, `diffusers`, `dasp_pytorch`).
   - Проверка `FFmpeg` в preflight (необходим для `matchering` при декодировании MP3/FLAC/M4A и для проверки lossy headroom).
3. **Честное A/B-сравнение по громкости и правильное вычисление компенсации:**
   - В `StemMixerEngine` сейчас `level_match` делит микс только на `attenuation_factor` (`1 / x`). Для мастеринга `attenuation_factor` (или отдельный `lufs_match_db`) должен вычисляться как `10 ** ((LUFS_original - LUFS_mastered) / 20.0)`, чтобы переключение `Original ↔ Mastered` происходило на одинаковой громкости без обмана слуха.
4. **Обработка длинных файлов (DJ-микс / концерт 30–60 минут) и точность экспортной битности:**
   - Детектор True Peak 4x и фильтры/компрессоры в `mastering.py` работают блочно/стримингово без аллокации всего 4x-буфера в RAM;
   - При экспорте в `WAV 16-bit` (`PCM_16`) добавляется опциональный **TPDF (Triangular PDF) dither** в `audio_engine/mixer.py` и `audio_lab/dsp.py`.
4. **Единая логика, тонкий UI:**
   - Вся логика валидации, пресетов и запуска живёт в [contracts.py](../../../src/app/audio_lab/contracts.py), [chains.py](../../../src/app/inference/chains.py) и [lab.py](../../../src/app/ui_core/lab.py); UI является тонким отображением.

---

## 3. План реализации по этапам

### Этап MS0 — Расширение диагностики и контрактов (`contracts.py`, `analyzer.py`)

1. **Расширенные метрики мастеринга (опциональное поле/версия в `AudioAnalysisReport` или отдельный блок `mastering_metrics`):**
   - `crest_factor_db` (`sample_peak_dbfs - rms_dbfs`) и `plr_lu` (`true_peak_dbtp - integrated_lufs`) — объективный индикатор пережатия;
   - `stereo_correlation` (`[-1.0 .. +1.0]`, контроль фазовых проблем) и `stereo_width_ratio` (`side_rms / mid_rms`);
   - 6-полосный спектральный профиль (в dB относительно общего RMS): `sub (<60 Hz)`, `low (60–200 Hz)`, `low_mid (200–800 Hz)`, `high_mid (800–4k Hz)`, `presence (4k–10k Hz)`, `air (>10k Hz)` + `high_freq_rolloff_hz` (определение обреза ВЧ как признак пережатого MP3).
2. **Новые валидируемые `DspOp` в [contracts.py](../../../src/app/audio_lab/contracts.py):**
   - `master_eq`:
     - `low_shelf_db` (`-12..+12`, freq `80..200 Hz`),
     - `low_mid_db` (`-12..+12`, `250..600 Hz`, мутность/коробочность),
     - `high_mid_db` (`-12..+12`, `1.5k..4k Hz`, читаемость/присутствие),
     - `high_shelf_db` (`-12..+12`, freq `6k..14k Hz`, воздух),
     - `tilt_db` (`-6..+6`, общий спектральный наклон вокруг `1 kHz`),
     - `ms_mode` (`false` = stereo, `true` = отдельный контроль `side_low_cut_hz` и `side_high_boost_db`).
   - `multiband_compressor` (3 полосы: `low < 150 Hz`, `mid 150–3500 Hz`, `high > 3500 Hz`, LR4-кроссовер):
     - пороги/ratio по полосам, `attack_ms`, `release_ms`, `makeup_db` — укрощение баса и резкой верхней середины без эффекта «дыхания» всего микса.
   - `compressor` (однополосный Bus / Glue Compressor):
     - `threshold_db` (`-40..0`), `ratio` (`1.2..12.0`), `attack_ms` (`1..100`), `release_ms` (`20..1000`), `knee_db` (`0..12`), `makeup_db` (`-6..+18`), `mix` (`0.0..1.0`, параллельная компрессия).
   - `deesser`:
     - `center_hz` (`4000..10000`), `threshold_db` (`-50..0`), `max_reduction_db` (`-18..0`), `listen_sibilance` (`bool`) — критично после вокальных/реставрационных цепочек.
   - `saturator`:
     - `drive_db` (`0.0..12.0`), `mode` (`"soft_clip" | "tape_tanh"`), `mix` (`0.0..1.0`), `oversample` (`2 | 4`) — мягкое скругление транзиентов и тёплые гармоники **до** лимитера для громких (`-9 LUFS`) мастеров без цифрового треска.
   - `stereo_imager`:
     - `width` (`0.0..2.0`, где `1.0` = без изменений, `<1.0` = уже, `>1.0` = шире),
     - `mono_bass_hz` (`0` или `50..200 Hz` — всё ниже частоты сводится в моно по LR4-кроссоверу для плотного баса и фазовой чистоты).
   - `true_peak_limiter`:
     - `ceiling_dbtp` (`-6.0..-0.1`, по умолчанию `-1.0`), `target_lufs` (`-24.0..-5.0` или `null`), `lookahead_ms` (`1.0..10.0`), `release_ms` (`20..500`), `oversample` (`4`).
   - `fade`:
     - `fade_in_ms` (`0..15000`), `fade_out_ms` (`0..20000`), `curve` (`"linear" | "equal_power" | "s_curve"`).
   - `reference_master`:
     - `reference_path` (`str`), `eq_strength` (`0.0..1.0`), `loudness_strength` (`0.0..1.0`), `stereo_strength` (`0.0..1.0`), `ceiling_dbtp` (`-6.0..-0.1`), `max_eq_boost_db` (`3.0..12.0`).
   - `vst3_fx` (только при установленном опциональном `pedalboard`):
     - `plugin_path` (`str`, проверенный путь к `.vst3`), `parameters` (`dict[str, float]`).
3. **Target Delivery Profiles (в `contracts.py`):**
   - Предустановленные ориентиры: `Spotify / YouTube / Tidal (-14.0 LUFS, -1.0 dBTP)`, `Apple Music (-16.0 LUFS, -1.0 dBTP)`, `Club / DJ (-9.5 LUFS, -1.5 dBTP)`, `EBU R128 Broadcast (-23.0 LUFS, -1.0 dBTP)` — с проверкой безопасного потолка для lossy-кодирования (предупреждение, если выбран MP3 320k/стриминг при `ceiling_dbtp > -1.0`).

---

### Этап MS1 — DSP-процессор мастеринга (`src/app/audio_lab/mastering.py`)

Создать чистый детерминированный модуль во внешнем runtime, подключаемый через `apply_dsp_step` в [dsp.py](../../../src/app/audio_lab/dsp.py):

1. **`apply_master_eq`:**
   - Каскад SOS бикуадных фильтров Audio EQ Cookbook (low-shelf, bell/peaking, high-shelf + плавный tilt) на `float64` с возвратом `float32`.
2. **`apply_compressor`:**
   - Мягкий RMS/Peak детектор с экспоненциальными `attack_ms` / `release_ms` огибающей (в linked-stereo режиме, чтобы не ломать панораму), `knee_db` (quadratic soft-knee), `makeup_db` и dry/wet подмешиванием.
3. **`apply_stereo_imager`:**
   - Фазово-согласованное разделение на Low (`<= mono_bass_hz`) и High (`> mono_bass_hz`) через LR4-кроссовер (`sosfilt` с компенсацией фазы / LR `sosfiltfilt`): в НЧ-полосе канал Side обнуляется (либо плавно подавляется), в ВЧ-полосе применяется `M = (L+R)*0.5`, `S = (L-R)*0.5 * width` с проверкой отсутствия инверсии фазы.
4. **`apply_true_peak_limiter`:**
   - Поддержка двух режимов: выравнивание к `target_lufs` (с предварительным расчётом BS.1770-4) либо чистый brickwall-лимитинг с входным запасом.
   - Детекция пиков по **4x oversampled (`soxr` VHQ)** копии сигнала с опережением (`lookahead_ms` смещение окна максимумов) и плавной кривой подавления гейна (быстрая атака + сглаженный релиз `release_ms`).
   - Финальный инвариант: измеренный после обработки `measure_true_peak_dbtp(out, sr)` гарантированно `<= ceiling_dbtp + 0.05`.
5. **`apply_reference_master`:**
   - Декодирование и BS.1770-4 + спектральный анализ `target` и `reference` (выбор активных фрагментов без учёта длинных пауз тишины).
   - Построение гладкой кривой разницы спектров по ~32 логарифмическим частотным бинам (с медианой/сглаживанием Савицкого-Голея и жёстким капом ±`max_eq_boost_db`, умноженной на `eq_strength`), применение через минимально-фазовый или zero-phase FIR/FFT-эквалайзер по окнам (Overlap-Add Hann).
   - Подгонка `M/S` отношения `Side/Mid` (`stereo_strength`) и интегрированной громкости `target_lufs_ref` (`loudness_strength`), завершаемая `apply_true_peak_limiter`.
   - Защита: обновление `dsp_digest()` с учётом хеша `reference_path` (через `compute_fast_sha256`), чтобы `ChainRunner` / кеш точно отличали разные референсы.

---

### Этап MS2 — Мастер-пресеты, авто-рекомендация и интеграция в цепочки

1. **Авто-рекомендация (`suggest_mastering_plan(report)`):**
   - Чистая функция правил поверх `AudioAnalysisReport` + спектральных/стерео-метрик:
     - `clipped_samples > 0` или `crest_factor_db < 5.5` → рекомендует предварительно шаг `becruily_delimit`;
     - `high_freq_rolloff_hz < 15500` → рекомендует шаг `apollo_lq_mp3_restoration`;
     - `leading_silence_sec > 0.35` / `trailing_silence_sec > 0.35` → включает `trim_silence`;
     - наличие DC-смещения или саб-гула (`sub - low > +4 dB`) → добавляет `highpass (30 Hz, remove_dc=True)`;
     - выставляет целевые значения EQ / Limiter (`-14 LUFS`, `-1.0 dBTP`).
2. **Курируемые пресеты в [chains.json](../../../src/app/models/catalog/chains.json):**
   - `master_streaming_14` — **Streaming Master (-14 LUFS)**: `highpass (28 Hz)` → `master_eq` → `compressor (glue)` → `stereo_imager (mono_bass=110 Hz)` → `true_peak_limiter (-14 LUFS, -1.0 dBTP)`.
   - `master_club_9` — **Club / High-Impact Master (-9 LUFS)**: `highpass (32 Hz)` → `compressor` → `stereo_imager` → `true_peak_limiter (-9.5 LUFS, -0.8 dBTP)`.
   - `delimit_and_remaster` — **De-Limit & Re-Master**: `dynamic.pymss_engine.bs_roformer.becruily_delimit` (`restored_audio_dynamics`) → `highpass` → `master_eq` → `true_peak_limiter (-14 LUFS, -1.0 dBTP)`.
   - `mp3_rescue_and_master` — **Lo-Fi / MP3 Rescue & Master**: `dynamic.pymss_engine.apollo.apollo_lq_mp3_restoration` (`restored`) → `trim_silence` → `compressor` → `true_peak_limiter (-14 LUFS, -1.0 dBTP)`.
3. **Мастеринг собранного микса и Stem-Aware Mastering (уникальная фича проекта):**
   - **Send Mix to Master Lab:** экспорт текущего баланса `MixerController` в `32-bit float WAV` и загрузка в `LAB` с готовым мастер-пресетом.
   - **Stem Mastering Pipeline (`stem_master`):** разделение трека на стемы (`vocals` / `drums` / `bass` / `other` через `htdemucs_ft` или `bs_roformer_4stems_ft`) → точечный DSP на каждый стем отдельно (`deesser` + мягкий `highpass` на вокал; `mono_bass` на бас; `saturator`/панч на ударные; широкий `stereo_imager` на гармонию) → суммирование через мастер-шину (`compressor` → `true_peak_limiter`) и вывод в `MIXER` для A/B сравнения.

---

### Этап MS3 — UI в WebView2 (`LAB` + `MIXER`)

1. **Бэкенд ([lab.py](../../../src/app/ui_core/lab.py), [bridge.py](../../../src/app/webui/bridge.py)):**
   - Расширение модального редактора DSP-шагов и новой карточки **Mastering Preset / Reference**;
   - API-методы `WebApi`: `lab_suggest_mastering(path)`, `lab_pick_reference()`, расширение `lab_run_quick_dsp` / шага `reference_master`;
   - Расширение `mock.js` (мок-спектральный профиль в `sampleReport`, мок `reference_master` и 2 мастер-цепочки).
2. **Фронтенд ([lab.js](../../../src/app/webui/static/js/views/lab.js), [mixer.js](../../../src/app/webui/static/js/views/mixer.js)):**
   - В **LAB**:
     - визуализация 6-band спектрального баланса, `Crest Factor` и `Stereo Correlation` в блоке `Analyzer`;
     - кнопка **«Auto-Suggest Mastering»** после анализа трека;
     - удобный выбор **Reference Track** при редактировании/добавлении шага `reference_master` и слайдеры параметров `master_eq`, `compressor`, `stereo_imager`, `true_peak_limiter`;
   - В **MIXER**:
     - при открытии результата мастеринга автоматический расчёт `attenuation_factor` по отношению `LUFS(original) / LUFS(mastered)`, чтобы чекбокс `Level Match` мгновенно уравнивал громкость при переключении `A/B`;
     - в карточке `Master`: отображение `GR` / индикатора клипа и переход **«Master This Mix»**.
3. **Локализация (`i18n.py`):**
   - Полная EN и UK локализация всех новых параметров и подсказок (`tests/test_i18n.py`).

---

### Этап MS4 — Подключаемые внешние движки (`Optional Addons` по выбору пользователя)

Все внешние движки оформляются по единому контракту **опциональных модулей**, которые пользователь сам выбирает, ставит и удаляет из интерфейса (без навязывания в базовый установщик):

1. **Реестр и менеджер аддонов (`src/app/models/addons.py` + `AddonController` / `WebApi`):**
   - Декларативный реестр `MASTERING_ADDONS` (каждый со своим изолированным venv, чтобы не ломать зависимости `pymss`):
     - **`matchering`** (*Matchering 2.0*, `matchering>=2.0`, CPU, reference mastering: Match EQ + RMS + Stereo + Hyrax brickwall limiter, **лицензия GPL-3.0**).
     - **`pedalboard`** (*Spotify Pedalboard + VST3 Host*, `pedalboard>=0.9`, CPU, встроенные C++ эффекты + **загрузка пользовательских VST3-плагинов** (FabFilter, TDR, Ozone и т.д.) прямо как шаг цепочки в LAB, **лицензия GPL-3.0**).
     - **`sonic_master`** (*SonicMaster*, `AMAAI-Lab/SonicMaster`, CUDA GPU, Flow-Matching нейросеть для реставрации и мастеринга по текстовому промпту / auto).
     - **`audiosr`** (*AudioSR*, `audiosr>=0.0.7`, CUDA GPU / CPU fallback, Latent Diffusion апскейл полосы частот до 48 kHz как дополнение к `Apollo`).
     - *(Опционально R&D / 2-я волна)* **`diff_mst` / `dasp_pytorch`** (*Diff-MST*, Apache-2.0, GPU) — интеллектуальный баланс и style transfer **на уровне отдельных стемов** по референс-треку.
   - Для каждого аддона менеджер проверяет фактическое состояние (`NOT_INSTALLED` / `INSTALLING` / `READY` / `ERROR`), наличие `ffmpeg`, свободное место, совместимость с GPU и позволяет:
     - **Установить** выбранный аддон через фоновый `uv pip install` в изолированное под-окружение `%LOCALAPPDATA%\BSRoFormer Studio\addons\<id>`;
     - **Скачать веса** (для `SonicMaster` / `AudioSR`) через общую систему прогресса/отмены и `offline_mode`-защиту;
     - **Удалить** аддон и его кэш весов в один клик.

2. **Исполнение в конвейере и воркере (`backend_id` + `READY` probe):**
   - **`matchering_master` / `vst3_fx`:** вызываются в изолированном подпроцессе своего аддона с передачей JSON и временных `float32 WAV`; при отсутствии аддона `validate_chain_spec` помечает шаг статусом `Not installed` с 1-клик кнопкой установки.
   - **Адаптер `SonicMaster` (`backend_id = "sonic_master"`):** `ModelSpec` с `prompt` (*Auto Master*, *Remove Reverb*, *Clean Clipping*, *Boost Vocals*), `guidance_scale`, `steps`, `seed` и чанкованием с overlap/crossfade под `vram_limit_gb`.
   - **Адаптер `AudioSR` (`backend_id = "audiosr"`):** `ModelSpec` с `ddim_steps`, `guidance_scale`, `seed`, выход `restored_48k`.
   - При старте воркеры и раннеры сообщают реальную доступность каждого установленного аддона (`READY` probe).

3. **UI выбора аддонов в WebView2:**
   - Вкладка **Models / Settings / LAB Dependencies**: карточки опциональных мастеринг-модулей (`Matchering 2.0 [CPU · GPL-3.0]`, `Pedalboard / VST3 Host [CPU · GPL-3.0]`, `SonicMaster [GPU · Flow Matching]`, `AudioSR [GPU · 48kHz Diffusion]`) с кнопками **«Install» / «Uninstall»**, размером загрузки, требованием к VRAM и бейджем лицензии;
   - В конструкторе цепочек **LAB** пользователь может свободно смешивать встроенный DSP, модели PyMSS/Demucs, свои VST3-плагины и внешние AI-модели в одной цепочке.

---

## 4. Критерии приёмки и тесты

1. **Математика DSP (`tests/test_mastering_ms1.py`):**
   - `true_peak_limiter` гарантирует `measure_true_peak_dbtp(out, sr) <= ceiling_dbtp + 0.05` на жёстких транзиентах и достижение `target_lufs ± 0.4 LU`;
   - `stereo_imager(mono_bass_hz=120)` подавляет Side-составляющую на `50 Hz` (`> 24 dB`), не трогая панораму на `2 kHz`;
   - `master_eq` и `compressor` детерминированы, без NaN/Inf, не создают кликов на границах;
   - `reference_master`: спектр выхода сближается со спектром референса (снижение L2-ошибки по полосам не менее чем на 50%), `dsp_digest()` меняется при смене референс-файла.
2. **Пресеты и цепочки (`tests/test_mastering_ms2.py`):**
   - все новые пресеты в `chains.json` валидируются через `validate_chain_spec`;
   - `suggest_mastering_plan` детерминированно выбирает `delimit` на клиппованном сигнале и `apollo` при обрезанных ВЧ;
   - цепочка `becruily_delimit → highpass → true_peak_limiter` проходит полный цикл в `ChainRunner`.
3. **WebUI + Thin-GUI (`tests/test_webui_mastering.py`):**
   - `LabController` и `WebApi` валидируют все параметры новых `DspOp`, корректно обрабатывают `reference_master` с несуществующим файлом (`FILE_NOT_FOUND`);
   - блокировка импорта `numpy`/`scipy`/`soxr`/`soundfile` в GUI-процессе не ломает анализ и выполнение мастеринг-цепочек;
   - `ruff`, `basedpyright` (`0 errors`), полный `pytest` и проверка в WebView2 (`1280×820` и `1024×680`, EN/UK) зелёные.
4. **Опциональные аддоны (`tests/test_mastering_ms4_addons.py`):**
   - менеджер аддонов корректно детектирует `NOT_INSTALLED` vs `READY` через mock/под-окружение и запрещает запуск цепочки с неустановленным `matchering`/`pedalboard`/`sonic_master`/`audiosr` с явной ошибкой до старта (`ADDON_NOT_INSTALLED`);
   - проверка `READY` handshake воркера корректно отражает наличие или отсутствие каждого опционального бэкенда;
   - изоляция `build_windows.bat`: ни `matchering`, ни `pedalboard`, ни `audiosr`, ни `diffusers` не попадают в thin-GUI `_internal`.

---

## 5. Согласованные решения

1. **Только WebView2 для нового UI мастеринга:** новые экраны и контролы (`MS3`, менеджер аддонов `MS4`) создаются только в WebView2-интерфейсе; вся логика живёт в общих `ui_core`/`audio_lab`/`inference` модулях. Tk-интерфейс удалён в `40b33c2` (U5), поэтому второй реализации UI нет.
2. **VST3-плагины включены:** поддержка пользовательских `.vst3`-плагинов через опциональный аддон Spotify `pedalboard` (`GPL-3.0`) входит в план (`vst3_fx` шаг в `LAB`).
3. **Порядок реализации:** **сначала** переносится **BENCH** в WebView2 (закрытие legacy-заглушек из [UI_REDESIGN_PLAN.md](UI_REDESIGN_PLAN.md)), и **затем** начинается реализация этапов **MS0–MS4**.

---

## 6. Статус реализации (2026-12-10)

| Этап | Статус | Где |
|---|---|---|
| **MS0** метрики + контракты | ✅ | `analyzer.py` (crest, PLR, корреляция, ширина, 6 полос, HF roll-off; `ANALYSIS_VERSION = 2`), `contracts.py`, `dsp_schema.py` (декларативные правила + EN/UK подписи), профили доставки |
| **MS1** DSP | ✅ | `mastering.py`: RBJ-EQ + M/S, компрессор с мягким коленом, 3-полосный LR4 multiband, split-band де-эссер, сатуратор с оверсемплингом, imager + mono bass, true-peak лимитер (инвариант ≤ потолок + 0.05 dB, цель LUFS ± 0.4 LU), фейды, TPDF-дизер, reference master (FIR в 2 прохода, digest учитывает хэш референса) |
| **MS2** авто-подбор, пресеты, стемы | ✅ | `mastering_plan.py`, 4 пресета в `chains.json`, `stem_mastering.py` + `run_stem_master_pipeline` (режим раннера `stem_master`), «Master This Mix» |
| **MS3** UI | ✅ | LAB: панель Mastering (профиль, Auto-Suggest с причинами, Match Reference), редактор шагов по схеме (слайдеры/списки/тумблеры), спектр и новые метрики; MIXER: «Master This Mix →», level match по LUFS в обе стороны; очередь: «Stem Master» |
| **MS4** аддоны | ✅ (без SonicMaster / Diff-MST) | `models/addons.py` + `addon_scripts/`: Matchering 2.0, Pedalboard (VST3), AudioSR в изолированных venv (uv, иначе venv+pip), вкладка Models › Add-ons, `ADDON_NOT_INSTALLED` до запуска, исключены из GUI-сборки |

Отклонения от плана:
- **SonicMaster и Diff-MST** не добавлены: у них нет стабильного pip-пакета; регистр `ADDONS` расширяется одной записью, когда пакет появится.
- **READY-handshake воркера** заменён проверкой маркера `addon.json` (пины пакетов) — аддоны работают не в воркере, а отдельным процессом на каждый шаг.
- **Потоковая обработка длинных файлов**: детектор true peak и лимитер считают огибающую блоками, но сама цепочка по-прежнему держит трек в RAM (как и существующий `run_dsp_pipeline`). Для часовых DJ-миксов это ~1.3 ГБ float32 — отдельная задача.
- **Дизер при экспорте микшера** не встроен в `audio_engine`; дизер доступен как последний шаг цепочки (`dither`).
- **AudioSR** возвращает 48 кГц; шаг ресемплирует результат обратно к частоте цепочки, так что выигрыш — восстановленная полоса, а не частота дискретизации.

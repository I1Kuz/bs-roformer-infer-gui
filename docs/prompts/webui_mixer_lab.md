Ты работаешь в репозитории `bs-roformer-infer-gui` (Windows, Python 3.12, uv venv `.venv`, ветка `feat/multi-model-contracts`). Задача — перенести разделы **MIXER** и **LAB** из старого Tk-интерфейса в новый веб-интерфейс на WebView2 (pywebview). Сейчас эти разделы в вебе — заглушки.

## Контекст: как устроен новый UI (прочитай перед началом)
- `src/app/ui_core/controller.py` — `AppController`: логика без Tk, потокобезопасная (RLock), методы принимают и возвращают JSON-совместимые dict. Асинхронные события отправляются через `self._emit(kind, payload)`. Ошибки для пользователя — `ControllerError(code, message)`.
- `src/app/webui/bridge.py`:
  - `WebApi` — публичные методы доступны из JS как `window.pywebview.api.<name>`. Каждый оборачивается в `_call(...)` и возвращает `{ok, data}` или `{ok:false, error:{code,message}}`. Атрибуты с `_` в JS не видны.
  - `EventPump` раз в ~80 мс вызывает `controller.pump()`, склеивает события и шлёт их в `window.__bsrEvents(batch)`. Для job/queue/state хранится только последнее значение, остальные события идут списком.
  - Нативные диалоги — `WebApi._dialog(...)`.
- `src/app/webui/app.py` — создание окна, drag&drop (из DOM-события берётся `pywebviewFullPath`), закрытие → `controller.close()`.
- Фронт: `src/app/webui/static/` — чистые ES-модули без сборки и без npm.
  - `js/dom.js` — `h()`, `panel()`, `row()`, `meter()`, `toggle()`, `select()`, `toast()`. Текст вставлять только через textContent, **никакого innerHTML с данными**.
  - `js/store.js` — `store`, `t(path, fallback, vars)`, `notify`.
  - `js/actions.js` — `act(method, ...args)`: вызывает API, применяет state/queue, ошибки показывает тостом.
  - `js/main.js` — `PAGES` (mixer и lab сейчас `legacy: true`, рендерятся через `renderPlaceholder`), `window.__bsrEvents`, хоткеи F1–F6.
  - `js/mock.js` — mock-бэкенд для предпросмотра в обычном браузере. **Его нужно расширять под каждый новый API-метод.**
  - `css/theme.css` + `css/app.css` — стиль PROPHECY:
    - фон бордовый (`--bg-*`), акцент бирюзовый (`--accent`);
    - заголовки панелей «TITLE™» с подзаголовком, puck-индикатор, `.ph.live`;
    - шрифты Bahnschrift и Consolas;
    - анимации отключаются через `prefers-reduced-motion` и `body.no-anim`.
- Тесты-образец: `tests/test_webui_controller.py` (FakeQueue, SettingsManager во временной папке, ModelManager с `include_pymss_catalog=False`).
- Переводы: `src/app/core/i18n.py`, dataclass `WebTranslations` (поле `web`), заполнен для EN и UK. Существующие группы `preview.*` и `lab.*` переиспользуй через `t("preview.xxx")` / `t("lab.xxx")`.

## Что переносить: старые реализации (источник истины по поведению)
- **MIXER**: `src/app/gui/widgets/stem_mixer_panel.py` (`StemMixerPanel`).
  - Работает через `AudioPlayerClient` (`src/app/audio_engine/client.py`) — отдельный процесс плеера.
  - Методы клиента: `start`, `load_session(MixerSessionRequest)`, `play`, `pause`, `stop_playback`, `seek`, `set_ab_mode`, `set_level_match`, `set_master_gain`, `set_track(...)`, `set_loop(...)`, `export_mix(path, fmt)`, `stop`.
  - События плеера — `PlayerEvent` (telemetry/ended/error/stopped) с `PlayerTelemetry`: позиция, длительность, playing, ab_mode, пики треков, master peak L/R, clipped. Посмотри, как Tk-панель их опрашивает (`poll_player_events`).
  - Контракты в `src/app/audio_engine/contracts.py`: `TrackSource`, `MixerSessionRequest`, `MixerLoadedInfo`, `build_session_from_job`, `build_session_from_manifest`.
  - Wiring в `src/app/gui/main_window.py`:
    - `player_client = AudioPlayerClient()`;
    - `_open_job_in_mixer`, `_open_manifest_in_mixer`, `_open_session_in_mixer`, `_on_mixer_settings_changed` (сохраняет `settings.preview_master_volume` / `preview_level_match`).
- **LAB**: `src/app/gui/widgets/audio_lab_panel.py` (`AudioLabPanel`, диалоги `_AddModelStepDialog` и `_AddDspStepDialog`).
  - Анализ: `run_analyze_subprocess` → `AudioAnalysisReport`, кеш `AnalysisCache`.
  - DSP: `DSP_OPERATIONS`, `DspStepSpec`, `run_dsp_subprocess`.
  - Цепочки: `src/app/inference/chains.py` (`ChainSpec`, `SeparateStep`, `DspStep`, валидация, встроенные и пользовательские цепочки) и `src/app/inference/chain_runner.py` (`ChainRunner.run_chain`, `ChainProgressEvent`, отмена).
  - Связь с моделями — `ModelManager` и `DownloadQueue` (они уже есть в `AppController`).
  - `_analyze_job_in_lab` в main_window берёт первый созданный файл задачи.
  - Важно: GUI-процесс «тонкий» — **никакого torch/numpy в процессе UI**. Тяжёлое выполняется только в сабпроцессах, как в существующем коде.

## Что сделать
1. **Бэкенд** (без Tk):
   - Вынеси логику панелей в контроллеры `src/app/ui_core/mixer.py` (`MixerController`) и `src/app/ui_core/lab.py` (`LabController`). Повтори поведение Tk-панелей. Tk-панели не ломай: если выносишь общий код, Tk должен его переиспользовать, а не дублировать.
   - `AppController` создаёт их, отдаёт им свой `_emit` и закрывает их в `close()`.
   - Телеметрию плеера доставляй через `pump()`. Ограничь частоту до ~20–30 Гц, событие `mixer` (только последнее значение, склейка в `EventPump`, как для queue).
   - Прогресс цепочек и анализа — события `lab`.
2. **API** в `WebApi`. Имена ориентировочные, держи единый стиль `_call`:
   - mixer: `mixer_state`, `mixer_open_job(job_id)`, `mixer_open_manifest()` (через нативный диалог), `mixer_play`, `mixer_pause`, `mixer_stop`, `mixer_seek(sec)`, `mixer_set_track(track_id, gain|mute|solo)`, `mixer_set_master(gain)`, `mixer_set_ab(mode)`, `mixer_set_level_match(bool)`, `mixer_set_loop(enabled, start, end)`, `mixer_export(fmt)` (через диалог сохранения).
   - lab: `lab_state`, `lab_pick_and_analyze()`, `lab_analyze(path)`, `lab_list_chains`, `lab_save_chain(spec)`, `lab_delete_chain(id)`, `lab_validate_chain(spec)`, `lab_run_chain(chain_id, files)`, `lab_cancel`, `lab_open_result_in_mixer(...)`.
3. **Фронт**: `js/views/mixer.js` и `js/views/lab.js` в стиле существующих `separate.js` и `models.js`. Убери `legacy: true` у mixer и lab в `main.js`.
   - **MIXER**:
     - транспорт (play/pause/stop, позиция/длительность, seek-полоса с выделением loop-региона);
     - канальные полосы на каждый `TrackSource`: имя, фейдер, mute, solo, peak-метр;
     - мастер-фейдер и стерео-метр L/R с индикатором клипа;
     - переключатель A/B и level match;
     - экспорт микса.
     - Метры обновляй точечно (меняй style ширины или высоты), **не перерисовывай всю страницу на каждый кадр телеметрии**.
   - В доке очереди у завершённой задачи добавь кнопки «🎧 в миксер» и «🔬 в лаб» (аналоги `on_listen_job` / `on_analyze_job`).
   - **LAB**:
     - слева файл и отчёт анализа (метрики `AudioAnalysisReport` в виде row/meter, рекомендации);
     - в центре редактор цепочки: список шагов SEPARATE/DSP, добавление шага модели или DSP-шага через модальную панель (вместо Toplevel-диалогов), перестановка и удаление, валидация с ошибками рядом с шагом;
     - справа запуск, прогресс по шагам и трекам, отмена, результаты с кнопкой «открыть в миксере».
   - Хоткеи: пробел — play/pause в MIXER (кроме полей ввода), Esc — закрыть модалку.
   - Расширь `mock.js`: фейковая сессия из 4–5 стемов с «играющей» телеметрией и фейковый отчёт анализа. Тогда раздел можно проверить в браузере без Python.
4. **i18n**: новые строки добавь в `WebTranslations` или переиспользуй `preview.*` / `lab.*`. Нужны EN и UK, `tests/test_i18n.py` должен проходить.
5. **Тесты** `tests/test_webui_mixer_lab.py`:
   - контроллеры с фейковым `AudioPlayerClient` и фейковыми runner'ами: маппинг команд, валидация аргументов (gain в диапазоне, неизвестный track_id → ControllerError), троттлинг телеметрии, сохранение настроек master/level_match, CRUD и валидация цепочек, отмена;
   - конверт `WebApi` для новых методов.

## Ограничения
- Не добавляй npm, сборщики, CDN, внешние шрифты и библиотеки. Ничего не скачивай.
- Не добавляй torch/numpy-зависимостей в UI-процесс.
- Не трогай существующие публичные методы `AppController` и `WebApi` без необходимости: SEPARATE, MODELS и SETTINGS должны продолжать работать.
- basedpyright в strict-режиме — ноль ошибок. `# pyright: ignore` только точечно и с конкретным правилом.
- Не коммить и не пушь.

## Проверка (обязательно, приложи результаты)
- `.venv\Scripts\ruff.exe check src tests`
- `.venv\Scripts\basedpyright.exe` → `0 errors`
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` → всё зелёное
- Визуально в mock-режиме: `.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory src/app/webui/static`, открыть `http://localhost:8765`. Проверить F2 (MIXER) и F3 (LAB) на 1280×820 и 1024×680: ничего не обрезается, кнопки помещаются, в консоли нет ошибок.
- Реальный запуск: `.venv\Scripts\python.exe src\app\main.py --ui=web`. Открой завершённую задачу в миксере, проиграй, подвигай фейдеры, экспортируй. Проанализируй файл в LAB и прогони короткую цепочку.
- В отчёте перечисли созданные и изменённые файлы, а также то, что не удалось проверить.

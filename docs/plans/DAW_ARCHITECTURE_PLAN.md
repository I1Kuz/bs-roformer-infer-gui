# DAW Architecture Plan — BS-RoFormer Studio → DAW (JUCE + Tracktion Engine)

**Версия:** v4.4 (2026-12-11). v4.4 вносит [анализ требований](DAW_REQUIREMENTS_AND_ARCHITECTURE.md): правило «наш код или Tracktion» (§5, §9b.8), правило адаптера (§6.4), пробелы требований в D1 и DF1 (§10.8), новые вопросы владельцу (§13). v4.3 добавляет режим **Connect** (§12b, этап DN): один проект на всех устройствах, передача правки между ними, звук и задания на выбранном устройстве; заменяет прежний «Hybrid». v4.2 добавляет функции для конкуренции с массовыми DAW: каталог встроенных эффектов, модуляцию, секвенсор и паттерны, контроллеры, live-режим, синтезатор (§9b, §10.4–10.6, этапы DF1, DM, DC, DF2, DL, DS). Remote-режим: WASM-плеер в браузере (§12a), сервер без рендера в реальном времени. Учтены четыре строгих ревью: [ревью 1](reviews/DAW_PLAN_REVIEW_2026-12-10.md), [ревью 2](reviews/DAW_PLAN_REVIEW_2_2026-12-10.md), [ревью 3](reviews/DAW_PLAN_REVIEW_3_2026-12-10.md), [ревью 4](reviews/DAW_PLAN_REVIEW_4_2026-12-10.md). Ключевые факты всех ревью перепроверены по исходникам в `docs/vendor/` и в коде проекта. В v4.1 внесена группа «до кода D0» ревью 4 (§10 ревью); пункты групп «внутри этапа» и «после измерений» вносятся в своих этапах.

**Статус:** можно начинать D0. Первыми идут задачи 1–6 из §15.1, съёмка эталона A/B и spike DW (§15.2, S1–S7). Блокеры B1–B5 — **контрольные точки внутри D0**, а не условие входа (§0).

**Как читать числа.** Все бюджеты, лимиты, квоты и оценки — **целевые значения, предложенные к приёмке**. Каждое подтверждается или правится по первому замеру на стенде (§14) и записывается сюда с датой. Число, которого ещё нет, помечено `[ЗАМЕР Dn]`.

**Принятые решения владельца** (меняются только отдельным решением):
- лицензия **AGPL-3.0-or-later**;
- движок — **JUCE + Tracktion Engine**, отдельный нативный процесс `bsr-engine`;
- UI и команды пользователя — на фронтенде, **один протокол** для local и remote (граница ввода уточнена в §10.1);
- плагины **VST3**; производственный **CLAP — после R4** (этап DCL, решение владельца 2026-12-11); VST2 нет.

---

## 0. Вход в D0 и контрольные точки

**Вход в D0:** согласованы envelope протокола (§6.1–6.2), правила версий и области ответственности; есть доступ к пин-репозиториям (§8). Полный реестр команд и двоичные vectors — результаты задач №5–6 §15.1. B1 блокирует только работы, которым нужна нативная сборка; эталоны A/B, схемы и spike DW начинаются параллельно с B1.

| № | Контрольная точка (B1–B5 — внутри D0, B6–B10 — spike DW, DW, D7) | Условие прохождения | Что разрешает |
|---|---|---|---|
| **B1** | Версии | Пины §8 записаны в `native/DEPENDENCIES.md`. Чистая сборка использует одну копию JUCE. Артефакт сборки содержит реальные include paths и версии из скомпилированных заголовков | всю остальную работу D0 |
| **B2** | Подтверждённая правка не теряется и не дублируется | Матрица отказов §15.1 №12 и случаи №24: убить host и engine до и после apply, commit и ACK; потерять ACK без убийства процессов. 100 повторов на точку: 0 потерь подтверждённых правок, 0 дубликатов | вместе с B3 и B5 — включить новый backend по умолчанию |
| **B3** | Нет универсального RPC | Реестр команд §6.3.1 покрывает каждый публичный вызов `WebApi` с ролью, областью и схемой ответа. Ни одна сетевая команда не принимает путь хоста. Все экраны работают через WS, Model Hub / Lab / Bench — без движка | то же |
| **B4** | Богатые события доходят до плагина | **Два независимых результата: CLAP и VST3.** CLAP здесь — минимальный хост только для тестового `clap_probe` (производственный CLAP — этап DCL): проба держит ABI событий и `PluginInstance` независимыми от VST3. Trace, записанный самими тестовыми плагинами: две перекрывающиеся ноты одной высоты и канала с разными ID; точка параметра на сэмпле 37 из 128; offset 0 и 127; кусочная обработка блока; seek; два параллельных Edit. Матрица потерь сохраняется | заморозить ABI событий (только при прохождении **обоих**). Провал VST3 через JUCE → spike прямого VST3-адаптера; D0 при этом может выпускать A/B-preview, ABI не замораживается |
| **B5** | Паритет с текущим A/B-микшером | Эталон §11.1 снят с numpy-кода до переключения. Тот же набор действий на движке даёт тот же результат с допусками §11.1 | вместе с B2 и B3 — включить backend по умолчанию |
| **B6** | Контракт freeze | Native и JS независимо читают один `FreezeManifestV1` (§7.5). Фикстура: инструмент 440 Гц в main и 880 Гц в aux уходят в разные returns, плюс pre-fader sidechain — после подмены freeze на выходах те же сигналы. Закрыт, когда зелёные оба теста: `D6/b6_native` и `DW/b6_js` (W17) | заморозить `FreezeManifestV1` и формат freeze D6 |
| **B7** | Частота графа в браузере | Граф плеера исполняется на частоте **проекта**; один выходной SRC с непрерывной фазой выдаёт ровно запрошенные `N`. Сверка native ↔ WASM до SRC проходит для всех четырёх частот §7.1 при контексте 44,1 и 48 кГц | обещание звукового паритета §12a |
| **B8** | Адресация preview по сэмплам | Абсолютные диапазоны §12a.5; проверка каждого стыка и 100 случайных seek. Lossless — точный PCM; Opus — 0 потерянных и 0 повторённых frames относительно непрерывного декода | DW preview и seek |
| **B9** | Смена графа во время воспроизведения | План строится вне worklet; на границе кванта ставится готовая версия. Тест: PCM незатронутой ветви не меняется, состояние FX не сбрасывается, граф отменённого seek не публикуется | DW во время редактирования |
| **B10** | Экспорт с desktop-only плагином | Сервер рендерит из актуального **lossless** freeze на тех же границах, включая aux. Устаревший ключ → явный отказ до старта рендера | серверный экспорт D7 |

Порядок: B1 → Hello-Edit → (B5, B2, B3 параллельно) → переключение backend; B4 — независимо, к заморозке ABI. B6–B9 — в spike DW (§15.2) и DW; B10 — к D7.

**Главная интеграционная фикстура:** проект **96 кГц** с многовыходным инструментом, sidechain и freeze, проигранный в браузере при **44,1 кГц** и экспортированный на сервере **без исходного плагина**. Её данные и native-эталон PCM создаются в D0 (№27), а проходится она по частям: B6 — в D6 и W17, B7 — в W9, B9 — в W15, B10 — в D7.

**Порядок заморозки схем:**
- в конце D0 замораживаются envelope и реестр §6, канонизация и vectors №6, SQL журнала §6.4.1, `protocol/events/v1` (§9a.3, №25) и схема модели §7.1–7.4 с правилом аддитивного minor;
- `PreviewManifestV1` — после S4 (W1);
- `FreezeManifestV1` и `render_key` — после B6.

До этого обе схемы манифестов публикуются со `status: "draft"`: код на них опирается, совместимость не обещается.

**Факты, из-за которых введён B4:** в Tracktion velocity ноты хранится в `uint8_t` ([MidiNote.h:87](../vendor/tracktion/repo/modules/tracktion_engine/midi/tracktion_MidiNote.h)); `PluginRenderContext` содержит только `MidiMessageArray*`, `bufferStartSample` и `editTime` — публичного поля для своей очереди событий нет ([Plugin.h:85](../vendor/tracktion/repo/modules/tracktion_engine/plugins/tracktion_Plugin.h)). Реальный путь описан в §9a.3.

---

## 1. Цели и не-цели

**Цели**
1. DAW: аудио- и MIDI-треки, клипы, микшер с шинами и посылами, автоматизация, VST3 (CLAP — после R4), запись, экспорт.
2. Сохранить уникальное: ИИ-разделение на таймлайне, Model Hub, AI Audio Lab, мастеринг.
3. Один фронтенд (WebView2 локально / браузер удалённо) и один протокол.
4. **C++ владеет графом воспроизведения, записью с устройства и аудио-callback. Python runtime выполняет офлайн-DSP и инференс; результат входит в проект одной транзакцией импорта.**

**Не-цели первого релиза**
- Запись, живой мониторинг и игра на плагинном инструменте в браузере. Remote v1 — прослушивание и редактирование: звук считает WASM-плеер в браузере (§12a), дорожки со сторонними плагинами играют как freeze-аудио. Для записи и живой игры — desktop-приложение. Управление проектом на своём ПК из браузера и продолжение работы на другом устройстве — режим Connect (§12b, этап DN) после D7.
- Сторонние плагины (VST3/CLAP) в браузере: браузер не загружает нативные DLL.
- Гарантия воспроизведения в браузере **любого** desktop-проекта: она зависит от полноты freeze и мощности устройства слушателя. UI до Play показывает неслышимые дорожки и причины (§12a.7); частичное прослушивание — по явному выбору.
- Рендер звука на сервере в реальном времени. Поток звука в браузер в режиме Connect идёт с устройства пользователя, а не с сервера (§12b.5).
- Совместное редактирование (исследование D8).
- Realtime warp (офлайн-stretch — D6; выбор библиотеки — §9b.5). Профили MIDI-контроллеров и Mackie Control входят в первый релиз (DC), прочие control surfaces — позже.
- Собственный синтезатор уровня «модульный синт с wavetable» — после первого релиза (этап DS, §9b.4); в первом релизе — сэмплер и простой синт D3.
- **VST2.** Steinberg прекратил выдачу новых лицензий на VST2 SDK (2018), а его условия несовместимы с AGPL. Хостинг через реверс-инжиниринговые заголовки — юридический риск. Поддержки нет.
- macOS/Linux-клиент. Ядро без Windows-only API; headless Linux — серверная цель: compile + run smoke с виртуальным драйвером с D0.
- 32-битные плагины (`unsupported_arch`).
- Перенос произвольного проекта с плагинами на сервер в desktop-релизе D5 (совместимый freeze — приёмка D6 и условие D7).

---

## 2. Лицензирование

| Компонент | Лицензия | Следствие |
|---|---|---|
| Наш код | AGPL-3.0-or-later | — |
| JUCE (пин §8) | AGPLv3 / коммерческая | объединённая программа выполняет AGPLv3 |
| Tracktion Engine | GPLv3 / коммерческая | совместима: GPLv3 §13 разрешает объединение с AGPLv3 |
| VST3 SDK 3.8.x | MIT | notice **поставляемой копии** — в дистрибутив и архив исходников; логотип VST — по правилам Steinberg |
| CLAP SDK 1.2.11 | MIT | notice в дистрибутив |
| ASIO SDK | есть GPLv3-вариант | перед D5 сверить происхождение поставляемых заголовков и notices |
| Сторонний DSP-код во встроенных FX (§9b.3) | MIT / BSD / LGPL / GPLv3 — для каждого файла | GPLv3 совместима (GPLv3 §13); проприетарный и «All rights reserved» без явной лицензии — нельзя. Notice каждой копии — в дистрибутив, список — в `native/DEPENDENCIES.md` |
| Встроенная библиотека сэмплов (§9b.6) | своя у каждого пака | только CC0 / CC-BY или лицензия с явным правом **распространять в составе ПО**; лицензия и источник каждого пака — в manifest библиотеки |
| ИИ-модели | своя у каждой | право на hosted inference — для каждой модели и ревизии |
| Сторонние плагины на сервере | своя у каждого | только allowlist с документированным правом серверного использования |

**AGPL §13:** UI и `GET /source` отдают **неизменяемый архив исходников запущенной сборки** (по build ID), включая изменения зависимостей и сценарии сборки. Приёмка — наличие архива и notices в опубликованной сборке.

---

## 3. Задержка

| Режим | Где звук | Что доступно |
|---|---|---|
| **Local** | движок открывает устройство (WASAPI shared → exclusive; ASIO с D5) | всё: MIDI-игра, запись, мониторинг, окна плагинов |
| **Remote** | **WASM-плеер в браузере** (AudioWorklet, §12a); сервер реального времени не считает | прослушивание, аранжировка, сведение встроенными FX, автоматизация, ИИ и экспорт (офлайн на сервере); плагинные дорожки — как freeze-аудио |
| **Connect** (DN, после D7; §12b) | writer — движок одного из своих устройств или сервера; звук — на этом устройстве, потоком в браузер, или в WASM-плеере браузера | всё из Local на устройстве-writer'е; из браузера — правка, транспорт, задания, звук потоком ≤ ~0,3 с; передача правки между устройствами |

Блок 128 frames при 48 кГц = 2,67 мс — бюджет всей последовательной цепи одного блока. На сервере `bsr-engine` работает **без аудиоустройства и без транспорта**: применяет правки (§6.4) и выполняет офлайн-рендер. `HostedAudioDeviceInterface` ([HostedAudioDevice.h:60](../vendor/tracktion/repo/modules/tracktion_engine/playback/tracktion_HostedAudioDevice.h)) остаётся для тестов без звуковой карты (`[ЗАМЕР D0]`, Linux run smoke).

---

## 4. Движок — отдельный процесс

| | Модуль в процессе Python | Отдельный процесс `bsr-engine` |
|---|---|---|
| Message thread JUCE | делит процесс с GIL и циклом pywebview/asyncio | свой главный поток |
| Падение плагина / движка | роняет UI и Python | перезапуск + восстановление (§6.4) |
| Задержка команды | без транспорта, очереди остаются | RTT pipe + commit, цели §6.5 |
| Уже есть в проекте | — | паттерн `player_process`, `worker_process` |

Ядро `bsr_engine_core` → **`bsr-engine.exe`**. Офлайн-рендер в D0 вызывается как `bsr-engine --offline` через процесс. **nanobind-модуль не делаем**, пока нет отдельного потребителя и теста жизненного цикла. Самостоятелен только `bsr-engine`; серверный сервис зависит от Python (сессии, ИИ, API).

---

## 5. Слои

```
Frontend (WebView2 / браузер)
  UI, таймлайн, piano roll, клавиатура/мышь, preview жестов.
  Не хранит авторитетное состояние.
  Remote: + WASM-плеер (bsr_dsp_core в AudioWorklet) — сам считает звук по
  подтверждённой модели и freeze-аудио; кеш медиа в OPFS (§12a).
      │ WebSocket (MessagePack, §6)
Python host (Starlette + asyncio)
  Аутентификация, реестр команд, сессии, журнал и фиксация (§6.4), upload/blobs,
  Model Hub, ИИ (worker_process), Lab, очередь GPU, peak-кеш, статика,
  библиотека сэмплов, профили контроллеров (файлы), настройки и ui_state.
      │ named pipe (§6.6) + shared memory SPSC (§6.7)
bsr-engine (C++: JUCE + Tracktion)
  Адаптер модели §7 → tracktion::Edit (единственный путь правок, §6.4).
  Общий планировщик событий: MIDI-клипы, паттерны, модуляторы, макросы,
    автоматизация → события §9a.3 для каждого экземпляра.
  bsr_dsp_core: встроенные FX, контейнеры, сэмплер, синт, stretch
    (то же ядро собирается в WASM).
  Tracktion: граф и PDC, транспорт, запись, comping, лаунчер, устройства,
    PluginHost (VST3; CLAP — этап DCL), рендер.
  Слой контроллеров: MCU, профили, MIDI learn → намерения → хост.
  Local: аудиоустройство + MIDI-вход. Remote (сервер): без устройства — правки и офлайн-рендер.
```

**Правило выбора реализации** (обоснование — [анализ требований](DAW_REQUIREMENTS_AND_ARCHITECTURE.md), §4): всё, что должно звучать одинаково на desktop, в экспорте и в браузере, — наш код (`bsr_dsp_core` и общий планировщик). Tracktion исполняет граф, сторонние плагины, запись и устройства на desktop. Механизм Tracktion берётся для функции только desktop и только если он не меняет `Edit` в обход журнала (§6.4). Распределение по функциям — §9b.8.

**Local bootstrap.**
1. Хост слушает только loopback на случайном порту.
2. WebView2 открывает URL с одноразовым секретом 256 бит **во fragment** (`#`), срок 30 с; страница сразу очищает fragment.
3. Страница обменивает секрет на **одноразовый WS-ticket**. Ticket привязан к Origin и конкретному запуску хоста, расходуется один раз и передаётся **первым сообщением** WS. До подтверждения ticket разрешён только handshake.
4. При reconnect WebView получает новый одноразовый bootstrap-секрет **доверенным native-вызовом** из процесса приложения (pywebview), недоступным обычной loopback-странице, и обменивает его на новый ticket.

Cookie для local не используем: область cookie — хост без учёта порта, и другой HTTP-сервис на loopback может её получить ([RFC 6265 §8.5](https://www.rfc-editor.org/rfc/rfc6265#section-8.5)). Remote — HTTPS/WSS, `Secure` cookie, OIDC (§12).

---

## 6. Протокол v1

### 6.0 Счётчики
| Имя | Что это | Когда меняется |
|---|---|---|
| `rev` | долговечный счётчик commit проекта | только успешно зафиксированная правка модели, включая undo/redo; открытие и рестарт не меняют |
| `engine_epoch` | UUID процесса движка | при каждом запуске `bsr-engine` |
| `generation` | UUID опубликованного checkpoint, хранит `checkpoint_rev` | при публикации поколения (§7.3) |
| `layout_rev` | версия порядка треков в телеметрии | при изменении состава или порядка треков |
| transport `seq` | эфемерный счётчик транспорта | при каждой команде транспорта; не долговечен |

Восстановление заканчивается сообщением `ready{engine_epoch, project_id, head_rev}`.

### 6.1 Кодирование
- Один бинарный кадр WS = одна MessagePack map, ключи UTF-8. `?` — необязательное поле.
- `id` — UUID, нижний регистр, с дефисами; на проводе — `str` 36 B. `u53` — целое `0…2⁵³−1`. `f64` — конечное.
- Поле `f64` принимает MessagePack int и float (JS-кодеки кодируют целочисленный `Number` как int) и канонизируется в binary64. Поле `u53` принимает только int; float → `E_SCHEMA`.
- Дубликат ключа, неверный тип, глубина > 32, неизвестное обязательное поле → `E_SCHEMA`.
- Кадр ≤ **1 MiB**. Медиа и plugin state — только через blob API (§6.3.2).

### 6.2 Сообщения

| Сообщение | Поля (после `type`) | Семантика |
|---|---|---|
| `hello` | `major:u16, minor:u16, client:id, ticket?, project:id?, last_rev:u53?, engine_epoch:id?` | первое после аутентификации (local — с ticket) |
| `welcome` | `major, minor, registry_digest, session:id, caps:string[]` | другой major → `E_VERSION`; minor = min двух; `registry_digest` = digest реестра согласованного minor (§6.3.1) |
| `cmd` | `id, project:id?, base_rev:u53?, name, args:map` | правки проекта требуют `project` и `base_rev`; команды хоста — без `project` |
| `ack` | `id, rev:u53?, result:map` | правка: долговечный commit, `rev` есть. Задание: `result={job_id}` = принято |
| `err` | `id?, code, message, retryable:bool, current_rev:u53?, domain_code?, retry_after_ms:u32?` | коды: `E_SCHEMA, E_SCHEMA_NEWER, E_VERSION, E_AUTH, E_FORBIDDEN, E_CONFLICT, E_ID_REUSE, E_LIMIT, E_BUSY, E_NOT_FOUND, E_UNSUPPORTED, E_DISK_FULL, E_ENGINE_LOST, E_CORRUPT, E_HASH, E_OFFSET, E_INTERNAL`. Прикладной код `ControllerError` — в `domain_code`. Состояния `device_lost`, `missing_media`, `source_changed`, `version_mismatch` — не коды отказа, а статусы сущностей |
| `patch` | `project, engine_epoch, from_rev, to_rev, cmd_id, ops` | `to_rev = from_rev+1`, атомарно. `ops` — нормализованные `put / del / place` с итоговыми UUID (§6.3.1) |
| `invalidate` | `project, engine_epoch, to_rev, cmd_id` | патч длиннее 1 MiB не отправляется; клиент делает `project.sync`. Если в нужной цепочке есть недоставляемая ревизия, `project.sync` **сразу** возвращает snapshot. Плеер публикует новый граф только после полной синхронизации |
| `host.sync` (cmd) | — | без проекта и без движка: задания, скачивания, возможности backend для этого principal |
| `project.sync` (cmd) | `project, engine_epoch?, after:u53?` | до 1024 последних ревизий — патчами; иначе snapshot. Ревизии долговечны, поэтому смена `engine_epoch` (рестарт, выгрузка и пробуждение сессии §12) сама по себе snapshot не вызывает: при `after = head` ответ пустой, при `after < head` — патчи. `engine_epoch` влияет только на телеметрию |
| `snap_begin` / `snap_part` / `snap_end` | `id, project, engine_epoch, rev, bytes:u53, parts:u32, sha256` / `id, index:u32, data:bin` / `id` | см. ниже |
| `event` | `job_id, seq:u53, kind, status, progress:f64?, error:map?` | `kind`: separate/download/verify/addon/lab/render/preview/freeze; `status`: queued/running/succeeded/failed/cancelled/interrupted. Прогресс объединяется по `job_id`; терминальный результат хранится у хоста и приходит в `host.sync` |
| `telemetry` | *(только local; в remote источник позиции — плеер, §10.2)* `engine_epoch, seq, rev, layout_rev, frame:u53, rate:u32, playing:bool, cpu:f32, xruns:u53?, gr_db:f32, meters:bin` | `cpu` = время callback / бюджет блока. `xruns` отсутствует = драйвер не даёт счётчик; 0 = измеренное отсутствие. `meters` — LE-пары `(peak, rms)` f32 линейной амплитуды, L/R каждого трека в порядке snapshot, **затем мастер**; при чужом `layout_rev` кадр пропускается |
| `ping` / `pong` | `nonce:u53` | каждые 10 с; 30 с без ответа → закрытие |

**Snapshot.** Содержимое — каноническая MessagePack map `{schema, project, entities, orders, layout_rev}` по правилам канонизации §6.3.1. `entities` — map `kind → array`, каждый массив отсортирован по байтам UUID; `orders` — map `relation → map parent_uuid → [child_uuid]` (те же отношения, что в `place`, порядок детей модельный). Byte-фикстура snapshot входит в vectors №6 §15.1. SHA-256 считается по конкатенации `snap_part.data` в порядке `index`. Части одного `id` не смешиваются с другим snapshot. Snapshot ≤ 64 MiB несжатых, части ≤ 256 KiB с индекса 0. **В исходящей очереди одновременно не больше 4 частей**, следующая ставится после освобождения места. Правки после `snap_begin` догружаются патчами из журнала; если клиент вышел из окна 1024 ревизий, выдаётся новый snapshot. Состояние UI меняется после проверки длины и SHA-256. До выделения памяти проверяются `bytes ≤ 64 MiB`, число частей и лимиты §7.4; декодирование — в worker. Превышение профильного бюджета памяти клиента → `E_LIMIT`, проект остаётся доступен для редактирования. Приёмка измеряет пиковую память при смене двух предельных snapshot.

### 6.3 Реестр команд

#### 6.3.1 Реестр, операции, канонизация
- `protocol/v1/registry.json` — источник имён команд, аргументов, результатов, роли, области (`host` / `project`), допустимых режимов развёртывания (`local` / `remote`), `since_minor`, required capability. Вызов команды, не разрешённой в текущем режиме, → `E_UNSUPPORTED`. Digest реестра встраивается в сборку клиента и хоста. Одна пара `(major, minor)` = один опубликованный digest; при согласовании меньшего minor используется digest его реестра; расхождение → `E_VERSION`. Новая опциональная команда → новый minor; изменение смысла поля → новый major.
- **Формат реестра:** JSON Schema 2020-12; `registry_digest = SHA-256(JCS(registry.json))` ([RFC 8785](https://www.rfc-editor.org/rfc/rfc8785)). Запись команды: `scope: host|project`, `class: edit|job|query|session`, `roles` (явный список, без наследования ролей), `modes: [local|remote]`, `since_minor`, `capability|null`, `rate_cost`, `args`, `result` (JSON Schema, `additionalProperties: false`), закрытый список `errors`. Типы провода задаются ключом `x-msgpack: uuid|u53|i64|f64|bin|str`.
- **Классы:** `edit` и `job` с `scope=project` требуют `project` и `base_rev` и имеют receipt в журнале проекта (§6.4.1). Host-команды класса `job` имеют receipt в `host.sqlite3` той же схемы `receipts`. `query` и `session` receipt не имеют, идемпотентны и стоят 1 токен. Распределение: `project.open` — `host/session`; `freeze.request`, `render.start`, `ai.separate` — `project/job` с `base_rev`, результат `{job_id}`; `job.get`, `device.list` — `query`.
- Произвольный вызов метода по имени запрещён. Всё вне allowlist полей → `E_SCHEMA`.
- **`model.apply.ops`:** `create{kind, id, fields}`, `set{kind, id, fields}`, `place{relation, parent, child, before_id|null}`, `delete{kind, id}`.
  - `before_id = null` — в конец; сосед должен быть в том же списке; перенос удаляет прежнее вхождение и вставляет один раз.
  - Порядок операций значим. Ссылки и отсутствие циклов проверяются на конечном состоянии транзакции. Ошибка → отклоняется вся команда.
  - После commit у каждого ребёнка ровно один владелец, упорядоченные списки без повторов; сервер обновляет обе стороны отношения в одной транзакции.
  - **Закрыты для `set`:** `id`, вид сущности, `Project.rev`, версия схемы, hash/размер/путь asset, plugin binary identity, совместимые layouts, AI provenance, списки владения (меняются только `place`).
  - **Изменяемы:** имена проекта и треков, параметры микшера, позиции и диапазоны клипов, fades, pitch/velocity/координаты нот и CC, точки автоматизации, BPM, размер, маркеры, значения и bypass плагина, gain/enabled/tap маршрута.
  - Blob, класс плагина, медиа — только типизированными командами хоста. Присланный клиентом `relpath` отклоняется.
- **Канонизация для `cmd_id`:** `request_hash = SHA-256(canonical_bytes)`; `id` выдаёт инициатор. Хешируется `{major, project?, name, base_rev?, args}` — **без `minor`**: повтор после reconnect к хосту с другим согласованным minor не должен давать ложный `E_ID_REUSE`. Поэтому в пределах major новое поле существующей команды добавляется только **без default** (отсутствие ≠ значение), и материализация default по реестру не зависит от minor.
  - Ключи map сортируются по байтам UTF-8, **рекурсивно**; порядок массивов сохраняется; строки — исходные байты UTF-8 без нормализации.
  - Отсутствующее необязательное поле — ключ опущен, не `nil`. У команд хоста ключи `project` и `base_rev` опущены.
  - Неотрицательное целое — минимальный из `positive fixint, uint8, uint16, uint32, uint64`; отрицательное — минимальный из `negative fixint, int8, int16, int32, int64`. `f64` — всегда `float64` (`0xcb`), `-0 → +0`. Минимальные заголовки `fixmap/map16/map32`, `fixarray/array16/array32`, `fixstr/str8/str16/str32`, `bin8/bin16/bin32`.
  - UUID валидируется до хеширования и кодируется `str` 36 B.
  - Тот же `id` с другим `base_rev` = другое содержимое; повтор после конфликта — с новым ID.
  - **Обязательные vectors №6** (байты публикуются до digest):
    - `{major:1, project:"00000000-0000-4000-8000-000000000001", name:"history.undo", base_rev:5, args:{}}` → 88 B `85a46172677380a8626173655f72657605a56d616a6f7201a46e616d65ac686973746f72792e756e646fa770726f6a656374d92430303030303030302d303030302d343030302d383030302d303030303030303030303031`, SHA-256 `bc894e06e5a05ae1ed9f5b12e3ace610ce082cb10db21bd255ae0cff67c43f31`;
    - `{major:1, name:"host.sync", args:{}}` → 29 B `83a46172677380a56d616a6f7201a46e616d65a9686f73742e73796e63`, SHA-256 `6d4ba333ae2d10f3e2d666706e2a6da46e7c3f73d918733aaf3127a3aa45f8d0`.
- **Словарь DAW v1:** `model.apply{ops}`, `history.undo{}`, `history.redo{}`, `transport.set{playing?, frame?, loop_start?, loop_end?, loop_enabled?}` *(local; в remote UI направляет play/seek/loop в локальный Player API плеера, на сервер они не уходят; транспорт двух вкладок remote независим)*, `mixer.compare{mode: original|mix, level_match}` *(local)*, `media.import{upload_id}`, `render.start{range_start, range_end, format, mode, track_ids}`, `ai.separate{clip_id, model_id}`, `freeze.request{track_id, expected_render_key}` (editor/owner; статус и готовые результаты видит viewer), `job.get{id}`, `job.cancel{id}`, `project.open{id}`, `project.save{}`, `device.list{}`, `device.set{device_id, mode, rate, block}` *(local)*, `editor.open{instance_id}` / `editor.close{instance_id}` *(local)*. Диапазоны полуоткрытые; пустой результат `{}`.
- Существующие функции Model Hub, Lab, Bench, Addons переносятся в реестр из текущего `WebApi` ([bridge.py](../../src/app/webui/bridge.py)); для каждого вызова указаны args/result, роль, область, local-only или заменяющая команда. Выбор файла: local — нативный диалог хоста, remote — upload.

#### 6.3.2 Медиа и blobs
- `POST /projects/{id}/uploads {size, sha256, role}` → `{upload_id, offset: 0, chunk_bytes: 4194304}`.
- Лимиты v1: asset 4 GiB, plugin state 64 MiB, до 4 одновременных upload на principal, плюс квота tenant.
- `HEAD` → следующий подтверждённый offset. `PATCH` — ровно один фрагмент с ожидаемым offset и digest части; последний может быть короче. Несовпадение offset → HTTP 409 с фактическим offset (`E_OFFSET`).
- Завершение проверяет длину и SHA-256; несовпадение → staging удаляется, `E_HASH`. TTL незавершённой загрузки — 24 ч. Каждая операция заново проверяет principal, project и роль.
- Blob публикуется неизменяемым **до** commit ссылки на него. Совпадение hash в чужом проекте не даёт доступа к содержимому, не раскрывает владельца и не обходит upload.
- Сборщик удаляет опубликованный blob через 24 ч после исчезновения ссылок из поколений, журнала, истории undo и активных заданий.

### 6.4 Доставка и фиксация
- **Один writer на проект.** Хост проверяет права и `(principal, project, cmd_id)` **до** `base_rev`: тот же ID и то же содержимое → сохранённый результат; другое содержимое → `E_ID_REUSE`; устаревший `base_rev` → `E_CONFLICT` без изменений.
- **Порядок:** (1) движок на message thread применяет транзакцию и возвращает нормализованный delta и inverse с итоговыми ID → (2) хост одной SQL-транзакцией пишет commit, receipt, head и изменение undo-стека (§6.4.1) → (3) только после `COMMIT`: `ack`, `patch`, приём следующей правки.
- **Отказ фиксации после apply:** если SQL `COMMIT` не удался после успешного `apply` (в том числе `ENOSPC`) при живом pipe, движок опережает долговечный head. Хост прекращает приём правок, определяет долговечный результат по receipt и выполняет ограждение ниже. Этот случай входит в матрицу B2. Порядок:
  1. `ROLLBACK` (ошибку игнорировать: SQLite может уже откатить транзакцию сам, а может нет — [документация](https://sqlite.org/lang_transaction.html)) и закрыть соединение;
  2. открыть новое соединение, прочитать `head.rev` и receipt по `(principal, cmd_id)`; при `SQLITE_IOERR` исход неизвестен, и только это чтение его определяет;
  3. оградить движок и восстановить его до прочитанного `head.rev`;
  4. receipt найден → отправить сохранённый `ack` и разослать `patch` для `(прежний head, head]` из журнала; не найден → `err{id, code: E_DISK_FULL | E_INTERNAL, retryable: true, current_rev: head}`. Повтор того же `id` исполняется один раз: receipt либо есть, либо движок уже восстановлен до head.
- **`write_blocked` после `E_DISK_FULL`:** новые правки проекта отклоняются **до** `apply` с `E_DISK_FULL` без рестарта движка, пока проверка свободного места (≥ 64 MiB на томе журнала, не чаще раза в 5 с) не пройдёт. Иначе каждый повтор клиента стоил бы рестарта движка.
- **Ограждение движка:** если исход `apply` неизвестен (обрыв pipe, таймаут, падение хоста) или commit не удался, этот экземпляр движка больше не принимает команд. Хост ограждает старый `engine_epoch`, завершает процесс, ждёт освобождения устройства и файлов, восстанавливает подтверждённый head и получает новый `ready`. Любой `applied` от старого epoch игнорируется. При потере хоста дочерний движок завершается сам (pipe EOF).
- **Правило адаптера:** долговечные изменения `tracktion::Edit` происходят **только** внутри `apply`. Механизмы Tracktion, которые меняют `Edit` сами (control surfaces, `MidiLearn`, автоматизация из GUI плагина, comping), либо выдают **намерение** в хост, которое становится обычной командой, либо их результат перехватывается как жест (§7.4). Debug-сборка сравнивает сериализацию `Edit` до и после каждого блока событий вне `apply`; расхождение — провал теста. Проверка входит в матрицу B2.
- **Размер:** до применения хост проверяет размеры канонических подопераций. Результат больше одного IPC-кадра передаётся частями (§6.6 `part` / `part_end`) с SHA-256 целого. Патч больше 1 MiB по WS не идёт — вместо него `invalidate` (§6.2).
- **Задания:** команда, receipt, запись задания и outbox фиксируются вместе до `ack`. После рестарта dispatcher сверяет `job_id` с уже опубликованным результатом; завершённый импорт повторно не делает побочных эффектов. Неизвестный исход внешнего worker → статус `interrupted` с явным действием «перезапустить». Replay журнала задания не перезапускает.
- **Фронт:** подтверждённая модель + слой незавершённых жестов. `err` снимает жест и показывает причину. Жест снимается ровно один раз — первым из двух событий: патч со своим `cmd_id` **или** подтверждённая модель клиента достигла `ack.rev` (через патчи или snapshot после `invalidate`, который тоже несёт `cmd_id`). До этого `ack` только запоминается.

#### 6.4.1 Журнал, checkpoint, replay
- Хранилище — `journal.sqlite3` на локальном поддерживаемом томе, один writer на проект, `journal_mode=WAL`, `synchronous=FULL` ([SQLite](https://sqlite.org/pragma.html#pragma_synchronous)). На старте фактические PRAGMA читаются и проверяются.
- Один файл журнала — один проект, поэтому столбца `project` нет. Схема (DDL vectors — часть №10 §15.1):

```sql
PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA foreign_keys=ON;
CREATE TABLE meta(key TEXT PRIMARY KEY, value BLOB NOT NULL);      -- project_id, journal_schema, created_utc_us
CREATE TABLE head(singleton INTEGER PRIMARY KEY CHECK(singleton=1),
  rev INTEGER NOT NULL CHECK(rev>=0), chain BLOB NOT NULL CHECK(length(chain)=32));
CREATE TABLE commits(rev INTEGER PRIMARY KEY CHECK(rev>=1),
  cmd_id TEXT NOT NULL, principal TEXT NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN('edit','undo','redo','system')),
  forward BLOB NOT NULL, inverse BLOB NOT NULL,
  chain BLOB NOT NULL CHECK(length(chain)=32),
  utc_us INTEGER NOT NULL);
CREATE TABLE receipts(principal TEXT NOT NULL, cmd_id TEXT NOT NULL,
  request_hash BLOB NOT NULL CHECK(length(request_hash)=32),
  outcome TEXT NOT NULL CHECK(outcome IN('committed','job_accepted')),
  rev INTEGER, result BLOB NOT NULL, utc_us INTEGER NOT NULL,
  PRIMARY KEY(principal, cmd_id));                                  -- без FK на commits: commits подвержен GC
CREATE TABLE history(pos INTEGER PRIMARY KEY CHECK(pos BETWEEN 1 AND 50),
  rev INTEGER NOT NULL, forward BLOB NOT NULL, inverse BLOB NOT NULL);
CREATE TABLE history_cursor(singleton INTEGER PRIMARY KEY CHECK(singleton=1),
  undo_top INTEGER NOT NULL, redo_top INTEGER NOT NULL);
CREATE TABLE jobs(job_id TEXT PRIMARY KEY, cmd_id TEXT NOT NULL, principal TEXT NOT NULL,
  kind TEXT NOT NULL, status TEXT NOT NULL
    CHECK(status IN('queued','running','succeeded','failed','cancelled','interrupted')),
  base_rev INTEGER NOT NULL, generation TEXT, render_key BLOB,
  result BLOB, error BLOB, created_utc_us INTEGER NOT NULL, updated_utc_us INTEGER NOT NULL);
CREATE TABLE outbox(seq INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL REFERENCES jobs(job_id), payload BLOB NOT NULL, dispatched_utc_us INTEGER);
```

- `chain(rev) = SHA-256(chain(rev−1) ‖ u64le(rev) ‖ forward ‖ inverse)`; для первой строки после checkpoint `chain(rev−1)` берётся из manifest поколения. Разрыв цепочки = неверная checksum §6.4.1 «Открытие».
- Инварианты: `commits.rev` без пропусков до `head.rev`; `head.chain = chain(head.rev)`; каждый receipt `committed` имеет `rev ≤ head.rev`; одна SQL-транзакция пишет commit + receipt + head + history (+ jobs + outbox).
- Receipts хранятся только для `committed` и `job_accepted`. Отказы (`E_CONFLICT`, `E_SCHEMA`, …) не хранятся; повтор того же `id` после отказа исполняется заново. Host-receipts — в `host.sqlite3` с той же таблицей `receipts`.
- Pin офлайн-задания = строка `jobs(base_rev, generation)`, записанная в одной транзакции с receipt. GC удаляет deltas и каталоги поколений только в транзакции, которая читает минимум `base_rev` и множество `generation` по `jobs` в статусах `queued|running`.
- Цена fsync заранее не гарантируется: публикуется p50/p95/p99 в мс для релизной ФС и диска `[ЗАМЕР D0]`.
- **Checkpoint** на ревизии `R` строится из одного зафиксированного состояния; поколение хранит `checkpoint_rev = R`. Сначала долговечно публикуются и проверяются оба доступных pointer и их поколения; только после этого можно удалить forward deltas до **меньшей** из их ревизий включительно (replay начинается со следующей). GC также учитывает: базу и диапазон журнала, удерживаемые активным офлайн-заданием (или его собственный snapshot), историю undo/redo, state blobs и незавершённую публикацию. Тест: падение между публикацией pointer и GC, затем восстановление из резервного. Последние 50 undo-операций и нужные blobs хранятся отдельно. Компактизация WAL SQLite и удаление логических commit — разные операции.
- **Receipts** переживают checkpoint, рестарт и undo; в v1 хранятся до удаления проекта. Копия проекта, открытая как новый проект, получает новый project ID.
- **Открытие:** проверить manifest → загрузить целое поколение → применить подтверждённые `rev+1…head` → сверить итоговую ревизию и digest → `ready`. Незавершённую SQL-транзакцию откатывает SQLite. Разрыв последовательности или неверная checksum **подтверждённой** строки → открыть последнее доказуемо целое состояние read-only с `E_CORRUPT`, сохранить оригиналы, предложить восстановление в копию. Молча отсекать такой хвост запрещено.

### 6.5 Лимиты и бюджеты
- **Rate limit** на **principal** (сохраняется между reconnect, общий для вкладок): token bucket, новый bucket стартует с 200, пополнение 100/с по монотонным часам, стоимость команды 1. При нехватке `retry_after_ms = ceil(1000 × deficit / 100)`. Отдельно — не больше 32 незавершённых на сессию, со своей причиной в `E_BUSY`. Повтор receipt вторую операцию не запускает.
- Исходящая надёжная очередь ≤ 8 MiB; переполнение → закрытие с требованием `project.sync`.
- Телеметрия: один последний кадр на клиента; потери видны по `seq`.
- **Цели local D0** `[ЗАМЕР D0]`:
  - RTT пустой команды: измеряется host send → host receive, payload 256 B, 6000 запросов, Release, отдельно cold и warm; цель p95 ≤ 5 мс, публикуются также p99 и число ошибок.
  - Commit простой правки при 100 правок/с в течение 60 с: цель p99 end-to-end ≤ 25 мс **и** среднее время обслуживания < 10 мс (иначе последовательный writer не держит 100/с). В отчёте: commit/s, p99, максимальная глубина очереди, доля `E_BUSY`; прогоны отдельно в простое и при параллельном экспорте/ИИ.

### 6.6 IPC Python ↔ движок
- Windows: named pipe с ACL текущего пользователя, движок получает private bootstrap handle. Linux (сервер): только **унаследованная** пара `socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC)`, дочернему процессу передаётся один fd; тот же framing и поведение EOF. `SO_PEERCRED` на такой паре возвращает учётные данные процесса, вызвавшего `socketpair`, то есть самого хоста ([unix(7)](https://man7.org/linux/man-pages/man7/unix.7.html)), поэтому как проверка не используется; защиту даёт то, что fd не покидает пару процессов. Изоляция процесса tenant (uid, namespaces, cgroups) — задача D7. B2 и пробуждение сессии прогоняются на выбранной серверной ОС. Хост ждёт `engine_hello` 5 с.
- Кадр: `u32le length` + ровно `length` байт MessagePack, ≤ 1 MiB; больше — частями с digest (§6.4). EOF внутри кадра = конец этого `engine_epoch`.
- Сообщения: `engine_hello{major, minor, build_sha, engine_epoch, pid}`, `engine_ready{engine_epoch, limits}`, `apply{cmd}`, `applied{id, delta, inverse, result}`, `restore{project, generation, rev}`, `ready{engine_epoch, project_id, head_rev}`, `shutdown{}`.
- **Части:** сообщение больше 1 MiB передаётся как `part{xfer_id:id, index:u32, count:u32, data:bin}` (каждая часть — целый кадр ≤ 1 MiB, индексы с 0 подряд), затем `part_end{xfer_id, sha256}`. Получатель собирает ≤ 64 MiB (больше → `E_LIMIT`) и декодирует собранные байты как одно сообщение. Пропуск или повтор index, чужой `xfer_id` посреди передачи или несовпадение SHA-256 → конец этого `engine_epoch` (ограждение §6.4).
- Несовместимая версия → перезапуски прекращаются.
- Восстановление и safe mode — единое правило §9a.8.
- SLO: p95 ≤ 5 с от обнаружения выхода движка до `ready(head_rev)` на фикстуре D0 при первом успешном запуске; backoff и terminal failure проверяются отдельным тестом.

### 6.7 Shared memory (телеметрия)
- SPSC-кольцо 8 слотов × 16 KiB (8 кадров = 133,3 мс при 60 Гц). Producer — единственный агрегатор в движке; consumer — **native reader** в Python-хосте (`struct.unpack` не даёт acquire/release).
- Заголовок слота: `slot_length:u32` + кадр §6.2 `telemetry`. 256 треков × 16 B = 4096 B — помещается.
- Mapping создаёт Python на каждый `engine_epoch`, закрывает после выхода процесса.
- Индексы `write` и `read` — монотонные `uint64` **на разных cache lines** (выравнивание 64 B).
- Producer: загружает `read` (**acquire**) до повторной записи слота; пишет только свободный слот; публикует `write` (**release**); при полном кольце пропускает **новый** кадр и `read` не трогает.
- Consumer: загружает `write` (**acquire**) до копирования; копирует; публикует `read` (**release**). При отставании может сам пропустить старые готовые кадры.
- На старте проверяются lock-free атомики и ABI заголовка; иначе `telemetry_unavailable`, воспроизведение продолжается.

---

## 7. Модель проекта

### 7.1 Сущности (схема v1)
Публичный ID сущности — **UUID в проекте**. Копирование и импорт назначают новые UUID с таблицей переноса ссылок; undo возвращает прежние. `EditItemID` Tracktion — приватная деталь адаптера. Ссылки проверяются до commit; неконечные числа запрещены; пустая коллекция = `[]`.

| Сущность | Поля и инварианты |
|---|---|
| Project | `id, schema_major=1, schema_minor=0, rev, name, rate:u32, ppq=960, master_id, track_ids[], tempo_ids[], meter_ids[], marker_ids[]`; `rate` ∈ {44100, 48000, 88200, 96000} |
| Track | `id, kind: audio/midi/group/return/master, name, parent_id?, clip_ids[], plugin_ids[], output_id?, gain_db, pan, mute, solo, arm`. Один master. `pan ∈ [-1,1]`, equal-power, центр −3,0103 dB на канал для mono. Циклы маршрутизации отклоняются |
| Asset | `id, sha256, role: import/record/stem/freeze, relpath, rate, channels, frames, sample_format`; неизменен после публикации; отсутствует → клип на месте, статус `missing_media`. Производные представления (preview, lossless-сегменты) адресуются относительно исходного asset через `representation_digest` и не подменяют его |
| Freeze | `id, boundary{track_ids[], plugin_ids[]}, manifest: FreezeManifestV1 (§7.5; содержит outputs[] и asset_ids), render_key` — ключ **опубликованного** артефакта. **Статус в модели не хранится** (иначе каждое `rendering` порождало бы ревизию, §6.0): хост вычисляет `fresh / stale / waiting_upstream / rendering / failed / unsupported_boundary / needs_desktop` и отдаёт его через `host.sync` и `event`. `needs_freeze` в UI (§12a.7, DW) — агрегат статусов, отличных от `fresh`. Публикация результата — системный commit (`principal = system`, `kind = system`, вне undo-стека) |
| AudioClip | `id, track_id, asset_id, start_frame, length_frames, source_start_frame, source_length_frames, gain_db, fade_in, fade_out` (fade — §7.4) |
| MidiClip | `id, track_id, start_tick, length_ticks, note_ids[], cc_ids[]` |
| Note | `id, clip_id, start_tick, duration_ticks ≥ 1, channel 0..15, key 0..127, velocity: f64 [0,1], release_velocity: f64, expr_ids[]`. UUID ноты и runtime `int32 note_id` — разные сущности |
| Expression | `id, note_id, tick` (от начала ноты), `kind, value`; tuning — полутоны, pressure/brightness — [0,1] |
| CC | `id, clip_id, tick, channel, controller 0..127, value 0..127` |
| Automation | `Lane{id, target_id, param_id, domain: frames/ticks, points[]}`, точка `{id, t, value, curve: hold/linear}`; `t` уникальны и упорядочены; до первой точки — сохранённое значение, после последней — последнее; ступенчатые параметры — только `hold` |
| Plugin | `id, track_id, format, class_id, version, binary_sha256?, bypass, state_blob?, state_context, params[], ports[]`; `state_blob` — ссылка по SHA-256, ≤ 64 MiB |
| Endpoint | `{owner_kind: track/plugin, owner_id: uuid, port_id: string}` |
| Connection (send / sidechain / routing) | `id, src: Endpoint, dst: Endpoint, tap: pre_fader/post_fader, gain_db, enabled`. Порт отсутствует после загрузки → соединение хранится выключенным со статусом `missing_port`. Удаление занятого порта требует отключить соединения в той же транзакции |
| Tempo | `id, tick, bpm_milli: u32` ∈ 20000…400000 (темп в четвертях в минуту × 1000); D1 — ступени |
| Meter / Marker | `Meter{id, tick, num 1..32, den 1/2/4/8/16/32}` на границе такта; в tick 0 обязательны Tempo и Meter; `Marker{id, name, domain, t}` |
| AI provenance | `id, output_asset_ids[], source_asset_id, source_sha256, source_range, source_rate, model_id, model_revision, manifest_sha256, created_clip_ids[]` |

**Сущности следующих minor** (добавляются аддитивно, без изменения существующих полей; клиент, не знающий вида сущности, получает `E_SCHEMA_NEWER` при открытии и не теряет данные):

| Сущность | Поля (черновик) | Этап |
|---|---|---|
| Pattern | `id, name, length_ticks, step_ticks, row_ids[]` | D3 |
| StepRow | `id, pattern_id, target{track_id, key}`, `steps[]{on, velocity, gate, offset_ticks, prob}` | D3 |
| PatternClip | `id, track_id, pattern_id, start_tick, length_ticks, offset_ticks` — экземпляр паттерна на таймлайне; правка паттерна меняет все экземпляры | D3 |
| Modulator | `id, owner{track_id\|plugin_id\|container_id}, kind: lfo/envelope/random/follower/midi/macro, params, retrigger` | DM |
| ModRoute | `id, src_modulator_id, dst{plugin_id, param_id}, depth, polarity: uni/bi, curve_id?` | DM |
| Container | `id, track_id, kind: multiband/parallel, bands[]/lanes[], macro_ids[]` | DF2 |
| Scene / ClipSlot | `Scene{id, name, index}`, `ClipSlot{id, track_id, scene_id, clip_id?, launch: trigger/gate/toggle, quantize_ticks}` | DL |

### 7.2 Время
- Сегмент темпа: `frames = Δticks × rate × 60 × 1000 / (960 × bpm_milli)`.
- Длительности сегментов суммируются в точной рациональной арифметике; округление до ближайшего frame (точная половина — вверх) выполняется один раз в конце. Обратное преобразование для UI — к ближайшему tick, половина вверх.
- Контрольное значение: 120 BPM, 48 кГц, 960 PPQ → 960 ticks = 24 000 frames.
- Десятичный ввод BPM переводится в `bpm_milli` округлением к ближайшему, половина вверх. Эталонный конвертер считает в больших целых (в JS — `BigInt`, не `Number`). Тесты: точная половина frame, тысячи смен темпа, большие ticks, время построения индекса.
- Позиция MIDI-события = `clip.start_tick + note.start_tick (+ expression.tick)`; каждая граница внутри клипа переводится через глобальную tempo map.
- Аудиоклип D1 привязан к frames, MIDI-клип — к ticks.

### 7.3 Файлы и поколения
- `project.bsrproj` — UTF-8 JSON `{schema_major, schema_minor, project_id, generation, previous_generation}`.
- `generations/<generation>/` — `edit.tracktionedit`, `metadata.json`, manifest с SHA-256, размером и `checkpoint_rev` каждого файла. Медиа — в `audio/` или `stems/`, blobs — в `state/`, peaks пересоздаются.
- **Сохранение:** временное поколение на том же томе → запись и flush → публикация → атомарная замена `project.bsrproj` с резервной копией.
- Повреждён основной pointer → резервный + проверка manifest; оба → UI предлагает проверенные поколения по убыванию ревизии. `ENOSPC` оставляет предыдущее поколение целым.
- Гарантия при отключении питания — отдельный тест на поддерживаемой ФС `[ЗАМЕР D1]`.
- Checkpoint каждые 30 с при наличии правок и при Save. Удаление журнала — по правилу §6.4.1.
- **Миграции схемы** (`schema_major/minor`, не путать с `generation`): миграция схемы `M → M+1` читает поколение со схемой M и пишет **новое поколение** со схемой M+1; исходное поколение остаётся. Более новая major → `E_SCHEMA_NEWER`. Для каждой поддерживаемой схемы в CI есть проект с ожидаемыми UUID, размещением клипов и результатом рендера. Схема Tracktion и наша мигрируют раздельно.

### 7.4 Undo, правила редактирования, лимиты
- **Undo включает:** сущности, маршруты, параметры, сохранённый plugin state, атомарный импорт ИИ-результата. **Не включает:** транспорт, выбор устройства, запуск и отмену заданий, телеметрию, Save. Источник истины после рестарта — долговечная история хоста; `juce::UndoManager` — только внутренний механизм текущего Edit.
- Undo/redo — новые ревизии, глубина 50, новая правка после undo очищает redo. Повтор receipt для undo возвращает прежний `ack` без второго undo.
- Отмена ИИ-импорта удаляет созданные ссылки и сущности; asset живёт, пока достижим из redo.
- **Жесты из GUI плагина:** `begin / value* / end` = одна транзакция со значениями до и после; промежуточные — preview. Закрытие редактора завершает незавершённый жест последним валидным значением. Изменение непрозрачного state без жеста — только через явную операцию «Применить preset/state» со снимками до и после. Скрытые изменения state без уведомлений отдельным шагом undo не обещаются; checkpoint сохраняет state, считанный на main.
- **Клипы D1:** координаты ≥ 0; длина клипа и диапазона источника ≥ 1; `source_start + source_length ≤ asset.frames`, иначе `E_SCHEMA`. Перекрывающиеся аудиоклипы на дорожке **суммируются** до track gain, без неявного crossfade.
- **Split** — строго внутри клипа; исходный UUID остаётся слева, новый создаётся справа. Fade хранится как **сегмент огибающей с амплитудами на границах и координатой в исходной огибающей**, поэтому split внутри fade сохраняет форму на обеих половинах. Проверка: PCM до и после split совпадает на всём диапазоне при неизменном графе; при SRC обе половины продолжают одну фазу чтения.
- **Автоматизация** D1/D2 привязана к таймлайну своего домена; перемещение клипа её не двигает.
- **Лимиты проекта v1:** 256 треков (включая master), 65 536 клипов, 250 000 нот, 250 000 точек автоматизации, сериализованный snapshot ≤ 64 MiB. Действует **первый достигнутый** предел. Все проверяются на конечном состоянии транзакции до ACK: нельзя подтвердить проект, который не помещается в recovery snapshot. Превышение → `E_LIMIT` с именем ограничения. В отчёт входят байты snapshot и пиковая RAM при декодировании. Большие проекты — через paged model в будущем minor.
- Лимиты модели ≠ бюджет плеера: проигрываемость в браузере оценивается отдельно (§12a.6).

### 7.5 Freeze (`FreezeManifestV1`)
- Freeze заменяет **подграф** с определённой границей. Для каждого выходящего за границу аудиосигнала manifest указывает `source_endpoint, tap, channel_layout, asset_id, rate, timeline_origin_frame, valid_frames, tail_frames, compensated_latency_frames`.
- v1 поддерживает только границы, у которых все внешние выходы — аудио. Если границу пересекает исходящий MIDI/event-маршрут → подграф расширяется до получателя или статус `unsupported_freeze_boundary`.
- **`render_key`** = SHA-256 канонической сериализации всего, что влияет на звук: версия спецификации, диапазон, digest исходных PCM и blobs, порядок клипов и FX, state и стабильные параметры плагинов, hash бинарников и build DSP, layout, автоматизация, ноты и CC, затронутые участки tempo map, частота проекта, входящие сигналы с tap/gain/автоматизацией, настройки SRC, PDC, preroll, seed, tail policy и влияющие на результат настройки исполнения. **Не входят:** `head_rev`, имя и цвет дорожки. Для внешних сэмплов и импульсных откликов фиксируются digest зависимостей; при непрозрачном внешнем состоянии гарантируется воспроизведение опубликованного артефакта по его SHA.
- **Воспроизведение:** каждый внешний потребитель получает свой сигнал из manifest; узлы внутри границы второй раз не исполняются. Входящий sidechain, уже запечённый в freeze, повторно не применяется; исходящий sidechain остаётся живым ребром. Файл привязан к project frames; снятая задержка в PDC повторно не добавляется.
- **Пересчёт:** после commit обходятся только достижимые зависимые узлы в топологическом порядке; несколько правок одного жеста → одно решение. Одновременно не больше одного задания на `(tenant, render_key)`. Результат публикуется, только если ожидаемый ключ всё ещё совпадает. Одинаковый digest выходного сигнала позволяет переиспользовать зависимый результат.
- **Формат файла:** float32 PCM без клиппинга (значения за ±1 сохраняются), частота проекта. Freeze и preview не подменяют исходные файлы и plugin state.

---

## 8. Сборка и поставка

| Зависимость | Пин | Примечание |
|---|---|---|
| Tracktion Engine | `a0d03c5d7f2c6c24c7c25f6e8ead39e7cccf2d99` (3.5.0) | тега 3.5.0 нет — пиннится commit |
| JUCE | `7ff644f65d7daa1428c34b9738ebb5c449dc9172` (9.0.5, gitlink Tracktion) | одна копия на сборку; локальный справочник `docs/vendor/juce` — 9.0.7 |
| VST3 SDK для хоста | внутри JUCE, 3.8.0 (`kVstVersionString "VST 3.8.0"`) | |
| VST3 SDK для тестовых плагинов и validator | `3cdf9ca5d1f5b1b21e0a86832aa4abe55607bd96` (`v3.8.1_build_84`) | |
| CLAP | `e0657772aac32bb40ab383d9bc2e342ee77aab6a` (`1.2.11`) | |

Полные SHA всех пинов записываются в build manifest.

- `native/`: `dsp_core` (§9a.6, без JUCE), `engine_core`, `engine_app`, `plugin_scan`, `wasm_player` (с DW), `tests/plugins/` (свои CLAP и VST3), `third_party/` (сабмодули на SHA), `DEPENDENCIES.md`.
- Windows x64, MSVC 2022 / v143, C++20, Release `/O2 /MD`; версии toolset и Windows SDK — в build manifest первой зелёной сборки.
- CI:
  - публичный CI: Debug и Release Windows x64, Linux compile + run smoke с hosted-драйвером без звуковой карты;
  - sanitizer — на Linux/clang (ASan, UBSan, TSan, RTSan), на Windows — MSVC ASan; поддержку RTSan на Windows не обещаем; полный набор проверок — §8.1;
  - с DW: сборка `dsp_core` Emscripten (версия emsdk пиннится в `DEPENDENCIES.md`) и прогон фикстур native ↔ WASM в headless Chromium;
  - self-hosted Windows nightly: WASAPI/ASIO и физическая петля на стенде §14, тесты `real_cuda`. Пропущенный hardware-прогон помечается **не проверено**;
  - **репозиторий публичный** (решение владельца 2026-12-11): задания на стандартных раннерах GitHub бесплатны, поэтому все проверки без железа идут там. **Self-hosted раннеры запускаются только по `push` в ветки владельца и по расписанию, никогда по `pull_request` из форков**: иначе чужой PR исполнит код на компьютере владельца. Для PR от внешних участников включено обязательное одобрение запуска workflow.
- Подпись GUI, engine, scanner и installer одним release-процессом с timestamp. Updater проверяет подпись и digest, хранит предыдущую версию для отката, не мигрирует единственную копию проекта.
- Бюджет прироста установщика в D0: **+80 MiB** сжатого установщика при одинаковом профиле сжатия относительно зафиксированной baseline-сборки; публикуются installer bytes и installed bytes, PDB — отдельно.

### 8.1 C++: проверки и защита от ошибок ИИ-агентов (D0)
Тот же принцип, что во фронтенде (§10.9): каждую ошибку ловит машина как можно раньше — компилятор → статический анализ → тесты и фикстуры звука → санитайзеры → фаззинг → ревью сильной моделью → человек (прослушивание и стенд). В движке ошибки агента опаснее всего: щелчки, гонки потоков, порча памяти, падения во время записи. Правила действуют только для нашего кода (`native/dsp_core`, `engine_core`, `engine_app`, `plugin_scan`, `wasm_player`, `tests`); JUCE, Tracktion и `third_party/` подключаются как системные заголовки (`/external:W0`, `-isystem`), их предупреждения не считаются. Числовые пороги — стартовые ориентиры.

**Два компилятора.**
- **MSVC** (основная сборка): `/W4 /WX /permissive- /Zc:__cplusplus /utf-8 /fp:precise`; отдельное задание `/analyze` (MSVC Code Analysis) — ошибки блокируют merge.
- **Clang** (Linux CI и локально через clang-cl): `-Wall -Wextra -Wpedantic -Werror -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wfloat-conversion -Wimplicit-fallthrough -Wold-style-cast -Wnon-virtual-dtor -Wnull-dereference -Wthread-safety -Wfunction-effects`, `-ffp-contract=off`. `-Wdouble-promotion` и `-Wfloat-conversion` защищают профиль детерминизма §9a.6.
- Код, который собирается только одним компилятором, без явной причины не принимается.

**Статический анализ.**
- **clang-tidy**, `WarningsAsErrors: '*'`: `bugprone-*`, `concurrency-*`, `performance-*`, `cppcoreguidelines-owning-memory`, `-no-malloc`, `-pro-type-member-init`, `-narrowing-conversions`, `-avoid-goto`, `-virtual-class-destructor`, `misc-*`, `modernize-use-override`, `-use-nullptr`, `readability-function-size` (≤ 60 строк, ≤ 4 уровня вложенности), `readability-braces-around-statements`. Отключение — `NOLINT(<проверка>): <причина>`; голый `NOLINT` запрещён.
- **Анализ потокобезопасности Clang:** данные, разделяемые между потоками, помечаются `GUARDED_BY` / `REQUIRES`, мьютексы — `CAPABILITY`. Доступ без нужной блокировки — ошибка компиляции.
- **Проверка RT-функций при компиляции:** все наши RT-входы (§9, п. 1; `process` ядра, адаптеры форматов, callback) помечены `[[clang::nonblocking]]`; `-Wfunction-effects` ловит вызов аллоцирующей или блокирующей функции на этапе сборки, RTSan (ниже) — во время выполнения. Поддержка атрибута проверяется на пиннованной версии Clang в D0; если её нет — остаётся только RTSan и instrumented build §9.
- **Запрещённые заголовки:** CI-скрипт проверяет, что `dsp_core` не включает `<thread>`, `<mutex>`, `<atomic>` (кроме разрешённого файла), `<iostream>`, `<fstream>`, `<chrono>`, `<random>`, заголовки JUCE и Tracktion (§9a.6).
- **clang-format** — проверка в CI.

**Правила кода для RT-путей** (проверяются clang-tidy, атрибутами и ревью):
- `process` и всё, что из него вызывается, — `noexcept`, без исключений, без `new`/`delete`, без `std::function`, без роста `std::vector`, без `std::string`; буферы выделяются в `prepare` (§9, п. 2); вход и выход — `std::span`.
- **Новые lock-free структуры агенты не пишут.** Очереди и кольцевые буферы — только из `native/engine_core/rt/` (одна SPSC-очередь и ring buffer §6.7 с собственными тестами под TSan). Эта папка — защищённый путь.
- Сырые владеющие указатели запрещены; владение — `std::unique_ptr`, RAII.

**Тесты** (GoogleTest, регистрация в ctest с метками этапов §15 через `gtest_discover_tests`):

| Уровень | Что проверяет |
|---|---|
| Модульные | модель и адаптер §7, журнал §6.4, кодек MessagePack, time map, планировщик событий |
| Golden-фикстуры DSP | для каждого эффекта (§9b.1): импульс, синус, шум, тишина, автоматизация каждого параметра; сравнение с сохранённым эталоном по допуску из карточки; NaN/Inf — провал |
| **Независимость от размера блока** | один и тот же вход при `N` = 37, 64, 128, 256, 512 и случайной нарезке блоков даёт тот же выход в пределах допуска. Ловит ошибки состояния между блоками — самый частый класс ошибок в DSP |
| Детерминизм | двойной прогон → одинаковый хеш (§9, п. 5); native ↔ WASM (§9a.6) |
| Денормалы | вход около порога и затухание в тишину: CPU на блок не растёт больше чем в 2 раза |
| Алиасинг | для нелинейных эффектов — синусоидальный sweep, уровень алиасинга ниже порога из карточки (ориентир −80 dB для эффектов с передискретизацией) |
| Щелчки | скачок параметра на границе блока ≤ −60 dBFS на синусе (DF1) |
| Свойства (RapidCheck) | «патч, затем inverse = исходное состояние», replay журнала = snapshot, кодек: decode(encode(x)) = x |
| Потоки | стресс: случайные команды, транспорт и IPC параллельно, под TSan |
| Восстановление | матрица B2 (§0) |
| Плагины | тестовые VST3/CLAP с режимами отказа (§14.2) |

**Санитайзеры** (на всех модульных тестах и фикстурах):
- Linux/Clang: **ASan + UBSan**; **TSan** для `engine_core` (поток сообщений, аудиопоток, IPC); **RTSan** для RT-входов.
- Windows: **MSVC ASan** (`/fsanitize=address`) в Debug.
- Файлы подавлений (шум JUCE и Tracktion) — защищённый путь; каждое подавление — с причиной.

**Фаззинг** (libFuzzer, Linux, ночью ≥ 30 мин на цель; корпус в репозитории): декодер MessagePack и реестра §6.3, IPC-кадры и `part`/`part_end` §6.6, загрузка проекта и поколений §7.3, manifest freeze §7.5, пресеты и state blobs §9a.9, профили контроллеров §10.5. Найденное падение превращается в регрессионный тест.

**Покрытие и мутации.** llvm-cov на Linux: строки `dsp_core` и модели/адаптера/журнала ≥ 85 %, порог не опускается. Мутационное тестирование (Mull) — ночью для кодека, time map и журнала; доля убитых мутантов ≥ 70 %.

**Человек.** Каждый новый встроенный эффект владелец прослушивает A/B против референса на 3 материалах (ударные, вокал, полный микс) до приёмки; результат — отметка в карточке эффекта. Стенд §14 (ASIO, петля, контроллер) — только владелец.

**Защита от ослабления проверок** — как в §10.9, метка `guard-approved`:
- защищённые пути: golden-эталоны и допуски в карточках эффектов, корпус фаззинга, файлы подавлений санитайзеров, `.clang-tidy`, `.clang-format`, флаги предупреждений в CMake, CI, `native/engine_core/rt/`, схемы реестра;
- эталоны перегенерирует только владелец отдельной командой;
- запрещены `DISABLED_`-тесты и `GTEST_SKIP` без ссылки на задачу; число `NOLINT`, `#pragma warning(disable)` и подавлений санитайзеров не может вырасти относительно `develop`;
- новая зависимость в `third_party/` — только с меткой владельца и записью лицензии в `DEPENDENCIES.md` (§2).

**Python-хост** — §8.2.

**Команды** (CMake presets, кеш компиляции sccache):
- `cmake --workflow --preset check` (цель ≤ 5 мин на инкрементальной сборке): Debug с предупреждениями как ошибками, clang-tidy по изменённым файлам, модульные тесты, golden-фикстуры изменённых эффектов. Агент запускает на каждой итерации.
- `check-full` в CI (цель ≤ 45 мин): MSVC Release и Debug + ASan, Linux Clang с ASan/UBSan, TSan, RTSan, полный clang-tidy, `/analyze`, все фикстуры, покрытие.
- Ночью: фаззинг, Mull, полные property-тесты со случайным seed.
- Задача агента выполнена только при зелёном `check-full`; ревью сильной моделью — после него.

### 8.2 Python-хост: проверки и защита от ошибок ИИ-агентов (D0)
Хост отвечает за самое ценное — журнал и квитанции (§6.4), авторизацию (§5), задания и связь с движком (§6.6). Типичные ошибки агента здесь: блокирующий вызов в asyncio, забытый `await`, гонка между двумя командами, неверная граница SQL-транзакции, путь за пределы проекта, «проглоченное» исключение. Сейчас в проекте уже есть ruff, basedpyright strict и pytest в CI (`.github/workflows/lint.yml`); ниже — что добавляется. Пороги — стартовые ориентиры.

**Как вводить для существующего кода.** Новые правила сразу действуют для нового кода хоста DAW. Для существующего кода — baseline: файл базовой линии basedpyright и список исключений ruff по папкам; **они могут только уменьшаться**, CI проверяет это.

**Типы (basedpyright).**
- `typeCheckingMode = "strict"` (уже), плюс: `failOnWarnings = true`, `reportImplicitOverride`, `reportUnnecessaryTypeIgnoreComment`, `reportIgnoreCommentWithoutRule`, `reportUnusedCoroutine`, `reportExplicitAny` и `reportAny` для нового кода хоста.
- **Тесты тоже проверяются** (сейчас `tests/` исключены): агенты пишут и тесты, а нетипизированный тест скрывает ошибку.
- Типы сообщений протокола **генерируются** из JSON Schema реестра (§6.3.1) — тот же источник, что для TypeScript (§10.9) и C++. CI перегенерирует и требует пустой diff.

**Линтер (ruff)** — к текущему набору добавляются:

| Правила | Что ловят |
|---|---|
| `ASYNC` | блокирующие вызовы внутри `async def`: `time.sleep`, синхронный I/O, `subprocess` |
| `S` (bandit) | `shell=True`, `pickle`, `eval`, слабые случайные числа для секретов, жёстко прописанные пароли |
| `BLE`, `TRY` (выборочно) | `except Exception: pass`, потерянная причина исключения |
| `PTH` | работа с путями только через `pathlib` (нужно для проверки путей §12) |
| `C90` (сложность ≤ 12), `PLR091x` | слишком длинные и запутанные функции |
| `ARG`, `RET`, `ERA`, `T20` | неиспользуемые аргументы, закомментированный код, `print` вместо логов |
| `DTZ` | время без часового пояса (журнал хранит UTC, §6.4.1) |
| `PT`, `PERF` | стиль pytest, очевидные потери производительности |
| `TID` (banned-api) | `sqlite3` вне модуля журнала, `subprocess` вне модуля запуска движка и worker, `asyncio.create_task` без сохранения ссылки |

`ruff format --check` в CI; `# noqa` — только с кодом правила.

**Границы модулей** (import-linter, нарушение — ошибка):
- `protocol` (кодек, реестр, сгенерированные типы) ни от чего не зависит;
- только `journal` открывает SQLite;
- только `engine_ipc` говорит с движком, только `jobs` запускает worker;
- WS/HTTP-слой не обращается к SQLite и движку напрямую — только через обработчики команд;
- ИИ-инференс (`worker_process`) не импортирует код хоста.

**Правила asyncio.**
- Структурная конкурентность: задачи — через `asyncio.TaskGroup` или хранимый реестр задач; «потерянная» задача запрещена.
- Каждое ожидание IPC и внешнего ресурса — с `asyncio.timeout`.
- Тесты идут в debug-режиме asyncio: обратный вызов, занявший цикл дольше 50 мс, — провал теста. Так ловится блокирующий код, который линтер не увидел.
- Тяжёлая работа (хеши файлов, peaks, архивы) — в пуле потоков или процессе, не в цикле событий.

**Тесты.**

| Уровень | Инструмент | Что проверяет |
|---|---|---|
| Модульные | pytest | обработчики команд, канонизация, receipts, проверка путей, квоты |
| Журнал как автомат | Hypothesis, stateful (`RuleBasedStateMachine`) | случайные последовательности правок, undo/redo, повторов `cmd_id` и «падений»: инварианты §6.4.1 (ревизии без пропусков, цепочка `chain`, один результат на `cmd_id`) выполняются после каждого шага |
| Свойства | Hypothesis | канонизация: эталонные векторы §6.3.1 и decode(encode(x)) = x; нормализация путей: результат всегда внутри корня проекта |
| Диск заполнен | pytest + `PRAGMA max_page_count` | имитация `SQLITE_FULL` в любой точке транзакции → процедура §6.4 и `write_blocked` |
| Падения | матрица B2 (§0) | убийство хоста и движка во внедрённых точках: до `COMMIT`, после `COMMIT` до `ack`, во время передачи частей |
| Контракт с движком | заглушка движка на Python + реальный движок (метка интеграции) | быстрые тесты — на заглушке; те же сценарии — на настоящем `bsr-engine` |
| Безопасность | таблицы входов | повтор ticket, чужой Origin, путь с `..`, UNC, junction, сверхбольшое сообщение, неизвестная команда → ожидаемые отказы |
| ИИ | существующие тесты; `real_cuda` — ночью на стенде владельца | числовые допуски моделей |

Настройки pytest: `-W error` (все предупреждения — ошибки, в том числе «coroutine was never awaited» и незакрытые файлы и сокеты), `--strict-markers`, `--strict-config`; `pytest-timeout` (30 с на тест по умолчанию — ловит зависания); `pytest-randomly` (случайный порядок — ловит скрытые зависимости между тестами); `pytest-xdist` для скорости.

**Покрытие и мутации.** coverage.py с ветвлениями: `journal`, `protocol`, `engine_ipc`, авторизация ≥ 90 %, порог не опускается. mutmut — ночью для журнала, канонизации и receipts; доля убитых мутантов ≥ 70 %.

**Защита от ослабления проверок** — как в §8.1 и §10.9, метка `guard-approved`:
- защищённые пути: эталонные векторы и фикстуры, `conftest.py`, секции `[tool.*]` в `pyproject.toml`, baseline-файлы, контракты import-linter, CI;
- число `# type: ignore`, `# pyright: ignore`, `# noqa`, `pytest.skip`, `pytest.mark.skip` и `xfail` не растёт относительно `develop` (сейчас в `src` 19 подавлений, в `tests` 5 пропусков); `xfail` — только `strict=True` со ссылкой на задачу;
- baseline-файлы могут только уменьшаться.

**Зависимости.** uv с lock-файлом (уже `uv sync --locked`); новая или обновлённая зависимость — только с меткой владельца; `pip-audit` по экспорту lock-файла (уязвимость high — ошибка); проверка лицензий по allowlist, совместимому с AGPL (§2).

**Команды.**
- `scripts/check.ps1 fast` (цель ≤ 2 мин): `ruff check`, `ruff format --check`, `basedpyright`, import-linter, проверка генерации, pytest без меток `slow` и интеграции.
- `scripts/check.ps1 full` (цель ≤ 15 мин): плюс матрица падений, интеграция с движком, покрытие.
- Ночью: Hypothesis с большим числом примеров и случайным seed, mutmut, `real_cuda` на стенде.
- Задача агента выполнена только при зелёном `full`.

---

## 9. Реальное время

1. Наши RT-входы (callback, `applyToBuffer` встроенных плагинов, адаптеры форматов) размечены. В instrumented build там запрещены heap, mutex, файловый и сетевой I/O; детектор проверяется намеренной тестовой аллокацией. За чужой код гарантий не даём — только измеряем.
2. Встроенные плагины наследуют `tracktion::Plugin`, буферы выделяются в `initialise()` на максимальный блок.
3. Параметры из UI — через атомики / `AutomatableParameter`, не через ValueTree из аудиопотока.
4. Дедлайны — в Release на физическом устройстве: p99 длительности callback, пропуски, xrun драйвера. В виртуальном CI это «нарушения simulated deadline».
5. Детерминизм: сравнение хешей — только для контролируемых детерминированных фикстур (свои DSP, целочисленный PCM без dither, фиксированный seed). Для стороннего DSP со случайностью, временем или свободной фазой публикуются допуски. Правильность проверяется отдельным эталоном.

### 9.1 PDC
Для ациклического графа считается накопленная задержка каждого пути в frames; на сумматоре коротким путям добавляется разность до максимума. Учитываются dry/wet, pre/post send, привязка sidechain к main input. Изменение latency инвалидирует граф. Live monitoring показывает добавленную PDC; скрытое отключение компенсации при arm запрещено.

### 9.2 Офлайн-рендер и стемы
- Задание фиксирует `project_id, rev, range, rate, format, mode, seed, tail_policy` и ссылки на blobs. **Отдельный экземпляр графа** строится из этой ревизии; live-граф (транспорт, solo, state) остаётся пользовательской сессии.
- Перед стартом проверяются бинарники внешних плагинов, восстановление state и право на вторую инстанциацию. **Плагина нет на сервере (desktop-only):** рендер идёт из актуального **lossless** freeze на тех же границах (§7.5), включая aux. Freeze отсутствует или устарел → отказ до старта со списком дорожек и выходов (B10). Экспорт частичного проекта — только по явному выбору, с manifest пропущенных выходов. Если плагин не работает в offline, предлагается paced realtime export с тем же snapshot; режим и проблемный `instance_id` пишутся в отчёт.
- Диапазон полуоткрытый. Master по умолчанию: WAV stereo float32 в частоте проекта, без нормализации, без dither. Для целочисленного PCM — явно выбранный TPDF один раз при финальном снижении разрядности; для регрессии фиксируется seed.
- **Форматы экспорта (D1):**
  - WAV и AIFF (16/24 bit, float32);
  - FLAC (libFLAC, BSD);
  - MP3 (библиотека libmp3lame, LGPL, в процессе рендера, не внешний `lame.exe`; патенты MP3 истекли);
  - OGG Vorbis (libvorbis, BSD) и Opus (libopus, BSD).

  Пресеты громкости: без нормализации (по умолчанию), −14 LUFS, −16 LUFS, −23 LUFS, с true-peak потолком. Метаданные: название, исполнитель, альбом, обложка. Lossy-форматы проверяются по длительности с учётом encoder delay и по численному допуску. Выгрузка на стриминговые сервисы требует договоров с дистрибьюторами и вне плана (§13).
- Tail: конечный — до указанной пользователем длительности, ≤ 30 с; `unknown/infinite` требует явного выбора `truncate` или отмены.
- **Стемы v1:** общий диапазон, точка съёма post-track-FX/post-fader до master; return — отдельным файлом. Все стемы стартуют с одной позиции, сохраняют тишину до первого сигнала и имеют одинаковую длину. Sidechain и send-источники работают при изолированном съёме. Нелинейный master по стемам не распределяется. Manifest экспорта: UUID, роль, rate, frames, latency compensation, tail, SHA файла.

---

## 9a. Плагины: VST3 + CLAP

**Объём по этапам (решение владельца 2026-12-11):** D0 — минимальный CLAP-хост только для пробы B4; D4 — производственный VST3; производственный CLAP-хост (сканер, GUI, state, пресеты, thread pool, `param_mod`) — этап **DCL после R4**. Таблицы ниже описывают оба формата, чтобы `PluginInstance` с самого начала не зависел от VST3.

### Факты (проверено по исходникам)
- JUCE хостит VST3; Tracktion оборачивает в `tracktion::ExternalPlugin`. Upstream-тест проверяет stereo main + mono aux, `getBusses()`, `canSidechain()` на искусственном процессоре ([ExternalPlugin.test.cpp](../vendor/tracktion/repo/modules/tracktion_engine/plugins/external/tracktion_ExternalPlugin.test.cpp)); путь **реального VST3** с независимым aux-выходом через наш `HostedPlugin` не подтверждён — проверяется фикстурой D4.
- **Штатного CLAP-хостинга нет ни в JUCE (пин §8), ни в Tracktion 3.5.0.** `ClapPlugin` в Tracktion — строка XML DAWproject. CLAP-хост пишем на `clap` SDK.
- Авторинг CLAP и AudioProcessor v2 в выбранном JUCE не подтверждены — в смету не входят.
- `HostedPlugin` сам не даёт PDC, sample-accurate automation, note expression и state: конвертация событий, сериализация и пересборка графа — наша работа.
- VST3 SDK: события имеют `sampleOffset`, note on/off — `noteId`, expression ссылается на начатую ноту, `IParameterChanges::addPoint(sampleOffset, value)` задаёт точку **глобального** параметра (голос не адресует). Доставка этим путём через JUCE не подтверждена — это B4.

### 9a.1 Идентичность
- Класс: `(format, class_id)`. Установка: `binary_sha256`. Экземпляр в проекте: UUID.
- Порт: `id, direction, role (main/sidechain/aux), layout, channels, dialect` (для note-портов: clap/midi1/midi2). Порты запрашиваются **после** согласования конфигурации.
- Один продукт в двух форматах не гарантирует совпадения ID параметров и state.

### 9a.2 `PluginInstance`: операции и потоки

| Операции | Поток и контракт |
|---|---|
| `create, destroy, describe, enumeratePorts, selectConfig, enumerateParams` | main (политика нашего хоста строже SDK: factory thread-safe). `enumeratePorts`, `selectConfig` — только деактивированному |
| `activate(rate, minBlock, maxBlock), deactivate` | main, вне process; не пересекаются с audio-функциями. Ошибка оставляет экземпляр выключенным |
| `startProcessing, process, stopProcessing, reset` | audio. CLAP: start — active и не processing; process/stop — active и processing; reset — active. Один экземпляр никогда не обрабатывает два блока одновременно |
| `getState(context), setState(context, blob)` | main. CLAP: `state-context`, при отсутствии — `state`. VST3: component и controller state раздельно, с версией контейнера; тест восстановления controller из component state до загрузки controller state |
| `flush` / `requestFlush` | CLAP `params.flush`: audio при active, main при inactive, никогда параллельно с process ([params.h:303](../vendor/clap/clap/include/clap/ext/params.h)). `request_flush` — отдельный thread-safe запрос, только не из audio; хост планирует flush сам |
| **Latency** | CLAP `latency.get` — только main и **being-activated или active** ([latency.h:13](../vendor/clap/clap/include/clap/ext/latency.h)). Порядок: порты перечислить в deactivated → activate → прочитать latency во время активации или в active. `host.latency.changed` допустим только во время activate; в active плагин вызывает `request_restart` |
| **Tail** | `tail.changed` может прийти на audio thread; значение ≥ `INT32_MAX` = infinite ([tail.h](../vendor/clap/clap/include/clap/ext/tail.h)). Храним `finite(frames)/infinite/unknown` |
| **Restart / ports changed** | callback только ставит флаг. Main: аудиопоток дорабатывает блок и подтверждает остановку → stop → deactivate → перечитать порты (deactivated) → activate → перечитать latency → пересчитать latency всех зависимых путей → опубликовать граф на границе блока. Не активировался → state сохранён, экземпляр в bypass с видимым статусом; инструмент выдаёт тишину |
| GUI | main. Сначала API и embedded/floating, затем размер и scale. `set_parent` — только для embedded, для floating не обязателен ([gui.h](../vendor/clap/clap/include/clap/ext/gui.h)). Отказ resize сохраняет последний согласованный размер. **Окно-владелец создаёт движок; протокол передаёт только `instance_id`** |
| Timer / main / thread check | `on_timer` и `on_main_thread` — main ([timer-support.h:12](../vendor/clap/clap/include/clap/ext/timer-support.h)); `thread_check` отвечает фактической ролью потока |
| Thread pool | `request_exec` вызывается внутри process и блокирует вызывающий поток до завершения задач; хост может отказать ([thread-pool.h](../vendor/clap/clap/include/clap/ext/thread-pool.h)). В D4 не рекламируется; включение — отдельное решение с замером RT-бюджета |
| Preset load / remote controls / voice info / POSIX FD | опциональны. `preset_load` и перечисление remote controls — main; `voice_info.get` — main **и active**; POSIX FD на Windows не объявляется |
| VST3 controller/buses | разбирать маску `restartComponent` по флагам ([ivsteditcontroller.h:116](../vendor/vst3/vst3sdk/pluginterfaces/vst/ivsteditcontroller.h)): опрос controller, пересогласование шин `setBusArrangements`, пересборка PDC по конкретному флагу; неизвестный флаг → полный переопрос вне callback. `IUnitInfo`, `IMidiMapping` опциональны; `IEditController2` — через query interface |

### 9a.3 События блока

**Путь доставки (решение B4).** Стандартный `PluginRenderContext` даёт только `MidiMessageArray`. Поэтому наш `bsr::HostedPlugin : tracktion::Plugin` при каждом вызове берёт **неизменяемое расписание событий своего экземпляра** для интервала `editTime` текущего графа, выбирает события интервала и сам вызывает адаптер CLAP/VST3. Расписание принадлежит экземпляру и графу (не глобальный «последний блок»); его работа при loop, seek, кусочной обработке блока, офлайн-рендере и двух параллельных Edit **проверяется B4** (trace двух Edit), до этого не считается доказанной. Live MIDI и цепочки MIDI-FX получают отдельные event-рёбра графа.

**Формат записи** — поля по фиксированным смещениям, little-endian, `sizeof` C++-структур не используется. Версионированная таблица `protocol/events/v1` задаёт для **каждого** типа: числовой `type`, разрешённые `flags`, смещение каждого поля payload, длину `data`, максимальный `count`, значение `size` с учётом padding (stride до следующей записи). Независимый JS-reader читает native-фикстуру и наоборот; есть отрицательные vectors (CLAP wildcard в недопустимом поле, неверный `size`). Заголовок 16 байт: `size@0:u32, offset@4:u32, type@8:u16, flags@10:u16, serial@12:u32`. Payload выровнен на 8, зарезервированные поля = 0. `size` = 16 + длина payload, кратно 8 (stride). `flags`: bit0 `live`, bit1 `dont_record`, остальные биты = 0, иначе запись отвергается. `serial` — монотонный на экземпляр в пределах блока, с 0. `offset < numFrames`; сортировка по `(offset, serial)`; событие на правой границе `[begin, end)` уходит в следующий блок с offset 0. Буфер блока начинается заголовком 16 байт: `magic@0:u32 = "BEV1"`, `count@4:u32`, `bytes@8:u32` (включая заголовок), `block_frames@12:u32`. Неизвестный `type` → запись отвергается по `size`, чтение продолжается. Значение `-1` в адресе допустимо только в полях и типах, где CLAP разрешает wildcard; таблица допустимости — часть vectors №25.

| Тип | Payload | Перенос |
|---|---|---|
| `note_on/off/choke/end` (type 1–4) | `port@0:i16, channel@2:i16, key@4:i16, reserved@6:u16, note_id@8:i32, reserved@12:u32, velocity@16:f64` — 24 байта, stride 40 | CLAP — напрямую. **`-1` в CLAP значит «не задан» или wildcard** в зависимости от типа события и поля ([events.h:165](../vendor/clap/clap/include/clap/events.h)); wildcard не превращается в одну VST3-ноту. VST3 on/off получают `noteId` и offset; choke/end без эквивалента → потеря в capability; voice-end от инструмента — хосту |
| `expression` (type 5) | `port@0:i16, channel@2:i16, key@4:i16, reserved@6:u16, note_id@8:i32, expr@12:u32, value@16:f64` — 24 байта, stride 40. `expr`: 0 volume, 1 pan, 2 tuning, 3 vibrato, 4 expression, 5 brightness, 6 pressure (порядок CLAP) | VST3 NoteExpression — только для объявленного type ID с явным пересчётом диапазона; неизвестный тип хранится в проекте и помечается недоставленным |
| `param_value / param_mod` (type 6 / 7) | адрес цели как у ноты (`port@0, channel@2, key@4, reserved@6, note_id@8`; `-1` = глобальный), `param@12:u32, value@16:f64` — 24 байта, stride 40. `value` — **plain** в единицах параметра; для `param_mod` — смещение в тех же единицах | CLAP различает значение и модуляцию. VST3: глобальное значение нормализуется в [0,1] и идёт точкой в `IParameterChanges`; **per-note модуляция в VST3 не отправляется** (глобальная очередь голос не адресует) — потеря показывается пользователю |
| `midi1` (type 8) / `ump` (type 9) | `midi1`: `port@0:u16, count@2:u16 (=3), data@4:u8[3], reserved@7:u8` — 8 байт, stride 24; SysEx в v1 не передаётся. `ump`: `port@0:u16, count@2:u16 (1–4 слова), reserved@4:u32, words@8:u32[4]` — 24 байта, stride 40 | только на порт с подходящим диалектом; VST3 CC — через `IMidiMapping`; произвольный UMP passthrough не обещается |
| `gesture_begin/end` (type 10 / 11) | `param@0:u32, reserved@4:u32` — 8 байт, stride 24 | автоматизация и группировка undo; порядок с событиями значения сохраняется |

- **Лимит:** 4096 событий и 256 KiB на экземпляр и блок, **отдельно для каждого направления**. Это жёсткий предел, а не доказанная производительность: на стенде проверяются 0, 64, 1024, 4096 и переполнение с замером callback и числа сохранённых note-off.
- **Завершение нот:** число активных голосов на экземпляр ограничено; есть отдельная приоритетная очередь завершений, которая учитывает **будущие** блоки, и политика panic. Новая нота не запускается, если её завершение не помещается.
- Потерянный непрерывный контроллер — сохраняется последнее значение, растёт счётчик переполнения.
- Seek, стоп и отключение устройства завершают активные голоса.
- Некорректный offset или размер в выходных событиях плагина отбрасываются до чтения payload; ошибки считаются и диагностируются вне RT.

### 9a.4 Сканирование
- `bsr-plugin-scan`: **один bundle — один дочерний процесс**, 15 с до завершения перечисления классов.
- Ключ кеша: формат, архитектура, hash содержимого bundle, версия сканера. Hash bundle = SHA-256 по списку `(относительный путь в UTF-8 с '/', размер, SHA-256 файла)`, отсортированному по байтам пути; для одиночного файла — SHA-256 файла.
- Статусы: `ok`, `timeout`, `crashed`, `modal_dialog`, `license_required` (только если плагин явно об этом сообщил; иначе это `timeout` или `modal_dialog`), `unsupported_arch`. Скан продолжается со следующего bundle.
- Сканирование CLAP тоже исполняет код плагина, поэтому изолируются оба формата.

### 9a.5 Отсутствующий плагин
Эффект пропускает главный вход, инструмент выдаёт тишину. UI показывает имя, сохранённый state и статус; исходный blob при сохранении не меняется.

### 9a.6 Встроенные FX и общее ядро `bsr_dsp_core`
- Встроенные FX (EQ, компрессор, де-эссер, сатуратор, имиджер, true-peak лимитер, gain/pan, fades, SRC) и микширование клипов реализуются **один раз** в `native/dsp_core` — библиотеке на C++20 **без JUCE и Tracktion**: без потоков, без аллокаций в `process`, без I/O, только `float` и фиксированные буферы.
- Нативно её оборачивает `BuiltinInstance : tracktion::Plugin`; для браузера та же библиотека собирается Emscripten в WASM (§12a). Двух реализаций одного эффекта нет.
- **Контракт ядра:** `prepare(project_rate, max_frames, layout)`, `reset()`, `process(inputs, outputs, N, param_events)`; один источник `latency_frames`, `tail`, стабильных ID параметров. Событие параметра применяется с сэмпла его offset. Нативный адаптер переводит автоматизацию Tracktion в эту шкалу, в браузере ту же последовательность строит планировщик. Двойное сглаживание и двойная регистрация latency запрещены.
- **Эталонный профиль детерминизма:** порядок суммирования по стабильным ID; коэффициенты округляются до binary32; одинаковая политика обнуления малых состояний в обоих targets (FTZ/DAZ в WASM нет — денормалы обнуляются явно); FP-флаги без `-ffast-math` и с выключенной контракцией FMA (`-ffp-contract=off` / `/fp:precise`), сгенерированный код проверяется на contraction; версия toolchain пиннится; скалярная реализация. Для критичных коэффициентов — общие таблицы или одна наша реализация `exp/pow/sin` вместо libm. SIMD-путь включается только после сравнения с эталоном при `N` = 64, 128, 256, 512, на хвостах, тишине, автоматизации и входе около порога. NaN или Inf = провал.
- **Сравнение native ↔ WASM:** до выходного SRC, на одинаковом PCM и одинаковой частоте проекта, peak residual по всем каналам без подбора сдвига: ≤ −120 dBFS (`max|native − wasm| ≤ 10⁻⁶`). Порог только для контролируемых фикстур; для внешних FX и lossy preview он не задаётся. Python-паритет, позиция импульса, loudness и true peak — отдельные критерии D2. Алгоритмы с анализом всего файла остаются офлайн или получают отдельную спецификацию потокового варианта.
- Экспорт встроенных FX как VST3/CLAP-плагинов — отдельное решение о релизе.

### 9a.7 Изоляция плагинов в отдельном процессе
Плоские события и state-blob допускают сериализацию, но **бесшовность OOP не гарантируется**. OOP-профиль требует отдельного spike: дедлайн IPC на блок, дополнительная latency и PDC, владение GUI, обрыв процесса и восстановление state, совместимость с текущим планировщиком. Отдельное решение о релизе после D4.

### 9a.8 Восстановление после падения (единое правило)
1. Первый неожиданный выход движка во время **открытия проекта или воспроизведения** → следующая загрузка этого проекта сразу идёт в **safe mode**: все внешние плагины отключены, их state сохранён.
2. Запуск в safe mode повторяется с паузами 0,25 / 1 / 4 с. После третьей неудачи автоматические попытки прекращаются, UI показывает последнее подтверждённое состояние и предлагает действия.
3. Виновника в общем процессе по последнему callback не определяем. Quarantine — только при воспроизводимом сбое в изолированном сканере или пробе. Повторное включение экземпляров — решение пользователя.

### 9a.9 Версии, пресеты, шины
- При открытии ищется точный `(format, class_id, binary_sha256)`. Есть только другая версия → статус `version_mismatch` и предложение открыть **копию** проекта. Исходный blob сохраняется.
- На копии: загрузить state, опросить параметры и порты, сопоставить значения **по стабильному ID**; использовать официальную миграцию формата, если плагин её объявляет. Совпадение отображаемого имени — не основание переназначать автоматизацию. Пропавшие параметры и порты — `unresolved`. Изменённый диапазон показывается пользователю; значения вне диапазона в оригинал не записываются.
- Preset приложения — manifest `{format, class_id, version, state_context=preset, blob_sha256, params_snapshot}`. Пресеты проекта и пользовательская библиотека хранятся раздельно.
- **MIDI-эффекты** имеют явные event in/out, поддерживаемые диалекты и позицию в ациклической цепи.
- **Multi-out:** каждая пара `(instance_id, port_id)` маршрутизируется независимо. Фикстура: тестовый инструмент выдаёт 440 Гц только в main и 880 Гц только в aux; каждое назначение записывается и проверяется отдельно.

---

## 9b. Встроенные эффекты, модуляция, инструменты

### 9b.1 Принципы
- **Функциональный референс** — линейка Kilohearts: скриншоты, параметры и документация каждого продукта лежат локально в `docs/vendor/kilohearts/` (не в git). Берём **набор эффектов и поведение параметров**. Интерфейс, графику, пресеты и фирменные названия (Faturator, Disperser, Snap Heap, Multipass, Carve EQ и т. п.) не копируем: у нас свои имена, свой UI и своя реализация.
- Каждый эффект реализуется **в `bsr_dsp_core`** по контракту §9a.6. Поэтому он работает и в desktop, и в браузерном плеере **без freeze**, а native ↔ WASM проверяется так же, как в DW (≤ −120 dBFS на контролируемых фикстурах).
- Карточка эффекта в `native/dsp_core/fx/<id>/`:
  - стабильные ID параметров, диапазоны, единицы, шкалы;
  - `structural_params`, `latency_frames`, `tail`, `algo_version`;
  - golden-фикстуры: импульс, синус, шум, тишина, автоматизация каждого параметра на границе блока, `N` = 64…512;
  - бюджет CPU на экземпляр при 48 кГц `[ЗАМЕР DF1]`.
- UI: автоматический редактор по схеме параметров для всех эффектов. Собственные дисплеи — только там, где без них работать нельзя: кривая EQ, спектр, огибающая, таблица шейпера.
- **Wet/dry mix** и **выходной gain** есть у каждого эффекта, где это осмысленно, единообразно.

### 9b.2 Каталог

Волна 0 уже в D2 (порт мастеринга): параметрический EQ, компрессор, де-эссер, сатуратор, стерео-имиджер, true-peak лимитер, gain/pan.

| Наш эффект | Референс Kilohearts | Что делает | Волна | Сложность |
|---|---|---|---|---|
| 3-полосный EQ | 3-Band EQ | low/mid/high с кроссоверами | DF1 | S |
| Гейт | Gate | шумовой гейт с гистерезисом, sidechain | DF1 | S |
| Динамика | Dynamics | компрессия и экспансия вверх/вниз двумя порогами | DF1 | M |
| Транзиент-шейпер | Transient Shaper | атака и сустейн без порога | DF1 | M |
| Клиппер | Clipper | жёсткое и мягкое ограничение | DF1 | S |
| Дилей | Delay | синхро с темпом, ping-pong, фильтр в петле | DF1 | M |
| Двойной дилей | Dual Delay | два независимых дилея L/R | DF1 | M |
| Ревербератор | Reverb | алгоритмическая комната/зал: decay, size, damp, width, early, pre-delay | DF1 | L |
| Хорус | Chorus | модулированная задержка | DF1 | M |
| Флэнжер | Flanger | короткая задержка с обратной связью | DF1 | M |
| Фейзер | Phaser | каскад all-pass с LFO | DF1 | M |
| Фильтр | Filter | LP/HP/BP/notch/peak/shelf, 12/24 dB | DF1 | M |
| Ladder-фильтр | Ladder Filter | аналоговый ladder с драйвом | DF1 | M |
| Дисторшн | Distortion | несколько типов кривых | DF1 | M |
| Биткраш | Bitcrush | понижение разрядности и частоты, dither | DF1 | S |
| Haas | Haas | расширение задержкой одного канала | DF1 | S |
| Микшер каналов | Channel Mixer | L/R матрица, mid/side | DF1 | S |
| Trance gate | Trance Gate | ритмический гейт по шагам, синхро с темпом | DF1 | M |
| Tape stop | Tape Stop | замедление и разгон «плёнки» | DF1 | M |
| Реверсер | Reverser | реверс кусками синхро с темпом | DF1 | M |
| Гребенчатый фильтр | Comb Filter | comb с обратной связью | DF2 | S |
| Ансамбль | Ensemble | многоголосый хорус | DF2 | M |
| Выравниватель громкости | Compactor | ограничитель с длинным окном (leveler) | DF2 | M |
| Формантный фильтр | Formant Filter | гласные A/E/I/O/U | DF2 | M |
| Сдвиг частоты | Frequency Shifter | сдвиг через преобразование Гильберта | DF2 | M |
| Нелинейный фильтр | Nonlinear Filter | фильтр с насыщением внутри петли | DF2 | M |
| Фазовая дисторсия | Phase Distortion | модуляция фазы входным сигналом | DF2 | M |
| Питч-шифтер | Pitch Shifter | сдвиг высоты в реальном времени | DF2 | L |
| Резонатор | Resonator | настроенные резонаторы (Karplus–Strong) | DF2 | M |
| Кольцевой модулятор | Ring Mod | умножение на генератор | DF2 | S |
| Шейпер | Shaper | waveshaper с кривой | DF2 | M |
| Графический EQ 31 | Carve EQ | 31 полоса, спектр, match | DF2 | L |
| Параметрический EQ Pro | Slice EQ | многополосный EQ, dynamic/mid-side/linear-phase | DF2 | L |
| Свёртка (IR) | Convolver | реверберация и кабинеты по импульсным откликам | DF2 | L |
| Дисперсия | Disperser | цепочка all-pass, «размазывание» фазы | DF2 | M |
| Плотный сатуратор | Faturator | насыщение с сохранением динамики | DF2 | M |
| Wavetable-шейпер | Shaper Table | waveshaper по таблице, морфинг | DF2 | L |
| Wavetable-фильтр | Filter Table | фильтр по таблице АЧХ, морфинг | DF2 | L |
| Многополосный контейнер | Multipass | до 5 полос (Linkwitz–Riley), цепочка в каждой полосе, pre/post, 8 макросов | DF2 | L |
| Параллельный контейнер | Snap Heap | параллельные цепочки с микшером, 8 макросов | DF2 | M |

Сложность: S — 2–4 дня, M — 4–8 дней, L — 2–4 недели, включая фикстуры, parity native ↔ WASM и UI. Волна DF1 — 20 эффектов, DF2 — 18 эффектов и 2 контейнера.

### 9b.3 Готовые решения для встроенного DSP
Брать код можно только с лицензией, совместимой с AGPL (§2). Лицензию проверять **по каждому файлу** до копирования.

| Источник | Лицензия | Что взять | Замечание |
|---|---|---|---|
| Airwindows (уже в дереве Tracktion: `3rd_party/airwindows`, 187 эффектов) | MIT по репозиторию автора; в заголовках файлов дерева Tracktion «All rights reserved» — **сверить** с upstream до использования | хорусы, дилеи, ревербы, сатураторы, клипперы, bitcrush (DeRez) | код в стиле VST2 `AudioEffectX`: переносится в контракт §9a.6 вручную |
| Signalsmith DSP / Signalsmith Stretch (Stretch уже в дереве Tracktion) | MIT | линии задержки, FFT, фильтры; питч-шифт и time-stretch | header-only, собирается Emscripten |
| Surge XT, библиотека эффектов `sst-effects` | GPLv3 (проверить) | фейзер, флэнжер, сдвиг частоты, ring mod, ревербы | совместима; сохранять notices |
| Freeverb; схема plate-ревербератора Dattorro (статья) | public domain / алгоритм | ревербератор DF1 | свой код по алгоритму |
| pffft / KissFFT | BSD-подобные | FFT для свёртки и EQ-спектра | детерминизм native ↔ WASM проверяется (§9a.6) |

Чужой код встраивается **внутрь** `bsr_dsp_core`: адаптируется под контракт §9a.6 и профиль детерминизма. SIMD-интринсики x86 без scalar-пути не допускаются.

### 9b.4 Синтезатор (этап DS, после первого релиза)
- Функциональный референс — Phase Plant (`docs/vendor/kilohearts/manual/phase_plant.md`):
  - генераторы: осциллятор, wavetable, сэмпл, шум;
  - FM/PM между генераторами;
  - модульная модуляция (§9b.7);
  - три цепочки эффектов из каталога §9b.2;
  - MPE.
- Кодовая база-кандидат: Surge XT (GPLv3), Vital (GPLv3; название — товарный знак, не используется), Dexed (GPLv3, FM). Решение — отдельный spike DS: качество, CPU, сборка Emscripten, лицензия каждого модуля.
- Синт живёт в `bsr_dsp_core`. Когда он готов, MIDI-дорожка со встроенным инструментом может играть в браузере **без freeze**: события планирует worklet. Это отдельное расширение §12a.1 в будущем minor.

### 9b.5 Time-stretch и коррекция высоты
- **Готовые библиотеки** (Tracktion умеет их подключать: `TimeStretcher`, [TimeStretch.h](../vendor/tracktion/repo/modules/tracktion_engine/timestretch/tracktion_TimeStretch.h)):

  | Библиотека | Лицензия | Качество / CPU | Вывод |
  |---|---|---|---|
  | Signalsmith Stretch | MIT, header-only, уже в дереве | хорошее / среднее | **по умолчанию**: realtime и браузер, один код |
  | Rubber Band | GPLv2+ или коммерческая | лучшее (движок R3) / высокое | режим «высокое качество» для офлайн-рендера |
  | SoundTouch | LGPL-2.1, уже в дереве | ниже / низкое | только для превью при нехватке CPU |
  | élastique (zplane) | проприетарная | высокое | **нельзя**: несовместима с AGPL |
  | ARA (Melodyne и др.) | ARA SDK Apache-2.0; плагин — у пользователя | — | desktop: точная правка вокала внешним плагином через ARA |

- **Коррекция высоты (вокал):** детекция pitch (YIN/pYIN), сдвиг с сохранением формант (Signalsmith Stretch) по нотам. Только **монофонический** материал; полифоническая правка «как Melodyne» не планируется.
- **Подводные камни:**
  - задержка realtime-стретча (lookahead) должна учитываться в планировщике клипов и PDC;
  - размазывание транзиентов: нужны режимы «ритмичный» и «мелодичный»;
  - форманты при сдвиге голоса;
  - CPU при 32 дорожках со стретчем;
  - разные FFT в native и WASM ломают паритет §9a.6, поэтому стретч входит в `render_key` и в контроль `algo_version`;
  - качество сильно зависит от материала — нужен корпус для слепого сравнения;
  - UI warp-маркеров — отдельная работа.
- **План:** D6 — офлайн-stretch и warp-маркеры на Signalsmith (уже в плане). Realtime-стретч клипа — решение после замера CPU в D6 (`[ЗАМЕР D6]`: 32 дорожки, 48 кГц, буфер 256). Коррекция высоты — DF2 (вместе с питч-шифтером). ARA-хостинг — отдельное решение после D4.

### 9b.6 Встроенные сэмплы
- **Контент ищет владелец. Требования к источнику:**
  - лицензия разрешает **распространять сэмплы в составе ПО**: CC0, CC-BY с атрибуцией или письменное разрешение. «Royalty-free для музыки» обычно запрещает перепродажу и раздачу самих сэмплов — такой пак не подходит;
  - на каждый пак — файл лицензии, источник, автор, дата; без лицензии пак не включается;
  - нет сэмплов, вырезанных из коммерческих паков или чужих треков.
- **Формат:** WAV 24 bit, 44,1 или 48 кГц; manifest пака JSON `{id, name, license, author, url, files[]{path, sha256, category, bpm?, key?, tags[]}}`.
- **Поставка:** установщик ограничен бюджетом +80 MiB (§8), поэтому библиотека скачивается отдельно — через тот же механизм, что модели Model Hub. В установщике — стартовый набор ≤ 30 MiB.
- **Браузер сэмплов** (D1): поиск, теги, избранное, прослушивание с подгонкой к темпу, перетаскивание на таймлайн и в сэмплер. В проект сэмпл попадает **копией** как Asset (§7.1).

### 9b.7 Модуляция (этап DM)
- Модуляторы (референс — `docs/vendor/kilohearts/manual/modulation.md`):
  - LFO (формы и своя кривая, синхро с темпом);
  - огибающая ADSR;
  - случайный генератор и sample & hold;
  - audio follower (огибающая входа, в том числе sidechain);
  - MIDI-источники: нота, velocity, pressure, CC, pitch wheel;
  - **8 макросов** на трек и на контейнер.
- ModRoute — `(источник, параметр, глубина, полярность, кривая)`. Модуляция встроенных FX передаётся в ядро как события `param_mod` (§9a.3) с точностью до сэмпла; для CLAP — нативный `param_mod` (с этапа DCL), для VST3 — только глобальное значение (как в §9a.3).
- **Детерминизм:** фаза LFO — функция абсолютной позиции проекта (синхро) или момента ретриггера. Свободно бегущий LFO берёт стартовую фазу из seed проекта. Поэтому рендер, freeze и браузер совпадают, а seed входит в `render_key`.
- Модуляторы считаются в `bsr_dsp_core`, поэтому работают в браузере.

### 9b.8 Наш код или Tracktion (решения по функциям)
По правилу §5. Подробное сравнение вариантов — [анализ требований](DAW_REQUIREMENTS_AND_ARCHITECTURE.md), §4.3.

| Функция | Реализация | Почему не механизм Tracktion |
|---|---|---|
| Встроенные FX | `bsr_dsp_core`; код `plugins/effects` и Airwindows из Tracktion — только как исходник для переноса (§9b.3) | плагины Tracktion зависят от JUCE и не собираются в WASM |
| Модуляторы и макросы | свои, в `bsr_dsp_core` и планировщике (сущности Modulator, ModRoute) | Modifiers и `MacroParameter` Tracktion живут в его графе; в браузере звук разошёлся бы |
| Пошаговый секвенсор | свой: Pattern разворачивается общим планировщиком | `StepClip` Tracktion — вторая модель паттернов вне §7 и вне браузера |
| Контейнеры | подграф внутри `bsr_dsp_core`, только встроенные FX | Racks Tracktion не переносятся в WASM; сторонние плагины в полосах — через треки и посылы |
| Сэмплер, простой синт D3, синт DS | `bsr_dsp_core` (FourOsc и Sampler Tracktion — референс алгоритмов) | браузер без freeze |
| Time-stretch | Signalsmith: на desktop через `TimeStretcher` Tracktion, в браузере — тот же код в `bsr_dsp_core` | — (используем Tracktion) |
| Live-режим | **Tracktion**: `ClipSlot`, `Scene`, `LaunchHandle`, `FollowActions`; модель Scene/ClipSlot — наша (§7.1), адаптер строит слоты `Edit`; состояние запуска — транспорт, не журнал | — (функция desktop, механизм проверен upstream-тестами) |
| Comping | **Tracktion** `CompManager` для рендера дублей; выбор дублей — правка модели через журнал | — |
| Mackie MCU, профили, MIDI learn | свой слой в движке; `control_surfaces/MackieMCU.cpp` — референс протокола | `ExternalController` и `MidiLearn` меняют `Edit` и его `UndoManager` напрямую — нарушение правила адаптера |
| Экспорт MP3 | libmp3lame (LGPL) в процессе рендера | `LAMEManager` вызывает внешний `lame.exe`: зависимость от PATH, подпись, поставка |
| Cmajor-плагины (`plugins/cmajor`) | не используем в v1 | второй язык DSP; пересмотреть, если DF2 окажется дорогим |

---

## 10. Ввод, фронтенд, ИИ

### 10.1 Граница ввода и устройства
- **Фронтенд** владеет командами пользователя, браузерным вводом (клавиатура, мышь) и выбором устройств. Web MIDI в remote v1 не используется (живой игры в браузере нет).
- **Local-движок** принимает с драйвера аудио и физический MIDI с временными метками (у них свои часы).
- **Native-окно плагина** получает ввод ОС само; изменения проекта из него проходят через тот же commit §6.4.
- Устройства (local): D0 — WASAPI shared, exclusive предлагается при успешном открытии; UI показывает фактические rate, block, input/output latency и ID. Запрос блока 64–1024 frames, показывается значение драйвера. Частота устройства ≠ проекта → SRC на границе устройства. Смена устройства: стоп → завершение take → открытие → пересборка графа → транспорт на последней позиции; неудача → одна попытка вернуть прежнее, затем `device_lost`. ASIO — D5.

### 10.2 Фронтенд
- **Стек (решение владельца 2026-12-11):** TypeScript (strict) + Vite + React. Нагруженные виды (таймлайн, клипы, waveform, piano roll, автоматизация, метры, курсор) рисует свой Canvas-отрисовщик вне React; React — панели, инспектор, диалоги, настройки, редакторы параметров. Типы протокола генерируются из реестра (§6.3.1). Текущие экраны переносятся на этот стек в D0 вместе с переводом на протокол v1. Node.js нужен только для сборки; в установщик идут статические файлы.
- Источник правды — подтверждённое состояние хоста. Drag рисует preview и отправляет одну правку при отпускании.
- **Единый источник позиции:** local — кадры `telemetry` движка; remote — плеер отдаёт `transport_generation, applied_rev, project_frame, context_time, playing, buffering`. `requestAnimationFrame` только рисует, интерполируя между отсчётами. На паузе, seek, смене `engine_epoch` или `transport_generation` и после возврата во вкладку позиция берётся заново.
- Метры: немастеровые дорожки в порядке snapshot, затем master ровно один раз — одинаково в local и remote.
- Peak worker: min/max f32 по каналам для окон 256 frames и уровней ×4; ключ `(asset_sha256, channels, algorithm_version)`; неполный кеш заменяется после завершения временного файла; для viewport — уровень с 1–4 bins на пиксель.
- Бюджет `[ЗАМЕР D1]`: при 1920×1080, 32 видимых треках, 60 с панорамирования — p95 интервала кадров ≤ 16,7 мс; отдельно публикуется CPU-время рисования.
- Горячие клавиши D1: Space, Home, Delete, Ctrl+Z / Ctrl+Shift+Z; в текстовых полях не перехватываются.

### 10.3 ИИ в проекте
- Задание сохраняет отдельно `source_sha256, source_range, source_rate, clip_id` (текущий `InputFingerprint` содержит только размер и SHA — [contracts.py](../../src/app/inference/contracts.py)).
- При commit результата: если изменился только `start_frame` клипа — стемы вставляются в текущую позицию клипа. После trim, смены asset или удаления клипа — только в пул со статусом `source_changed`.
- Все стемы — одна undo-транзакция. Повторный ответ worker с тем же `job_id` → один комплект.

### 10.4 Инструменты сочинения и редактирования
- **Пошаговый секвенсор и паттерны (D3):** сетка шагов по строкам (StepRow → трек и нота): velocity, gate, сдвиг, вероятность, длина паттерна и шаг. Паттерн ставится на таймлайн экземплярами (PatternClip, §7.1): правка паттерна меняет все экземпляры; «сделать уникальным» создаёт копию. На проигрывании паттерн разворачивается в события §9a.3 тем же планировщиком, что MIDI-клипы.
- **Инструменты piano roll (D3):**
  - подсветка и привязка к ладу;
  - штамп аккордов;
  - strum;
  - арпеджиатор как встроенный MIDI-FX (§9a.9);
  - humanize и рандомизация velocity/времени с seed;
  - legato;
  - «призраки» нот других клипов;
  - редактор velocity линиями и кривыми.

  Каждое действие — одна транзакция `model.apply`.
- **Редактирование аудио (D1 и D3):** реверс, нормализация, gain, тишина, удаление DC, редактор fade-кривых. Нарезка по транзиентам — в клипы (D1) и в сэмплер (D3). Всё недеструктивно: операция создаёт **новый Asset** офлайн-рендером с provenance, клип ссылается на него, undo возвращает прежний asset. Исходный файл не меняется.

### 10.5 MIDI-контроллеры (этап DC)
- **MIDI learn** (D3): любой параметр, сохранение назначений в проекте или глобально.
- **Профили устройств:** JSON-файлы `controller_profiles/<vendor>_<model>.json` — распознавание по имени порта и SysEx Identity Reply; карта «элемент → действие»:
  - транспорт;
  - микшер выбранного банка из 8 треков;
  - параметры плагина в фокусе или 8 макросов (§9b.7);
  - пэды → сэмплер или пошаговый секвенсор.

  Профили — пользовательская настройка, не часть проекта.
- **Реализация (§9b.8):** свой слой в движке. Он разбирает MIDI контроллера и выдаёт хосту **намерения** (жест фейдера, транспорт, банк); хост превращает их в команды §6.4. Обратная связь строится из патчей модели. Классы Tracktion `ExternalController` и `MidiLearn` не подключаются к `Edit`.
- **Mackie Control Universal** (и HUI по возможности): один протокол покрывает большинство контроллеров с моторными фейдерами и транспортом — фейдеры, pan, mute/solo/arm, банки по 8, jog, текст на дисплее.
- **Обратная связь:** светодиоды, моторные фейдеры, дисплей отражают состояние модели. Движение фейдера — жест `begin / value* / end` = одна транзакция (§7.4).
- **Задержка:** события контроллера читает local-движок с метками времени (§10.1); изменение параметра слышно по preview-пути, как жест GUI.
- **Стенд:** один MCU-совместимый контроллер (желательно с моторными фейдерами) и один пэд-контроллер. Первый релиз — MCU и 2 профиля; остальные профили добавляются файлами.

### 10.6 Live-режим (этап DL, после первого релиза)
- Сетка клипов: строки — сцены, столбцы — треки (Scene/ClipSlot, §7.1). Запуск клипа и сцены с квантованием по такту, режимы trigger/gate/toggle, остановка трека.
- Запись в слот, запись исполнения сессии в аранжировку одной транзакцией.
- Управление с контроллера (§10.5) и клавиатуры.
- В браузере аудиоклипы слотов играют через `bsr_dsp_core`; MIDI — по правилам §12a.1.
- **Реализация (§9b.8):** на desktop — механизмы Tracktion (`ClipSlot`, `Scene`, `LaunchHandle`, `FollowActions`); модель — наша, запуск и остановка клипов — команды транспорта, не правки журнала.


### 10.7 Темы и масштаб (D1)
- **Токены.** Весь цвет, шрифты, радиусы и отступы фронтенда — только через CSS-переменные. Сейчас в [theme.css](../../src/app/webui/static/css/theme.css) 21 переменная, а в [app.css](../../src/app/webui/static/css/app.css) — 47 жёстко заданных цветов и размеры в `px`: их переводим на токены до D1. Холсты (таймлайн, waveform, piano roll, метры, кривые EQ) берут цвета из тех же токенов через `getComputedStyle`, а не из констант в JS.
- **Встроенные темы:** тёмная (по умолчанию) и светлая; режим «как в системе» (`prefers-color-scheme`). Акцентный цвет выбирается отдельно поверх любой темы; оттенки акцента (hover, выделение) вычисляются из него.
- **Пользовательская тема** — файл `*.bsrtheme.json`: `{schema: 1, name, author, base: "dark"|"light", tokens: {<имя токена>: <значение>}}`. Неизвестный токен игнорируется с предупреждением, отсутствующий берётся из `base`. Значения — только цвета (`#rrggbb`, `#rrggbbaa`), числа и длины из разрешённого списка; `url()`, `expression` и прочий CSS не принимаются, поэтому тема не может загрузить внешний ресурс или выполнить код. Импорт и экспорт из настроек; редактор с живым превью. Тема — настройка пользователя, не часть проекта; в remote хранится в профиле principal.
- **Контраст:** при сохранении темы проверяется контраст текста и фона по WCAG 2.x (≥ 4,5:1 для обычного текста); при нарушении — предупреждение, не запрет.
- **Масштаб интерфейса:** 75–200 % шагом 5 %, отдельно от системного DPI. Реализуется через корневой размер шрифта и токены в `rem`, а холсты рисуются с учётом `devicePixelRatio × масштаб`, чтобы линии и текст оставались чёткими. Горячие клавиши Ctrl+= / Ctrl+− / Ctrl+0. Окна нативных плагинов масштабом UI не управляются (их размер согласуется по §9a.2).
- **Приёмка D1:** нет цветов вне токенов (линтер CSS и проверка JS-холстов); переключение темы без перезагрузки; 3 масштаба (75, 100, 200 %) × 2 темы — скриншот-тесты основных экранов без обрезанного текста; повреждённый или вредоносный файл темы (`url()`, огромные значения, неверный JSON) отвергается с сообщением.

### 10.8 Удобство и сопровождение (D1, пресеты — DF1)
Пробелы, найденные анализом требований (G-1…G-8, G-12 в [анализе требований](DAW_REQUIREMENTS_AND_ARCHITECTURE.md), §6).
- **Доступность (D1):** у каждого элемента управления — ARIA-роль и подпись; полная навигация с клавиатуры (Tab, стрелки, Enter/Space) по трекам, клипам, микшеру и диалогам; видимый фокус; встроенная тема высокого контраста (§10.7). Холсты (таймлайн, piano roll) дублируют выделение и значения в доступном для экранного диктора виде.
- **Локализация (D1):** все строки DAW — через существующий `src/app/core/i18n.py`, на тех же языках, что остальное приложение (`AppLanguage`: сейчас EN и UK). Новые языки добавляются там же. Числа, время и единицы форматируются по выбранному языку.
- **Состояние рабочего места (D1):** зум, прокрутка, открытые панели, размеры разделителей, выделение — в `ui_state.json` рядом с проектом. Не входит в модель, журнал и undo; не синхронизируется как правка (в Connect — у каждого устройства своё). Повреждённый файл молча заменяется значениями по умолчанию.
- **Шаблоны (D1):** шаблон проекта — поколение без медиа (треки, шины, цепочки FX, темп); шаблон трека — трек с цепочкой FX и маршрутизацией. Заводские шаблоны и свои из «Сохранить как шаблон».
- **Время открытия проекта (D1):** проект 32 трека × 5 мин с тёплого диска — до первого звука ≤ 3 с `[ЗАМЕР D1]`; peaks и плагины догружаются после, UI показывает прогресс.
- **Нагрузка (D1):** в статус-баре — CPU аудиопотока по телеметрии (§6.7), счётчик xrun с момента открытия и предупреждение при перегрузке.
- **Настройки и профили (D1):** файлы настроек, тем, профилей контроллеров и ключей устройств пишутся атомарно (временный файл → `fsync` → замена), как поколения проекта (§7.3).
- **Пресеты встроенных FX и синтов (DF1):** формат пресета §9a.9 для встроенных устройств, браузер пресетов с поиском и тегами, заводские пресеты с лицензией (§2). Пресет — данные, а не код: только значения параметров из схемы эффекта, неизвестные параметры игнорируются.
- **Поиск действий (D3, желательно):** палитра команд по Ctrl+K: все действия фронтенда с горячими клавишами из одного реестра.

### 10.9 Фронтенд: проверки и защита от ошибок ИИ-агентов (D0)
Разработка идёт в основном ИИ-агентами (§13, п. 19), поэтому каждую ошибку должна ловить машина и как можно раньше: компилятор → линтер → быстрые тесты → тесты в браузере → ревью сильной моделью → человек. Python-сторона уже устроена так (ruff, basedpyright strict, pytest в `.github/workflows/lint.yml`). Числовые пороги ниже — стартовые ориентиры, уточняются по первым неделям работы.

**Структура и границы модулей** (проверяются линтером, импорт через границу и циклы — ошибка):

| Папка | Содержимое | Может импортировать |
|---|---|---|
| `protocol/` | MessagePack-кодек, WS-клиент, **сгенерированные** типы и валидаторы | — |
| `time/` | ticks ↔ frames, сетка, квантизация — чистые функции | — |
| `model/` | подтверждённая модель, применение патчей, слой жестов (§6.4) — без React и DOM | `protocol/` (типы), `time/` |
| `render/` | Canvas-отрисовщик: «модель + viewport → список фигур» и тонкий слой рисования — без React | `model/`, `time/` |
| `actions/` | команды пользователя → протокол | `protocol/`, `model/` |
| `ui/`, `views/` | React | `model/` (через `useSyncExternalStore`), `actions/`, `render/`; **не** `protocol/` напрямую |
| `theme/`, `i18n/` | токены и строки | — |

**Компилятор.** `tsconfig`: `strict`, плюс `noUncheckedIndexedAccess`, `exactOptionalPropertyTypes`, `noImplicitOverride`, `noFallthroughCasesInSwitch`, `noPropertyAccessFromIndexSignature`, `verbatimModuleSyntax`, `isolatedModules`; `allowJs: false`. React — в `StrictMode` в dev-сборке.

**Линтеры** (`--max-warnings 0`, предупреждений нет — только ошибки):
- typescript-eslint `strictTypeChecked` + `stylisticTypeChecked`. Запрещены: `any`; non-null `!`; `as`-приведения кроме `as const` и `protocol/generated`; необработанные промисы (`no-floating-promises`, `no-misused-promises`); `switch` без всех вариантов (`switch-exhaustiveness-check`).
- `eslint-plugin-react-hooks`: `rules-of-hooks` и `exhaustive-deps` — ошибки.
- `eslint-plugin-jsx-a11y` (§10.8).
- `import-x/no-cycle` и `no-restricted-imports` по таблице выше.
- `no-restricted-syntax`: `innerHTML`, `dangerouslySetInnerHTML`, `eval`, `new Function`, прямой `new WebSocket` вне `protocol/`.
- Размер: файл ≤ 400 строк, функция ≤ 60 строк, `complexity` ≤ 15.
- `eslint-comments`: `eslint-disable` только с описанием, без отключения всех правил.
- Stylelint: цвета только через CSS-переменные темы (§10.7); `#hex`, `rgb()`, `hsl()` вне файлов токенов запрещены.
- Prettier — форматирование, проверяется в CI.

**Протокол — один источник правды.**
- Типы TypeScript и функции проверки сообщений генерируются из JSON Schema реестра (§6.3.1). Каждое входящее сообщение проверяется на границе `protocol/`; ошибка → `invalidate`-путь (§6.2) и запись в лог, а не падение экрана.
- CI перегенерирует код и требует пустой diff; ручная правка сгенерированного запрещена.
- **Общие эталоны с Python и C++:** канонические байтовые векторы (§6.3.1) — TS-кодек выдаёт те же байты; цепочка snapshot + патчи из фикстуры движка даёт в TS-хранилище тот же хеш состояния, что у хоста.

**Тесты.**

| Уровень | Инструмент | Что проверяет |
|---|---|---|
| Логика | Vitest | `model/`, `time/`, `protocol/`, `actions/` |
| Свойства | fast-check (фиксированный seed в CI, случайный — ночью) | «патч, затем inverse = исходное состояние»; «последовательность патчей = snapshot»; undo/redo без потерь; квантизация идемпотентна; ticks → frames → ticks на сетке без ошибки |
| Компоненты | Vitest + Testing Library | поиск только по роли и подписи (заодно доступность); снимки DOM не используются |
| Отрисовщик | Vitest | список фигур для заданной модели и viewport (данные, не пиксели) |
| Браузер | Playwright (Chromium = движок WebView2) | сценарии на мок-сервере и на реальном хосте с движком; скриншоты 2 тем × 3 масштабов (§10.7); проход только с клавиатуры; axe-core без нарушений critical/serious (§10.8) |
| Мутации | Stryker, ночью | `model/`, `time/`, `protocol/`: доля убитых мутантов ≥ 70 % |
| Производительность | Playwright trace, только на стенде | 32 трека, 60 с прокрутки: p95 кадра ≤ 16,7 мс (§10.2) |

Покрытие строк для `model/`, `time/`, `protocol/` ≥ 90 %; порог не может опускаться.

**Защита от ослабления проверок.**
- **Защищённые пути:** golden-фикстуры, скриншоты, эталонные векторы, `tsconfig`, конфиги линтеров и тестов, CI, схемы реестра. Если diff их трогает, CI требует метку владельца `guard-approved`.
- **Скриншоты** обновляет только владелец; ветка агента не может принять новый эталон.
- **Запрещены** `.skip`, `.only`, `test.todo`, `@ts-ignore`. Число `eslint-disable` и `@ts-expect-error` (только с описанием) не может вырасти относительно `develop` — CI считает и сравнивает.
- **Ревьюер-модель** получает diff и этот раздел и отдельно ищет ослабленные проверки, удалённые утверждения и подменённые эталоны.

**Зависимости.**
- `pnpm` с lock-файлом; версии Node и pnpm закреплены (`packageManager`, `.nvmrc`); в CI `pnpm install --frozen-lockfile`.
- Новая или обновлённая зависимость — только с меткой владельца (защита от выдуманных имён пакетов и подмены).
- Проверка лицензий по allowlist, совместимому с AGPL (§2); `pnpm audit` с уязвимостью high или critical — ошибка.

**Команды.**
- `pnpm check` (цель ≤ 2 мин): Prettier, `tsc --noEmit`, ESLint, Stylelint, проверка генерации, Vitest. Агент запускает её на каждой итерации.
- `pnpm check:full` (цель ≤ 10 мин): плюс Playwright и axe-core. Обязательна перед ревью и в CI.
- Задача агента считается выполненной только при зелёном `check:full`; ревью сильной моделью — только после него.

**Сборка и поставка.** Vite собирает статические файлы, хост отдаёт их как сейчас. Шаг сборки добавляется в `build_windows.bat`, установщик и `release.yml`; Node.js на машине пользователя не нужен.

---

## 11. Что переиспользуется

| Сейчас | В DAW |
|---|---|
| `audio_engine/player_process.py` + numpy-микшер | эталон B5 до прохождения паритета, затем «Edit из N треков» с режимом сравнения |
| `ui_core/*` | обработчики команд реестра §6.3; `ControllerError` → `err.domain_code` |
| `webui/static` | остаётся; + ARRANGE и piano roll; `pywebview.api` → WS-клиент |
| ИИ (`worker_process`, очередь) | без изменений; результат — импорт §10.3 |
| AI Lab / мастеринг (Python DSP) | эталоны C++-порта D2; текущие тесты проверяют свойства, для порта добавляются фикстуры |
| Анализатор LUFS/TP/спектр | офлайн в Python; real-time метры — в движке (D2) |

### 11.1 Миграция текущего A/B-микшера
- Старые `manifest.json` открываются через `build_session_from_manifest`, текущие задания — через `build_session_from_job` ([contracts.py:208–240](../../src/app/audio_engine/contracts.py)). Сохраняются порядок `created_files`, `attenuation_factor`, `export_sample_rate`, warnings, ручной выбор original.
- Открытие создаёт **временную** сессию. `.bsrproj` пишется только по явной команде; входные файлы и manifest остаются доступны прежнему приложению.
- **Семантика, которую нужно сохранить** ([mixer.py:244](../../src/app/audio_engine/mixer.py), [mixer.py:418](../../src/app/audio_engine/mixer.py)):
  - в `mix` mute/solo применяются к стемам;
  - для `original` при level match коэффициент = `min(1, attenuation_factor)`; при `attenuation_factor > 1` mix с доступным original ослабляется на обратный коэффициент;
  - **экспорт всегда рендерит `mix` без level match**, независимо от текущего preview.
- Фикстуры: отсутствующий original, частично отсутствующие exports, пустой набор читаемых файлов, `attenuation_factor` = 1, < 1 и > 1.
- Приёмка на PCM после декодирования: одинаковое число frames и положение импульса; max |разность| ≤ 1e-6 на float32-фикстуре одной частоты. SRC и lossy-кодеки — отдельные фикстуры с допусками.

---

## 12a. WASM-плеер в браузере (remote)

**Зачем.** Сервер не рендерит звук в реальном времени. Браузер сам проигрывает проект, а сервер делает ИИ, офлайн-рендер, freeze, preview и хранение.

**Почему в WASM только DSP-ядро.** Для пинов §8 у нас нет проверенной сборки Tracktion + JUCE под Emscripten. В исходниках Tracktion `EMSCRIPTEN` встречается только во встроенных `choc` и `doctest`. У JUCE есть неофициальный порт ([Dreamtonics/juce_emscripten](https://github.com/Dreamtonics/juce_emscripten)), но его совместимость с нашим пином и с Tracktion не проверена. Главное: браузер в любом случае не загрузит desktop-бинарники VST3/CLAP. Поэтому в DW поддерживаем `bsr_dsp_core` (§9a.6) и ограниченный проигрыватель модели §7. Совместимость двух проигрывателей, нативного и браузерного, проверяем на одних и тех же проектах: маршрутизация, транспорт, автоматизация.

### 12a.1 Что играет плеер
| Элемент проекта | В браузере |
|---|---|
| Аудиоклипы, fades, gain, pan, mute, solo, группы, посылы, returns, sidechain | да, по модели §7 |
| Автоматизация обоих доменов (frames и ticks) | да; события в ticks переводятся по глобальной tempo map до планирования блока |
| Встроенные FX, PDC (§9.1) | да, `bsr_dsp_core` |
| Сторонние плагины и **все MIDI-дорожки**, включая встроенные инструменты v1 | только через freeze (§7.5). Правка MIDI инвалидирует затронутый `render_key` |
| Запись, живой MIDI, окна плагинов | нет (desktop) |

### 12a.2 Частота и такт
- Граф и PDC работают в **project frames на частоте проекта**. Клипы с другой частотой получают свой входной SRC. Выходной SRC стоит после master, с непрерывной фазой, и выдаёт ровно запрошенные `N` (B7).
- `process()` берёт `N` из фактической длины выходного канала. Бюджет вызова = `N / contextRate`. При 48 кГц и `N` = 128 это 2,667 мс; при 96 кГц — 1,333 мс. `renderSizeHint` и `renderQuantumSize` ([MDN](https://developer.mozilla.org/en-US/docs/Web/API/BaseAudioContext/renderQuantumSize)) учитываются, если браузер их поддерживает. Внутренние алгоритмы с фиксированным блоком работают через предвыделенный адаптер.
- При seek выполняется preroll, чтобы прогреть состояние SRC и FX, либо используется проверенный checkpoint состояния. Пока прогрев не закончен, позиция остаётся в статусе `buffering`.

### 12a.3 Потоки и смена графа (B9)
- **Worklet** только исполняет готовое расписание. Декодирование, построение графа и подготовку буферов делают **workers**. Несколько `AudioWorkletNode` в одном контексте параллелизма не гарантируют. Ждать worker из аудиоколбэка нельзя.
- Worker объединяет последовательные ревизии, компилирует **неизменяемый render plan** и публикует только последнюю целую версию. На границе кванта worklet переключается на готовую версию. Старая версия освобождается после подтверждения от аудиопотребителя. Состояние неизменённых FX и фаза SRC переносятся по ID.
- При опережающем рендере каждый заранее рассчитанный блок PCM помечен `graph_rev`, диапазоном frames и `transport_generation`. Seek или правка, задевающая этот диапазон, отменяет устаревшие блоки.
- Preview жеста (drag громкости) применяется к плееру сразу, не дожидаясь подтверждения.

### 12a.4 Подача PCM
- **Кольцо SharedArrayBuffer**, один producer и один consumer на поток.
  - Счётчики `read`/`write` — 32-битные атомарные индексы frames. Разность считается по модулю 2³², ёмкость меньше 2³¹ frames.
  - Producer: `Atomics.load(read)` → пишет только свободный диапазон → `Atomics.store(write)`. Если кольцо полное, остаток сохраняется для следующей записи; **PCM не отбрасывается**, в отличие от телеметрии §6.7.
  - Consumer: `Atomics.load(write)` → читает опубликованный диапазон → `Atomics.store(read)`.
  - Worklet **никогда** не вызывает `Atomics.wait`.
  - Если PCM не хватает, общий транспорт переходит в `buffering`: остаток выхода заполняется нулями, и все дорожки возобновляются с одного project frame. Счётчики недостающих frames и число эпизодов публикуются отдельно.
- **Fallback без изоляции** (`!crossOriginIsolated`): worker передаёт **сырой PCM до редактируемых FX** через `MessagePort`, перенося владение `ArrayBuffer`. Пакет: `stream_id, transport_generation, first_frame, frame_count, channels`. На поток выдаётся ограниченное число кредитов. Устаревший пакет возвращается в пул. При seek используется новое поколение и новый набор буферов. Готовый микс в очередь не кладётся, иначе правка gain стала бы слышна через секунду.
- **Изоляция:** только HTTPS. Основной профиль — `Cross-Origin-Opener-Policy: same-origin` и `Cross-Origin-Embedder-Policy: require-corp`. Вход по OIDC — top-level redirect с PKCE и восстановлением проекта после возврата, без попапов и без `window.opener`. Сторонние шрифты, скрипты, workers и медиа проверяются с реальными заголовками. `credentialless` допускается после теста браузера и только для публичных ресурсов: cross-origin `no-cors` запрос в этом режиме теряет credentials. Встраивание страницы плеера проверяется по всей цепочке документов; если изоляция недоступна — fallback.

### 12a.5 Медиа: preview и lossless (B8)
**Профиль `opus48-v1`:**
- Один непрерывно закодированный поток на asset: 48 000 Hz, пакеты по 20 мс. Раздача — индексированные диапазоны пакетов этого потока.
- Manifest: SHA исходника, `representation_digest` (включает версию энкодера), source rate/frames, channel layout, `pre_skip_48k`, конечная granule position, SHA каждого объекта.
- Сегмент: `first_valid_48k`, `valid_frames_48k`, индекс первого декодируемого пакета и абсолютная позиция его первого декодированного сэмпла. Полный сегмент — 480 000 **полезных** frames; последний может быть короче.
- Последовательное чтение — с тем же экземпляром декодера.
- Произвольный seek начинается с индексированной границы пакета, не меньше чем за 3 840 frames до цели, либо с начала потока. PCM до абсолютной позиции цели и после конечной позиции отбрасывается. Начальный pre-skip учитывается один раз. Прогрев на таймлайн не попадает. Время в мкс для WebCodecs выводится из абсолютного номера сэмпла и не накапливается. Фаза SRC между сегментами непрерывна.
- Декодирование: demux и decode — в worker, через WebCodecs `AudioDecoder`. Интерфейс есть в desktop Chrome/Edge 94+, Firefox 130+, Safari 26+ ([MDN BCD](https://raw.githubusercontent.com/mdn/browser-compat-data/main/api/AudioDecoder.json)). Поддержка Opus в конкретной версии **проверяется на старте**: `isConfigSupported`, декод реального пакета, число frames, seek-фикстура. Если `AudioDecoder` нет или он не работает — версионированный WASM-декодер тех же пакетов или lossless. `decodeAudioData` принимает только полный файл и ресэмплирует его, поэтому для сегментов он не используется.
- Многоканальный asset: manifest хранит layout каждого используемого порта. Downmix в stereo — только в явно объявленном представлении.

**Lossless-профиль:** независимые интервалы `[start_frame, end_frame)` в исходной частоте, без потери точности. Целочисленный PCM до 24 bit — FLAC. Float32 (в том числе freeze) — float32 PCM без клиппинга. Трафик в несжатом виде: 2,304 Мбит/с на stereo-дорожку 48 кГц / 24 bit, 73,728 Мбит/с на 32 дорожки; float32 — 98,304 Мбит/с. **Холодный lossless на линии 25 Мбит/с не гарантируется.** Коэффициент сжатия FLAC измеряется на корпусе.

**Приёмка B8:**
- lossless — точный PCM;
- Opus — 0 потерянных и 0 повторённых frames относительно непрерывного декода;
- индекс таймлайна, позиция корреляционного пика и форма сигнала у стыка измеряются раздельно;
- 30 границ и 100 случайных seek, частоты 44,1, 48 и 96 кГц.

**Кеш:**
- OPFS, ключ `(principal, project_id, representation_digest, segment_index)`. URL сегмента содержит `representation_digest`. При открытии проверяются право чтения и manifest. Неполная запись попаданием в кеш не считается.
- Перед записью сверяется `navigator.storage.estimate()` (значение приблизительное). Сначала удаляются неиспользуемые сегменты по LRU. После повторного `QuotaExceededError` плеер продолжает с ограниченным кешем в RAM.
- 4 GiB — верхняя граница **нашего** кеша, а не гарантия. Квота origin общая, best-effort данные браузер может вытеснить, приватный режим обычно удаляет данные в конце сессии ([MDN](https://developer.mozilla.org/en-US/docs/Web/API/Storage_API/Storage_quotas_and_eviction_criteria)). Запуск и воспроизведение должны работать и при нулевой доступной постоянной квоте.
- После смены пользователя кеш новому principal недоступен. После отзыва доступа сохранённый объект без повторной проверки прав не открывается.
- В приёмку входят очистка данных сайта, приватный режим, eviction и смена пользователя.
- Ориентир объёма: 4 GiB вмещают около 140 мин суммарного воспроизведения 32 Opus-потоков. Трафик: 32 × 128 кбит/с = 4,096 Мбит/с, за 5 мин — 153,6 MB полезной нагрузки без учёта контейнера, preroll и HTTP/TLS.

### 12a.6 Режимы прослушивания и проигрываемость
- UI всегда показывает активный режим: **«Экономичный (Opus)»** или **«Точный источник»**. Opus подходит для аранжировки и предварительного сведения. На lossy-входе нелинейные FX (компрессор, true-peak лимитер) работают иначе, поэтому для проверки динамики, фазовой суммы и финального баланса есть два пути:
  - lossless-прослушивание после буферизации;
  - прослушивание опубликованного **серверного bounce** конкретной ревизии.
- Экспорт использует только lossless-источники и проверенные freeze. Отдельно проверяются две вещи: совпадение графа на одинаковом PCM и то, насколько меняется результат при включении Opus.
- **Проигрываемость:** при открытии проекта оцениваются число одновременно активных декодируемых потоков, layout и память. Если проект превышает проверенный профиль, редактировать его всё равно можно. Перед Play предлагается офлайн-bounce неизменяемых ветвей (только подграфы с определёнными границами §7.5) или явно ограниченный профиль.
- Буфер: запас загрузки 5 с на поток (32 stereo × 48 кГц = 61 440 000 B ≈ 58,6 MiB только в кольцах; при 96 кГц — 122 880 000 B). Предрендер изменяемого звука ограничивается отдельно. Для старта после seek свой порог меньше 5 с.
- Память плеера: собственный потолок wasm32 linear memory — 2 GiB (адресация wasm32 допускает 4 GiB). Memory64 в базовом профиле не используется: его поддерживают не все целевые браузеры.

### 12a.7 UX неслышимых дорожек
- До Play UI показывает число неслышимых дорожек, затронутые выходы и причину для каждой:
  - freeze отсутствует;
  - изменилась зависимость;
  - нужен desktop-плагин;
  - формат границы не поддерживается.
- Частичное прослушивание включается явным выбором. Во время воспроизведения такие дорожки остаются помеченными, а master meter показывает слышимую смесь.
- **«Пересчитать»** — для плагинов из серверного allowlist: очередь, отмена, ревизия, статус публикации.
- **«Подготовить в desktop»** — для остальных: экспорт задания freeze в desktop-приложение и загрузка проверенного результата. Это не зависит от будущего Hybrid.
- Изменение параметра внутри границы freeze требует нового freeze. Параметры после границы меняются сразу.
- Экспорт при неполном графе по умолчанию показывает причины и останавливается (§9.2).

### 12a.8 Браузеры
- Целевые: актуальные Chrome, Edge, Firefox. Safari — по результату DW (AudioWorklet в Safari есть с 14.1, полный набор OPFS/WebCodecs/SIMD и нагрузка 32 дорожек не подтверждены).
- Минимум: AudioWorklet, WebAssembly SIMD, OPFS. WebCodecs и SharedArrayBuffer — с fallback.
- Для допуска браузера записываются его версия, результаты `isConfigSupported` и декодирования фикстуры.
- **Фон и энергосбережение:** проверяются отдельно — 10 мин в фоновой вкладке и 10 мин на батарее. При прерывании `AudioContext` UI показывает остановку. Возобновление начинает новый `transport_generation` с последней подтверждённой позиции плеера. Непрерывное воспроизведение при усыплении вкладки или устройства не гарантируется.

---

## 12. Серверный режим (D7)

**Сервер не считает звук в реальном времени.** Его работа:
- хранение проектов;
- применение правок (§6.4);
- ИИ;
- офлайн-рендер и экспорт;
- freeze разрешённых плагинов;
- preview (§12a.5);
- раздача исходников (§2).
- в режиме Connect (§12b) — канонический журнал проекта, аренда writer'а, ретрансляция протокола между устройствами и TURN.

- **Writer на проект.** Один `bsr-engine` (writer) обслуживает один загруженный проект, без аудиоустройства и без транспорта. Несколько вкладок не создают независимых записывающих Edit. Финальные ID, нормализованный delta и inverse по-прежнему выдаёт движок, поэтому B2 не меняется. Вариант «правки применяет хост, движок только для заданий» допустим, только если есть общий редуктор и тесты replay; экономия RAM не измерена.
- **Плагины в серверном Edit** — только метаданные и непрозрачные state blobs. Реальный бинарник открывает лишь авторизованный офлайн-worker, и только из allowlist по хешу с правом hosted execution. GUI плагинов на сервере нет.
- **Выгрузка сессии.** После 30 мин без проектной активности (ping и локальное прослушивание активностью не считаются) writer по шагам:
  1. сериализует выгрузку относительно `apply`;
  2. завершает или откатывает незавершённую операцию;
  3. сохраняет и проверяет checkpoint;
  4. только после этого освобождает процесс.
  
  Ошибка сохранения → `E_DISK_FULL` или `E_CORRUPT`, восстановление остаётся возможным. Если несколько клиентов будят сессию одновременно, создаётся один движок, и новый `engine_epoch` получают все подписчики. Офлайн-задание удерживает свою ревизию и blobs независимо от выгрузки. Утверждение «в простое CPU около 0» остаётся гипотезой до замера §14.
- **Квоты и очередь** (начальные, тестовые):
  - диск — 10 GiB на tenant: сумма опубликованного, staging и резерва результата; пользователь видит ожидаемый расход до старта. Пример: исходник и 6 часовых стемов, 7 × 1 036 800 000 B, оставляют 3 479 818 240 B;
  - офлайн-задания: 1 выполняющееся CPU-задание и до 8 ожидающих на tenant, не больше 1 выполняющегося на одинаковый ключ, 1 GPU-задание в очереди, 60 мин CPU-времени в сутки;
  - перед постановкой preview или freeze резервируются CPU-бюджет, место, число сегментов и объём распакованного PCM. Резерв атомарно передаётся от очереди к worker и освобождается при отказе или отмене;
  - очередь имеет глобальный предел и справедливое распределение между tenant;
  - превышение → `E_LIMIT` с именем ограничения.
- **Изоляция.** Клиенту и загруженному проекту не доверяем. Каждый объект разрешается через `(principal, project_id, object_id)`, включая staging, дедупликацию blobs, preview и повторную выдачу. Отклоняются локальные пути, UNC, junction/symlink за пределы корня и абсолютные пути в архивах. Архив распаковывается в приватный staging с лимитами числа файлов, размера и длины имени. У каждого tenant отдельный каталог, учётные права ОС и ресурсы.
- **Авторизация:** OIDC authorization code + PKCE через top-level redirect, роли owner/editor/viewer, проверка роли на каждой команде и каждом скачивании.
- **Заголовки** страниц плеера: COOP/COEP по §12a.4. Медиа и статика — с `Cross-Origin-Resource-Policy: same-origin`.
- **IPC на Linux** — §6.6.

---

## 12b. Режим Connect: один проект на всех устройствах (этап DN, после D7)

**Решение владельца 2026-12-11.** Проект живёт в учётной записи и открывается с любого устройства, как в Spotify. Работу, начатую дома, можно продолжить на ноутбуке или в браузере на работе. Обработка (ИИ, freeze, экспорт) продолжается на том устройстве, где запущена: на домашнем ПК, ноутбуке или сервере. Этот режим заменяет прежний «Hybrid».

### 12b.1 Роли устройств
- **Устройство** — экземпляр desktop-приложения с движком (домашний ПК, ноутбук) или вкладка браузера. Desktop регистрируется в учётной записи и показывается в списке «Мои устройства»: имя, онлайн или нет, что сейчас выполняет.
- **Writer** — движок, который применяет правки проекта (§6.4). У проекта в каждый момент **ровно один writer**: движок домашнего ПК, ноутбука или серверный движок D7. Браузер writer'ом не бывает.
- **Где звучит** — выбирается отдельно от writer'а:
  - **на устройстве-writer'е**: звук идёт в браузер потоком (§12b.5), работают все плагины этого ПК;
  - **в этом браузере**: WASM-плеер (§12a) играет по патчам writer'а, задержка меньше, сторонние плагины — только freeze;
  - **на самом desktop**: обычный локальный режим.
- **Где выполняются задания** — на устройстве, где их запустили. Задание не зависит от открытого окна или вкладки. Прогресс виден на всех устройствах, отменить можно с любого.

### 12b.2 Синхронизация проекта
- **Канонический журнал — на сервере.** Writer записывает коммит в свой журнал (§6.4.1), затем отправляет его на сервер через `outbox`. Сервер принимает коммит только при совпадении `prev_chain` и текущей аренды (§12b.3) и отвечает подтверждением; запись в `outbox` удаляется после подтверждения. Повтор после обрыва безопасен: сервер проверяет `(device_id, rev, chain)`.
- **Цель задержки репликации:** p95 ≤ 2 с от commit до подтверждения сервера при работающей сети `[ЗАМЕР DN]`.
- **Остальные устройства** подписываются на проект (`project.sync`, §6.2) и получают патчи с ревизиями из канонического журнала. Undo-история принадлежит проекту, а не устройству, и переходит вместе с арендой.
- **Медиа** хранятся по содержимому (SHA-256, как blobs D7). Коммит может сослаться на файл до окончания его загрузки. Порядок загрузки: сначала preview-Opus и peaks (§12a.5), чтобы проект быстро открылся на другом устройстве, потом lossless. Загрузка докачивается после обрыва и проверяется хешем. Пока lossless не загружен, на других устройствах клип помечен «загружается с <устройство>».
- **Библиотека сэмплов и пресеты** — общие для учётной записи по тому же принципу. Пути локальной ФС в проект не попадают.

### 12b.3 Аренда writer'а и передача между устройствами
- Сервер хранит для проекта аренду: `writer_device_id`, `lease_epoch` (монотонный), срок. Writer продлевает аренду каждые 10 с, срок — 30 с.
- **Каждый коммит несёт `lease_epoch`.** Сервер отвергает коммит со старым epoch — это ограждение (fencing) от двух writer'ов одновременно.
- **Обычная передача** («Продолжить здесь»):
  1. новое устройство просит аренду;
  2. сервер просит текущего writer'а сдать её;
  3. writer завершает жест, дожидается подтверждения всех коммитов из `outbox` и освобождает аренду с `head_rev`;
  4. сервер выдаёт аренду с `lease_epoch + 1`;
  5. новый writer загружает проект на `head_rev`; старое устройство переходит в режим просмотра.

  Цель: передача ≤ 5 с p95 для проекта 32 трека, если медиа уже в кеше `[ЗАМЕР DN]`.
- **Writer недоступен** (ПК выключен, сеть пропала): после истечения срока сервер выдаёт аренду новому устройству с последней подтверждённой ревизии.
- **Коммиты, не дошедшие до сервера**, при возвращении старого устройства не теряются и не сливаются молча. Из них создаётся **конфликтная копия проекта** («Проект — копия с <устройство>, <дата>»), и пользователь сам решает, что оставить. Автоматическое слияние — исследование D8.
- **Работа без сети.** Desktop без аренды открывает проект только как копию. Desktop с действующей арендой при обрыве сети продолжает работу; если за время обрыва аренду забрало другое устройство, его новые коммиты становятся конфликтной копией по правилу выше.

### 12b.4 Связь с устройствами
- Desktop **не открывает входящих портов.** Он держит исходящее WSS-соединение к серверу. Сервер пересылает сообщения протокола v1 между браузером и writer'ом по `(principal, device_id, project_id)`.
- Протокол тот же (§6). В реестр (§6.3) добавляются команды `device.list`, `device.revoke`, `project.lease.acquire` / `release`, `playback.target.select`, `stream.start` / `stop`. Роли проверяются дважды: на сервере и на устройстве.
- Цель RTT команды браузер → сервер → домашний ПК: p95 ≤ 150 мс при сетевой задержке до сервера ≤ 50 мс с обеих сторон `[ЗАМЕР DN]`. Превью жестов на фронтенде (§7.4) скрывает эту задержку.

### 12b.5 Звук с устройства в браузер
- Writer выводит master в поток **WebRTC, Opus 48 кГц stereo, 128–256 кбит/с**. Транспорт, позиция и метры идут по существующему каналу телеметрии через сервер.
- Цель задержки «Play в браузере → звук» и «звук на ПК → в наушниках» ≤ 300 мс p95 `[ЗАМЕР DN]`. Этого достаточно для аранжировки и сведения, но мало для игры на MIDI-клавиатуре. Для игры пользователь переключается на «Этот браузер» или на desktop.
- Если сеть не пропускает UDP (корпоративная), используется запасной путь TURN поверх TCP/TLS 443 с большей задержкой. Его стоимость — трафик сервера (§16).
- Окна сторонних плагинов через браузер не показываются. Вместо них — автоматический редактор параметров (D4, DF1).

### 12b.6 Помощь браузеру
Если звук считается «в этом браузере», а writer — desktop, writer в фоне замораживает дорожки со сторонними плагинами по `FreezeManifestV1` (§7.5) и выкладывает результат. Браузер играет проект целиком, без потока и почти без задержки. Устаревший freeze помечается `needs_freeze` (§12a.7) и обновляется после паузы в правках этой дорожки (по умолчанию 10 с).

### 12b.7 Безопасность
- **Регистрация устройства:** вход через OIDC в системном браузере (authorization code + PKCE, loopback redirect). Устройство получает свой ключ (Ed25519); закрытый ключ хранится в DPAPI текущего пользователя Windows. Отозванное устройство теряет доступ не позже 60 с.
- **Удалённый доступ к приложению, а не к ПК (решение владельца 2026-12-11).** Удалённо управляется только наше приложение и только командами протокола v1 из реестра (§6.3), помеченными в реестре `remote_allowed`. Никакого доступа к рабочему столу, экрану, командной строке, файлам и другим программам нет. Любая команда вне списка отвергается движком с `E_FORBIDDEN`, даже если сервер её пропустил.
- **Включение:** отдельная настройка «Разрешить работу с этим ПК из других устройств», **по умолчанию выключена**; при первом подключении нового устройства desktop показывает запрос. Индикатор «Подключено удалённо: <устройство>» виден всегда, пока сессия идёт.
- **Удалённо можно:** правки проекта, транспорт, задания, выбор «где звучит», добавление в проект **уже установленных** плагинов и смена их параметров через автоматический редактор.
- **Удалённо нельзя:** выбирать файлы на диске ПК, сканировать и устанавливать плагины, открывать окна плагинов, менять аудиоустройство и настройки приложения, запускать что-либо вне приложения.
- **Остаточный риск:** установленные сторонние плагины — чужой машинный код, и удалённая правка может добавить такой плагин в проект. Защита: только плагины из списка просканированных на этом ПК, падение плагина изолировано (§9a.8).
- **Сервер видит проект** (он хранит канонический журнал и медиа), поэтому сквозного шифрования нет. Изоляция tenant — по §12.

### 12b.8 Питание и фоновая работа
Пока идёт задание или удалённая сессия, desktop не даёт системе уснуть (`SetThreadExecutionState`), если это разрешено в настройках. Сворачивание в трей не останавливает движок. Если ПК всё же уснул, устройство показывается как «не в сети», а аренда истекает по §12b.3.

### 12b.9 Компромиссы режима
1. Править проект одновременно может одно устройство; остальные смотрят (до D8).
2. Звук с удалённого ПК — с задержкой до ~0,3 с; для игры — локальный режим.
3. Сторонние плагины звучат только на своём ПК; на других устройствах — freeze.
4. Домашний ПК должен быть включён и в сети; иначе остаются браузер и сервер.
5. Первая загрузка медиа зависит от скорости отдачи домашнего интернета.
6. Правки без сети на устройстве без аренды — только в копии.
7. Сервер платит за хранение, ИИ и трафик TURN — нужны квоты (§12) и, возможно, платный тариф.

---

## 13. Продуктовые решения

**Значения по умолчанию ниже — не ответы владельца.** Они действуют до ответа и помечаются в отчётах как допущения.

1. **Первый публичный релиз:** локальная Windows x64 DAW после D5 → D6 → WASM-плеер (DW) → отдельный серверный релиз D7 → режим Connect (DN).
2. **Эталонное железо (решение владельца 2026-12-11):** основной ПК владельца + **Focusrite Scarlett Solo 3-го поколения** с драйвером Focusrite ASIO. Обещание ≤ 10 мс публикуется только для этой пары драйвер/устройство (§14).
3. **Объём первого релиза:** comping, MIDI learn и горячие клавиши — да. Также: встроенные эффекты волн 0 и 1 (§9b.2, ~27 эффектов), модуляция и макросы (DM), пошаговый секвенсор и паттерны, инструменты piano roll, редактирование аудио, браузер сэмплов (§10.4, §9b.6), MCU и профили контроллеров (DC), экспорт MP3/OGG/Opus/FLAC. После релиза: эффекты волны 2 и контейнеры (DF2), live-режим (DL), синтезатор (DS). Realtime warp — после замера D6 (§9b.5).
4. **Сервер и плагины:** в браузере играют встроенные FX и freeze-аудио; на сервере плагины только из allowlist и только для офлайн-freeze/экспорта; пользовательские VST3/CLAP — в desktop-приложении, перенос в браузер — через freeze (D6).
5. **Проект через год после обновления коммерческого плагина (подтверждено владельцем 2026-12-11):** сохраняются исходный state и версия; открывается копия; гарантия точного звучания — для сохранённого аудио (freeze) и проверенных версий DSP. Влияет на формат проекта уже в D0.
6. **Доступность платного сервиса:** падение процесса — 0 потерянных подтверждённых правок; потеря узла — RPO 5 мин, RTO 4 ч, проверяется восстановлением на чистой машине.
7. **Очередь ИИ в платном режиме:** для 5-минутного трека публикуются отдельно p95 ожидания и p95 обработки на названной модели; целевое время ожидания определяет, нужна ли вторая GPU.
8. **Финальное решение о мастере в браузере:** да — через прослушивание lossless серверного bounce выбранной ревизии (не 32 lossless-потока в реальном времени).
9. **Частичная смесь без freeze:** да — после явного выбора, со списком неслышимых дорожек; полный экспорт по умолчанию останавливается.
10. **Автономное прослушивание после выхода из учётной записи:** нет в D7. Кеш OPFS ускоряет только повторное открытие в авторизованной сессии.
11. **Библиотека сэмплов (решение владельца 2026-12-11):** сэмплы делает владелец сам — права принадлежат ему. Лицензия пака (§9b.6): разрешено использовать в любой музыке, в том числе коммерческой, без указания автора; запрещено распространять сами сэмплы как сэмплы или пак. Текст лицензии лежит в каждом паке. Оборудование для DC (контроллер с Mackie Control, пэд-контроллер) владелец ищет; до его появления hardware-тесты DC — **не проверено**, приёмка DC ждёт стенда.
12. **Платформы и форматы:** macOS — нет до появления стенда для тестов; VST2 — нет (§1); производственный CLAP — после R4, этап DCL (решение владельца 2026-12-11).
13. **Выгрузка на стриминговые сервисы:** не в плане; требует договора с дистрибьютором — отдельное решение после D7.
14. **Темы оформления (решение владельца 2026-12-11):** светлая и тёмная, акцентный цвет, **пользовательские темы из файла** и **масштаб интерфейса** — в первом релизе (§10.7, D1).
15. **Референсы эффектов:** функциональный референс — Kilohearts (§9b.1); синтезатор — Phase Plant как референс функций (§9b.4). Внешний вид и названия — свои.
16. **Режим Connect (решение владельца 2026-12-11):** да, по §12b, после D7. Сервер — **только наш сервис**, self-hosted версия не поставляется (решение владельца 2026-12-11; исходники сервера всё равно раздаются по AGPL, §2). Открытые вопросы: (б) тарифы на хранение, ИИ и TURN-трафик; (в) удалённый доступ к приложению по умолчанию **выключен**, при первом подключении нового устройства — запрос на ПК (решение владельца 2026-12-11). Решено: удалённо управляется только приложение, а не ПК (§12b.7). Объём удалённого доступа — **задания и правка**: постановка заданий на ПК, правка проекта с установленными плагинами через автоматический редактор и звук потоком с ПК (§12b.1, §12b.5); этап DN остаётся в оценке 20–34 (решение владельца 2026-12-11).
17. **Ableton Link** (синхронизация темпа с другими приложениями; в Tracktion есть `playback/tracktion_AbletonLink.cpp`): открытый вопрос. По умолчанию — не в первом релизе. Перед включением проверить лицензию библиотеки Link на совместимость с AGPL.
18. **Телеметрия и cookies (решение владельца 2026-12-11):** в ранних релизах не собираются. Позже — для развития продукта и монетизации, по правилам:
    - **только с явного согласия**: в desktop — выключено, пока пользователь не согласился (opt-in); на сайте — баннер, где отказ так же прост, как согласие; без согласия работают только необходимые cookies (вход, сессия, CSRF);
    - **минимум данных:** события использования функций, версии, сбои; без содержимого проектов, имён файлов, аудио и текста;
    - **своя аналитика** на нашем сервере (§12), без сторонних рекламных трекеров; данные не продаются;
    - политика конфиденциальности и соответствие законам о персональных данных стран, где есть пользователи (например, GDPR и ePrivacy в ЕС) — до включения; список собираемых событий публикуется, код отправки открыт (AGPL);
    - основная монетизация — платные функции сервиса: хранение, ИИ на серверных GPU, Connect (§12b), а не данные пользователей.
19. **Команда (решение владельца 2026-12-11):** один разработчик. Порядок этапов и поэтапные релизы R1–R4 (подтверждены владельцем) — §15.

---

## 14. Стенд, замеры, наблюдаемость

**Стенд (до D0):**
- **Focusrite Scarlett Solo 3-го поколения** (решение владельца): родной ASIO, direct monitoring; входы — микрофонный XLR и инструментальный/линейный 6,3 мм, выходы — 2 линейных RCA и наушники;
- кабель для петли: RCA line out → инструментальный вход 6,3 мм; gain входа минимальный, чтобы не было перегруза, уровень калибруется один раз и записывается;
- ограничение стенда: один линейный вход, поэтому тесты, которым нужны ≥ 2 входа одновременно (стерео-запись с линии, многоканальная запись), идут на виртуальном устройстве, а на железе — **не проверено**, пока не появится интерфейс с двумя линейными входами;
- проводные наушники;
- MIDI-клавиатура с velocity, педалью sustain и регуляторами; на время проверки MPE — настоящий MPE-контроллер;
- для замера MIDI→DAC: общий внешний отсчёт начала MIDI-сообщения и аналогового выхода (например, MIDI-to-audio преобразователь импульса в линейный вход той же карты или двухканальный осциллограф).

До первого замера записываются CPU, режим питания, устройство, драйвер, сборка Windows, sample rate и размер буфера.

**До хранения пользовательских проектов:** NVMe и отдельное хранилище копий с историей версий; критерий — восстановление целой сессии на чистую машину.

**До публичной беты:** второй Windows-ПК со встроенным звуком, браузер через Wi-Fi, телефон через мобильную сеть.

**Объёмы:** час стерео 48 кГц / 24 bit = 1 036 800 000 B; исходник + 6 стемов = 7 257 600 000 B; 32 стереодорожки = 9 216 000 B/с. Медиафайл хранится один раз и неизменно.

**Смешанный прогон перед закупкой серверного железа:** открытые сессии (правки без звука), параллельные офлайн-экспорт, freeze, генерация preview и разделение 5-минутного трека; 1, 2, 4, 8 пользователей. Записать время заданий и ожидания в очереди, пик RAM/VRAM (PyTorch + память процесса), p99 commit, задержку диска, исходящий трафик preview.

**Браузерный стенд (DW):** проект 32 stereo-дорожки × 5 мин со встроенными FX на 3 машинах (основной ПК, второй ПК со встроенным звуком, ноутбук на батарее) в Chrome, Edge, Firefox. Публикуется **manifest нагрузки**: частота проекта и контекста, число одновременно активных клипов, цепи FX, oversampling, PDC. Записываются:
- недостающие frames, число эпизодов `buffering`, max и p99 времени `process` относительно `N / contextRate` (p99 сам по себе ноль пропусков не доказывает: за 10 мин при `N` = 128 это 225 000 вызовов);
- **внешняя запись** тестового сигнала с выхода (пустое кольцо не исключает пропуск после worklet);
- память вкладки, точные builds браузеров, режим питания;
- foreground, 10 мин в фоне, 10 мин на батарее отдельно; 5-минутный проект — два прохода по loop.

**Серверная сессия (D7):** RSS пустой и полной сессии, CPU в простое, холодное восстановление, максимальное число одновременно открытых Edit.

**GPU:** три самых тяжёлых модели каталога, один 5-минутный трек с реальными segment/overlap/precision, по одному и по два задания.

### 14.0 Инфраструктура разработки (решение владельца 2026-12-11)
- **Удалённый ПК с RTX 3090 (24 ГБ)** — сервер языковой модели для ИИ-агентов. Модель отдаётся по OpenAI-совместимому API (llama.cpp server, vLLM или Ollama) только внутри частной сети (WireGuard или Tailscale), без доступа из интернета.
- **Агент** работает в изолированной среде (виртуальная машина или контейнер) с копией репозитория: без доступа к ключам подписи, токенам GitHub с правом записи в защищённые ветки и личным файлам. Пушит только в свои ветки `agent/**`; merge в `develop` делает владелец после зелёных проверок (§8.1, §8.2, §10.9) и ревью сильной моделью.
- **Основной ПК (локальная видеокарта)** — тесты `real_cuda`, ночные GPU-прогоны, стенд §14 (ASIO, петля, контроллеры) и self-hosted раннер §8. Языковая модель на нём не работает, поэтому GPU-тесты не конкурируют с агентом.
- **Вторая видеокарта на удалённом ПК** — по желанию: позволит держать модель-ревьюер локально или запускать модель покрупнее. Решение — после замера качества на первых задачах.
- **Метрики первых задач** (D0 и первые 2 эффекта DF1): время от задачи до merge, доля ревью, вернувших задачу, часы владельца на задачу. По ним пересчитывается календарь §15.

### 14.1 Наблюдаемость
- Логи local: `%LOCALAPPDATA%/BSRStudio/logs/`, отдельные JSONL для host, engine, scanner; ротация 5 файлов × 10 MiB на процесс.
- Поля: `utc, level, build_id, process, engine_epoch, cmd_id?, job_id?, event_code, duration_us?`. По умолчанию INFO; DEBUG — на 30 минут по действию пользователя.
- RT-код пишет только счётчики и предвыделенные записи, которые читаются вне callback.
- Не логируются: bootstrap-секреты, ticket, cookie, содержимое plugin state, медиа, полные клиентские пути.
- Windows minidump сохраняется локально; символы индексируются по build ID; отправка — только после отдельного согласия с показом размера и адресата.
- Метрики D7: p50/p95/p99 commit, длительность и ожидание офлайн-заданий по типам, глубина GPU-очереди, пик VRAM, трафик preview, отказы по квотам, время восстановления сессии. Underrun и p99 `process` WASM-плеера показываются в UI самого клиента и на сервер не отправляются. UUID в labels метрик не попадают.
- Плеер (локально, в отладочном отчёте): `graph_rev`, `transport_generation`, недостающие frames, эпизоды `buffering`, профиль декодера (WebCodecs / WASM / lossless), режим прослушивания.

### 14.2 Фикстуры и CI
- `tests/fixtures/daw/`: синтетические импульсы, stereo/mono, неудобное отношение частот, legacy-проекты A/B, проекты миграций, ожидаемые позиции и PCM digests.
- `native/tests/plugins/`: свои CLAP и VST3 с одним проверяемым DSP, event recorder, aux in/out, переключаемой latency и режимами отказа.
- `tests/fixtures/daw/integration96`: главная фикстура §0 (96 кГц, многовыходной инструмент, sidechain, freeze).
- Потолки времени быстрых меток D0…D8 и DW: 20 / 25 / 30 / 20 / 35 / 20 / 30 / 35 / 15 мин, DW — 25 мин (headless Chromium); DF1, DF2 — по 30 мин (native и WASM-фикстуры всех эффектов волны), DM, DC, DL — по 15 мин, DCL — 20 мин, DN — 25 мин (сетевые сценарии с эмуляцией обрывов); фронтенд `pnpm check:full` — 10 мин на каждый push; C++ `check-full` — 45 мин (§8.1); Python `full` — 15 мин (§8.2); ночной фаззинг и мутации — отдельная метка, 90 мин; hardware, большой ИИ-бенчмарк и сетевой soak — отдельные метки с потолком 90 мин. Уточняются по первому полному прогону.

---

## 15. Этапы

**Приёмка этапа:** `ctest --test-dir build -C Release -L '^<STAGE>$' --no-tests=error --output-on-failure`, где CI подставляет имя этапа из manifest (`D0`…`D8`, `DW`, `DF1`, `DF2`, `DM`, `DC`, `DL`, `DS`, `DN`, `DCL`). CI дополнительно сверяет список обязательных имён тестов этапа с manifest — пустая или неполная метка не даёт зелёной приёмки. Пропуск hardware-теста имеет статус «не проверено», а не «пройдено». Для D0 также `python -m pytest -q`.

**Оценки** — человеко-недели одного опытного разработчика, с интеграцией, тестами и исправлениями. Приведены две: ревью 1 и ревью 2. **Для планирования берём ревью 2**, кроме DW и D7 — для них оценка ревью 3 (покрывает состав v4).

| Этап | Цель и состав | Проверяемая приёмка | Зависит от | Ревью 1 | **Ревью 2** |
|---|---|---|---|---|---|
| **D0** | Пины, Hello-Edit, A/B на движке, протокол v1 + реестр, журнал и ограждение движка, WS + bootstrap, перевод всех экранов **на TypeScript + React (§10.2) с системой проверок §10.9**, системы проверок C++ (§8.1) и Python (§8.2), программный save/open минимального A/B-проекта, пробы двух plugin ABI, схема endpoint/шин | Контрольные точки B1–B5 (§0). Восстановление ≤ 5 с p95 (§6.6). Бюджеты §6.5. Без exe Model Hub / Lab / Bench работают. `pnpm check:full` зелёный в CI; все защищённые пути и запреты §10.9 срабатывают на тестовых нарушениях (намеренно сломанная ветка: `any`, `.skip`, правка скриншота, новая зависимость — каждая блокируется). То же для C++ (§8.1): намеренные аллокация в `process`, гонка данных, выход за буфер, ослабленный допуск golden и голый `NOLINT` ловятся соответственно `-Wfunction-effects`/RTSan, TSan, ASan, защитой путей и clang-tidy. Для Python (§8.2): `time.sleep` в `async def`, забытый `await`, `sqlite3` вне журнала, путь с `..` и новый `# type: ignore` ловятся ruff, pytest `-W error`, import-linter, тестами безопасности и подсчётом подавлений | — | 6–10 | **15–26** *(9–15 + 3–5 за перенос фронтенда и §10.9 + 2–4 за §8.1 + 1–2 за §8.2)* |
| **D1** | Аудиотаймлайн: треки, клипы (move/trim/split/fade/gain), транспорт, луп, метроном, темп/размер, сетка; импорт, peak cache, клавиши, пользовательский Save/Open, ИИ-импорт, офлайн-экспорт; **браузер сэмплов (§9b.6), реверс/нормализация/нарезка по транзиентам в клипы (§10.4), экспорт WAV/AIFF/FLAC/MP3/OGG/Opus с пресетами громкости (§9.2), темы и масштаб интерфейса (§10.7), доступность, локализация, состояние рабочего места, шаблоны, индикатор нагрузки (§10.8)** | Недеструктивная операция создаёт новый asset, undo возвращает прежний, исходный файл не меняется. Пресет −14 LUFS: результат −14 ± 0,4 LU. Темы и масштаб — приёмка §10.7. Все экраны DAW проходятся с клавиатуры без мыши; автоматическая проверка доступности (axe-core) без ошибок уровня critical; строки без перевода — провал CI. Открытие проекта 32 × 5 мин ≤ 3 с до первого звука `[ЗАМЕР D1]`. Повреждённый `ui_state.json` не мешает открыть проект. 32 stereo × 5 мин, WAV 48 кГц/24 bit, буфер 256: 0 xrun на стенде (если драйвер даёт счётчик). Split на заданном frame без пропуска/дублирования, PCM до и после совпадает. 50 undo/redo. 20 обрывов сохранения и отказ записи → целое поколение. WAV/FLAC по декодированному PCM; MP3 — длительность с encoder delay и численный допуск. Релизный профиль: 60 мин со сменой фокуса, загрузкой peaks и параллельным экспортом | D0 | 8–14 | **18–30** *(10–17 + 3,5–5,5 за сэмплы, аудиоправку, форматы + 1–2 за темы и масштаб + 3–5 за §10.8)* |
| **D2** | Шины, группы, посылы, sidechain (встроенный компрессор), PDC, автоматизация, встроенные FX (порт мастеринга) в `bsr_dsp_core` §9a.6, LUFS/TP, экспорт стемов §9.2, DAWproject | 4 PDC-фикстуры (0/17/128/511 frames, sidechain и параллельный return): ±1 frame. Линейный DSP: residual ≤ −90 dBFS; нелинейный — опубликованные допуски; loudness ≤ 0,4 LU; overshoot ≤ 0,1 dBTP. Импульс автоматизации на заданном frame. Сценарий sidechain «создать → услышать → сохранить → экспортировать». **Обязательный профиль DAWproject:** один темп, один размер, аудиоклипы, MIDI-ноты, громкость и пан треков — импорт и round-trip ±1 tick без предупреждений. Остальное (несколько темпов и др.) — round-trip или точное предупреждение до импорта; текущий импортёр Tracktion игнорирует `isBeats` ([DAWprojectImport.cpp:984](../vendor/tracktion/repo/modules/tracktion_engine/project/dawproject/tracktion_DAWprojectImport.cpp)) | D1 | 10–18 | **13–23** |
| **D3** | Piano roll, сэмплер (из стемов) и простой синт, CC, expression, квантизация, MIDI learn с сохранением назначений, SMF import/export; **пошаговый секвенсор и паттерны, инструменты piano roll, арпеджиатор, нарезка в сэмплер (§10.4)** | Паттерн из 16 шагов на 4 экземплярах: события на ожидаемых ticks ±0, правка паттерна меняет все экземпляры, «сделать уникальным» — только один. Humanize с фиксированным seed воспроизводим. Арпеджиатор на блоке 128 — offset событий совпадает с эталоном. Две ноты одной высоты и канала завершаются независимо по ID. Offset 0, 37, 127 при блоке 128. SMF round-trip поддерживаемого подмножества ±1 tick, потери перечислены. **MIDI→DAC**: 100 импульсов с общим внешним отсчётом (§14), p95 ≤ 10 мс на заявленном стенде или публикуется достигнутое | D0 event bridge, D1 time map | 7–12 | **18–30** *(9–15 + 8,5–15 за секвенсор, паттерны, инструменты piano roll, слайсер)* |
| **D4** | Производственный VST3 (CLAP — этап DCL), сканер, generic и native GUI, state, пресеты, версии §9a.9, MIDI-FX, multi-out, safe mode | VST3: lifecycle, stopped flush, dynamic latency, смена шин, resize, восстановление state, offset 37. Скан 32-bit, зависающего, многоклассового и исправного bundle проходит до конца. Падение при воспроизведении → safe mode. Тестовый DSP в оболочке VST3 против встроенного: residual ≤ −100 dBFS. Multi-out 440/880 Гц. Sidechain и multi-out внешних VST3. Сторонние плагины — interop smoke | D0, D2 PDC, D3 события | 12–22 | **13–25** *(16–30 без производственного CLAP)* |
| **D5** | Запись, punch, count-in, лупинг-тейки, comping, смена устройства, ASIO | **Audio RTL**: цифровая петля, 100 импульсов, ±1 frame после компенсации; физическая петля line out → line in измеряется отдельно, калибровка хранится для пары вход/выход. Punch и границы take совпадают с диапазоном. Потеря устройства и заполнение диска сохраняют доступную часть take, файл перечитывается. 20 смен устройства без зависания | D1, D2 PDC, стенд | 6–11 | **8–14** |
| **DF1** | Встроенные эффекты волны 1 — 20 штук (§9b.2) в `bsr_dsp_core`: карточки, golden-фикстуры, автоматический редактор параметров, собственные дисплеи фильтра/дилея/ревербератора; пресеты встроенных устройств и браузер пресетов (§10.8) | Для каждого эффекта: golden-фикстуры, автоматизация каждого параметра на границе блока без щелчков (скачок ≤ −60 dBFS на синусе), `latency_frames` совпадает с измеренной по импульсу, tail объявлен и не обрезается при экспорте, NaN/Inf — провал. Native ↔ WASM ≤ −120 dBFS на контролируемых фикстурах. CPU на экземпляр опубликован. Пресет сохраняется и загружается без изменения звука (residual 0); пресет с неизвестным параметром загружается с предупреждением | D2 (контракт ядра §9a.6, PDC); S2 (lock emsdk) | — | **16–31** *(15–29 + 1–2 за пресеты)* |
| **DM** | Модуляция: LFO, огибающая, random, sample & hold, audio follower, MIDI-источники, 8 макросов, ModRoute (§9b.7) | LFO синхро с темпом на 3 сменах темпа совпадает с аналитической фазой ±1 frame. Рендер дважды и freeze дают одинаковый PCM при одном seed. Модуляция параметра встроенного FX — с точностью до сэмпла; для VST3 модулированное значение доходит до тестового плагина как глобальный параметр (trace §9a.3); CLAP `param_mod` — в приёмке DCL | D2, DF1 (цели модуляции) | — | **6–10** |
| **DC** | MIDI-контроллеры: Mackie Control, 2 профиля устройств, обратная связь, макросы и плагин в фокусе (§10.5) | MCU: 8 фейдеров, pan, mute/solo/arm, банки, транспорт, текст дисплея на стенде; движение фейдера = одна запись undo; отключение и подключение устройства без перезапуска. Профили распознаются по SysEx Identity | D3 (MIDI learn), D4 (плагин в фокусе), DM (макросы), стенд с контроллером | — | **4–7** |
| **DF2** *(после первого релиза)* | Эффекты волны 2 — 18 штук, многополосный и параллельный контейнеры, коррекция высоты (§9b.2, §9b.5) | Критерии DF1 для каждого эффекта. Многополосный контейнер: сумма полос при пустых цепочках = вход (Linkwitz–Riley, отклонение АЧХ ≤ 0,1 dB). Свёртка: совпадение с прямой свёрткой ≤ −100 dBFS. Коррекция высоты на монофоническом корпусе: отклонение от ноты ≤ 5 центов | DF1, DM | — | **20–35** |
| **DL** *(после первого релиза)* | Live-режим: сцены, слоты, квантованный запуск, запись в слот и в аранжировку (§10.6) | Запуск с квантованием 1 такт: старт на границе ±0 frames при 3 темпах. Запись сессии в аранжировку — одна транзакция, undo возвращает прежнее состояние | D3, D5, DC | — | **6–10** |
| **DS** *(будущее)* | Синтезатор по функциональному референсу Phase Plant (§9b.4) | Отдельный spike: качество, CPU, сборка Emscripten, лицензии модулей; приёмка — после spike | DF2, DM | — | **16–30** *(оценка до spike)* |
| **DCL** *(после R4)* | Производственный CLAP-хост на `clap` SDK (§9a): сканер в изолированном процессе, lifecycle, state и state-context, пресеты, GUI embedded/floating, timer и thread check, thread pool, latency и tail, note expressions и `param_mod`, multi-out, sidechain | Критерии D4 для CLAP: lifecycle, stopped flush, dynamic latency, смена шин, resize, восстановление state, offset 37; скан зависающего и многоклассового bundle; падение → safe mode. Один тестовый DSP в оболочках VST3 и CLAP: residual ≤ −100 dBFS. `param_mod` и note expression доходят до тестового плагина с точностью до сэмпла (trace §9a.3). Interop smoke со сторонними CLAP | D4, проба B4 | — | **5–9** |
| **D6** | ИИ-ремикс, stem-aware мастеринг, Auto-Suggest, темп/тональность → tempo map, render-to-new-clip, freeze/bounce по `FreezeManifestV1` и `render_key` (§7.5), включая многовыходные границы, офлайн-stretch с warp-маркерами | Повторный ответ worker с тем же job ID → один комплект. Отмена, перемещение источника, смена source range, нехватка места, перезапуск → ожидаемые статусы (§10.3). Undo импорта одной операцией. Freeze → unfreeze восстанавливает state и маршрутизацию. Freeze-артефакт открывается без исходных плагинов. B6: main 440 Гц и aux 880 Гц в разных returns и pre-fader sidechain сохраняются после подмены | D1, D2, D4 | 5–10 | **9–17** |
| **DW** | WASM-плеер: `bsr_dsp_core` → Emscripten, AudioWorklet на частоте проекта, планировщик клипов, `opus48-v1` и lossless, OPFS-кеш, смена графа по rev, подмена freeze, UI неслышимых дорожек (§12a) | **Spike S1–S7 (§15.2)** — в D0, с решениями стоп/продолжать. **Приёмка:** B7–B9. Native ↔ WASM до SRC на контролируемых фикстурах ≤ −120 dBFS. Lossless: 0 потерянных и 0 повторённых frames; Opus — по §12a.5. 32 stereo × 5 мин: 0 недостающих frames за 10 мин на основном ПК в Chrome, Edge, Firefox **по внешней записи**, отчёт по остальным машинам. Первый звук от Play после `resume()` ≤ 2 с из кеша и ≤ 5 с из сети 25 Мбит/с (подготовленный Opus; авторизация, загрузка WASM и генерация preview — отдельные таймеры). Gain/fader на подготовленном PCM: `input event → изменённый PCM на выходе графа` ≤ 100 мс; структурная правка и cache miss — отдельный статус. Устаревший freeze → `needs_freeze` | Spike — нет; W11–W14 — D2; W17 — D6 | — | **16–28** *(ревью 3; v3.1 давал 8–14)* |
| **D7** | Изолированный сервис: сессии без звука, офлайн-очередь, квоты, upload, preview-задания, раздача исходников (§12) | Две сессии с одинаковыми именами медиа не видят объекты друг друга по WS, HTTP, preview, скачиванию, дедупликации. Простаивающая сессия выгружается и восстанавливается до той же `head_rev`. Квоты и source-архив проверены на опубликованной сборке. Экспорт на сервере совпадает с локальным офлайн-рендером той же ревизии (residual ≤ −100 dBFS для встроенных FX). B10: экспорт с desktop-only плагином из lossless freeze. Выгрузка во время `apply` не теряет правку. Квоты и резерв задания освобождаются при отмене. B2 на Linux IPC | D0, D1, D4 allowlist, D6; очередь, квоты и изоляция — до DW; релиз — после совместного прогона с DW | 10–18 | **14–26** *(ревью 3: Linux IPC, жизненный цикл writer, резервы, pinning ревизий, подмена freeze при экспорте)* |
| **DN** *(после D7)* | Режим Connect (§12b): регистрация устройств, ретрансляция протокола через сервер, репликация журнала, аренда writer'а и передача, медиа по содержимому с докачкой, поток звука WebRTC с TURN/443, помощь браузеру freeze, удалённые задания, защита от сна | **Передача:** writer A → B на той же `head_rev`, 0 потерянных и 0 повторённых коммитов, A в просмотре ≤ 2 с. **Разрыв:** сеть A обрезана → по истечении аренды writer B; коммит A со старым `lease_epoch` отвергнут; при возвращении A — конфликтная копия с его неподтверждёнными коммитами, данные целы. **Репликация:** 1000 коммитов со случайными обрывами (фиксированный seed) → цепочка сервера = цепочка устройства. **Медиа:** 1 GiB с 10 обрывами докачивается, хеш совпадает. Все клиенты закрыты → задание завершается, результат виден на другом устройстве. Отозванное устройство отключено ≤ 60 с; удалённая команда к ПК без разрешения → `E_FORBIDDEN`; путь вне проекта отвергнут. Сеть без UDP → звук через TURN/443. Цели RTT ≤ 150 мс, звук ≤ 300 мс, передача ≤ 5 с — замер на стенде с эмуляцией сети | D7 (учётные записи, хранение, изоляция), D6 (freeze), DW (браузерный плеер), D4 (автоматический редактор плагинов) | — | **20–34** *(предварительно: синхронизация и аренда 9–15, связь и регистрация 4–7, поток звука 3–5, помощь браузеру и задания 4–7)* |
| **D8** | Исследование: совместное редактирование | Collaboration: 2 клиента, 1000 конфликтующих операций с фиксированным seed → совпадающий snapshot или воспроизводимый список отвергнутых правок | D7 | 3–6 | **2–4** |

**Итого:**
- **до первого публичного релиза** (D0–D5, DF1, DM, DC): **111–196 человеко-недель**;
- **до D7 включительно** (плюс D6, DW, D7): **150–267** (без новых функций было 104–185 по ревью 3);
- **до Connect включительно** (плюс DN): **170–301**;
- **после релиза отдельно:** DCL (CLAP) 5–9, DF2 20–35, DL 6–10, DS 16–30 (до spike).

Это трудоёмкость, а не календарный срок команды. Production collaboration (одновременная правка) и серверный OOP-hosting не входят. Оценки D1, D3, DF1, DM, DC, DF2, DL, DS — предварительные (ревью 4 + каталог §9b), уточняются по первым двум эффектам DF1 и по первому паттерну D3.

**Команда — один разработчик (решение владельца 2026-12-11).** Этапы идут последовательно: D0 → D1 → D2 → D3 → D4 → D5, эффекты DF1 — пачками по 4–6 между этапами, DM — после первых 5 эффектов DF1, DC — после D4. При ~46 рабочих неделях в году 111–196 человеко-недель — это **29–51 месяц** до полного первого релиза, поэтому выпуск идёт **поэтапными релизами** R1 → R2 → R3 → R4 в порядке ниже (подтверждено владельцем 2026-12-11):

| Релиз | Состав | Трудоёмкость | Нарастающим итогом |
|---|---|---|---|
| **R1 — ранний доступ** | D0–D2: таймлайн, ИИ-стемы на таймлайне, сведение с шинами и автоматизацией, эффекты волны 0, экспорт, темы | 46–79 | 12–21 мес. |
| **R2** | D3 (MIDI, piano roll, паттерны, сэмплер, простой синт) + первые ~8 эффектов DF1 | 24–42 | 18–32 мес. |
| **R3** | D4 (сторонние VST3) + D5 (запись, comping, ASIO) | 21–39 | 24–42 мес. |
| **R4 — полный первый релиз** | остальные эффекты DF1, DM, DC | 20–36 | 29–51 мес. |

Календарь — моя оценка, а не замер. Каждый релиз — законченный продукт со своей приёмкой; форматы проекта и протокол не меняются между релизами (журнал, §7, события B4, PDC закладываются в D0–D2). Сократить срок без переделки архитектуры можно отложенными пунктами из ревью 4 §9.2 (−9…−16 недель). D6, DW, D7 и DN (59–105 человеко-недель) при одном разработчике — ещё ~15–27 месяцев после R4.

### 15.1 Пошаговый план D0
Имена файлов и тестов — предлагаемые. Все задачи с меткой `D0`, железные — ещё `hardware`.

| № | Дни | После | Артефакт | Готово, когда |
|---|---:|---|---|---|
| 1 | 1 | — | `native/DEPENDENCIES.md`, lock сабмодулей | SHA всего дерева совпадают с §8; один JUCE target |
| 2 | 2 | 1 | `native/CMakeLists.txt`, пресеты Windows/Linux | чистые Release/Debug на Windows, Linux compile, отчёт реальных версий заголовков (B1) |
| 3 | 2 | 2 | `engine_app`, `hello_edit` | Edit создан, импульс прошёл через hosted-драйвер без устройства, процесс штатно завершился; Linux run smoke |
| 4 | 1,5 | — | `tests/fixtures/daw/legacy`, `test_ab_baseline` | эталон numpy-кода снят, включая экспорт при включённых original и level match (§11.1) |
| 5 | 2 | — | `protocol/v1/registry.json`, таблица legacy API | каждый публичный вызов UI описан: args/result, роль, область, local-only или заменяющая команда |
| 6 | 2 | 5 | `protocol/v1/vectors`, тесты кодеков Python/JS/C++ | три реализации совпадают по digest, ошибкам, дубликатам ключей, граничным числам; оба обязательных vector §6.3.1 и byte-фикстура snapshot §6.2 воспроизводятся побайтно; int в поле `f64` принимается, float в `u53` → `E_SCHEMA` |
| 7 | 2 | 2, 6 | `EngineClient`, `engine/ipc`, `ipc_framing` | частичные чтения, EOF, wrong version, stale epoch, задержанный ответ покрыты |
| 8 | 2 | 3, 7 | `engine/ab_session`, `ab_mix_parity` | original/mix, solo/mute, master gain, attenuation совпадают с №4 |
| 9 | 2 | 8 | `ab_transport_export` | seek, loop, естественный конец, WAV-экспорт из original preview, закрытие сессии совпадают с эталоном (B5) |
| 10 | 2 | 5, 6 | `host/journal`, `journal_receipt` | DDL §6.4.1 создан, PRAGMA проверены; `COMMIT` раньше ACK; повтор и другое содержимое с тем же ID дают оговорённый исход; разрыв `chain` → `E_CORRUPT` |
| 11 | 2 | 8, 10 | `engine/checkpoint`, `restore_to_head` | новый epoch открывает checkpoint, применяет журнал, возвращает точный `head_rev` |
| 12 | 2 | 7, 11 | `test_commit_fault_matrix` | матрица B2 пройдена |
| 13 | 1,5 | 7 | native telemetry reader, `spsc_wrap` | полное кольцо, wrap, медленный reader, другой epoch, неподдержанный ABI → ожидаемые статусы |
| 14 | 2 | 5, 6 | local bootstrap + WS-клиент + mock | повторный ticket и устаревшая сессия отвергнуты; Model Hub открывается без движка |
| 15 | 2 | 14 | адаптеры local dialog / upload | импорт каждым путём, отмена, неверный hash, reconnect посередине; путь хоста по сети не передаётся |
| 16 | 2 | 14, 15 | перевод Model Hub и заданий | после reconnect через `host.sync` актуальные queue/download без Edit |
| 17 | 2 | 14, 15 | перевод Lab, Bench, Addons | выбор источника, отмена, результат, отказ по роли, отсутствие движка — поэкранно |
| 18 | 2 | 8, 9, 14 | перевод Mixer, интеграция shell | полный legacy-сценарий из UI, включая сохранение результата (B3) |
| 19 | 2 | 2, 3 | `native/tests/plugins/clap_probe` | плагин сам записал две ноты, разные ID, offset 37 |
| 20 | 3 | 2, 3 | `native/tests/plugins/vst3_probe` | сохранён trace callback VST3 с реальными `IEventList` и `IParameterChanges`; при провале B4-VST3 открыт |
| 21 | 2 | 19, 20 | `rich_event_schedule`, `test_two_edits` | одинаковые ноты, кусочный блок, seek, два параллельных Edit дают независимые trace; матрица потерь сохранена (B4) |
| 22 | 2 | 8, 13, 18 | `hardware_ab_smoke`, отчёт таймингов | WASAPI shared, выбранные block/rate, отсутствие и снятие устройства, физический выход проверены на стенде |
| 24 | 1 | 10, 12 | случаи `commit_fail_after_apply`, `enospc_commit`, `ioerr_commit_hidden_success`, `retry_while_write_blocked` в матрице B2 | живой движок опережает head → `ROLLBACK`, чтение receipt на новом соединении, ограждение, восстановление; повтор клиента при `write_blocked` не перезапускает движок |
| 25 | 1 | 6 | `protocol/events/v1` + JS-reader | native fixture читается JS и наоборот, отрицательные vectors отвергнуты |
| 26 | 1 | 14 | доверенный reconnect | новый bootstrap выдаётся только native-вызовом приложения; loopback-страница его не получает |
| 27 | 2 | 5 | черновики `FreezeManifestV1`, `PreviewManifestV1` (`status: draft`), фикстура `integration96` | черновые схемы и vectors опубликованы (заморозка — §0 «Порядок заморозки схем»); проект с tempo, sidechain и двумя output ports есть в фикстурах вместе с native-эталоном PCM |
| 23 | 2 | 12, 16–22, 24–27 | packaging/CI manifest, D0 release gate | установленная сборка проходит именованные тесты и `pytest`; опубликованы размер, времена восстановления и незакрытые capabilities |

Spike DW (S1–S7, §15.2) идёт параллельно задачам №1–23 и входит в оценку DW, а не D0.

Если №20 покажет, что нужен собственный полноценный VST3 process adapter, его реализация оценивается отдельно: 3-дневное исследование срок реализации не доказывает.

### 15.2 Пошаговый план DW
**Spike — первые 10 рабочих дней одного разработчика**, стартует в D0 на синтетической модели. Имена предлагаемые.

| № | Дни | После | Артефакт | Готово, когда |
|---|---:|---|---|---|
| S1 | 1 | — | `dw/fixture-v1` | проекты 44,1/48/96 кГц, импульс на стыке, 8/32 дорожки, sidechain, aux, короткий loop имеют native reference PCM |
| S2 | 2 | S1 | `dsp_core_probe`, lock emsdk | gain, фильтр, компрессор и lookahead — один код в native и WASM; опубликованы peak residual и первый расходящийся frame |
| S3 | 2 | S2 | `worklet_probe` | 8 дорожек 60 с в Chrome и Firefox; trace `N`, загрузки и недостающих frames; проба 32 дорожек с именованной цепью |
| S4 | 2 | S1 | `segment_probe` | непрерывный декод против 30 границ и 100 seek; pre-skip, последний неполный сегмент, 44,1/48/96 кГц, fallback |
| S5 | 1 | S3 | `transport_probe` | SAB и transfer-пути, seek при заполненной очереди; после смены поколения ни одного старого блока |
| S6 | 1 | S3–S5 | `browser_trace` | cold/warm start, буферизация, patch→PCM, фон и батарея с build браузера и машиной |
| S7 | 1 | S1–S6 | `DW-spike-decision` | по каждому критерию ниже принято решение; fixture, trace и команды воспроизведения сохранены |

**Решения по spike:**
- **Продолжать базовый профиль**, если 8 дорожек проходят 60 с в обоих браузерах, при seek нет старых блоков, lossless сохраняет сэмплы, проект 96 кГц работает при контексте другой частоты. Тест 32 дорожек задаёт следующую конфигурацию нагрузки.
- **Стоп Opus-профиля**, если длина или координата стыка ошибочна хотя бы раз. Повторить корпус через контролируемый WASM-декодер; при повторном провале — lossless-профиль и пересчёт сетевого SLO.
- **Стоп обещания 32 дорожек на этом устройстве**, если trace показывает пропуски на именованном графе. Сравнить prerender в worker и bounce неизменяемой ветви; повторить тест правки ≤ 100 мс на выбранном варианте.
- **Стоп заморозки общего ABI ядра**, если одинаковый PCM расходится до выходного SRC. Локализовать первое несовпадение по узлу, параметру и frame. Простой gain не закрывает компрессор и лимитер.
- **Стоп exact-прослушивания**, если браузеру недоступен lossless-источник или проверенный freeze нужного порта. Редактирование остаётся доступным.

**После spike** (каждая задача 0,5–3 дня; повторяемые — отдельно на FX, браузер или профиль):

| № | Дни | После | Артефакт | Приёмка |
|---|---:|---|---|---|
| W1 | 2 | S7 | `preview-manifest-v1` + vectors | JS и сервер совпадают по диапазонам и digest, включая последний короткий сегмент |
| W2 | 2 | S7 | `freeze-manifest-v1` + vectors | native и JS читают main/aux, pre/post tap, preroll, tail, compensated origin (B6) |
| W3 | 2 | W1 | `preview_packager` | идемпотентная публикация всего представления; отмена не оставляет видимого неполного manifest |
| W4 | 3 | W1, W3 | `decode_worker` | demux, Opus, trim, random seek проходят S4 во всех обязательных браузерах (B8) |
| W5 | 2 на профиль | W1 | `lossless_reader` | integer PCM и float32 freeze побайтно совпадают с декодированным эталоном |
| W6 | 2 | W3 | `segment_cache` | cold, warm, eviction, отказ квоты, приватный режим, смена principal — предсказуемо |
| W7 | 2 | S5 | `pcm_ring` | wrap u32, заполнение, голодание, seek при активном producer — под нагрузкой |
| W8 | 2 | S5 | `pcm_transfer` | лимит кредитов при зависшем consumer, буферы возвращаются, устаревший пакет не слышен |
| W9 | 3 | W7, W8 | `project_clock` | четыре частоты §7.1, ступени темпа, точная граница loop, непрерывный выходной SRC (B7) |
| W10 | 3 | W9 | `clip_scheduler` | split внутри fade, перекрывающиеся клипы и SRC сохраняют положение сэмпла |
| W11 | 3 | W9, D2 | `graph_compiler` | группы, посылы, aux, sidechain, `missing_port`; циклическая транзакция отвергнута |
| W12 | 2 | W11 | `automation_schedule` | ticks/frames, hold/linear, точка внутри блока и на соседних блоках совпадают с native |
| W13 | 2 на семейство FX | S2, D2 | `dsp_parity` | EQ, dynamics, saturation, imaging, limiter на одной последовательности событий и разных `N` |
| W14 | 3 | W11, W13 | `pdc_parity` | параллельные пути 0/17/128/511 frames, sidechain, dry/wet совпадают на импульсах |
| W15 | 3 | W10–W14 | `graph_swap` | 1000 последовательных правок применяются по rev, состояния незатронутых FX сохранены (B9) |
| W16 | 2 | W15 | `player_sync` | digest mismatch, `invalidate`, reconnect во время snapshot, старый целый граф играет до перехода |
| W17 | 3 | W2, W14, D6 | `freeze_substitution` | два независимых выхода, входящий и исходящий sidechain, unfreeze, устаревший результат |
| W18 | 2 | W16, W17 | `player_ui` | playhead, метры, `buffering`, частичная смесь, `needs_freeze`, отмена и ошибка задания видны |
| W19 | 2 | W4, W6, W18 | `remote_auth_smoke` | OIDC redirect, восстановление проекта, изолированный и fallback-профили, отказ доступа к сегменту |
| W20 | 2 на браузер | W15–W19 | `DW-browser-report` | Chrome, Edge, Firefox на матрице §14: пропуски, p99/max, память, режим питания, точные builds |
| W21 | 2 | W20 | `DW-release-manifest` | обязательные трассы и тесты в CI; hardware-пропуск — «не проверено» |

W1–W10 работают на синтетическом manifest параллельно D2/D6. D2 закрывает интеграцию реальных FX и PDC, D6 — реальный производитель freeze.

---

## 16. Риски

| Риск | Вероятность / ущерб | Ранний сигнал | План Б |
|---|---|---|---|
| JUCE/Tracktion теряют note ID или offset | высокая / смена ABI и формата D3–D4 | B4: offset 0 или слитые голоса | своё расписание событий §9a.3, прямой VST3-адаптер, неподтверждённые capabilities выключены |
| После ACK восстанавливается старая правка | средняя / потеря проекта | матрица B2 даёт меньшую ревизию | стоп записи, восстановление checkpoint + журнал, исправление границы commit до D1 |
| GC журнала делает резервное поколение непригодным | средняя / потеря проекта | восстановление из резервного pointer не доходит до head | удаление только до меньшей из ревизий двух поколений (§6.4.1) |
| Смесь поколений или обрезанный take | средняя / потеря записи | после `ENOSPC` manifest и файлы расходятся | предыдущее поколение, восстановление закрытой части take, staging сохраняется |
| Плагин вызывает цикл падений | высокая / проект не открыть | первый неожиданный выход при открытии или воспроизведении | safe mode по §9a.8 |
| Средний CPU низкий, но дедлайны пропускаются | высокая / щелчки | p99 callback близок к блоку | больший буфер, freeze, честный профиль нагрузки |
| Чужой файл в проекте или media request | средняя / утечка данных tenant | двухпользовательский тест видит чужой UUID, путь или blob | стоп remote rollout, приватные project roots, проверка владельца на каждой операции, включая staging и dedup |
| Hosted-плагин или модель без права на сервер | средняя / отключение сервиса | нет лицензии на binary или ревизию модели | исключить из allowlist |
| Обновление пинов или стороннего DSP меняет звук старых проектов | средняя / невоспроизводимые проекты | golden-фикстура меняет позиции, параметры или звук | удержать прошлую сборку, мигрировать копию, выпуск с отчётом совместимости; для плагинов — §9a.9 и freeze |
| D0 ломает диалоги и не-DAW экраны | высокая / регрессия продукта | WS smoke зелёный, а Bench/Lab/Model Hub не выбирают файл или не получают события | перевод по реестру с local-адаптером, старый путь отключается поэкранно, legacy-фикстуры |
| Сложность Tracktion и скудная документация | средняя / сдвиг сроков | Hello-Edit дольше 2 недель | исходники, тесты и примеры в `docs/vendor/tracktion/repo`, узкий срез |
| Расхождение DSP Python ↔ C++ | средняя / расхождение звука | фикстуры D2 расходятся | Python — эталон, общие тест-векторы, допуски по алгоритмам |
| Расхождение `bsr_dsp_core` native ↔ WASM | низкая / разный звук в браузере и экспорте | фикстура DW > −120 dBFS до SRC | эталонный профиль §9a.6 (свои `exp/pow`, явное обнуление денормалов, скалярный путь), общие vectors в CI обеих сборок |
| Браузер не держит 32 дорожки без underrun | средняя / remote непригоден на слабых машинах | недостающие frames или max `process` близко к `N / contextRate` на браузерном стенде | prerender в worker, офлайн-bounce неизменяемых подграфов с определёнными границами (§7.5; правка внутри инвалидирует bounce, UI предупреждает заранее), ограниченный профиль, предупреждение о мощности |
| Устаревший freeze не замечен | средняя / в браузере звучит старая версия дорожки | `render_key` не меняется при правке, влияющей на звук | состав ключа §7.5, тест «каждая влияющая на звук сущность меняет ключ, имя и цвет — нет» |
| Многовыходной freeze теряет маршрут | высокая / в браузере и серверном экспорте неверная смесь | B6: aux 880 Гц не доходит до своего return | `FreezeManifestV1` по портам; неподдерживаемая граница → `unsupported_freeze_boundary` |
| Opus на входе нелинейных FX меняет динамику | высокая / решения о сведении на неверном звуке | разница lossless/Opus на компрессоре и лимитере | режим «Точный источник», серверный bounce ревизии (§12a.6) |
| Отказ `COMMIT` после успешного apply | низкая / движок опережает журнал | B2 `commit_fail_after_apply` | ограждение и восстановление по receipt (§6.4) |
| Каталог эффектов разрастается и сдвигает первый релиз | высокая / релиз позже на месяцы | после 5 эффектов DF1 среднее время на эффект > 1,5× оценки | волна 1 урезается до 12 самых используемых, остальное — DF2; автоматический редактор вместо своих UI |
| Чужой DSP-код с несовместимой лицензией | средняя / нарушение AGPL, переписывание | файл без явной лицензии или «All rights reserved» в `3rd_party` | проверка лицензии по файлу до копирования (§9b.3), список в `DEPENDENCIES.md`, своя реализация по алгоритму |
| Внешнее сходство с Kilohearts (UI, названия) | низкая / претензия правообладателя | макет или название повторяет продукт | только функциональный референс (§9b.1), своё оформление, ревью макетов |
| Сэмплы без права распространения | средняя / удаление контента, претензии | у пака нет файла лицензии или лицензия запрещает раздачу | требования §9b.6, manifest с лицензией каждого пака |
| Синтезатор (DS) дороже оценки | высокая / срыв DS | spike DS: CPU или качество не проходят | взять готовую GPLv3-кодовую базу целиком (§9b.4), урезать модули |
| Раздвоение writer'а в Connect (два устройства правят одновременно) | средняя / расхождение проекта | коммит со старым `lease_epoch` дошёл до сервера; цепочки устройства и сервера расходятся | ограждение по `lease_epoch` и `prev_chain` (§12b.3), конфликтная копия вместо слияния; тест разрыва DN |
| Удалённый доступ к приложению становится точкой атаки | низкая / чужой код на ПК пользователя через плагины проекта | вход с нового устройства без подтверждения; команды вне списка §12b.7 | выключено по умолчанию, подтверждение нового устройства, отзыв ≤ 60 с, запрет файлового доступа и установки плагинов удалённо; список команд `remote_allowed` проверяет движок |
| Стоимость трафика TURN и хранения медиа | средняя / убыточный сервис | доля сессий через TURN > 20 %; рост хранения на пользователя | квоты, лимит битрейта, тарифы (§13, п. 16) |
| Корпоративные сети блокируют поток | средняя / нет звука с ПК на работе | ICE не устанавливается | TURN/443; иначе «Этот браузер» с помощью freeze (§12b.6) |
| Preview Opus не выравнивается по сэмплу | средняя / фазовые артефакты между дорожками | S4/B8: хотя бы один потерянный или повторённый frame | контролируемый WASM-декодер; затем lossless-профиль и пересчёт сетевого SLO |

# docs/

Все планы, концепты и справочные материалы проекта.

| Папка | Что там | В git |
|---|---|---|
| [plans/](plans/) | DAW: [DAW_ARCHITECTURE_PLAN.md](plans/DAW_ARCHITECTURE_PLAN.md), [DAW_REQUIREMENTS_AND_ARCHITECTURE.md](plans/DAW_REQUIREMENTS_AND_ARCHITECTURE.md); ревью планов и промпты к ним — [plans/reviews/](plans/reviews/) | да |
| [archive/separator/](archive/separator/) | Завершённые планы сепаратора (до релиза 1.0.0): [PLAN.md](archive/separator/PLAN.md), [STEM_MODELS_PLAN.md](archive/separator/STEM_MODELS_PLAN.md), [PHASE0_FINDINGS.md](archive/separator/PHASE0_FINDINGS.md), [MODEL_HUB_AND_MODELS_PLAN.md](archive/separator/MODEL_HUB_AND_MODELS_PLAN.md), [AUDIO_PREVIEW_AND_LAB_PLAN.md](archive/separator/AUDIO_PREVIEW_AND_LAB_PLAN.md), [MASTERING_PLAN.md](archive/separator/MASTERING_PLAN.md), [UI_REDESIGN_PLAN.md](archive/separator/UI_REDESIGN_PLAN.md). Исторические документы: ссылки на удалённый Tk-интерфейс (`src/app/gui/`) и `requirements.txt` в них не обновляются | да |
| [ui-concept/](ui-concept/) | Макеты интерфейса | да |
| `vendor/` | Скачанные сторонние мануалы и документация API | **нет** (см. ниже) |

## vendor/ — сторонние материалы (только локально)

`docs/vendor/` в `.gitignore`: это чужие материалы под авторским правом (их нельзя распространять в нашем AGPL-репозитории), и они большие. Каждый хранит свою копию; ниже — откуда взять.

| Путь | Источник | Дата загрузки |
|---|---|---|
| `vendor/ableton/live12-manual-en.pdf` | Ableton Live 12 Reference Manual (официальный PDF, редакция 2026-10-01): https://cdn-resources.ableton.com/resources/pdfs/live-manual/12/2026-10-01/live12-manual-en.pdf — ссылка со страницы https://www.ableton.com/en/live-manual/12/ | 2026-12-10 |
| `vendor/fl-studio/online-manual/` | Зеркало FL Studio Online Manual (HTML + картинки): https://www.image-line.com/fl-studio-learning/fl-studio-online-manual/ — полного официального PDF у Image-Line нет. Открывать `index.html` или `Index_Frame_Left.html` | 2026-12-10 |
| `vendor/juce/api-docs/` | Зеркало JUCE API Reference (doxygen, ветка master): https://docs.juce.com/master/ — открывать `index.html` | 2026-12-10 |
| `vendor/juce/repo/` | Неглубокий sparse-клон https://github.com/juce-framework/JUCE (коммит `ae9ad0d`, 2026-12-07): только `docs/` (CMake API, гайды), `examples/`, `extras/Build/CMake`. Обновить: `git -C docs/vendor/juce/repo pull` | 2026-12-10 |
| `vendor/tracktion/api-docs/` | Зеркало Tracktion Engine API (doxygen): https://tracktion.github.io/tracktion_engine/ — открывать `index.html` | 2026-12-10 |
| `vendor/tracktion/repo/` | Неглубокий клон https://github.com/Tracktion/tracktion_engine (v3.5.0, коммит `a0d03c5`, 2026-12-03) без сабмодулей: `tutorials/`, `examples/`, `docs/`, исходники модулей, CHANGELIST/BREAKING-CHANGES. Сабмодуль JUCE запинен на `7ff644f` | 2026-12-10 |
| `vendor/clap/clap/` | Официальный CLAP SDK https://github.com/free-audio/clap (v1.2.11, коммит `e065777`, 2026-12-05, MIT). Документация — комментарии в `include/clap/*.h` и `include/clap/ext/*.h`, плюс `conventions/` и `ChangeLog.md` | 2026-12-10 |
| `vendor/clap/clap-helpers/` | https://github.com/free-audio/clap-helpers (коммит `a380c97`): C++-обёртки и проверки для хостов и плагинов | 2026-12-10 |
| `vendor/clap/clap-host/` | https://github.com/free-audio/clap-host (коммит `c8ce3ee`): эталонный пример CLAP-хоста — образец для нашего `ClapInstance` | 2026-12-10 |
| `vendor/vst3/vst3sdk/` | VST3 SDK https://github.com/steinbergmedia/vst3sdk (v3.8.1_build_84, MIT) с сабмодулями `base`, `pluginterfaces`, `public.sdk`, `cmake`, `tutorials`, `doc`; без `vstgui4`. Справочник API — `doc/index.html` (то же, что https://steinbergmedia.github.io/vst3_doc/) | 2026-12-10 |
| `vendor/vst3/dev-portal/` | Зеркало VST 3 Developer Portal (гайды, FAQ, история версий, лицензия): https://steinbergmedia.github.io/vst3_dev_portal/ — открывать `index.html`; поиск сайта работает только через HTTP-сервер | 2026-12-10 |
| `vendor/kilohearts/` | Функциональный референс встроенных эффектов (план §9b): скриншоты 45 продуктов с https://kilohearts.com/products/, тексты параметров и документация https://kilohearts.com/docs/ с иллюстрациями. Только референс: UI, графику и названия не копируем. Оглавление — `README.md` в папке | 2026-12-10 |


Сюда же складываем новую документацию API: `vendor/<проект>/`, с записью в эту таблицу.

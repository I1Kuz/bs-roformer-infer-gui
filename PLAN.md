Я бы вообще не ограничивал этот проект рамками BS-Roformer GUI. Мне кажется, из него можно сделать полноценную AI Music Production Workstation — что-то на пересечении UVR, RipX, Ultimate Vocal Remover, Audacity и DAW вроде FL Studio.

Причём я бы развивал его постепенно: сначала сделать универсальную платформу для работы с AI-моделями обработки аудио, затем добавить полноценное редактирование дорожек, а потом превратить всё это в музыкальный секвенсер.

Самая интересная идея: не просто программа, которая разделяет вокал и инструменты, а программа, в которой пользователь может загрузить любую песню, разобрать её на составляющие, изменить отдельные элементы, обработать их нейросетями и собрать из них совершенно новую композицию.

# 1. Какие AI-модели можно добавить

Я бы сделал архитектуру с поддержкой нескольких семейств моделей, а не привязывался к одному BS-Roformer.

[Find Inspiration from other Max Users | Cycling '74](https://images.openai.com/static-rsc-4/VI9V7noB3aQGhGTlwweh-YZQmMj79Buee665k5yS_YWC249flF0fpekzJ2idFFEayEH4weB2piTuxJdUJzBMxfXZLRedc-U6EbaJhBjoefPiNmkbAKhJA0ogcOI-x-QDbJYfZ8qDllutTOkRFG_bzIyMcHNLVphGF3JMUpidtOg?purpose=inline)

1\. BS-RoFormer / Mel-Band RoFormer

Оставить основой проекта. Разные чекпоинты для вокала, инструментала и отдельных инструментов.

Приоритет №1

[How to Split Any Song into 6 Stems on Your Mac (Demucs, Offline)](https://images.openai.com/static-rsc-4/XFTuo4FNZ8JygiOTv_Mhrh4sSiYznuAoKmCMAre_T4VgwQHZOeC6PF0VJi2R5adQbyp7Kyw00s97r44DeAgucY9UwQ_PE2Ml1IMVGmNyxRK-r2keBPeSZwP3s-r_ricJj5CY8Ngi6TH3CP_PavxAFdpleOhHGI98gucg0r_GO1s?purpose=inline)

2\. Demucs

Поддержка:

- HTDemucs
- HTDemucs FT
- HTDemucs 6S

Хорошая альтернатива RoFormer. Особенно полезна для сравнения результатов разных моделей.

[GitHub - ZFTurbo/MVSEP-MDX23-music-separation-model: Model for MDX23 music separation contest](https://images.openai.com/static-rsc-4/lTLqbvoWLybGuN1DnlD8N7TANe-kn16ZOPGhVPMdXfCeg3pISV3Wm5OuYRa5UQ1HMthHUnled7lGv0myhw2HXdaiIYdme7vq04101TtInvhVVrGN4fZOD8RcMlAaVeQRzcm-JZtihpjAZqD3raayuUx3KAW9uDIHN1U0Xr92HvA?purpose=inline)

3\. MDX-Net / MDX23C

Разделение вокала и инструментала, дополнительные специализированные модели. Можно сделать режим быстрого разделения и режим высокого качества.

[Frontiers | Music Demixing Challenge 2021](https://images.openai.com/static-rsc-4/MCF52JxduNlvJDk6jh0qq-g6WgPlqDQC_iHwEQCa__J5jtN2ho2uw0dnSTcpXiod68vFMV4KclRfD0CHGanW9HqgoTsgicVkJ6956EO2M2kEYz9YxfldQMeooGmGwr57OUUzaqUCUKvHCHPiBo31riwVD1HC48FfyB44DGEZv1A?purpose=inline)

4\. SCNet

Ещё одна архитектура для source separation. Интересна как альтернативный движок, особенно если пользователь хочет экспериментировать с качеством и скоростью.

[GitHub - sigsep/open-unmix-demo-electron: desktop source separation demo player · GitHub](https://images.openai.com/static-rsc-4/RFeFnqB1Pw94z0kyK1VebiuwIMwPum98L9w7GBreBXsBFlACxZM0hDs0Se5ibS9-I6Jg9QHNQUFZI8ypAZgTP8uIWhMq0R_6wlrTMw74CTWwmLMGg2H2yys3YM2_okaa6Q76yYjFpSG2XQhgymo36OXfpAUFHlV-gXhqKhj4uyE?purpose=inline)

5\. Open-Unmix

Более лёгкая модель для разделения на четыре базовых стема. Хороший вариант для слабых компьютеров.

Мой совет: посмотри на библиотеку PyMSS. Она уже поддерживает множество архитектур: BS-RoFormer, Mel-Band RoFormer, HTDemucs, MDX23C, Bandit, SCNet, Apollo и VR. Это потенциально позволит не писать отдельную интеграцию под каждую модель с нуля.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



Репозитории и материалы:

- [PyMSS — поддерживаемые архитектуры](https://github.com/pymss-project/pymss?utm_source=chatgpt.com)
- [Demucs](https://github.com/facebookresearch/demucs?utm_source=chatgpt.com)
- [Обзор моделей и сравнение SDR](https://github.com/Detrixbwu/audio-separation-models?utm_source=chatgpt.com)

Но есть кое-что интереснее, чем просто добавить 10 моделей.

# 2. Сделать Model Hub — центр управления моделями

[NodeTool — The open creative AI workspace](https://images.openai.com/static-rsc-4/1snm5bUV27SNdMZYDZG_YEl_2Zq8JrGdsNi0fVxmaFsGD5rJhxKHZv-ObTQuJcxR8Q7TtPF5QlvMbqLq3iu1Y3Dr3jlQS3_X_fKFxFM2AYIvUA6DNAe7rlOWbAmsi0PooaU1Z-t3znmDIvMEjRrrd8oWVw9sdZlAKIEFsoOqcaM?purpose=inline)

[nodetool.ai](https://nodetool.ai/?utm_source=chatgpt.com)

Я бы сделал отдельную вкладку `Models`.

Пользователь сможет:

- Смотреть каталог доступных моделей.
- Скачивать модели прямо из приложения.
- Удалять ненужные модели.
- Смотреть размер модели.
- Смотреть поддерживаемые инструменты.
- Видеть совместимость с GPU.
- Выбирать модель по качеству или скорости.
- Добавлять собственные модели через локальный файл.
- Указывать конфигурацию и тип архитектуры.

Например:

| Модель            | Назначение       | Режим    |
| ----------------- | ---------------- | -------- |
| BS-RoFormer       | 6 инструментов   | Quality  |
| Mel-Band RoFormer | Vocal separation | Quality  |
| HTDemucs          | 4 стема          | Balanced |
| MDX23C            | Vocal separation | Fast     |
| SCNet             | 4 стема          | Fast     |

Важно: не стоит обещать универсальную совместимость всех чекпоинтов. У моделей отличаются форматы весов, конфигурации, лицензии и требования к inference runtime. Поэтому нужен реестр с проверкой совместимости.

# 3. AI Audio Processing — отдельная большая категория

Вот тут проект может стать действительно полезным.

Не только разделять аудио, но и обрабатывать его.

[How to clean up recorded vocals](https://images.openai.com/static-rsc-4/NqcpacCIpjkroImPPzVELiM2YgQTdv7LwG5Ssnf1WKFpUfOvc0JHdUTCNe8sAsV0cAj7fEWiaX4essHUIZKrvNhcwssQTAZYmwOx-27f2DsdfEkO1UzEOUYy0h591uM4tkuSrz4WzWcX_l1AwIcsHfdgoXOoROZ833W88AOnWJM?purpose=inline)

Vocal Denoiser

Удаление фонового шума, шипения, треска и других артефактов из вокала.

[Audio Gets More Intelligent in Audition CC](https://images.openai.com/static-rsc-4/auiVz4hNx3xNXiHECxksnasoUmPf1ol7A_tc2_FCDGN2W0lJLZEL7-OaGlk8Cp4rrGSGMYZIjuN6WKkL1PAoMeZvSKLTehvn_LxuzhlFcVI_ELsd1rDyIAbnn5RMK6412VasJeGzVb-xG1rsN_sI6BQLeGRxczy2Wp6-LPR2n3s?purpose=inline)

De-Reverb

Удаление реверберации из вокала. Особенно полезно при работе с записями из комнаты.

[​8 招用 Waves 插件实现底鼓和贝斯的完美混音_Rider_Bass_电平](https://images.openai.com/static-rsc-4/74bpEcQ7ZNg81Q_f2cu-utTCqreAR0fNTTK3afikoQyY1jYLir_ywyNBFLea3xiHYoCigprDGoUP7GyvH9thZE-nJAFv4f9Wn04CCzN7FzbrOT-IrswniZ1WDo4GEmPmZmTEtpkI-7aIICjktKK3BfUXvodBCfeTa-xbr1w-thY?purpose=inline)

De-Bleed

Уменьшение просачивания других инструментов в выделенную дорожку.

[iZotope RX 11 Advanced](https://images.openai.com/static-rsc-4/GPbcQXJuTuiObp2d_7FDNXT1_hmLR8FjTCxiXgK0aEVO0CnZhxAvFGYPvoetOwtU0ieAAP4gIf5xANy7d-sa-RYtuyQvO3aVqucDoF4V0lVDWqIaGDVfdIs5h8tNR1aKkBN1EjuI9gn0YYsltWvAs0yDWHauyRo8Q6nToCUJ8bs?purpose=inline)

Audio Restoration

Устранение щелчков, клиппинга, искажений и восстановление повреждённых записей.

[Celemony Melodyne 5 Studio | Sweetwater](https://images.openai.com/static-rsc-4/lTLn-qbGzK3tDKcs1yyCMrovW9-6kuwv21oZTHAg0lmLGkjqalrnkcWoPPo9uX11z6V2mwiI38WTRl1PbXs387tDih5CHrFz40RMjX2f_o56pZr9bKxBPOJrEvUmepdG2R6yOUBkIPOj1SYdt_wAY9kLIA26yrCFnXrAh3JJgBo?purpose=inline)

Pitch Correction

Коррекция высоты нот, настройка тональности и автоматический pitch correction.

Отдельно можно добавить:

- BPM Detector.
- Key Detection.
- Chord Recognition.
- Vocal Pitch Tracking.
- Audio-to-MIDI.
- Instrument Recognition.
- Silence Detection.
- Automatic Loudness Normalization.

Для реализации можно исследовать CREPE, Basic Pitch, librosa, Demucs и специализированные модели обработки аудио. Не все эти инструменты являются нейросетями — некоторые классические DSP-алгоритмы будут быстрее и практичнее.

# 4. Самая интересная идея — превратить приложение в Audio Workstation

Вот это уже направление, которое я бы выбрал в качестве долгосрочной цели.

[Bitwig takes its flagship DAW to "another level" with Bitwig Studio 6, bringing improved automation, key signature awareness and a host of workflow enhancements | MusicRadar](https://images.openai.com/static-rsc-4/unFxnQ2aTaKMF7gI2dtFhW0bQqWOE36Vkk3zfUVMMarzKV7HlgGbn1c3Wt4hDfUg3mXPPj8AL-7RfzuyeUxhySQdjKeqHUgaQj2AYK0XmT4f82WcTirAmVmDoo7mR6UasxlKAb5ZbsIJsLVxdiN-iCCnCY6wAvPR7utGuQ70tdI?purpose=inline)

[musicradar.com](https://www.musicradar.com/music-tech/bitwig-takes-its-flagship-daw-to-another-level-with-studio-6-bringing-improved-automation-scale-awareness-and-a-host-of-workflow-enhancements?utm_source=chatgpt.com)

Представь следующий сценарий:

1. Загружаешь песню.
2. Нажимаешь `Separate`.
3. Программа создаёт вокал, ударные, бас и другие инструменты.
4. Все стемы автоматически попадают в многодорожечный редактор.
5. Ты можешь двигать их, обрезать, зацикливать, менять громкость.
6. Добавляешь эффекты и MIDI-инструменты.
7. Создаёшь совершенно новый трек.

То есть от одного файла до полноценного проекта.

Я бы разделил будущую DAW на следующие модули.

## 4.1. Multitrack Editor

[The Faceless Dancer](https://images.openai.com/static-rsc-4/-7bdLZgSMpuk2qqePI2ar-vDPa2pAjcc0MPih2i-egLBcn5_DIO0IX5fUVPtWsW2zmsUdmHfDEF9qn0ajIt-XCOQRex_hHOb4F6xKmRTHHEHUMkoOtOjLQ3M_FpLtxMCXxHzB5aUg-v7MiPaDB5pZeB7G53_Sk1I7J0mjjmMGyI?purpose=inline)

[facelessdancer.com](https://facelessdancer.com/?utm_source=chatgpt.com)

Функции:

- Неограниченное количество аудиодорожек.
- Waveform каждой дорожки.
- Перемещение клипов мышкой.
- Обрезка и склейка.
- Split / Trim / Duplicate.
- Fade in / Fade out.
- Loop.
- Mute / Solo.
- Volume / Pan.
- Автоматизация громкости.
- Группировка дорожек.

## 4.2. Piano Roll и MIDI

[Ardour 9.0: A Major Leap for the Open-Source DAW | by Re: News | Feb, 2026 | Medium](https://images.openai.com/static-rsc-4/zpqsvsLWrtYUHroLXvbdjUxpIwr8l5tvvsexXGu35doJ_xHzBqUY0aa1d6Jp497FdK0IlJI0AvETHCgVtE5TEt_RaCQbMsLlCMeoYVlEUfsWWK6kUc0Cya5tuO_zKzJSKpvQ_DmcKhWbZTkJ7JUP18XImhfBkKuVmmBGiBdC8oE?purpose=inline)

[medium.com](https://medium.com/%40Re-News/ardour-9-0-a-major-leap-for-the-open-source-daw-4cb0b92b36e9?utm_source=chatgpt.com)

Это уже настоящий секвенсер.

- Piano Roll.
- Создание MIDI-нот мышкой.
- Изменение длительности нот.
- Velocity.
- Quantization.
- Snap to grid.
- MIDI Import / Export.
- Подключение виртуальных инструментов.

А ещё можно сделать функцию:

Audio → MIDI

Загружаешь выделенный инструмент, например бас, и получаешь MIDI-партию, которую можно редактировать в Piano Roll.

Для этого стоит посмотреть на Spotify Basic Pitch. [GitHub Basic Pitch](https://github.com/spotify/basic-pitch?utm_source=chatgpt.com).

## 4.3. Mixer

[Steinberg Cubase Pro 8 and Cubase Artist 8 Announced! - InSync](https://images.openai.com/static-rsc-4/wHdiYhDT9KlTvW9j4YwVBRuWns99WysNnTsAz4ASleAYrGKJa0POb7HAYFm_0u02R2XtseEEc-_bZzvpvD1zUpwdu1hdI06xHcRY19IqBj9MknuRJlMQo2z688jDTO4iQYoUUUkwaJ6jcjPEFkIdZp1ZUX5oAQN8AvJ5AlK4V1k?purpose=inline)

[sweetwater.com](https://www.sweetwater.com/insync/steinberg-cubase-pro-8-and-cubase-artist-8-announced/?utm_source=chatgpt.com)

Каждая дорожка получает собственную цепочку эффектов:

- EQ.
- Compressor.
- Limiter.
- Reverb.
- Delay.
- Distortion.
- Saturation.
- Stereo Width.
- Noise Gate.

Можно добавить VST3-плагины, чтобы пользователь мог подключать сторонние эффекты и инструменты.

## 4.4. AI Remix Studio

[Aurora: Modern Dance Vocals & Construction Kits  – The Producer School](https://images.openai.com/static-rsc-4/Iic7ynLaczDjjO5iDUDAg7JonGEAtTIlEQxsIgnBYP_TbKQwg2M6BZ9_Rz0lMnJJomIo3YOGjIjiAFEQx7CbY_ebvcwvP7HSKXLFcIwHnMXJd3OUMJ11poS2tg7JNf2o0zVvFBdyCP_6OAKrdRG0xGyDYPAfnV8Mx6aLalAztsg?purpose=inline)

[theproducerschool.com](https://theproducerschool.com/products/aurora?utm_source=chatgpt.com)

Это может стать уникальной фишкой программы.

Например:

- Удалить вокал из песни.
- Оставить только ударные.
- Изменить BPM.
- Изменить тональность.
- Заменить басовую партию.
- Сделать instrumental remix.
- Переставить части песни.
- Создать альтернативную аранжировку.

# 5. Функции, которые я бы добавил ещё

Это небольшие функции, которые сделают приложение намного интереснее даже до появления DAW.

| Функция               | Что делает                                  |
| --------------------- | ------------------------------------------- |
| A/B Comparison        | Сравнение оригинала и результата            |
| Model Benchmark       | Сравнение нескольких моделей на одном аудио |
| GPU Monitor           | VRAM, GPU load, температура                 |
| Audio Preview         | Прослушивание до экспорта                   |
| Stem Mixer            | Одновременное прослушивание стемов          |
| Smart Export          | Экспорт всех стемов одной кнопкой           |
| Project System        | Сохранение проектов                         |
| Presets               | Сохранение настроек обработки               |
| Audio Visualizer      | Спектрограмма и waveform                    |
| Undo / Redo           | История изменений                           |
| Plugin System         | Подключение сторонних модулей               |
| Model Recommendations | Автоматический выбор подходящей модели      |

Особенно рекомендую Model Benchmark.

Пользователь загружает одну композицию, выбирает три модели и запускает их одновременно или последовательно.

Затем получает:

- Время обработки.
- Использование VRAM.
- Размер результата.
- Возможность сравнить качество на слух.
- Возможность сравнить спектрограммы.

Это превратит приложение ещё и в инструмент для энтузиастов AI-аудио.

# 6. Как я вижу структуру будущего приложения

Я бы постепенно менял позиционирование и интерфейс.

STEMFORGE STUDIO

Concept

AI MUSIC PRODUCTION WORKSTATION

Separation

Разделение аудио на стемы

AI Processing

Нейросетевые эффекты

Multitrack

Многодорожечный редактор

Sequencer

MIDI и Piano Roll

Mixer

Сведение и эффекты

Model Hub

Каталог AI-моделей

Shared Inference Engine · Audio Engine · Project Manager

# 7. Как бы я технически развивал именно твою репу

Я посмотрел структуру GitHub. Сейчас у тебя уже есть хорошая отправная точка:

- `audio/` — сканирование аудио.
- `inference/` — отдельный процесс инференса, очередь задач и протокол.
- `models/` — менеджер моделей.
- `storage/` — сохранение настроек.
- `gui/` — Tkinter-интерфейс.
- Отдельный inference worker с JSON-RPC, поэтому тяжёлые вычисления не блокируют интерфейс.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

  GitHub



Я бы не переписывал всё с нуля. Но заложил бы архитектуру, позволяющую подключать новые движки.

Предлагаемая архитектура

GUI / Application Layer

Separation · Editor · Sequencer · Mixer

Core Audio Engine

Audio Processing · Project Manager · Job Queue

Model Adapter

BS-RoFormer

Model Adapter

Demucs

Model Adapter

MDX / SCNet

Model Adapter

Future Models

Главная идея — единый интерфейс для всех моделей. Например, каждая модель реализует одинаковые методы:

```
class BaseModelAdapter:    def validate(self, config):        ...    def load(self, config, device):        ...    def separate(self, audio, options):        ...    def unload(self):        ...    def get_capabilities(self):        ...
```

Тогда добавление новой модели не потребует переписывать GUI, очередь задач и систему экспорта.

Для будущего секвенсера я бы отдельно создал `audio_engine/`, чтобы не смешивать реальное воспроизведение, обработку аудио и нейросетевой inference.

# 8. Мой конкретный Roadmap

Я бы не пытался делать DAW сразу. Вот последовательность, которая даст ощутимый результат на каждом этапе.

Phase 1 · Сейчас

Universal AI Separator

- Demucs
- MDX23C
- SCNet
- Mel-Band RoFormer
- Model Hub
- A/B Comparison
- Model Benchmark

Phase 2

AI Audio Lab

- Denoise
- De-Reverb
- De-Bleed
- BPM / Key Detection
- Chord Detection
- Audio-to-MIDI
- Batch Processing Presets

Phase 3

Audio Editor

- Waveform Editor
- Multitrack Timeline
- Audio Clips
- Volume / Pan
- Fade / Trim / Split
- Project Save / Load

Phase 4

Music Production

- Piano Roll
- MIDI Sequencer
- Virtual Instruments
- Mixer
- VST3 Support
- Automation
- Mastering

Phase 5 · Большая цель

AI Music Studio

- AI Arrangement
- AI Remix
- AI Stem Replacement
- Music Generation
- Smart Mixing
- AI Assistant

# 9. Ещё несколько проектов, на которые стоит посмотреть

Не обязательно копировать их — полезно изучить, как они решают похожие задачи.

[ULTIMATE VOCAL REMOVERのボーカル分離に感動した話｜e](https://images.openai.com/static-rsc-4/fEMzdmd-I1f32RKvfL7asaefQa9-sZzzilBVqU7ICu3eJe-5CjPcQQzlgZ1RbHXDLvJaab4gH4LojtYUTaxPrUdnH-VElIi23kkqGYZpfRfdm-dUM_QHj7vXF4O4aASDQw1WFXx8rCNF_qeP5ijaYCTBClQVqB1GW7k540N3O8s?purpose=inline)

Ultimate Vocal Remover

Пример большого каталога моделей и инструментов разделения.

[GitHub](https://github.com/Anjok07/ultimatevocalremovergui?utm_source=chatgpt.com)

[Hit'n'Mix RipX: DeepRemix (Producto digital) - Muziker](https://images.openai.com/static-rsc-4/sod5xbpXjowNfqxuUERd7itW-k1V9OsM1SE-AvMF5pt0BaWSaM17d8wg175xCEYD_QP8TJEcL8yxPmwx9LqP0DNtF7V7VMAxCZyzOIURxJVgfmqX02K6Ch6lEh0iLfTkus5d6L7pJCNqQm0eNfO6akiKLUzaACRuwh_qr29Urg8?purpose=inline)

RipX

Очень интересный ориентир для идеи превращения стемов в редактируемые музыкальные элементы.

[Официальный сайт](https://hitnmix.com/?utm_source=chatgpt.com)

[Cockos REAPER - Preiswertes virtuelles Tonstudio](https://images.openai.com/static-rsc-4/Y6Gl3KhAkNkHMLqWsKPQbJssIt_HxGv5Kv966Oqbvqhk5rTLHnE6or4CL43I2y51n4_qccAgkiW4XqS3IDc805vTI8WsDCEdwuyLox43VqAZFCzlUhBpt9UpRGOvda7-s4h32_0rr6guBShcx5IkMaULtA11PeOtPeWWBQ5ZL1A?purpose=inline)

REAPER

Хороший ориентир для архитектуры многодорожечного редактора и работы с плагинами.

[Официальный сайт](https://www.reaper.fm/?utm_source=chatgpt.com)

[Mientras la IA musical crece como problemón para Spotify, yo la uso para tener gratis un karaoke que no pensé que fuera posible](https://images.openai.com/static-rsc-4/1TYp5JvxVKv0ozfQS6GTquW_GuRL7MlJdf4zkz9hZ9fKMy6xstcmrwiLnHfG6MQSEOTtIKnOOH579UfP0pg7uq16OEiwzBXAcnIk_kh2Nyl81DYfnHnXaeH4fOIAIuSx4Kxws0qAh_MDCy_DRVSjjdUcA7tfCHGz2zg3TK4PtvI?purpose=inline)

PyMSS Studio

Особенно интересен как пример того, насколько далеко можно развить приложение вокруг source separation.

[Официальный сайт](https://pymss.net/en/?utm_source=chatgpt.com)

# 10. Что я считаю самым правильным направлением

Я бы сформулировал конечную концепцию так:

An open-source, local-first AI music production studio.

То есть:

- Работает локально, без обязательной подписки.
- Использует GPU пользователя.
- Поддерживает разные AI-модели.
- Позволяет устанавливать собственные модели.
- Может разделять, восстанавливать и преобразовывать аудио.
- Позволяет создавать музыку с нуля.
- Имеет собственный секвенсер и редактор.

И самое важное: я бы не стал превращать программу в очередную копию FL Studio. Её уникальность должна быть в том, что AI Separation является центральной частью музыкального процесса, а не просто отдельной утилитой.

Мой фаворит для ближайшего релиза — `Model Hub + Demucs + MDX23C + Model Benchmark`. Это уже даст проекту совершенно другой масштаб, не заставляя тебя пока строить полноценную DAW.

Ещё могу помочь с дальнейшим развитием проекта: следить за новыми open-source аудиомоделями и собирать подборку интересных интеграций раз в неделю.

🎧Еженедельный обзор новых AI-аудиомоделейTap to set up
# Отчёт Фазы 0: исследование backend, зависимостей и аудио-поведения

Дата: 2026-12-07
Базовое окружение репозитория: Python `3.12.15`, `torch 2.6.0+cu124`, `torchaudio 2.6.0+cu124`, GPU `NVIDIA GeForce RTX 3070 Laptop GPU`, `uv 0.12.23`.

Все проверки зависимостей и инференса выполнены в изолированных временных окружениях без изменения `pyproject.toml`, `uv.lock` и основного `.venv` репозитория.

---

## 1. Анализ текущего backend: `bs-roformer-infer 0.1.5`

- **Лицензия**: MIT.
- **Прямые зависимости**: `beartype>=0.14`, `einops>=0.6.1`, `ml-collections>=0.1.1`, `numpy>=1.23`, `packaging>=14.1`, `pyyaml>=6.0`, `requests>=2.31`, `rotary-embedding-torch>=0.3.5`, `soundfile>=0.12`, `torch>=2.0`, `tqdm>=4.64`.
- **Ограничения API, выявленные в коде пакета**:
  - `get_model_from_config(model_type, config)` поддерживает **только** `model_type == "bs_roformer"`; `mel_band_roformer` отсутствует.
  - `BSModel.default_sources` в `model_registry.py` не различает `multi-stem` (например, 6-стемовый `roformer-model-bs-roformer-sw-by-jarredou` с `BS-Rofo-SW-Fixed.yaml`, где 6 стемов `['bass', 'drums', 'other', 'vocals', 'guitar', 'piano']` и `target_instrument: null`) и ошибочно возвращает `["vocals", "other"]`. Это подтверждает необходимость авторитетного `builtin` `catalog.json`.
  - В `data/checksums.json` уже присутствуют SHA-256 и точные `size` для всех встроенных чекпоинтов и конфигов.
  - `demix_track()` использует `torch.cuda.amp.autocast()` (FP16 на CUDA, FP32 на CPU) и `border = C - step` (`step = C // N`).
- **Синтетическая проверка `BSRoformer` (`demix_track`, CPU и CUDA)**:
  - `silence` `(44100, 2)`: выход `(44100, 2)`, `finite=True`, `max_abs=0.000000`.
  - `dc_const` (`0.25`, `std == 0`): выход `(44100, 2)`, `finite=True` (деления на ноль нет).
  - `short_0.5s` (`22050`), `odd_len` (`100003`): выход точно соответствует входной длине, `finite=True`.

---

## 2. Сравнение кандидатов второго backend: `demucs` vs `demucs-infer` vs `pymss`

### 2.1. Разрешение зависимостей в изолированных `uv`-окружениях (`Python 3.12.15`, `torch 2.6.0+cu124`)

| Пакет | Зафиксированная версия | Лицензия | Всего пакетов в venv | Ключевые транзитивные пакеты | Пригодность |
| --- | --- | --- | --- | --- | --- |
| `demucs` + `soxr` | `demucs 4.1.0`, `soxr 1.2.0` | MIT | 83 | `dora-search`, `lameenc`, `openunmix`, `julius` | Тяжелее за счёт training-утилит (`dora-search`) |
| **`demucs-infer` + `soxr`** | **`demucs-infer 4.4.0`, `soxr 1.2.0`** | **MIT** | **35** | `einops`, `julius 0.2.8`, `soundfile`, `tqdm`, `soxr` | **Оптимален для Фазы 4 (Demucs)** |
| `pymss` + `soxr` | `pymss 2.4.2`, `pymss-core 0.1.17`, `soxr 1.2.0` | MIT | 50 | `av`, `librosa`, `numba`, `llvmlite`, `scipy`, `scikit-learn`, `pooch` | Тяжёлый runtime; каталог без SHA-256 |

### 2.2. Детальная оценка `demucs-infer 4.4.0`

- **Каталог и целостность**: поставляется с `config/checkpoints.toml` (schema v2), где для всех моделей (`htdemucs`, `htdemucs_6s`, `htdemucs_ft`, `hdemucs_mmi`, `mdx*`, `drumsep`) зафиксированы URL (`dl.fbaipublicfiles.com`) и **полные SHA-256**.
- **Проверенные через HTTP `HEAD` размеры и хеши ключевых моделей**:
  - `htdemucs` (`955717e8-8726e21a.th`): `84 141 911` байт, SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4`
  - `htdemucs_6s` (`5c90dfd2-34c22ccb.th`): `54 996 327` байт, SHA-256 `34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd`
  - `htdemucs_ft` (4 компонента `BagOfModels`, каждый `84 141 271` байт):
    - `f7e0c4bc-ba3fe64a.th`: `ba3fe64ae8ef66ac9a4857222ce48efbdc5eb3ad375cb79dd13debee5aaa4066`
    - `d12395a8-e57c48e6.th`: `e57c48e6b0e38af4f7118d7bd08c49f0a0c0edf7d09143bdd902ea0d237303e6`
    - `92cfc3b6-ef3bcb9c.th`: `ef3bcb9c8b40d14ae5d51b6db2587339cc12c6b77c0be151ce6d69002e087bf2`
    - `04573f0d-f3cf25b2.th`: `f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49`
- **Критичные особенности API и ограничения, обнаруженные на тестах**:
  1. **`segment_sec` для `HTDemucs` ограничен сверху `7.8` сек**: у реального `htdemucs_6s` `segment = Fraction(39, 5) = 7.8` и `use_train_segment = True`. При проверке `apply_model(..., split=True, segment=seg)`:
     - `seg = 2.0`, `4.0`, `7.8` — успешно;
     - `seg = 8.0` и `10.0` — **падает с `RuntimeError: shape '[1, 4, -1, 343980]' is invalid`**.
     Следовательно, в `ModelSpec.parameter_schema` для `HTDemucs` верхняя граница `segment_sec.max` должна быть `7.8` (или не выше `model.max_allowed_segment`), а не `12.0`.
  2. **`BagOfModels` обёртка**: `CheckpointRuntime.load_registered_model()` возвращает `BagOfModels` даже для однокомпонентных моделей; у `BagOfModels` нет атрибута `.segment`, нужно использовать `bag.max_allowed_segment` (и `sub_model.segment`).
  3. **Детерминизм `shifts`**: `apply_model` берёт случайный сдвиг через stdlib `random.randint(...)`, а не через `torch` RNG. `DemucsAdapter` обязан вызывать `random.seed(seed)` перед `apply_model` при заданном `seed`.
  4. **Формат весов и безопасность**: `demucs_infer/states.py` загружает Meta `.th` пакеты через `torch.load(..., weights_only=False)` (из-за сериализованных `klass/args/kwargs`). Это допустимо **только** для `builtin` артефактов после строгой проверки SHA-256, и **запрещено** для `local` моделей.
  5. **Нормализация и граничные входы**:
     - Схема нормализации `Separator.separate_tensor`: `(wav - ref.mean()) / (ref.std() + 1e-8)` с последующим обращением `out * (ref.std() + 1e-8) + ref.mean()`.
     - На реальном чекпоинте `htdemucs_6s` (offline-загрузка из локального файла после SHA-256 проверки, запуск с `cwd=%TEMP%` вне репозитория):
       - CPU (3с аудио, `shifts=1`, `segment=7.8`): `11.43s`, `(6, 2, 132300)`, `finite=True`.
       - CUDA (3с аудио, `shifts=1`, `segment=7.8`): `2.58s`, `(6, 2, 132300)`, `finite=True`, пик VRAM `603.6 MB`.
     - На синтетических тестах `HTDemucs` (`CPU` и `CUDA`):
       - `silence`: `max_abs = 0.000000`, `finite=True`;
       - `dc_const` (`0.25`): `max_abs = 0.250000` (не обнуляется и не делится на ноль);
       - `short_0.5s` (`22050`) и `odd_len` (`100003`): выход точно совпадает по длине (0 сэмплов расхождения);
       - временное выравнивание на гауссовом импульсе (`htdemucs_6s`, CUDA): `shifts=0` -> `xcorr_lag=1` сэмпл (`sum_rms_err=0.00660`); `shifts=1, 2` -> `xcorr_lag=4` сэмпла (`< 0.1 мс`).

### 2.3. Детальная оценка `pymss 2.4.2` / `pymss-core 0.1.17`

- **Совместимость**: `pymss 2.4.2` и `pymss-core 0.1.17` (MIT) **совместимы** с Python `3.12.15` и `torch 2.6.0+cu124` / `torchaudio 2.6.0+cu124` (проверено установкой и импортом `MelBandRoformer` на CUDA).
- **Каталог**: `pymss/resources/model_catalog.json` содержит 326 моделей (`mel_band_roformer`: 144, `bs_roformer`: 93, `vr`: 29, `legacy_demucs`: 18, `scnet`: 13, `htdemucs`: 8, `mdx23c`: 7, `bandit_v2`: 6, `apollo`: 5, `legacy_tasnet`: 2, `bandit`: 1).
- **Недостатки полного `pymss` для ранних фаз**:
  - Нет SHA-256 в `model_catalog.json` (только `size_bytes`), скачивание привязано к одному стороннему зеркалу `baicai1145/pymss` (HF/ModelScope).
  - Тянет тяжёлое дерево из 50 пакетов (`av`, `librosa`, `numba`, `llvmlite`, `scipy`, `scikit-learn`).
  - `pymss_core/checkpoint.py` также использует `weights_only=False` для `htdemucs`/`demucs`/`apollo`.
- **Вывод по архитектуре**:
  - Для **Фазы 4 (Demucs)** выбираем **`demucs-infer==4.4.0` + `soxr==1.2.0`** (минимальные зависимости, MIT, встроенные SHA-256 и официальные URL).
  - Для **Фазы 5 (`Mel-Band RoFormer`, `MDX23C`, `SCNet`)** оптимально использовать **`pymss-core==0.1.17`** (всего 3 зависимости: `numpy`, `pyyaml`, `torch` — без `numba`/`llvmlite`/`librosa`/`av`) в связке с нашим `ArtifactStore` (с курируемыми SHA-256 в `catalog.json`) вместо тяжёлого `pymss`.

---

## 3. Проверка `soxr 1.2.0` и внешнего Windows runtime

- **`soxr.resample(..., quality="HQ")`** (CPU, `float32`):
  - `44100 -> 44100 -> 44100` (`132317` сэмплов): длина точная, `diff_len = 0`.
  - `48000 -> 44100 -> 48000` (`144017 -> 132316 -> 144017`): `diff_len = 0`.
  - `32000 -> 44100 -> 32000` (`96017 -> 132323 -> 96017`): `diff_len = 0`.
- **Запуск вне репозитория и `installer/setup.iss`**:
  - В системе отсутствует установленный `{app}/runtime/python.exe` или `%LOCALAPPDATA%\BSRoFormer Studio\runtime\python.exe` (приложение в dev-режиме использует `.venv`).
  - В [installer/setup.iss](../../../installer/setup.iss#L9) `RuntimeZipURL` ссылается на `runtime-cu121.zip` от `v0.1.0`, тогда как [pyproject.toml](../../../pyproject.toml#L34) использует `cu124` (`torch 2.6.0+cu124`). Перед релизом с `Demucs` необходимо обновить архив portable runtime до `cu124` с `demucs-infer==4.4.0` и `soxr==1.2.0` и провести проверку собранного установщика.

---

## 4. Корректировки, внесённые в `STEM_MODELS_PLAN.md` по итогам Фазы 0

1. В примере `ModelSpec` для `htdemucs_6s` исправлена граница `segment_sec.max` с `12.0` на `7.8`, а также вписаны реальные `size_bytes = 54996327`, SHA-256 и URL из `demucs-infer` (вместо placeholder-значений).
2. Зафиксирован выбор пакетов:
   - Фаза 4: `demucs-infer==4.4.0` + `soxr==1.2.0` (адаптер `demucs_infer`).
   - Фаза 5: приоритетно `pymss-core==0.1.17` (3 зависимости) для `Mel-Band RoFormer` / `MDX23C` / `SCNet` вместо полного `pymss` с 50 пакетами.
3. Зафиксированы требования к `DemucsAdapter`: `random.seed(seed)` для воспроизводимости `shifts`, работа через `BagOfModels.max_allowed_segment`, запрет `segment > max_allowed_segment` при `use_train_segment=True`.

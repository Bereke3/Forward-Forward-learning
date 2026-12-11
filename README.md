# Forward-Forward Benchmark

> A hands-on learning project: I implemented Forward-Forward to understand how it works, then compared it with backpropagation under the same experimental setup.

I started this project out of curiosity about learning without end-to-end backpropagation. Reading about an algorithm was not enough for me, so I built a working version, ran experiments, and checked where my expectations matched the results. This repository reflects how I try to learn something new every day: build it, measure it, and be honest about what I find.

The project compares a supervised Forward-Forward (FF) MLP with a backpropagation (BP) MLP on MNIST and Fashion-MNIST. It includes reproducible training, validation-based checkpoint selection, three-seed runs, inference and memory benchmarks, plots, and a [detailed research report](docs/research_report.md).

## What I learned

- FF trains each layer with its own local objective. Implementing this made the difference from end-to-end backpropagation concrete for me.
- A working algorithm is not necessarily the best choice for every metric. In this implementation, BP was more accurate and faster on both datasets.
- Experimental details matter: I used the same train/validation split for both methods, selected checkpoints on validation, and evaluated the test set only after selection.
- My next questions are whether other label encodings, negative samples, and architecture-specific tuning improve FF.

| Test accuracy, 30 epochs, CPU | Backpropagation | Forward-Forward |
| --- | ---: | ---: |
| MNIST | **98.04 ± 0.12%** | 94.51 ± 0.01% |
| Fashion-MNIST | **89.11 ± 0.26%** | 84.23 ± 0.27% |

Values are mean ± sample standard deviation over three seeds. These numbers describe this particular FF implementation and training budget; they are not a general verdict on the algorithm. See the [full report](docs/research_report.md) for methods, timing, memory, plots, and limitations.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --config configs/mnist.yaml --algorithm both
```

The datasets download on the first run. Python 3.10+ is required. The exact environment used for the reported CPU runs is listed in [`requirements-lock.txt`](requirements-lock.txt).

## Подробная документация

Ниже — команды воспроизведения и подробности экспериментов на русском языке. Полная методика и результаты также приведены в [отчёте](docs/research_report.md). CIFAR-10 и CNN остаются дополнительными направлениями.

## Установка

Требуется Python 3.10+; для PyTorch используйте поддерживаемую вашей платформой сборку. `requirements-lock.txt` содержит точные версии использованного окружения Python 3.13.3 на macOS arm64.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

MNIST и Fashion-MNIST автоматически скачиваются в `data/` при первом запуске. Если зеркало Fashion-MNIST в torchvision недоступно, выполните `python scripts/download_fashion_mnist.py`: скрипт загрузит файлы из [официального репозитория Zalando Research](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion), проверит контрольные суммы и распакует их в `data/FashionMNIST/raw/`.

## Запуск

```bash
python run.py --config configs/mnist.yaml --algorithm both
```

Для короткой проверки всей цепочки после загрузки датасета:

```bash
python run.py --algorithm both --epochs 1 --max-batches 2
```

Сравнение по трём независимым seed с новым именем эксперимента (старые результаты сохранятся):

```bash
python run.py --algorithm both --seeds 42 123 2026 --experiment-name mnist_bestval_3seed
python experiments/plot_baseline.py --experiment-name mnist_bestval_3seed
```

Допустимые значения `--algorithm`: `backprop`, `forward-forward`, `both`. Все основные настройки находятся в [`configs/mnist.yaml`](configs/mnist.yaml). Отдельные запуски BP и FF используют одинаковое разделение и порядок тренировочных примеров. По умолчанию `auto` выбирает CUDA, затем MPS, затем CPU.

Результаты записываются в `results/metrics/` как CSV по эпохам и JSON с итоговой оценкой, а веса и состояние оптимизаторов — в `results/checkpoints/`. После каждой эпохи сравнивается validation accuracy; сохраняются лучший (`_best.pt`) и последний (`_last.pt`) checkpoint. Тестовый набор оценивается один раз после обучения, на **лучшем по validation** checkpoint. Для нескольких seed дополнительно создаётся `*_aggregate.json` со средним и выборочным стандартным отклонением. Датасеты и checkpoint исключены из Git; CSV, JSON и графики включены.

## Исследовательские серии

```bash
python -m experiments.tune --epochs 15
python -m experiments.study --kind all --epochs 15 --fashion-epochs 30 --seeds 42 123 2026 --resume
python -m experiments.plot_studies --report results/metrics/study_depth_report.json
python -m experiments.plot_studies --report results/metrics/study_width_report.json
python -m experiments.plot_studies --report results/metrics/study_data_report.json
```

Подбор использует 6 проб на алгоритм и только validation. Серии глубины, ширины и доли данных также оцениваются только на validation. Fashion-MNIST использует гиперпараметры, выбранные на MNIST, и получает test-оценку по лучшему validation checkpoint. Методика, таблицы и ограничения собраны в [`docs/research_report.md`](docs/research_report.md).

## Предварительный результат на MNIST

Запуск `mnist_bestval_3seed`: 30 эпох, seed 42/123/2026, CPU, PyTorch 2.15.0. В таблице среднее ± выборочное стандартное отклонение; test оценён по checkpoint с лучшей validation accuracy каждого запуска.

| Метрика | BP | FF |
| --- | ---: | ---: |
| Test accuracy | 98.04 ± 0.12% | 94.51 ± 0.01% |
| Test macro F1 | 98.03 ± 0.12% | 94.45 ± 0.01% |
| Время обучения, с | 39.16 ± 0.96 | 49.55 ± 0.38 |

Эти результаты относятся к стартовым гиперпараметрам. Время обучения исключает validation, test и запись файлов; устройства с другим ускорителем следует сравнивать отдельно. Кривые обучения и test accuracy находятся в `results/figures/mnist_bestval_3seed_comparison.png` после локального запуска команды построения графика.

## Inference и время до целевого качества

Команда использует уже сохранённые лучшие checkpoint и CSV, без повторного обучения:

```bash
python -m experiments.benchmark_efficiency --experiment-name mnist_bestval_3seed --device cpu
python -m experiments.benchmark_efficiency --experiment-name mnist_bestval_3seed --device cpu --batch-size 1
```

Для той же серии на CPU (среднее ± выборочное SD по трём seed):

| Метрика | BP | FF |
| --- | ---: | ---: |
| Время обучения до 94% validation, с | 1.31 ± 0.07 | 40.71 ± 2.72 |
| Задержка одного изображения, batch 1, мс | 0.0174 ± 0.0004 | 0.0678 ± 0.0040 |
| Throughput, batch 128, изображений/с | 1 468 544 ± 27 254 | 106 040 ± 3 293 |

FF не достиг 95% validation за 30 эпох ни при одном из трёх seed. Замер включает весь вызов `predict`, в том числе проверку десяти меток у FF, но исключает загрузку данных и передачу batch на устройство. Для каждого размера batch каждый checkpoint измерен на трёх проходах по test images. Указанное SD отражает различия между тремя checkpoint, а не изменчивость повторных измерений. Время до 94% суммирует только время обучения по эпохам до первого достижения порога; ожидание validation исключено. Эти цифры относятся только к данному CPU и размеру batch. Подробные данные: `results/metrics/mnist_bestval_3seed_efficiency_cpu_b128.json` и `..._b1.json`.

## Пиковая память и глубина сети

Каждая конфигурация запускается в **новом процессе**. `ru_maxrss` измеряет максимальный RSS всего процесса, включая Python, загрузку MNIST, модель и две эпохи обучения. Сравнение проведено на CPU для ширины 256 и seed 42/123/2026:

```bash
python -m experiments.benchmark_memory --device cpu --depths 2 4 8 16 --width 256 --seeds 42 123 2026 --epochs 2
python -m experiments.plot_memory --input results/metrics/mnist_memory_depth_w256_cpu_e2_3seed.json
```

| Скрытых слоёв | Пик RSS BP, MiB | Пик RSS FF, MiB |
| ---: | ---: | ---: |
| 2 | 412.36 ± 0.21 | 414.43 ± 1.72 |
| 4 | 413.56 ± 1.41 | 419.22 ± 0.68 |
| 8 | 418.34 ± 2.62 | 422.25 ± 3.52 |
| 16 | 424.32 ± 0.17 | 433.11 ± 3.88 |

Часть около 396–398 MiB уже занята перед обучением; поэтому отчёт также содержит RSS перед обучением и прирост максимума процесса во время обучения. При 16 слоях этот прирост составил 26.65 ± 0.14 MiB у BP и 35.60 ± 3.90 MiB у FF. В данном варианте FF не продемонстрировал экономии памяти. Результат относится к этой архитектуре, реализации и CPU; показатели на MPS и CUDA необходимо измерять отдельно. Подробные данные и число параметров: `results/metrics/mnist_memory_depth_w256_cpu_e2_3seed.json`; график: `results/figures/mnist_memory_depth_w256_cpu_e2_3seed.png`.

## Расширенные эксперименты

Серии глубины (2/4/8/16), ширины (64/128/256/512/1024) и доли train (5/10/25/50/100%) выполнены по трём seed и 15 эпохам. Их 84 запуска используют только validation; test не участвовал в выборе архитектуры. Таблицы и графики находятся в [исследовательском отчёте](docs/research_report.md).

Fashion-MNIST использует гиперпараметры, выбранные на MNIST, и 30 эпох. Test accuracy по лучшему validation checkpoint: **89.11 ± 0.26% BP** и **84.23 ± 0.27% FF**. График: `results/figures/study_fashion_transfer_comparison.png`.

## Методика первой версии

- Train/validation: фиксированное случайное разделение официальных 60 000 обучающих изображений MNIST или Fashion-MNIST на 50 000/10 000. Test: официальный набор из 10 000 изображений. Уменьшенные train-подвыборки вложены и стратифицированы.
- BP: MLP `784 → 256 → 256 → 10`, ReLU, Cross Entropy, Adam.
- FF: MLP `794 → 256 → 256`; десять дополнительных признаков — one-hot метка. Для каждого изображения на каждом шаге выбирается одна неверная метка. Каждый слой имеет отдельный Adam и минимизирует `softplus(θ − G⁺) + softplus(G⁻ − θ)`, где `G` — среднее квадратов активаций. Перед каждым слоем вход нормализуется до единичного RMS. Следующий слой получает активации, пересчитанные после обновления предыдущего слоя и отсоединённые от его графа градиентов.
- FF при предсказании оценивает все десять меток и выбирает наибольшую сумму goodness по слоям. Бенчмарк inference учитывает этот полный вызов `predict`.

Порог `0.5` и скорость обучения `0.001` победили в ограниченном поиске для двухслойного MNIST MLP; их не следует считать оптимальными для всех архитектур и данных. Числа Cross Entropy и FF loss между собой напрямую не сравниваются. CSV основного обучения содержит время, throughput и моментальный RSS; для пика памяти используйте отдельный benchmark выше. `total_training_seconds` исключает validation и test; `total_wall_seconds` включает их и сохранение файлов.

## Структура

`src/data/` — MNIST и кодирование меток; `src/models/` — BP и FF; `src/training/` — обучение; `src/evaluation/` — метрики, время и память; `tests/` — проверки критической логики; `run.py` — единая точка входа.

## Следующие этапы

Дополнительные направления: отдельный подбор гиперпараметров для глубоких моделей, наложение метки на пиксели вместо конкатенации, несколько отрицательных примеров, CNN/CIFAR-10, анализ скрытых представлений и повторение измерений на MPS или CUDA. Эти задачи не входят в завершённую MLP-серию.

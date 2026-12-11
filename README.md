# Влияние синтетических данных на SFT для SST-2

В каждой серии меняется доля синтетических примеров в обучении: 0%, 25%, 50%, 75% или 100%. Внутри серии фиксируются размер выборки, баланс классов, исходный checkpoint, формат задания, гиперпараметры и бюджет обновлений. Результаты и интерпретация приведены в [научном отчёте](reports/research.md).

## Результат выполненного прогона

Полная серия Qwen LoRA при N=160 выполнена на Apple MPS с пятью парными seed. Test accuracy по долям 0%, 25%, 50%, 75% и 100% составила 91,17%, 90,85%, 89,77%, 90,30% и 87,96%. Парная разница при 100% относительно 0% составила −3,21 п.п. (95% ДИ от −7,30 до +0,88 п.п.). Прошли 35 тестов, smoke, sanity и три validation-пилота. Серии Qwen N=640 и N=1600 подготовлены к воспроизведению. Для SGDClassifier выполнены все три размера.

[Сводные метрики](artifacts/analysis/statistics.json) · [25 строк результатов](artifacts/analysis/results.csv) · [PDF отчёта](output/pdf/research-report.pdf)

## Дизайн

| Параметр | Значение |
| --- | --- |
| Student | `Qwen/Qwen2.5-0.5B`, Base, ревизия `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| Teacher | `Qwen/Qwen2.5-0.5B-Instruct`, ревизия `7ae557604adf67be50417f59c2c2f167def9a775` |
| Серии | `N=160`, `640`, `1600`, ровно `N/2` примеров на класс |
| Paired seeds | `101,202,303,404,505` |
| Данные | GLUE SST-2, 64 968 real train, 2 000 validation из GLUE train, 872 test из размеченного GLUE dev |
| Основная метрика | Accuracy на фиксированном test; первичные контрасты относительно 0% |
| Sampling | Один порядок для каждого пула и класса на seed. Квоты берутся префиксами без возвращения и вложены по доле и N |
| Вычислительный бюджет | Одинаковые optimizer steps, размер micro-batch и паддинг до 64 позиций в каждой основной серии. Реальные непаддинговые токены и target tokens записываются отдельно |

Qwen Base — модель общего назначения с 494 млн параметров. PEFT LoRA позволяет обучать её на машине с ограниченной памятью. Версия Instruct используется как отдельный teacher. Работа заимствует у Self-Instruct генерацию с заданным выходом и последующую фильтрацию. Задача, инструкция и набор классов фиксированы. [Self-Instruct](https://arxiv.org/abs/2212.10560) · [Qwen Base](https://huggingface.co/Qwen/Qwen2.5-0.5B) · [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2)

## Подготовка и тесты

Команды запускаются из корня репозитория. Проверенное окружение — Python 3.10 и PyTorch 2.9.1. Для CUDA используйте колесо PyTorch 2.9.1 под установленный CUDA runtime. `--device auto` выбирает CUDA, Apple MPS или CPU. `--local-model` принимает каталог локального снимка соответствующей ревизии. В логи попадают версии, SHA-256 файлов данных, использованных модулей и локальных снимков, а также отпечатки начальных весов и обучаемых параметров.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests -v

python prepare_data.py --sst2-dir .cache/SST-2 \
  --synthetic data/synthetic_train.json --output .cache/legacy.json
```

Пул из [176 исторических примеров](data/synthetic_train.json) используется для воспроизведения baseline. Фиксированная версия расширенного пула содержит идентификатор генерации у каждого примера. Команда ниже проверяет SHA-256 подготовленных реальных данных и сохраняет исходные real train, validation и test.

```bash
python -m sft_research.synthetic prepare-frozen \
  --data .cache/legacy.json --pool data/synthetic_qwen.json --out .cache/study.json
```

Генерация расширенного пула с нуля. В генератор поступают только параметры жанра, темы, синтаксиса, длины и целевой тональности. Проверка точных и близких совпадений с фиксированными сплитами выполняется после генерации. Для воспроизведения серии используйте сохранённый пул: результаты сэмплирования teacher могут зависеть от аппаратного backend.

```bash
python -m sft_research.synthetic generate --device auto \
  --out artifacts/new-generation --draws 3072 --batch-size 64 --max-new-tokens 40
python -m sft_research.label_audit --draws-dir artifacts/new-generation \
  --out artifacts/new-label-audit --device cpu --threshold .80
python -m sft_research.synthetic attach --data .cache/legacy.json \
  --draws-dir artifacts/new-generation --quality-audit artifacts/new-label-audit/audit.json \
  --out .cache/new-synthetic.json --prepared .cache/new-study.json --target 2000
```

Фильтр использует порог cosine similarity 0,85 по символьным TF-IDF 3–5-граммам. Модель аудита обучена на Twitter, поэтому её уверенное несогласие используется как сигнал для исключения, а нейтральный ответ сохраняется для разбора. Сырые ответы, точные отформатированные промпты, версии, score и причина исключения сохраняются в артефактах. [Карточка модели аудита](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)

## Smoke и пилот

```bash
python -m sft_research.experiment run --phase smoke --n 8 \
  --config configs/qwen-smoke.json --validation-limit 32 \
  --data .cache/legacy.json --out artifacts/local-smoke

for entry in zero:qwen-a:160 sanity:qwen-sanity:24 pilot:qwen-a:160 pilot:qwen-b:160 pilot:qwen-c:160; do
  IFS=: read -r phase config n <<EOF_INNER
$entry
EOF_INNER
  python -m sft_research.experiment run --phase "$phase" --n "$n" \
    --config "configs/$config.json" --validation-limit 256 \
    --data .cache/legacy.json --out "artifacts/local-$phase-$config"
done

python -m sft_research.experiment select --out configs/local-lock.json \
  --zero artifacts/local-zero-qwen-a/n160-p000-seed101/result.json \
  --sanity artifacts/local-sanity-qwen-sanity/n24-p000-seed101/result.json \
  artifacts/local-pilot-qwen-{a,b,c}/n160-p000-seed101/result.json
```

Validation подвыборка (128/128, отдельный фиксированный seed) общая для диагностики, выбора гиперпараметров и серий. Выбор идёт по validation accuracy, затем macro F1 и LM loss. Для фиксации требуются минимум 95% train accuracy на sanity-подвыборке, превышение majority baseline на 10 п.п., balanced accuracy не ниже 60% и отсутствие коллапса в один класс. Test используется для итоговой оценки. В smoke тестируется запись метрик всех сплитов.

LoRA-пилот покрывает LR `3e-4–8e-4`, effective batch `8–16`, 2–3 эпохи, warmup `0.05–0.10`, rank `8–16` и weight decay `0–0.01`. Кандидаты образуют ограниченный перебор, поэтому пилот оценивает конфигурации целиком. Для опционального Full FT на большем GPU стартовый диапазон LR `1e-5–5e-5`, effective batch `8–16`, 1–3 эпохи, warmup `0.05–0.10`, weight decay `0–0.01`. Пример настройки — [configs/qwen-full-reference.json](configs/qwen-full-reference.json).

## Контролируемый прогон

Чтобы пересчитать статистику и графики по сохранённой серии N=160:

```bash
python -m sft_research.analysis artifacts/study-n160 --out artifacts/analysis \
  --baseline SGDClassifier artifacts/sgd-n160/results.csv \
  --baseline TinyStories artifacts/tiny-n160/results.csv
```

Чтобы выполнить все три серии на одном backend:

```bash
for n in 160 640 1600; do
  python -m sft_research.experiment run --phase study --n "$n" \
    --data .cache/study.json --lock configs/study-lock.json --out "artifacts/study-n$n"
done

python -m sft_research.analysis artifacts/study-n160 artifacts/study-n640 artifacts/study-n1600 \
  --out artifacts/analysis \
  --baseline SGDClassifier artifacts/sgd-n160/results.csv \
  --baseline TinyStories artifacts/tiny-n160/results.csv
```

Чтобы использовать больше парных seed, передайте одинаковый `--seeds` со списком минимум из пяти значений во все три команды. Для повтора укажите тот же каталог вывода. Уже завершённые ячейки сверяются с манифестом и пропускаются. Незавершённая ячейка архивируется и повторяется со свежими весами. Изменение среды или параметров требует нового каталога. Сравнение размеров требует одинаковых данных, seed, устройства и precision. Для совместного сравнения на CUDA выполните все три размера на CUDA, включая N=160; локальная серия на MPS остаётся воспроизводимой отдельно.

Для отдельного сравнения размеров на SGDClassifier выполните те же три размера на новом пуле.

```bash
for n in 160 640 1600; do
  python run_experiment.py --n "$n" --data .cache/study.json --out "artifacts/sgd-expanded-n$n"
done
python -m sft_research.analysis --out artifacts/analysis \
  --sgd-size 160 artifacts/sgd-expanded-n160/results.csv \
  --sgd-size 640 artifacts/sgd-expanded-n640/results.csv \
  --sgd-size 1600 artifacts/sgd-expanded-n1600/results.csv
```

Исторические реализации доступны по прежним командам. Для TinyStories локальный каталог должен содержать модель и совместимые файлы GPT-2 tokenizer; на Hugging Face в этом checkpoint tokenizer установлен как GPT-2.

```bash
python run_experiment.py --data .cache/legacy.json --out artifacts/sgd-n160
python run_sft.py --device cpu --data .cache/legacy.json --out artifacts/tiny-n160
```

## Метрики и артефакты

- Instruction и padding маскируются `-100`. Для токена ответа в позиции `t` используется логит позиции `t-1`. Градиенты нормируются по числу всех целевых токенов за optimizer step, включая неполный батч. Поддерживаются многотокенные ответы и опциональный EOS.
- `lm_loss` — full-vocabulary NLL на токенах правильного ответа, в натах на целевой токен. `classification_log_loss` — NLL истинного класса после нормировки вероятностей двух полных взаимоисключающих продолжений. Эти loss имеют разные шкалы.
- В `request.json` лежит дизайн серии. `steps.jsonl` содержит каждый optimizer step, LR, норму градиента до clipping, время и память. `validation.jsonl` содержит замеры по эпохам, `result.json` — сводку. Сжатые `*_predictions.jsonl.gz` содержат предсказания и вероятности. Локальные `checkpoint/` содержат веса, tokenizer, optimizer и scheduler state.
- `statistics.json` включает среднее, выборочное SD, 95% t-интервал, seed-дельты, Cohen’s dz, двухсторонний sign-flip test и поправку Холма на четыре контраста по каждой метрике и N. Интервалы описывают изменчивость по seed при фиксированном test. Accuracy, macro F1, accuracy-дельты, loss, LR, градиенты, confusion matrices и сравнение baseline публикуются отдельными графиками.
- На CUDA логируется пиковая память allocator. На MPS хранится максимум по замерам после optimizer step и RSS процесса. Они измеряются разными способами, а RSS содержит и общую память процесса.

Исторические результаты исходного проекта сохранены в [первоначальном README](reports/historical-readme.md).

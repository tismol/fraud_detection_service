В папке `./train_data` хранятся данные `train.csv` из сорвенования и ноутбук с обучением модели.

## Быстрый старт
> Сервис выполняется один раз; `input/test.csv` должен существовать до старта контейнера.
### Соберите образ

```bash
docker build -t fraud_detector .
```

### Запустите контейнер

```bash
docker run --rm \
  -v "$PWD/input":/app/input \
  -v "$PWD/output":/app/output \
  -v "$PWD/models":/app/models \
  fraud_detector
```

---

## Результаты и формат выходных файлов

В каталоге `./output` появятся:

* `sample_submission.csv` - результат работы модели,
* `top5_feature_importances.json` - топ 5 самых важных фич: `{ "feature": importance, ... }`,
* `density_plot.png` - график плотности предсказанных моделью скоров.

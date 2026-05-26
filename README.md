# Лабораторная работа №6. Механизм внимания. Трансформеры

Цель: реализовать систему машинного перевода с русского на мокшанский на основе трансформера.
В проекте используется символьная токенизация и набор данных, чтобы проверить пайплайн обучения.


## Формат данных
Каждая строка — это пара `русский<TAB>мокшанский`.

## Запуск
```powershell
pip install -r requirements.txt
python -m src.train --data_dir data --out_dir artifacts --epochs 20
python -m src.translate --text "я люблю весенний лес" --checkpoint artifacts/model.pt
```

## Вывод программы
```
python -m src.train --data_dir data --out_dir artifacts --epochs 20
epoch 1: train_loss=0.5174 valid_loss=0.0226
epoch 2: train_loss=0.1241 valid_loss=0.0054
epoch 3: train_loss=0.0948 valid_loss=0.0029
epoch 4: train_loss=0.0453 valid_loss=0.0024
epoch 5: train_loss=0.0833 valid_loss=0.0048
epoch 6: train_loss=0.1399 valid_loss=0.0044
epoch 7: train_loss=0.0264 valid_loss=0.0030
epoch 8: train_loss=0.0347 valid_loss=0.2767
epoch 9: train_loss=0.0966 valid_loss=0.0018
epoch 10: train_loss=0.0549 valid_loss=0.0034
epoch 11: train_loss=0.0524 valid_loss=0.0107
epoch 12: train_loss=0.0422 valid_loss=0.0158
epoch 13: train_loss=0.0615 valid_loss=0.0028
epoch 14: train_loss=0.0289 valid_loss=0.0020
epoch 15: train_loss=0.0475 valid_loss=0.0009
epoch 16: train_loss=0.0508 valid_loss=0.0010
epoch 17: train_loss=0.0585 valid_loss=0.0031
epoch 18: train_loss=0.0663 valid_loss=0.0003
epoch 19: train_loss=0.0580 valid_loss=0.0018
epoch 20: train_loss=0.0391 valid_loss=0.0025
saved: artifacts\model.pt

python -m src.translate --text "я люблю весенний лес" --checkpoint artifacts/model.pt
мон кельгса тундань вирть
```
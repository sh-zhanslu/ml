# Частые ошибки и как чинить

## KeyError: 'column_name'
Причина: неправильное имя столбца.
Фикс: посмотреть data.columns.tolist() в ячейке 1 и подставить точное имя.

## ValueError: could not convert string to float
Причина: в числовом столбце остались строки (например '?' или пробелы).
Фикс: pd.to_numeric(df[col], errors='coerce') перед обработкой пропусков.

## ValueError: Input contains NaN
Причина: скейлер получил NaN.
Фикс: сначала обработать пропуски (ячейка 6), потом скейлер (ячейка 8).

## ValueError: y contains previously unseen labels
Причина: stratify при редком классе.
Фикс: убрать stratify или объединить редкие классы.

## get_dummies даёт разные колонки в train и test
Фикс: test = test.reindex(columns=train.columns, fill_value=0)

## Лестница не удалилась
Фикс: print(df['target'].unique()) и посмотреть точное написание класса,
затем добавить его в stairs_names.

## FileNotFoundError: data.csv
Фикс: проверить, что ноутбук лежит в той же папке, что и csv.
Или указать полный путь: pd.read_csv('/path/to/data.csv').

## GroupShuffleSplit не работает
Фикс: проверить, что group_col реально есть в df.columns.
Если ID нет — group_col = None, сработает train_test_split.

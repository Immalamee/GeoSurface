# GeoSurface Unified

GeoSurface восстанавливает геологические поверхности по сеткам GRD и профильным данным SHP или CSV. Сборка `unified-extrapolation-2` поддерживает интерполяцию между профилями, экстраполяцию за пределы покрытия наблюдений и увязку соседних горизонтов.

## Запуск на Windows

1. Установите 64-разрядный Python 3.11 или 3.12 с `tkinter`.
2. Запустите `INSTALL_DEPENDENCIES.bat` из корня проекта.
3. Откройте `START_GEOSURFACE.bat` и выберите нужный режим в окне программы.

Требования к данным, настройка расчёта и описание результатов есть в [руководстве](READ_ME_RU.md). Для настройки профильного проекта используйте [пример конфигурации](profile_project.example.json).

## Структура проекта

| Путь | Содержимое |
| --- | --- |
| [`code/src/geosurface_plugin/`](code/src/geosurface_plugin/) | Интерфейс и расчётные модули |
| [`code/tests/`](code/tests/) | Автоматические тесты |
| [`validation/`](validation/) | Отчёты и журналы контрольных прогонов сборки |
| [`run_geosurface.py`](run_geosurface.py) | Основная точка входа |
| [`run_stage2.py`](run_stage2.py) | Отдельный запуск этапа увязки GRD |

[Заметки к сборке](RELEASE_NOTES_RU.md) · [Источники алгоритмов](ALGORITHM_SOURCES.md) · [Метаданные сборки](BUILD_INFO.json)

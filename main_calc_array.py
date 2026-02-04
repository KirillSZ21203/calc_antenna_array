import argparse
import os.path
import tomllib
from sys import exit

import matplotlib.pyplot as plt

from antarray.data import CalcResults
from antarray.tasks import Tasks, TOMLError
from antarray.tools import get_lambda


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("filename")
    return parser.parse_args()


def main():
    args = parse_args()
    input_fname = args.filename

    # Загрузка файла с заданием
    print(f"Файл с заданием: {input_fname}")
    try:
        with open(input_fname, encoding="utf-8") as fp:
            input_toml = fp.read()
    except OSError:
        print(f"[E] Ошибка чтения файла с заданием: {input_fname}")
        exit(1)

    workdir = os.path.dirname(input_fname)
    try:
        toml_dict = tomllib.loads(input_toml)
    except ValueError as err:
        print(f"[E] Ошибка разбора файла с заданием ({input_fname}).")
        exit(1)

    # Разбор задания
    try:
        tasks = Tasks(toml_dict, workdir)
        freq = tasks.frequency
        coord = tasks.coord
    except TOMLError as err:
        print(f"[E] Ошибка формата файла с заданием. {err}")
        exit(1)

    wavelength = get_lambda(freq)

    print(f"Частота: {freq / 1e9} ГГц")
    print(f"Длина волны: {wavelength / 1e-3:.3f} мм")
    print(f"Число элементов: {coord.shape[0]}")

    results = CalcResults()
    try:
        task_list = tasks.tasks
    except TOMLError as err:
        print(f"[E] Ошибка раздела с заданием. {err}")
        exit(1)

    for task in task_list:
        print(f"\nВыполнение задачи: {task.name}")
        task.run(results)

    if results.show_graph:
        plt.show()


if __name__ == "__main__":
    main()

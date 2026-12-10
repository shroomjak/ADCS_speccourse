# -*- coding: utf-8 -*-
"""
Главная программа: CLI. Запрашивает начальную угловую скорость КА (град/с,
связанная СК), коэффициент ускорения времени и длительность моделирования.
Параметры системы, ограничения, начальные скорости маховиков и закон
управления задаются в stabilization_sim.py.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # корень репозитория

import numpy as np
import matplotlib.pyplot as plt

from common.attitude_math import DEG
from stabilization_sim import J_TOTAL, J_WHEEL, W_MAX, build_windows

def read_floats(prompt, n):
    while True:
        raw = input(prompt).replace(",", " ").split()
        try:
            vals = np.array([float(v) for v in raw], dtype=float)
            if vals.size == n:
                return vals
        except ValueError:
            pass
        print(f"  Ожидалось {n} чисел через пробел или запятую. Повторите ввод.")

def main():
    print("=== Стабилизация угловой скорости КА маховиками (релейный закон) ===")
    w0 = read_floats("Начальная угловая скорость КА: wx wy wz [град/с]: ", 3) * DEG

    # осуществимость: момент корпуса должен поместиться в маховики
    over = np.abs(J_TOTAL * w0) > J_WHEEL * W_MAX
    for i in np.flatnonzero(over):
        print(f"  внимание: по оси {'xyz'[i]} момент {abs(J_TOTAL[i]*w0[i]):.2f} Н*м*с больше "
              f"ёмкости маховика {J_WHEEL[i]*W_MAX:.2f} Н*м*с - нулевая скорость недостижима")

    speed = float(input("Коэффициент ускорения времени (1 = реальное время): ") or 1)
    T = float(input("Длительность моделирования T [с]: ") or 120)
    figs, ani, sim = build_windows(w0, speed=speed, T=T)
    plt.show()

if __name__ == "__main__":
    main()

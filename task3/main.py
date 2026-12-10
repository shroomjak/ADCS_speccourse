# -*- coding: utf-8 -*-
"""
Главная программа: CLI.
Запрашивает тип задания начальной ориентации (1 - углы Эйлера, 2 - углы Крылова,
3 - кватернион), саму ориентацию, начальную угловую скорость КА, коэффициент
ускорения времени и длительность моделирования. Параметры системы, ограничения,
начальные скорости маховиков и закон управления задаются в stabilization_sim.py.
"""
import numpy as np
import matplotlib.pyplot as plt

from adcs_common.attitude_math import DEG, qmul, qz, qx, qy
from stabilization_sim import J_TOTAL, J_WHEEL, W_MAX, WHEEL_W0, build_windows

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

def read_mode():
    while True:
        try:
            m = int(input("Тип ориентации (1 - Эйлер, 2 - Крылов, 3 - кватернион): "))
            if m in (1, 2, 3):
                return m
        except ValueError:
            pass
        print("  Введите 1, 2 или 3.")

def main():
    print("=== Стабилизация угловой скорости КА маховиками (релейный закон) ===")
    print("Ограничения и закон управления - в stabilization_sim.py.\n")
    mode = read_mode()
    if mode == 1:
        a0 = read_floats("Начальные углы: psi theta phi [град]: ", 3) * DEG
        q0 = qmul(qmul(qz(a0[0]), qx(a0[1])), qz(a0[2]))
    elif mode == 2:
        a0 = read_floats("Начальные углы: psi theta gamma [град]: ", 3) * DEG
        q0 = qmul(qmul(qz(a0[0]), qy(a0[1])), qx(a0[2]))
    else:
        q0 = read_floats("Начальный кватернион: q0 q1 q2 q3: ", 4)
        q0 = q0 / np.linalg.norm(q0)
    w0 = read_floats("Начальная угловая скорость КА: wx wy wz [град/с]: ", 3) * DEG

    # оценка осуществимости по осям: момент должен поместиться в маховик
    H0 = J_TOTAL * w0 + J_WHEEL * WHEEL_W0
    for i in np.flatnonzero(np.abs(H0) > J_WHEEL * W_MAX):
        print(f"  внимание: по оси {'xyz'[i]} момент {abs(H0[i]):.2f} Н*м*с больше ёмкости "
              f"маховика {J_WHEEL[i]*W_MAX:.2f} Н*м*с - полностью погасить скорость не удастся")

    speed = float(input("Коэффициент ускорения времени (1 = реальное время): ") or 1)
    T = float(input("Длительность моделирования T [с]: ") or 120)

    figs, ani, sim = build_windows(q0, w0, speed=speed, T=T)
    plt.show()

if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
Главная программа: CLI.
Запрашивает тип задания начальной ориентации (1 - углы Эйлера, 2 - углы Крылова,
3 - кватернион), саму ориентацию, коэффициент ускорения времени и длительность.
Начальные угловые скорости, параметры системы и ускорения маховиков
задаются программно в attitude_simulation.py.
"""
import numpy as np
import matplotlib.pyplot as plt

from adcs_common.attitude_math import DEG, qmul, qz, qx, qy
from attitude_simulation import build_windows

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
    print("=== Динамика корпуса с маховиками: заданные ускорения маховиков ===")
    print("Ускорения - функция wheel_accelerations(t) в attitude_simulation.py.\n")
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
    speed = float(input("Коэффициент ускорения времени (1 = реальное время): ") or 1)
    omega0 = read_floats("Начальная угловая скорость аппарата: wx wy wz [град/с]: ", 3) * DEG
    wheel_w0 = read_floats("Начальная угловая скорость маховиков: wx wy wz [град/с]: ", 3) * DEG
    T = float(input("Длительность моделирования T [с]: ") or 60)

    figs, ani, sim = build_windows(q0, omega0=omega0, wheel_w0=wheel_w0, speed=speed, T=T)
    plt.show()

if __name__ == "__main__":
    main()

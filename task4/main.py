# -*- coding: utf-8 -*-
"""
Главная программа ТЗ 4: CLI. Запрашивает файл TLE и КА, модель (1 - уравнения в
инерциальной СК, 2 - в орбитальной СК), начальную ориентацию (Эйлер / Крылов /
кватернион), начальные угловые скорости корпуса и маховиков, ускорение времени
и длительность. Параметры КА, демпфера, программа ускорений маховиков и шаги -
в gravity_sim.py. Требуется: pip install sgp4.

Модель 1: ориентация относительно ИСК, omega - абсолютная скорость [град/с].
Модель 2: ориентация относительно орбитальной СК, omega_rel [град/с];
          нули (углы 0 0 0, omega_rel = 0) - Oz1 в надир.
"""
import numpy as np
import matplotlib.pyplot as plt

from adcs_common.attitude_math import DEG, qmul, qz, qx, qy
from adcs_common.orbit import Orbit, read_tle_file, find_tle
from gravity_sim import (InertialSim, OrbitalSim, build_windows, J_TOTAL, J_WHEEL, K_DAMP,
    DEFAULT_TLE_FILE, DEFAULT_SAT, DEFAULT_SPEED, DEFAULT_T, ORBIT_GRID_DT, ORBIT_MARGIN)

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

def read_int(prompt, allowed):
    while True:
        try:
            m = int(input(prompt))
            if m in allowed:
                return m
        except ValueError:
            pass
        print(f"  Введите одно из: {sorted(allowed)}.")

def main():
    print("=== Корпус с маховиками на орбите: гравитационный момент (SGP4) ===")
    print(f"J = {J_TOTAL} кг*м^2, Jr = {J_WHEEL} кг*м^2, K_DAMP = {K_DAMP:g} Н*м*с")
    print("Ускорения маховиков - wheel_accelerations(t), остальное - в gravity_sim.py.\n")
    path = input(f"Файл TLE [{DEFAULT_TLE_FILE}]: ").strip() or DEFAULT_TLE_FILE
    entries = read_tle_file(path)
    key = (input(f"КА: часть имени или номер 1..{len(entries)} [{DEFAULT_SAT}]: ").strip()
           or DEFAULT_SAT)
    name, l1, l2 = find_tle(entries, int(key) if key.isdigit() else key)
    print(f"  выбран: {name}")

    model = read_int("Модель (1 - инерциальная СК, 2 - орбитальная СК): ", {1, 2})
    mode = read_int("Тип ориентации (1 - Эйлер, 2 - Крылов, 3 - кватернион): ", {1, 2, 3})
    if mode == 1:
        a0 = read_floats("Начальные углы: psi theta phi [град]: ", 3) * DEG
        q0 = qmul(qmul(qz(a0[0]), qx(a0[1])), qz(a0[2]))
    elif mode == 2:
        a0 = read_floats("Начальные углы: psi theta gamma [град]: ", 3) * DEG
        q0 = qmul(qmul(qz(a0[0]), qy(a0[1])), qx(a0[2]))
    else:
        q0 = read_floats("Начальный кватернион: q0 q1 q2 q3: ", 4)
    w0 = read_floats("Начальная угловая скорость КА wx wy wz [град/с]: ", 3) * DEG
    wr0 = read_floats("Начальная угловая скорость маховиков wx wy wz [град/с]: ", 3) * DEG

    speed = float(input(f"Коэффициент ускорения времени (1 = реальное время) "
                        f"[{DEFAULT_SPEED:g}]: ") or DEFAULT_SPEED)
    T = float(input(f"Длительность моделирования T [с] [{DEFAULT_T:g}]: ") or DEFAULT_T)

    orbit = Orbit(l1, l2, t_max=T + ORBIT_MARGIN, dt=ORBIT_GRID_DT)
    cls = InertialSim if model == 1 else OrbitalSim
    sim = cls(orbit, q0, w0, wr0)
    figs, ani, sim = build_windows(sim, speed=speed, T=T)
    plt.show()

if __name__ == "__main__":
    main()

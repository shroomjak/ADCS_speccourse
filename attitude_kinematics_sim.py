# -*- coding: utf-8 -*-
"""
Имитация кинематики вращения связанной системы координат (СК) OX1Y1Z1,
жёстко закреплённой на твёрдом теле, относительно инерциальной СК OXYZ.

Варианты параметризации ориентации (выбирается в консоли):
  1 - углы Эйлера: прецессия psi (вокруг OZ), нутация theta (вокруг линии узлов),
      собственное вращение phi (вокруг OZ1); последовательность Z-X-Z
  2 - углы Крылова (Тэйта-Брайана): курс psi, тангаж theta, крен gamma;
      последовательность 3-2-1
  3 - кватернион поворота q = (q0, q1, q2, q3)

Соглашения:
  - матрица ориентации C (DCM) переводит координаты из инерциальной СК в связанную:
        v_связ = C @ v_инерт
  - угловая скорость w задана проекциями на оси СВЯЗАННОЙ СК;
  - уравнение Пуассона: C' = -[w x] C, где [w x] - кососимметрическая матрица;
  - кватернионное уравнение: q' = 0.5 * q (o) (0, w) - произведение Гамильтона.

Обработка вырожденных ("неустойчивых") положений:
  уравнения для углов Эйлера вырождаются при sin(theta) = 0 (theta = 0, pi),
  уравнения для углов Крылова - при cos(theta) = 0 (theta = +-pi/2): скорости
  углов содержат деление на эти величины и неограниченно растут. Поэтому
  ориентация параллельно интегрируется кватернионом (он лишён сингулярностей),
  а в зоне вырождения углы не интегрируются, а извлекаются из кватерниона.
  Физика вращения при этом не искажается; при выходе угла theta из зоны
  вырождения интегрирование угловых уравнений возобновляется.
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

plt.rcParams["font.family"] = "DejaVu Sans"   # гарантия кириллицы в подписях

DEG = np.pi / 180.0
EPS_BAND = 0.02   # полуширина зоны вырождения, рад (~1.1 градуса)
H = 1e-3          # шаг интегрирования, с
FRAME_DT = 0.02   # модельное время на один кадр анимации, с

# --------------------- базовые операции ---------------------

def skew(w):
    return np.array([[0.0, -w[2], w[1]],
                     [w[2],  0.0, -w[0]],
                     [-w[1], w[0], 0.0]])

def qmul(a, b):
    # произведение Гамильтона кватернионов (w, x, y, z)
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                     w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2])

def qz(a): return np.array([np.cos(a/2), 0.0, 0.0, np.sin(a/2)])
def qx(a): return np.array([np.cos(a/2), np.sin(a/2), 0.0, 0.0])
def qy(a): return np.array([np.cos(a/2), 0.0, np.sin(a/2), 0.0])

def A1(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
def A2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
def A3(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

def dcm_from_quat(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)],
                     [2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)],
                     [2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)]])

# --------------------- параметризации ориентации ---------------------

def dcm_euler(a):      # a = (psi, theta, phi), Z-X-Z
    return A3(a[2]) @ A1(a[1]) @ A3(a[0])

def dcm_krylov(a):     # a = (psi, theta, gamma), 3-2-1
    return A1(a[2]) @ A2(a[1]) @ A3(a[0])

def euler_rates(a, w):
    # прямые кинематические уравнения Эйлера, разрешённые относительно производных углов
    psi, th, phi = a
    st = np.sin(th)
    if abs(st) < 1e-9:                      # защита от деления на ноль внутри RK4
        st = 1e-9 if st >= 0.0 else -1e-9
    thd  = w[0]*np.cos(phi) - w[1]*np.sin(phi)
    psid = (w[0]*np.sin(phi) + w[1]*np.cos(phi)) / st
    phid = w[2] - psid*np.cos(th)
    return np.array([psid, thd, phid])

def krylov_rates(a, w):
    # прямые кинематические уравнения Крылова (курс-тангаж-крен)
    psi, th, gam = a
    ct = np.cos(th)
    if abs(ct) < 1e-9:
        ct = 1e-9 if ct >= 0.0 else -1e-9
    thd  = w[1]*np.cos(gam) - w[2]*np.sin(gam)
    psid = (w[1]*np.sin(gam) + w[2]*np.cos(gam)) / ct
    gamd = w[0] + psid*np.sin(th)
    return np.array([psid, thd, gamd])

def euler_from_dcm(C):
    # извлечение углов Эйлера; theta принадлежит [0, pi] (главная ветвь)
    th  = np.arccos(np.clip(C[2, 2], -1.0, 1.0))
    psi = np.arctan2(C[2, 0], -C[2, 1])
    phi = np.arctan2(C[0, 2], C[1, 2])
    return np.array([psi, th, phi])

def krylov_from_dcm(C):
    # извлечение углов Крылова; theta принадлежит [-pi/2, pi/2]
    th  = -np.arcsin(np.clip(C[0, 2], -1.0, 1.0))
    psi = np.arctan2(C[0, 1], C[0, 0])
    gam = np.arctan2(C[1, 2], C[2, 2])
    return np.array([psi, th, gam])

def in_band(mode, a):
    # признак нахождения в зоне вырождения угловой параметризации
    if mode == 1:
        return abs(np.sin(a[1])) < EPS_BAND
    if mode == 2:
        return abs(np.cos(a[1])) < EPS_BAND
    return False

# --------------------- интегратор и модель ---------------------

def rk4(f, x, h, w):
    k1 = f(x, w)
    k2 = f(x + 0.5*h*k1, w)
    k3 = f(x + 0.5*h*k2, w)
    k4 = f(x + h*k3, w)
    return x + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)

def quat_deriv(q, w):
    return 0.5 * qmul(q, np.array([0.0, w[0], w[1], w[2]]))

class KinematicsSim:
    """Совместное интегрирование: кватернион (всегда) + углы (вне зоны вырождения)."""
    def __init__(self, mode, a0, q0, w):
        self.mode = mode
        self.a = np.array(a0, dtype=float)   # углы выбранной параметризации
        self.q = np.array(q0, dtype=float)   # кватернион ориентации
        self.w = np.array(w, dtype=float)    # угловая скорость, связанная СК
        self.t = 0.0
        self.band_entries = 0                # счётчик входов в зону вырождения
        self._in_band = False
        self.max_dcm_err = 0.0               # рассогласование углов и кватерниона

    def step(self, h):
        self.q = rk4(quat_deriv, self.q, h, self.w)
        self.q /= np.linalg.norm(self.q)
        if self.mode in (1, 2):
            if in_band(self.mode, self.a):
                # вырождение: углы не интегрируем, а восстанавливаем из кватерниона
                if not self._in_band:
                    self.band_entries += 1
                    self._in_band = True
                self.a = euler_from_dcm(dcm_from_quat(self.q)) if self.mode == 1 \
                    else krylov_from_dcm(dcm_from_quat(self.q))
            else:
                self._in_band = False
                rates = euler_rates if self.mode == 1 else krylov_rates
                self.a = rk4(rates, self.a, h, self.w)
                # контроль согласованности углового и кватернионного каналов
                C_a = dcm_euler(self.a) if self.mode == 1 else dcm_krylov(self.a)
                err = np.abs(C_a - dcm_from_quat(self.q)).max()
                self.max_dcm_err = max(self.max_dcm_err, err)
        self.t += h

# --------------------- консольный ввод ---------------------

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
            m = int(input("Вариант параметризации (1 - Эйлер, 2 - Крылов, 3 - кватернион): "))
            if m in (1, 2, 3):
                return m
        except ValueError:
            pass
        print("  Введите 1, 2 или 3.")

# --------------------- визуализация ---------------------

def build(mode, a0, q0, w, speed=1.0, T=60.0):
    """Создаёт окно анимации. Возвращает (fig, ani, sim)."""
    sim = KinematicsSim(mode, a0, q0, w)
    n_sub = max(1, int(round(FRAME_DT*speed / H)))   # подшагов на кадр

    fig = plt.figure(figsize=(13.5, 6.5))
    fig.suptitle("Кинематика связанной СК: " +
                 {1: "углы Эйлера (Z-X-Z)", 2: "углы Крылова (3-2-1)",
                  3: "кватернион"}[mode], fontsize=12)

    # Единая сетка 3x2: левая колонка целиком отдана 3D-полю, правая - трём графикам.
    # tight_layout здесь не применяется: он некорректно раскладывает смешанную
    # композицию из 3D-оси и 2D-осей, созданных в разных подсетках, и назначает
    # одному из графиков позицию поверх 3D-поля.
    gs = fig.add_gridspec(3, 2)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax3d.set_xlim(-1.25, 1.25); ax3d.set_ylim(-1.25, 1.25); ax3d.set_zlim(-1.25, 1.25)
    ax3d.set_box_aspect((1, 1, 1))
    ax3d.set_xlabel("X"); ax3d.set_ylabel("Y"); ax3d.set_zlabel("Z")

    # опорная (инерциальная) СК - неподвижные стрелки
    base_cols = ["0.55", "0.55", "0.55"]
    for i, lab in enumerate("XYZ"):
        v = np.zeros(3); v[i] = 1.0
        ax3d.quiver(0, 0, 0, *v, color=base_cols[i], linewidth=1.5, arrow_length_ratio=0.07)
        ax3d.text(*(v*1.12), lab, color="0.35")

    body_cols = ["#d62728", "#2ca02c", "#1f77b4"]   # X1, Y1, Z1
    body_art = []

    # правая колонка - графики
    axp = [fig.add_subplot(gs[i, 1]) for i in range(3)]
    # в режиме 3 на первом графике 4 кривые (компоненты q), на третьем 3 (углы);
    # каждому графику нужен СВОЙ набор объектов Line2D - по одному на кривую
    if mode == 3:
        line_specs = [["q0", "q1", "q2", "q3"], [None], ["psi", "theta", "gamma"]]
    else:
        line_specs = [[None], [None], [None]]
    lines = []
    for ax, labs in zip(axp, line_specs):
        group = [ax.plot([], [], lw=1.5, label=lab)[0] for lab in labs]
        if labs[0] is not None:
            ax.legend(fontsize=7, loc="best")
        lines.append(group)
    if mode == 1:
        plines = ["psi, град\n(прецессия)", "theta, град\n(нутация)", "phi, град\n(собств. вращ.)"]
    elif mode == 2:
        plines = ["psi, град\n(курс)", "theta, град\n(тангаж)", "gamma, град\n(крен)"]
    else:
        plines = ["компоненты q", "|q|", "экв. углы Крылова,\nград"]

    for ax, lab in zip(axp, plines):
        ax.grid(True)
        ax.set_ylabel(lab, fontsize=8)
    # фиксированные поля вместо tight_layout - раскладка не зависит от версии matplotlib
    fig.subplots_adjust(left=0.055, right=0.975, top=0.90, bottom=0.07,
                        wspace=0.28, hspace=0.55)

    t_h = []
    y_h = []   # углы (рад) либо кватернион, по кадрам

    state = {"stopped": False}

    def update(_):
        if state["stopped"]:
            return []
        for _ in range(n_sub):
            sim.step(H)
        t_h.append(sim.t)
        if mode == 3:
            y_h.append(sim.q.copy())
        else:
            y_h.append(sim.a.copy())

        # --- 3D: перерисовка связанной СК ---
        C = dcm_from_quat(sim.q)
        for art in body_art:
            art.remove()
        body_art.clear()
        for i, lab in enumerate(("X1", "Y1", "Z1")):
            vec = C[i, :]   # i-я ось связанной СК в координатах инерциальной СК
            body_art.append(ax3d.quiver(0, 0, 0, vec[0], vec[1], vec[2],
                                        color=body_cols[i], linewidth=2.5,
                                        arrow_length_ratio=0.09))
            body_art.append(ax3d.text(*(vec*1.12), lab, color=body_cols[i],
                                       fontsize=11, fontweight="bold"))

        # --- текстовая строка состояния ---
        wdeg = sim.w / DEG
        if mode == 3:
            q = sim.q
            ang = krylov_from_dcm(C) / DEG
            info = (f"t = {sim.t:7.2f} с   q = ({q[0]:+.3f}, {q[1]:+.3f}, "
                    f"{q[2]:+.3f}, {q[3]:+.3f})   |q| = {np.linalg.norm(q):+.3f}\n"
                    f"экв. Крылов: psi = {ang[0]:+7.2f}  theta = {ang[1]:+7.2f}  "
                    f"gamma = {ang[2]:+7.2f} град\n"
                    f"омега (связ. СК) = ({wdeg[0]:+.2f}, {wdeg[1]:+.2f}, "
                    f"{wdeg[2]:+.2f}) град/с")
        else:
            ang = sim.a / DEG
            sing = f"входов в зону вырождения: {sim.band_entries}" if mode in (1, 2) else ""
            info = (f"t = {sim.t:7.2f} с\n"
                    f"psi = {ang[0]:+8.2f}   theta = {ang[1]:+8.2f}   "
                    f"{'phi' if mode == 1 else 'gamma'} = {ang[2]:+8.2f} град   {sing}\n"
                    f"омега (связ. СК) = ({wdeg[0]:+.2f}, {wdeg[1]:+.2f}, "
                    f"{wdeg[2]:+.2f}) град/с")
        ax3d.set_title(info, fontsize=9, loc="left")

        # --- графики справа ---
        if mode == 3:
            Q = np.array(y_h)
            for i in range(4):
                lines[0][i].set_data(t_h, Q[:, i])
            lines[1][0].set_data(t_h, np.abs(np.linalg.norm(Q, axis=1)))
            ang_k = np.array([krylov_from_dcm(dcm_from_quat(qq)) / DEG for qq in y_h])
            for i in range(3):
                lines[2][i].set_data(t_h, ang_k[:, i])
        else:
            Y = np.array(y_h) / DEG
            for i in range(3):
                lines[i][0].set_data(t_h, Y[:, i])
        for ax in axp:
            ax.relim(); ax.autoscale_view()

        if sim.t >= T:
            state["stopped"] = True
            print(f"Моделирование завершено: t = {sim.t:.1f} с, "
                  f"макс. рассогласование каналов = {sim.max_dcm_err:.2e}, "
                  f"входов в зону вырождения = {sim.band_entries}")
        return []

    ani = FuncAnimation(fig, update, interval=20, cache_frame_data=False)
    return fig, ani, sim

# --------------------- главная программа ---------------------

def main():
    print("=== Имитация вращения связанной СК относительно инерциальной ===")
    print("Углы вводятся в градусах, угловая скорость - в градусах/с "
          "(проекции на оси связанной СК).\n")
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
        a0 = krylov_from_dcm(dcm_from_quat(q0))   # справочные углы для отображения
    w = read_floats("Угловая скорость: wx wy wz [град/с]: ", 3) * DEG
    speed = float(input("Коэффициент ускорения времени (1 = реальное время): ") or 1)
    T = float(input("Длительность моделирования T [с]: ") or 60)

    fig, ani, sim = build(mode, a0, q0, w, speed, T)
    plt.show()

if __name__ == "__main__":
    main()

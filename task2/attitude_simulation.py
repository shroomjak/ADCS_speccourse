# -*- coding: utf-8 -*-
"""
Модуль моделирования: течение времени, численное решение кинематических
уравнений при программно заданных угловых ускорениях, анимация и графики.

Модель - надстройка над задачей чистой кинематики с постоянной угловой
скоростью: теперь задаются угловые ускорения eps_i(t) по главным осям
связанной СК (функция angular_accelerations ниже), угловая скорость
интегрируется, а кватернионное уравнение решается в общем виде
(замкнутой формы при переменной w нет).

Состояние: omega (3), q (4), углы Эйлера aE (3), углы Крылова aK (3).
Все каналы интегрируются одновременно и обязаны давать одну ориентацию;
кватернион лишён сингулярностей и служит опорой: в зонах вырождения
угловых параметризаций углы не интегрируются, а извлекаются из кватерниона.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from attitude_math import (DEG, dcm_from_quat, dcm_euler, dcm_krylov,
    euler_rates, krylov_rates, euler_from_dcm, krylov_from_dcm, in_band,
    quat_rates)

OMEGA0 = np.array([0.0, 0.0, 0.0])   # начальная угловая скорость, рад/с (правится в коде)

def angular_accelerations(t):
    """Угловые ускорения (eps1, eps2, eps3), рад/с^2, по главным осям связанной СК -
    явные функции времени моделирования. Задаются вручную.
    Базовый сценарий: нулевые ускорения.
    Примеры:
        return (0.01, 0.0, 0.0)                          # постоянный разгон вокруг оси 1
        return (0.02*np.sin(0.3*t), 0.0, 0.05*(t < 10))  # гармоника + импульс
    """
    return (0.02*np.sin(0.3*t), 0.0, 0.05*(t < 10))

H_STEP = 1e-3     # шаг интегрирования, с
FRAME_DT = 0.02   # модельное время на один кадр анимации, с

def rk4(f, x, h, t):
    # классический RK4 для неавтономной системы x' = f(x, t)
    k1 = f(x, t)
    k2 = f(x + 0.5*h*k1, t + 0.5*h)
    k3 = f(x + 0.5*h*k2, t + 0.5*h)
    k4 = f(x + h*k3, t + h)
    return x + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)

class AttitudeSim:
    """Состояние движения и его интегрирование с заданными ускорениями."""
    def __init__(self, mode, q0, w0=None, eps_func=angular_accelerations):
        self.mode = mode
        self.eps = eps_func
        self.t = 0.0
        self.omega = OMEGA0.copy() if w0 is None else np.array(w0, dtype=float)
        self.q = np.array(q0, dtype=float)
        self.q /= np.linalg.norm(self.q)
        C0 = dcm_from_quat(self.q)
        self.aE = euler_from_dcm(C0)
        self.aK = krylov_from_dcm(C0)
        self.band_entries = {1: 0, 2: 0}   # входы в зоны вырождения (Эйлер, Крылов)
        self._in_band = {1: False, 2: False}
        self.max_dcm_err = {1: 0.0, 2: 0.0}   # рассогласование каналов с кватернионом

    def rhs(self, x, t):
        omega, q, aE, aK = x[0:3], x[3:7], x[7:10], x[10:13]
        # блок ускорений: производная угловой скорости задана явно
        wdot = np.asarray(self.eps(t), dtype=float)
        return np.concatenate([wdot, quat_rates(q, omega),
                               euler_rates(aE, omega), krylov_rates(aK, omega)])

    def step(self, h):
        x = np.concatenate([self.omega, self.q, self.aE, self.aK])
        x = rk4(self.rhs, x, h, self.t)
        self.omega = x[0:3]
        self.q = x[3:7] / np.linalg.norm(x[3:7])
        self.aE, self.aK = x[7:10], x[10:13]
        C = dcm_from_quat(self.q)
        # зоны вырождения угловых каналов: углы извлекаются из кватерниона
        for m, attr, ext, dcmf in ((1, "aE", euler_from_dcm, dcm_euler),
                                  (2, "aK", krylov_from_dcm, dcm_krylov)):
            if in_band(m, getattr(self, attr)):
                if not self._in_band[m]:
                    self.band_entries[m] += 1
                    self._in_band[m] = True
                setattr(self, attr, ext(C))
            else:
                self._in_band[m] = False
                err = np.abs(dcmf(getattr(self, attr)) - C).max()
                self.max_dcm_err[m] = max(self.max_dcm_err[m], err)
        self.t += h

def build_animation(mode, q0, w0=None, eps_func=angular_accelerations,
                    speed=1.0, T=60.0):
    """Окно анимации: слева вращающаяся СК, справа графики углов,
    угловой скорости и заданных ускорений. Возвращает (fig, ani, sim)."""
    sim = AttitudeSim(mode, q0, w0, eps_func)
    n_sub = max(1, int(round(FRAME_DT*speed / H_STEP)))

    fig = plt.figure(figsize=(13.5, 6.5))
    fig.suptitle("Кинематика с заданными угловыми ускорениями: " +
                 {1: "углы Эйлера (Z-X-Z)", 2: "углы Крылова (3-2-1)",
                  3: "кватернион"}[mode], fontsize=12)
    gs = fig.add_gridspec(3, 2)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax3d.set_xlim(-1.25, 1.25); ax3d.set_ylim(-1.25, 1.25); ax3d.set_zlim(-1.25, 1.25)
    ax3d.set_box_aspect((1, 1, 1))
    ax3d.set_xlabel("X"); ax3d.set_ylabel("Y"); ax3d.set_zlabel("Z")

    for i, lab in enumerate("XYZ"):
        v = np.zeros(3); v[i] = 1.0
        ax3d.quiver(0, 0, 0, *v, color="0.55", linewidth=1.5, arrow_length_ratio=0.07)
        ax3d.text(*(v*1.12), lab, color="0.35")

    body_cols = ["#d62728", "#2ca02c", "#1f77b4"]
    body_art = []

    # правая колонка: углы, угловая скорость, ускорения
    axp = [fig.add_subplot(gs[i, 1]) for i in range(3)]
    cols3 = ["#1f77b4", "#2ca02c", "#d62728"]
    l_om = [axp[1].plot([], [], lw=1.5, color=c, label=l)[0]
            for c, l in zip(cols3, ("eps1", "eps2", "eps3"))]
    l_w  = [axp[2].plot([], [], lw=1.5, color=c, label=l)[0]
            for c, l in zip(cols3, ("omega1", "omega2", "omega3"))]
    if mode == 1:
        an_labels = ("psi", "theta", "phi")
    elif mode == 2:
        an_labels = ("psi", "theta", "gamma")
    else:
        an_labels = None
    if mode in (1, 2):
        l_an = [axp[0].plot([], [], lw=1.5, color=c, label=l)[0]
                for c, l in zip(cols3, an_labels)]
        l_an_q = [axp[0].plot([], [], lw=1.0, ls="--", color=c)[0] for c in cols3]
        axp[0].set_ylabel("углы, град\n(пунктир - из кватерниона)", fontsize=8)
    else:
        l_an = [axp[0].plot([], [], lw=1.5, color=c, label="Э: " + l)[0]
                for c, l in zip(cols3, ("psi", "theta", "phi"))]
        l_an_q = [axp[0].plot([], [], lw=1.2, ls=":", color=c, label="К: " + l)[0]
                  for c, l in zip(cols3, ("psi", "theta", "gamma"))]
        axp[0].set_ylabel("углы, град\n(Э - Эйлер, К - Крылов)", fontsize=8)
    axp[1].set_ylabel("ускорения, рад/с^2", fontsize=8)
    axp[2].set_ylabel("угловая скорость,\nрад/с", fontsize=8)
    for ax in axp:
        ax.grid(True)
        ax.legend(fontsize=7, loc="best")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.90, bottom=0.07,
                        wspace=0.28, hspace=0.55)

    t_h, om_h, ep_h, aE_h, aK_h, aq_h = [], [], [], [], [], []
    state = {"stopped": False}

    def update(_):
        if state["stopped"]:
            return []
        for _ in range(n_sub):
            sim.step(H_STEP)
        C = dcm_from_quat(sim.q)
        t_h.append(sim.t)
        om_h.append(sim.omega.copy())
        ep_h.append(np.asarray(sim.eps(sim.t), dtype=float))
        aE_h.append(sim.aE.copy())
        aK_h.append(sim.aK.copy())
        if mode in (1, 2):
            aq_h.append(euler_from_dcm(C) if mode == 1 else krylov_from_dcm(C))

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

        if mode == 3:
            q = sim.q
            info = (f"t = {sim.t:8.2f} с   q = ({q[0]:+.3f}, {q[1]:+.3f}, "
                    f"{q[2]:+.3f}, {q[3]:+.3f})   |q|-1 = {np.linalg.norm(q)-1:+.1e}\n"
                    f"omega = ({sim.omega[0]:+.4f}, {sim.omega[1]:+.4f}, "
                    f"{sim.omega[2]:+.4f}) рад/с")
        else:
            ang = (sim.aE if mode == 1 else sim.aK) / DEG
            info = (f"t = {sim.t:8.2f} с   входов в вырождение: "
                    f"Э = {sim.band_entries[1]}, К = {sim.band_entries[2]}\n"
                    f"psi = {ang[0]:+8.2f}   theta = {ang[1]:+8.2f}   "
                    f"{'phi' if mode == 1 else 'gamma'} = {ang[2]:+8.2f} град\n"
                    f"omega = ({sim.omega[0]:+.4f}, {sim.omega[1]:+.4f}, "
                    f"{sim.omega[2]:+.4f}) рад/с")
        ax3d.set_title(info, fontsize=9, loc="left")

        EP = np.array(ep_h); OM = np.array(om_h)
        for i in range(3):
            l_om[i].set_data(t_h, EP[:, i])
            l_w[i].set_data(t_h, OM[:, i])
        if mode in (1, 2):
            A = (np.array(aE_h) if mode == 1 else np.array(aK_h)) / DEG
            AQ = np.array(aq_h) / DEG
            for i in range(3):
                l_an[i].set_data(t_h, A[:, i])
                l_an_q[i].set_data(t_h, AQ[:, i])
        else:
            AE = np.array(aE_h) / DEG
            AK = np.array(aK_h) / DEG
            for i in range(3):
                l_an[i].set_data(t_h, AE[:, i])
                l_an_q[i].set_data(t_h, AK[:, i])
        for ax in axp:
            ax.relim(); ax.autoscale_view()

        if sim.t >= T:
            state["stopped"] = True
            print(f"Моделирование завершено: t = {sim.t:.1f} с\n"
                  f"  рассогласование угловых каналов с кватернионом: "
                  f"Эйлер {sim.max_dcm_err[1]:.2e}, Крылов {sim.max_dcm_err[2]:.2e}\n"
                  f"  входов в зоны вырождения: Эйлер {sim.band_entries[1]}, "
                  f"Крылов {sim.band_entries[2]}")
        return []

    ani = FuncAnimation(fig, update, interval=20, cache_frame_data=False)
    return fig, ani, sim

# -*- coding: utf-8 -*-
"""
Стабилизация угловой скорости КА тремя маховиками при ограничениях на
скорости и ускорения маховиков (надстройка над ТЗ 2: те же уравнения,
те же четыре окна; вместо заданной программы u(t) - обратная связь).
Задача: из начального состояния привести угловые скорости корпуса
как можно ближе к нулю.

Модель (все векторы - проекции на оси связанной СК, главные оси инерции):
    q_dot       = 0.5 * q (o) (0, omega)
    J*omega_dot = (J*omega + Jr*omega_r) x omega - Jr*u
    omega_r_dot = u
  omega   - угловая скорость корпуса; omega_r - скорости маховиков
  относительно корпуса; u - ускорения маховиков (управление);
  J - тензор инерции всей системы (корпус с маховиками), Jr - осевые
  моменты инерции маховиков. Внешних моментов нет: полный кинетический
  момент H = J*omega + Jr*omega_r сохраняется.

Ограничения: |u_i| <= U_MAX;  |omega_r_i| <= W_MAX (в том числе внутри шага).

Закон управления (вариант 1 по ТЗ): по каждой оси маховик разгоняется
с максимально допустимым ускорением в ту же сторону, куда вращается КА, -
реактивный момент -Jr*u тормозит корпус (при omega_i > 0 берётся u_i > 0).
Чтобы вблизи нуля управление не переключалось каждый шаг ("дребезг"),
знак заменён насыщением в узкой окрестности нуля:
    u_i = U_MAX * clip(omega_i / OMEGA_LAYER, -1, 1)
Вне окрестности это релейное управление (максимальное ускорение), внутри -
пропорциональное: omega_i затухает экспоненциально с постоянной времени
tau = J_i*OMEGA_LAYER / (Jr_i*U_MAX). При OMEGA_LAYER -> 0 закон
переходит в идеальное реле.

Предел любого закона: H сохраняется, поэтому скорость по оси обнуляется
полностью, только если момент помещается в маховик, |h_i| <= Jr_i * W_MAX.
Управление пересчитывается каждый шаг интегрирования и на шаге постоянно.

Окна: 1 - интерактивная 3D-сцена; 2 - углы (Эйлер, Крылов); 3 - скорости
корпуса и маховиков по осям x, y, z; 4 - ускорения корпуса и маховиков.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from adcs_common.attitude_math import (DEG, dcm_from_quat, dcm_euler, dcm_krylov,
    euler_rates, krylov_rates, euler_from_dcm, krylov_from_dcm, align_2pi, in_band,
    quat_rates)

# ------------------- параметры системы, ограничения, закон -------------------

J_TOTAL = np.array([3.0, 4.0, 5.0])         # главные моменты инерции системы, кг*м^2
J_WHEEL = np.array([0.02, 0.02, 0.02])      # осевые моменты инерции маховиков, кг*м^2
WHEEL_W0 = np.zeros(3)                      # начальные скорости маховиков (отн. корпуса), рад/с

U_MAX = 1.0           # предел ускорения маховика, рад/с^2
W_MAX = 200.0         # предел скорости маховика, рад/с
OMEGA_LAYER = 2e-4    # полуширина зоны насыщения закона, рад/с
SETTLE_TOL = 1e-3     # порог "достаточно близко к нулю" для отчёта, рад/с

H_STEP = 1e-3      # шаг интегрирования = период обновления управления, с
FRAME_DT = 0.02    # модельное время на один кадр анимации, с
PLOT_EVERY = 3     # графики обновляются каждый PLOT_EVERY-й кадр

class RelayController:
    """Релейное управление с насыщением: максимальное ускорение против скорости КА."""
    def __init__(self, u_max=U_MAX, layer=OMEGA_LAYER):
        self.u_max, self.layer = u_max, layer

    def command(self, omega):
        return self.u_max * np.clip(omega / self.layer, -1.0, 1.0)

def apply_limits(u_cmd, wheel_w, h):
    # |u| <= U_MAX и |Omega + u*h| <= W_MAX на шаге h
    u = np.clip(u_cmd, -U_MAX, U_MAX)
    return np.clip(u, (-W_MAX - wheel_w) / h, (W_MAX - wheel_w) / h)

def rk4(f, x, h, t):
    k1 = f(x, t)
    k2 = f(x + 0.5*h*k1, t + 0.5*h)
    k3 = f(x + 0.5*h*k2, t + 0.5*h)
    k4 = f(x + h*k3, t + h)
    return x + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)

class AttitudeSim:
    """Состояние: omega (3), omega_r (3), q (4), углы Эйлера (3), углы Крылова (3)."""
    def __init__(self, q0, omega0, wheel_w0=WHEEL_W0, controller=None):
        if np.any(np.abs(wheel_w0) > W_MAX):
            raise ValueError("начальная скорость маховика превышает W_MAX")
        self.J, self.Jr = J_TOTAL.copy(), J_WHEEL.copy()
        self.ctrl = controller if controller is not None else RelayController()
        self.t = 0.0
        self.omega = np.array(omega0, dtype=float)
        self.wr = np.array(wheel_w0, dtype=float)
        self.q = np.array(q0, dtype=float)
        self.q /= np.linalg.norm(self.q)
        C0 = dcm_from_quat(self.q)
        self.aE, self.aK = euler_from_dcm(C0), krylov_from_dcm(C0)
        self.band_entries = {1: 0, 2: 0}
        self._in_band = {1: False, 2: False}
        self.max_dcm_err = {1: 0.0, 2: 0.0}
        self._H0, self.max_H_drift = None, 0.0
        self.t_last_above = 0.0       # последний момент, когда max|omega| > SETTLE_TOL

    def control(self, h=H_STEP):
        # измерение omega -> команда закона -> ограничения
        return apply_limits(self.ctrl.command(self.omega), self.wr, h)

    def rhs(self, x, u):
        omega, wr, q, aE, aK = x[0:3], x[3:6], x[6:10], x[10:13], x[13:16]
        H = self.J*omega + self.Jr*wr                   # полный момент, связанная СК
        wdot = (np.cross(H, omega) - self.Jr*u) / self.J
        return np.concatenate([wdot, u, quat_rates(q, omega),
                               euler_rates(aE, omega), krylov_rates(aK, omega)])

    def accelerations(self):
        # ускорения корпуса и маховиков в текущий момент (для графиков)
        u = self.control()
        x = np.concatenate([self.omega, self.wr, self.q, self.aE, self.aK])
        return self.rhs(x, u)[0:3], u

    def step(self, h):
        u = self.control(h)                              # постоянно на шаге
        x = np.concatenate([self.omega, self.wr, self.q, self.aE, self.aK])
        x = rk4(lambda y, t: self.rhs(y, u), x, h, self.t)
        self.omega, self.wr = x[0:3], x[3:6]
        self.q = x[6:10] / np.linalg.norm(x[6:10])
        self.aE, self.aK = x[10:13], x[13:16]
        C = dcm_from_quat(self.q)
        for kind, attr, ext, dcmf in ((1, "aE", euler_from_dcm, dcm_euler),
                                     (2, "aK", krylov_from_dcm, dcm_krylov)):
            a = getattr(self, attr)
            if in_band(kind, a):
                # вырождение: углы извлекаются из кватерниона
                if not self._in_band[kind]:
                    self.band_entries[kind] += 1
                    self._in_band[kind] = True
                setattr(self, attr, align_2pi(ext(C), a))
            else:
                self._in_band[kind] = False
                self.max_dcm_err[kind] = max(self.max_dcm_err[kind],
                                             np.abs(dcmf(a) - C).max())
        # контроль: полный кинетический момент в инерциальной СК постоянен
        H_in = C.T @ (self.J*self.omega + self.Jr*self.wr)
        if self._H0 is None:
            self._H0 = H_in.copy()
        self.max_H_drift = max(self.max_H_drift, np.linalg.norm(H_in - self._H0))
        self.t += h
        if np.abs(self.omega).max() > SETTLE_TOL:
            self.t_last_above = self.t

# ----------------------------- визуализация -----------------------------

AXES = ("x", "y", "z")

def _pair_axes(axs, ylab_body, ylab_wheel, names_body, names_wheel, limit=None):
    # по одной паре линий на ось: корпус - левая шкала, маховик - правая шкала;
    # limit - пунктирные линии предела на шкале маховика
    out = []
    for ax, a, nb, nw in zip(axs, AXES, names_body, names_wheel):
        ax2 = ax.twinx()
        lb, = ax.plot([], [], lw=1.5, color="#1f77b4", label=nb)
        lw_, = ax2.plot([], [], lw=1.5, color="#d62728", label=nw)
        if limit is not None:
            ax2.axhline(+limit, color="0.5", ls="--", lw=0.8)
            ax2.axhline(-limit, color="0.5", ls="--", lw=0.8)
        ax.set_ylabel(ylab_body, color="#1f77b4", fontsize=8)
        ax2.set_ylabel(ylab_wheel, color="#d62728", fontsize=8)
        ax.grid(True)
        ax.legend([lb, lw_], [nb, nw], fontsize=7, loc="upper left")
        out.append((lb, lw_, ax, ax2))
    return out

def build_windows(q0, omega0, speed=1.0, T=120.0, wheel_w0=WHEEL_W0, controller=None):
    """Создаёт четыре окна. Возвращает (figs, ani, sim)."""
    sim = AttitudeSim(q0, omega0, wheel_w0, controller)
    n_sub = max(1, int(round(FRAME_DT*speed / H_STEP)))

    # окно 1: 3D-сцена (вращается мышью)
    fig3 = plt.figure("1: 3D-сцена", figsize=(7.5, 7.5))
    ax3d = fig3.add_subplot(111, projection="3d")
    ax3d.set_xlim(-1.25, 1.25); ax3d.set_ylim(-1.25, 1.25); ax3d.set_zlim(-1.25, 1.25)
    ax3d.set_box_aspect((1, 1, 1))
    ax3d.set_xlabel("X"); ax3d.set_ylabel("Y"); ax3d.set_zlabel("Z")
    for i, lab in enumerate("XYZ"):
        v = np.zeros(3); v[i] = 1.0
        ax3d.quiver(0, 0, 0, *v, color="0.55", linewidth=1.5, arrow_length_ratio=0.07)
        ax3d.text(*(v*1.12), lab, color="0.35")
    body_cols, body_art = ["#d62728", "#2ca02c", "#1f77b4"], []

    # окно 2: углы
    fig_a, (axE, axK) = plt.subplots(2, 1, sharex=True, figsize=(9, 7), num="2: углы")
    cols3 = ["#1f77b4", "#2ca02c", "#d62728"]
    lE = [axE.plot([], [], lw=1.5, color=c, label=l)[0]
          for c, l in zip(cols3, ("psi (прецессия)", "theta (нутация)", "phi (собств. вращение)"))]
    lK = [axK.plot([], [], lw=1.5, color=c, label=l)[0]
          for c, l in zip(cols3, ("psi (курс)", "theta (тангаж)", "gamma (крен)"))]
    axE.set_ylabel("углы Эйлера, град"); axK.set_ylabel("углы Крылова, град")
    axK.set_xlabel("t, с")
    for ax in (axE, axK):
        ax.grid(True); ax.legend(fontsize=8, loc="upper left")

    # окно 3: скорости, окно 4: ускорения (пары корпус/маховик по осям)
    fig_v, axv = plt.subplots(3, 1, sharex=True, figsize=(9, 8), num="3: скорости")
    pv = _pair_axes(axv, "корпус, рад/с", "маховик, рад/с",
                    [f"omega_{a} (корпус)" for a in AXES],
                    [f"Omega_{a} (маховик)" for a in AXES], limit=W_MAX)
    axv[-1].set_xlabel("t, с")
    fig_u, axu = plt.subplots(3, 1, sharex=True, figsize=(9, 8), num="4: ускорения")
    pu = _pair_axes(axu, "корпус, рад/с²", "маховик, рад/с²",
                    [f"omega_dot_{a} (корпус)" for a in AXES],
                    [f"u_{a} (маховик)" for a in AXES], limit=U_MAX)
    axu[-1].set_xlabel("t, с")
    for f in (fig_a, fig_v, fig_u):
        f.tight_layout()

    hist = {k: [] for k in ("t", "om", "wr", "wd", "u", "aE", "aK")}
    state = {"stopped": False, "frame": 0}

    def redraw_plots():
        t = hist["t"]
        AE, AK = np.array(hist["aE"]) / DEG, np.array(hist["aK"]) / DEG
        OM, WR = np.array(hist["om"]), np.array(hist["wr"])
        WD, U = np.array(hist["wd"]), np.array(hist["u"])
        for i in range(3):
            lE[i].set_data(t, AE[:, i]); lK[i].set_data(t, AK[:, i])
            pv[i][0].set_data(t, OM[:, i]); pv[i][1].set_data(t, WR[:, i])
            pu[i][0].set_data(t, WD[:, i]); pu[i][1].set_data(t, U[:, i])
        for ax in (axE, axK):
            ax.relim(); ax.autoscale_view()
        for grp in (pv, pu):
            for _, _, a1, a2 in grp:
                a1.relim(); a1.autoscale_view(); a2.relim(); a2.autoscale_view()
        for f in (fig_a, fig_v, fig_u):
            f.canvas.draw_idle()

    def update(_):
        if state["stopped"]:
            return []
        for _ in range(n_sub):
            sim.step(H_STEP)
        wd, u = sim.accelerations()
        hist["t"].append(sim.t); hist["om"].append(sim.omega.copy())
        hist["wr"].append(sim.wr.copy()); hist["wd"].append(wd); hist["u"].append(u)
        hist["aE"].append(sim.aE.copy()); hist["aK"].append(sim.aK.copy())

        C = dcm_from_quat(sim.q)
        for art in body_art:
            art.remove()
        body_art.clear()
        for i, lab in enumerate(("X1", "Y1", "Z1")):
            vec = C[i, :]   # i-я ось связанной СК в координатах инерциальной СК
            body_art.append(ax3d.quiver(0, 0, 0, *vec, color=body_cols[i], linewidth=2.5,
                                        arrow_length_ratio=0.09))
            body_art.append(ax3d.text(*(vec*1.12), lab, color=body_cols[i],
                                      fontsize=11, fontweight="bold"))
        ax3d.set_title(
            f"t = {sim.t:7.2f} с   max|omega| = {np.abs(sim.omega).max():.2e} рад/с\n"
            f"омега = ({sim.omega[0]:+.4f}, {sim.omega[1]:+.4f}, {sim.omega[2]:+.4f}) рад/с\n"
            f"Омега маховиков = ({sim.wr[0]:+.1f}, {sim.wr[1]:+.1f}, {sim.wr[2]:+.1f}) рад/с",
            fontsize=9, loc="left")

        state["frame"] += 1
        if state["frame"] % PLOT_EVERY == 0:
            redraw_plots()
        if sim.t >= T:
            state["stopped"] = True
            redraw_plots()
            print(f"Моделирование завершено: t = {sim.t:.1f} с\n"
                  f"  конечные |omega_i| = {np.abs(sim.omega)} рад/с\n"
                  f"  время входа и удержания max|omega| < {SETTLE_TOL:g} рад/с: "
                  f"{sim.t_last_above:.2f} с\n"
                  f"  заполнение скорости маховиков: {tuple(np.round(np.abs(sim.wr)/W_MAX, 3))}\n"
                  f"  дрейф полного кинетического момента: {sim.max_H_drift:.2e} Н*м*с\n"
                  f"  рассогласование угловых каналов с кватернионом: "
                  f"Эйлер {sim.max_dcm_err[1]:.2e}, Крылов {sim.max_dcm_err[2]:.2e}")
        return []

    ani = FuncAnimation(fig3, update, interval=20, cache_frame_data=False)
    return (fig3, fig_a, fig_v, fig_u), ani, sim

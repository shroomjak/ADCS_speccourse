# -*- coding: utf-8 -*-
"""
Стабилизация угловой скорости КА тремя маховиками при ограничениях на
скорости и ускорения маховиков. Задача: из начального состояния привести
угловые скорости корпуса как можно ближе к нулю.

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
знаковая функция заменена насыщением в узкой окрестности нуля:
    u_i = U_MAX * clip(omega_i / OMEGA_LAYER, -1, 1)
Вне окрестности это ровно релейное управление (максимальное ускорение),
при OMEGA_LAYER -> 0 закон переходит в идеальное реле sign(omega_i).

Результат определяется сохранением H: нулевая скорость достижима, только
если момент помещается в маховики, |h_i| <= Jr_i * W_MAX (иначе по оси
остаётся ненулевая скорость; это предел любого закона, а не недостаток реле).
Управление пересчитывается каждый шаг интегрирования и на шаге постоянно.

Окна: 1 - 3D-сцена; 2 - угловые скорости КА по осям (линейный и
логарифмический масштаб); 3 - ускорения маховиков; 4 - скорости маховиков.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from common.attitude_math import dcm_from_quat, quat_rates

# ---------------- параметры системы, ограничения, закон управления ----------------

J_TOTAL = np.array([3.0, 4.0, 5.0])      # главные моменты инерции системы, кг*м^2
J_WHEEL = np.array([0.02, 0.02, 0.02])   # осевые моменты инерции маховиков, кг*м^2
WHEEL_W0 = np.zeros(3)                   # начальные скорости маховиков, рад/с
Q0 = np.array([1.0, 0.0, 0.0, 0.0])      # начальная ориентация (кватернион)

U_MAX = 2.0           # предел ускорения маховика, рад/с^2
W_MAX = 200.0         # предел скорости маховика, рад/с
OMEGA_LAYER = 2e-4    # полуширина зоны насыщения закона, рад/с
SETTLE_TOL = 1e-3     # порог "достаточно близко к нулю" для отчёта, рад/с

H_STEP = 1e-3         # шаг интегрирования = период обновления управления, с
FRAME_DT = 0.02       # модельное время на кадр анимации, с
PLOT_EVERY = 3        # графики обновляются каждый PLOT_EVERY-й кадр

class RelayController:
    """Релейное управление с насыщением: максимальное ускорение против скорости КА."""
    def __init__(self, u_max=U_MAX, layer=OMEGA_LAYER):
        self.u_max, self.layer = u_max, layer

    def command(self, omega):
        return self.u_max * np.clip(omega / self.layer, -1.0, 1.0)

def apply_limits(u_cmd, wheel_w, h):
    """Ограничения управления: |u| <= U_MAX и |Omega + u*h| <= W_MAX на шаге h."""
    u = np.clip(u_cmd, -U_MAX, U_MAX)
    return np.clip(u, (-W_MAX - wheel_w) / h, (W_MAX - wheel_w) / h)

class StabilizationSim:
    """Динамика КА с маховиками, замкнутая законом управления."""
    def __init__(self, omega0, wheel_w0=WHEEL_W0, q0=Q0, controller=None):
        self.J, self.Jr = J_TOTAL.copy(), J_WHEEL.copy()
        self.ctrl = controller if controller is not None else RelayController()
        self.t = 0.0
        self.omega = np.array(omega0, dtype=float)
        self.wr = np.array(wheel_w0, dtype=float)
        self.q = np.array(q0, dtype=float)
        self.q /= np.linalg.norm(self.q)
        self.u = np.zeros(3)
        self.t_last_above = 0.0      # последний момент, когда max|omega| > SETTLE_TOL
        self._H0, self.max_H_drift = None, 0.0

    def rhs(self, x, u):
        omega, wr, q = x[0:3], x[3:6], x[6:10]
        H = self.J*omega + self.Jr*wr
        wdot = (np.cross(H, omega) - self.Jr*u) / self.J
        return np.concatenate([wdot, u, quat_rates(q, omega)])

    def step(self, h):
        # измерение -> команда -> ограничения -> интегрирование с постоянным u на шаге
        self.u = apply_limits(self.ctrl.command(self.omega), self.wr, h)
        x = np.concatenate([self.omega, self.wr, self.q])
        k1 = self.rhs(x, self.u)
        k2 = self.rhs(x + 0.5*h*k1, self.u)
        k3 = self.rhs(x + 0.5*h*k2, self.u)
        k4 = self.rhs(x + h*k3, self.u)
        x = x + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        self.omega, self.wr = x[0:3], x[3:6]
        self.q = x[6:10] / np.linalg.norm(x[6:10])
        C = dcm_from_quat(self.q)
        H_in = C.T @ (self.J*self.omega + self.Jr*self.wr)
        if self._H0 is None:
            self._H0 = H_in.copy()
        self.max_H_drift = max(self.max_H_drift, np.linalg.norm(H_in - self._H0))
        self.t += h
        if np.abs(self.omega).max() > SETTLE_TOL:
            self.t_last_above = self.t

# ----------------------------- визуализация -----------------------------

AXES = ("x", "y", "z")
COLS = ["#1f77b4", "#2ca02c", "#d62728"]

def _stacked(title, ylabel, T, ylim, limit=None):
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 8), num=title)
    lines = []
    for ax, a, c in zip(axs, AXES, COLS):
        lines.append(ax.plot([], [], lw=1.4, color=c, label=f"{ylabel[0]}_{a}")[0])
        if limit is not None:
            ax.axhline(+limit, color="0.5", ls="--", lw=0.8)
            ax.axhline(-limit, color="0.5", ls="--", lw=0.8)
        ax.set_xlim(0, T); ax.set_ylim(-ylim, ylim)
        ax.set_ylabel(ylabel[1], fontsize=8); ax.grid(True)
        ax.legend(fontsize=8, loc="upper right")
    axs[-1].set_xlabel("t, с")
    fig.tight_layout()
    return fig, lines

def build_windows(omega0, speed=1.0, T=120.0, wheel_w0=WHEEL_W0, q0=Q0, controller=None):
    """Создаёт четыре окна. Возвращает (figs, ani, sim)."""
    sim = StabilizationSim(omega0, wheel_w0, q0, controller)
    n_sub = max(1, int(round(FRAME_DT*speed / H_STEP)))
    w_scale = max(np.abs(omega0).max(), 1e-3)

    # окно 1: 3D-сцена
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

    # окно 2: угловые скорости КА - линейный и логарифмический масштаб
    fig_w, (axl, axg) = plt.subplots(2, 1, sharex=True, figsize=(9, 7),
                                     num="2: угловые скорости КА")
    lw_lin = [axl.plot([], [], lw=1.5, color=c, label=f"omega_{a}")[0]
              for a, c in zip(AXES, COLS)]
    lw_log = [axg.plot([], [], lw=1.2, color=c, label=f"|omega_{a}|")[0]
              for a, c in zip(AXES, COLS)]
    axl.axhline(0.0, color="0.5", lw=0.8)
    axg.axhline(SETTLE_TOL, color="0.5", ls="--", lw=0.8, label="порог отчёта")
    axg.set_yscale("log"); axg.set_ylim(1e-8, 10*w_scale)
    axl.set_xlim(0, T)
    axl.set_ylabel("угловая скорость КА, рад/с"); axg.set_ylabel("модуль, рад/с (лог. шкала)")
    axg.set_xlabel("t, с")
    for ax in (axl, axg):
        ax.grid(True); ax.legend(fontsize=8, loc="upper right")
    fig_w.tight_layout()

    # окна 3 и 4: ускорения и скорости маховиков с линиями ограничений
    fig_u, lu = _stacked("3: ускорения маховиков", ("u", "ускорение, рад/с²"), T, 1.15*U_MAX, U_MAX)
    fig_m, lm = _stacked("4: скорости маховиков", ("Omega", "скорость, рад/с"), T, 1.1*W_MAX, W_MAX)

    hist = {k: [] for k in ("t", "om", "u", "wr")}
    state = {"stopped": False, "frame": 0}

    def redraw_plots():
        t = hist["t"]
        OM, U, WR = np.array(hist["om"]), np.array(hist["u"]), np.array(hist["wr"])
        for i in range(3):
            lw_lin[i].set_data(t, OM[:, i])
            lw_log[i].set_data(t, np.maximum(np.abs(OM[:, i]), 1e-12))
            lu[i].set_data(t, U[:, i]); lm[i].set_data(t, WR[:, i])
        axl.relim(); axl.autoscale_view(scalex=False)
        for f in (fig_w, fig_u, fig_m):
            f.canvas.draw_idle()

    def update(_):
        if state["stopped"]:
            return []
        for _ in range(n_sub):
            sim.step(H_STEP)
        hist["t"].append(sim.t); hist["om"].append(sim.omega.copy())
        hist["u"].append(sim.u.copy()); hist["wr"].append(sim.wr.copy())

        C = dcm_from_quat(sim.q)
        for art in body_art:
            art.remove()
        body_art.clear()
        for i, lab in enumerate(("X1", "Y1", "Z1")):
            vec = C[i, :]
            body_art.append(ax3d.quiver(0, 0, 0, *vec, color=body_cols[i], linewidth=2.5,
                                        arrow_length_ratio=0.09))
            body_art.append(ax3d.text(*(vec*1.12), lab, color=body_cols[i],
                                      fontsize=11, fontweight="bold"))
        fill = np.abs(sim.wr) / W_MAX
        ax3d.set_title(
            f"t = {sim.t:7.2f} с   max|omega| = {np.abs(sim.omega).max():.2e} рад/с\n"
            f"omega = ({sim.omega[0]:+.4f}, {sim.omega[1]:+.4f}, {sim.omega[2]:+.4f}) рад/с\n"
            f"заполнение скорости маховиков: {fill[0]:.0%}, {fill[1]:.0%}, {fill[2]:.0%}",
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
                  f"  дрейф полного кинетического момента: {sim.max_H_drift:.2e} Н*м*с")
        return []

    ani = FuncAnimation(fig3, update, interval=20, cache_frame_data=False)
    return (fig3, fig_w, fig_u, fig_m), ani, sim

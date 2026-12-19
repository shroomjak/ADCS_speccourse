# -*- coding: utf-8 -*-
"""
ТЗ 4: корпус с тремя маховиками (ТЗ 2) на орбите SGP4 под действием
гравитационного момента. Параметры системы, среды, шагов и значения по
умолчанию - в начале файла; решатель RK4 ручной, как в ТЗ 2/3.

Модель (проекции на главные оси инерции, связанная СК):
    J*omega_dot = (J*omega + Jr*omega_r) x omega - Jr*u + M_gg + M_d
    omega_r_dot = u
    M_gg = k*mu/|r|^5 * (r x J r)                 (common.orbit.gravity_torque)
    M_d  = -K_DAMP * (omega - omega_орб)          (пассивный демпфер)
K_DAMP = 0 отключает демпфер; без диссипации либрации вокруг вертикали не затухают.

InertialSim (этап 1) - уравнения в инерциальной СК:
    q' = 0.5 q (o) (0, omega);  r_связ = C @ r_инерт;  omega_орб = (r x v)/|r|^2.
    Начальная omega задаётся большой; по графикам определяется выход на
    "спокойный режим" (omega_rel -> 0) и соответствующие углы в ИСК.
OrbitalSim (этап 2) - уравнения в орбитальной СК Oo1o2o3 (o3 - в надир):
    omega = omega_rel + C_bo @ w_o, w_o = (0, -h/r^2, 0), h = |r x v|,
    omega_rel' = omega' + omega_rel x (C_bo @ w_o) - C_bo @ w_o',
    w_o' = (0, 2 h (r.v)/r^4, 0), q_bo' = 0.5 q_bo (o) (0, omega_rel),
    r_связ = C_bo @ (0, 0, -|r|), M_d = -K_DAMP * omega_rel.
    Нули omega_rel и C_bo = E <=> Oz1 смотрит в надир.

Окна: 1 - 3D-сцена; 2 - углы; 3 - скорости корпуса (сплошная - omega,
штрих - omega_rel) и маховиков; 4 - ускорения корпуса и маховиков; 5 - моменты
M_gg (левая шкала) и M_d (правая). Течение времени как в ТЗ 2/3: на кадр
приходится ровно FRAME_DT*speed секунд модели (шаги не больше H_STEP),
графики обновляются каждый PLOT_EVERY-й кадр.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from adcs_common.attitude_math import (DEG, dcm_from_quat, dcm_euler, dcm_krylov,
    euler_rates, krylov_rates, euler_from_dcm, krylov_from_dcm, align_2pi, in_band,
    quat_rates)
from adcs_common.orbit import gravity_torque, orbital_rate, cross3

# ------------------------------ КА ------------------------------
# оценка для Hubble: цилиндр L = 13.2 м, D = 4.2 м, m = 11110 кг;
# J_ось = m R^2 / 2, J_поперёк = m (3 R^2 + L^2) / 12; Ox1 - продольная ось
J_TOTAL = np.array([2.5e4, 1.70e5, 1.75e5])   # главные моменты инерции системы, кг*м^2
J_WHEEL = np.array([20.0, 20.0, 20.0])        # осевые моменты инерции маховиков, кг*м^2

def wheel_accelerations(t):
    """Ускорения маховиков (u1, u2, u3), рад/с^2, по осям x, y, z связанной СК -
    явные функции времени (как в ТЗ 2). Нулевое управление - только гравитация."""
    return (0.0, 0.0, 0.0)

# ------------------------------ среда ------------------------------
GG_FACTOR = 3.0       # множитель в M_gg = k mu/|r|^5 (r x J r); 3 - классика, 1 - формула из условия
K_DAMP = 100.0        # коэффициент демпфера M_d = -K (omega - omega_орб), Н*м*с; 0 - выключен
SETTLE_TOL = 2e-4     # порог "спокойного режима" max|omega - omega_орб|, рад/с

# ------------------------------ орбита ------------------------------
ORBIT_GRID_DT = 5.0   # шаг сетки SGP4 для интерполяции, с
ORBIT_MARGIN = 10.0   # запас сетки сверх длительности моделирования, с

# --------------------- интегрирование и отрисовка ---------------------
H_STEP = 1e-3         # максимальный шаг интегрирования RK4, с
FRAME_DT = 0.02       # модельное время на один кадр при speed = 1, с (как в ТЗ 2/3)
FRAME_INTERVAL_MS = 20    # период кадра анимации, мс
PLOT_EVERY = 3        # графики обновляются каждый PLOT_EVERY-й кадр

# ----------------------- значения по умолчанию CLI -----------------------
DEFAULT_TLE_FILE = "TLE.txt"
DEFAULT_SAT = "1"
DEFAULT_SPEED = 1.0       # 1 = реальное время (модельная секунда за секунду реального времени)
DEFAULT_T = 20000.0       # длительность моделирования, с

# ----------------------------- динамика -----------------------------

def rk4(f, x, h, t):
    k1 = f(x, t)
    k2 = f(x + 0.5*h*k1, t + 0.5*h)
    k3 = f(x + 0.5*h*k2, t + 0.5*h)
    k4 = f(x + h*k3, t + h)
    return x + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)

class BaseSim:
    """Состояние: w (3), omega_r (3), q (4), углы Эйлера (3), углы Крылова (3).
    w - omega (инерциальная модель) или omega_rel (орбитальная модель);
    q и углы - ориентация связанной СК относительно опорной (ИСК или ОСК)."""
    frame_labels = ("X", "Y", "Z")
    w_name = "omega"

    def __init__(self, orbit, q0, w0, wheel_w0, u_func=None):
        self.orbit = orbit
        self.J, self.Jr = J_TOTAL.copy(), J_WHEEL.copy()
        self.k_damp = K_DAMP
        self.u_func = u_func if u_func is not None else wheel_accelerations
        self.t = 0.0
        self.w = np.array(w0, dtype=float)
        self.wr = np.array(wheel_w0, dtype=float)
        self.q = np.array(q0, dtype=float); self.q /= np.linalg.norm(self.q)
        C0 = dcm_from_quat(self.q)
        self.aE, self.aK = euler_from_dcm(C0), krylov_from_dcm(C0)
        self.band_entries, self._in_band = {1: 0, 2: 0}, {1: False, 2: False}
        self.max_dcm_err = {1: 0.0, 2: 0.0}
        self.max_wr = np.abs(self.wr)
        self.t_last_above, self.calm = 0.0, None   # calm: снимок на входе в спокойный режим
        self.refresh()

    # --- наследники
    def wdot(self, t, w, wr, u, C):
        """Возвращает (w_dot, M_gg, M_d, omega_abs, omega_rel) в связанной СК."""
        raise NotImplementedError

    def rates(self, t, w, C):
        """(omega_abs, omega_rel) без расчёта моментов - для проверки спокойного режима."""
        raise NotImplementedError

    def axis_error(self, C):
        raise NotImplementedError

    def ref_arrows(self):
        raise NotImplementedError

    def rhs(self, x, t):
        w, wr, q, aE, aK = x[0:3], x[3:6], x[6:10], x[10:13], x[13:16]
        C = dcm_from_quat(q / np.linalg.norm(q))
        u = np.asarray(self.u_func(t), dtype=float)
        wd = self.wdot(t, w, wr, u, C)[0]
        return np.concatenate([wd, u, quat_rates(q, w), euler_rates(aE, w), krylov_rates(aK, w)])

    def refresh(self):
        # диагностика текущего состояния (для графиков и заголовка), вызывается раз в кадр
        C = dcm_from_quat(self.q)
        self.u = np.asarray(self.u_func(self.t), dtype=float)
        self.wd, self.Mgg, self.Md, self.om_abs, self.om_rel = \
            self.wdot(self.t, self.w, self.wr, self.u, C)
        self.axis_err = self.axis_error(C)

    def step(self, h):
        x = np.concatenate([self.w, self.wr, self.q, self.aE, self.aK])
        prev = {1: self.aE.copy(), 2: self.aK.copy()}   # опорные значения для align_2pi
        x = rk4(self.rhs, x, h, self.t)
        self.w, self.wr = x[0:3], x[3:6]
        self.q = x[6:10] / np.linalg.norm(x[6:10])
        self.aE, self.aK = x[10:13], x[13:16]
        C = dcm_from_quat(self.q)
        for kind, attr, ext, dcmf in ((1, "aE", euler_from_dcm, dcm_euler),
                                     (2, "aK", krylov_from_dcm, dcm_krylov)):
            a = getattr(self, attr)
            if in_band(kind, a):
                if not self._in_band[kind]:
                    self.band_entries[kind] += 1
                    self._in_band[kind] = True
                setattr(self, attr, align_2pi(ext(C), prev[kind]))
            else:
                self._in_band[kind] = False
                self.max_dcm_err[kind] = max(self.max_dcm_err[kind],
                                             np.abs(dcmf(a) - C).max())
        self.t += h
        self.max_wr = np.maximum(self.max_wr, np.abs(self.wr))
        om_abs, om_rel = self.rates(self.t, self.w, C)
        if np.abs(om_rel).max() > SETTLE_TOL:
            self.t_last_above, self.calm = self.t, None
        elif self.calm is None:
            self.calm = (self.t, self.aE.copy(), self.aK.copy(), om_abs)

class InertialSim(BaseSim):
    frame_labels = ("X", "Y", "Z")
    w_name = "omega"

    def _w_orb(self, t, C):
        r, v = self.orbit.rv(t)
        return C @ (cross3(r, v) / (r @ r)), r      # орбитальная скорость в связанной СК

    def rates(self, t, w, C):
        w_orb, _ = self._w_orb(t, C)
        return w.copy(), w - w_orb

    def wdot(self, t, w, wr, u, C):
        w_orb, r = self._w_orb(t, C)
        Mgg = gravity_torque(C @ r, self.J, k=GG_FACTOR)
        Md = -self.k_damp * (w - w_orb)
        wd = (cross3(self.J*w + self.Jr*wr, w) - self.Jr*u + Mgg + Md) / self.J
        return wd, Mgg, Md, w.copy(), w - w_orb

    def axis_error(self, C):
        # угол между продольной осью Ox1 и линией надир-зенит
        r, _ = self.orbit.rv(self.t)
        return np.arccos(np.clip(abs(C[0, :] @ r) / np.linalg.norm(r), 0.0, 1.0))

    def ref_arrows(self):
        r, _ = self.orbit.rv(self.t)
        return [(-r / np.linalg.norm(r), "k", "надир")]

class OrbitalSim(BaseSim):
    frame_labels = ("o1", "o2", "o3")
    w_name = "omega_rel"

    def rates(self, t, w, C):
        r, v = self.orbit.rv(t)
        w_o, _ = orbital_rate(r, v)
        return w + C @ w_o, w.copy()

    def wdot(self, t, w, wr, u, C):
        r, v = self.orbit.rv(t)
        w_o, wd_o = orbital_rate(r, v)
        a = C @ w_o
        w_abs = w + a
        Mgg = gravity_torque(-np.linalg.norm(r) * C[:, 2], self.J, k=GG_FACTOR)
        Md = -self.k_damp * w
        wd_abs = (cross3(self.J*w_abs + self.Jr*wr, w_abs) - self.Jr*u + Mgg + Md) / self.J
        wd = wd_abs + cross3(w, a) - C @ wd_o
        return wd, Mgg, Md, w_abs, w.copy()

    def axis_error(self, C):
        return np.arccos(np.clip(abs(C[0, 2]), 0.0, 1.0))

    def ref_arrows(self):
        return [(np.array([0.0, 0.0, -1.0]), "k", "надир")]

# ----------------------------- визуализация -----------------------------

AXES = ("x", "y", "z")
C_BODY, C_WHEEL = "#1f77b4", "#d62728"

def _pair_axes(axs, ylab_l, ylab_r, names_l, names_r, dashed=None):
    # по оси: левая шкала (синий) - корпус, правая (красный) - маховик/демпфер;
    # dashed - подписи пунктирной линии на левой шкале
    out = []
    for k, ax in enumerate(axs):
        ax2 = ax.twinx()
        l1, = ax.plot([], [], lw=1.5, color=C_BODY, label=names_l[k])
        l2, = ax2.plot([], [], lw=1.5, color=C_WHEEL, label=names_r[k])
        handles, labels = [l1, l2], [names_l[k], names_r[k]]
        l3 = None
        if dashed is not None:
            l3, = ax.plot([], [], lw=1.0, ls="--", color=C_BODY, label=dashed[k])
            handles.append(l3); labels.append(dashed[k])
        ax.set_ylabel(ylab_l, color=C_BODY, fontsize=8)
        ax2.set_ylabel(ylab_r, color=C_WHEEL, fontsize=8)
        ax.grid(True)
        ax.legend(handles, labels, fontsize=7, loc="upper left")
        out.append((l1, l2, l3, ax, ax2))
    return out

def report(sim):
    a = lambda v: np.array2string(np.asarray(v) / DEG, precision=3, suppress_small=True)
    print(f"Моделирование завершено: t = {sim.t:.1f} с\n"
          f"  конечные |{sim.w_name}_i| = {np.abs(sim.w)} рад/с\n"
          f"  угол оси Ox1 с линией надир-зенит: {sim.axis_err / DEG:.4f} град\n"
          f"  максимальные |omega_r_i| маховиков: {sim.max_wr} рад/с")
    if sim.calm is None:
        print(f"  спокойный режим (max|omega_rel| < {SETTLE_TOL:g} рад/с) не достигнут")
    else:
        tc, aE, aK, w = sim.calm
        print(f"  вход и удержание max|omega_rel| < {SETTLE_TOL:g} рад/с: t = {tc:.1f} с\n"
              f"  углы Эйлера в этот момент, град:  {a(aE)}\n"
              f"  углы Крылова в этот момент, град: {a(aK)}\n"
              f"  omega (связ. оси) в этот момент, град/с: {a(w)}")
    print(f"  рассогласование угловых каналов с кватернионом: "
          f"Эйлер {sim.max_dcm_err[1]:.2e}, Крылов {sim.max_dcm_err[2]:.2e}\n"
          f"  входов в зоны вырождения: Эйлер {sim.band_entries[1]}, Крылов {sim.band_entries[2]}")

def build_windows(sim, speed, T):
    """Создаёт пять окон. Возвращает (figs, ani, sim)."""
    fl, wn = sim.frame_labels, sim.w_name

    fig3 = plt.figure("1: 3D-сцена", figsize=(7.5, 7.5))
    ax3d = fig3.add_subplot(111, projection="3d")
    ax3d.set_xlim(-1.25, 1.25); ax3d.set_ylim(-1.25, 1.25); ax3d.set_zlim(-1.25, 1.25)
    ax3d.set_box_aspect((1, 1, 1))
    ax3d.set_xlabel(fl[0]); ax3d.set_ylabel(fl[1]); ax3d.set_zlabel(fl[2])
    for i, lab in enumerate(fl):
        v = np.zeros(3); v[i] = 1.0
        ax3d.quiver(0, 0, 0, *v, color="0.55", linewidth=1.5, arrow_length_ratio=0.07)
        ax3d.text(*(v*1.12), lab, color="0.35")
    body_cols, body_art = ["#d62728", "#2ca02c", "#1f77b4"], []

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

    fig_v, axv = plt.subplots(3, 1, sharex=True, figsize=(9, 8), num="3: скорости")
    pv = _pair_axes(axv, "корпус, рад/с", "маховик, рад/с",
                    [f"omega_{a} (корпус)" for a in AXES],
                    [f"Omega_{a} (маховик)" for a in AXES],
                    dashed=[f"omega_rel_{a} (отн. орбиты)" for a in AXES])
    axv[-1].set_xlabel("t, с")
    fig_u, axu = plt.subplots(3, 1, sharex=True, figsize=(9, 8), num="4: ускорения")
    pu = _pair_axes(axu, "корпус, рад/с²", "маховик, рад/с²",
                    [f"{wn}_dot_{a} (корпус)" for a in AXES],
                    [f"u_{a} (маховик)" for a in AXES])
    axu[-1].set_xlabel("t, с")
    fig_m, axm = plt.subplots(3, 1, sharex=True, figsize=(9, 8), num="5: моменты")
    pm = _pair_axes(axm, "M_gg, Н*м", "M_d, Н*м",
                    [f"M_gg_{a} (гравитационный)" for a in AXES],
                    [f"M_d_{a} (демпфер)" for a in AXES])
    axm[-1].set_xlabel("t, с")
    for f in (fig_a, fig_v, fig_u, fig_m):
        f.tight_layout()

    hist = {k: [] for k in ("t", "om", "rel", "wr", "wd", "u", "mg", "md", "aE", "aK")}
    st = {"stopped": False, "frame": 0}

    def _scale(axs):
        for ax in axs:
            ax.relim(); ax.autoscale_view()

    def draw_angles():
        t = hist["t"]
        AE, AK = np.array(hist["aE"]) / DEG, np.array(hist["aK"]) / DEG
        for i in range(3):
            lE[i].set_data(t, AE[:, i]); lK[i].set_data(t, AK[:, i])
        _scale((axE, axK))

    def _pairs(grp, keys):
        # keys: массивы для (левая, правая, пунктир) линий каждой оси
        t, arrs = hist["t"], [np.array(hist[k]) if k else None for k in keys]
        for i, (l1, l2, l3, a1, a2) in enumerate(grp):
            l1.set_data(t, arrs[0][:, i]); l2.set_data(t, arrs[1][:, i])
            if l3 is not None:
                l3.set_data(t, arrs[2][:, i])
            _scale((a1, a2))

    redraws = {
        fig_a: draw_angles,
        fig_v: lambda: _pairs(pv, ("om", "wr", "rel")),
        fig_u: lambda: _pairs(pu, ("wd", "u", None)),
        fig_m: lambda: _pairs(pm, ("mg", "md", None)),
    }

    def redraw_all():
        for f, draw in redraws.items():
            draw()
            f.canvas.draw_idle()

    n_sub = max(1, int(np.ceil(FRAME_DT*speed / H_STEP)))   # шагов на кадр
    h_sub = FRAME_DT*speed / n_sub                           # шаг <= H_STEP; приращение за кадр постоянно

    def update(_):
        if st["stopped"]:
            return []
        for _ in range(n_sub):
            sim.step(h_sub)
        sim.refresh()
        hist["t"].append(sim.t); hist["om"].append(sim.om_abs.copy())
        hist["rel"].append(sim.om_rel.copy()); hist["wr"].append(sim.wr.copy())
        hist["wd"].append(sim.wd.copy()); hist["u"].append(sim.u.copy())
        hist["mg"].append(sim.Mgg.copy()); hist["md"].append(sim.Md.copy())
        hist["aE"].append(sim.aE.copy()); hist["aK"].append(sim.aK.copy())

        C = dcm_from_quat(sim.q)
        for art in body_art:
            art.remove()
        body_art.clear()
        for i, lab in enumerate(("X1", "Y1", "Z1")):
            vec = C[i, :]   # i-я ось связанной СК в координатах опорной СК
            body_art.append(ax3d.quiver(0, 0, 0, *vec, color=body_cols[i], linewidth=2.5,
                                        arrow_length_ratio=0.09))
            body_art.append(ax3d.text(*(vec*1.12), lab, color=body_cols[i],
                                      fontsize=11, fontweight="bold"))
        for vec, col, lab in sim.ref_arrows():
            body_art.append(ax3d.quiver(0, 0, 0, *vec, color=col, linewidth=1.5,
                                        arrow_length_ratio=0.07))
            body_art.append(ax3d.text(*(vec*1.12), lab, color=col, fontsize=9))
        ax3d.set_title(
            f"t = {sim.t:9.2f} с   max|omega_rel| = {np.abs(sim.om_rel).max():.2e} рад/с\n"
            f"omega_rel = ({sim.om_rel[0]:+.5f}, {sim.om_rel[1]:+.5f}, {sim.om_rel[2]:+.5f}) рад/с\n"
            f"omega маховиков = ({sim.wr[0]:+.1f}, {sim.wr[1]:+.1f}, {sim.wr[2]:+.1f}) рад/с\n"
            f"угол Ox1 - надир/зенит = {sim.axis_err / DEG:.3f} град",
            fontsize=9, loc="left")

        st["frame"] += 1
        if st["frame"] % PLOT_EVERY == 0:
            redraw_all()
        if sim.t >= T:
            st["stopped"] = True
            redraw_all()
            report(sim)
        return []

    ani = FuncAnimation(fig3, update, interval=FRAME_INTERVAL_MS, cache_frame_data=False)
    return (fig3, fig_a, fig_v, fig_u, fig_m), ani, sim

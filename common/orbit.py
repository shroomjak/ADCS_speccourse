# -*- coding: utf-8 -*-
"""
Модуль орбитального движения: разбор TLE, положение и скорость центра масс КА
по модели SGP4, орбитальная система координат и гравитационный момент.
Только чистые функции и один класс-кэш.

Соглашения:
  - единицы СИ: м, м/с, с; время t отсчитывается от эпохи TLE;
  - выход SGP4 (система TEME, км, км/с) используется как геоцентрическая
    инерциальная СК OXYZ без дополнительных поворотов (прецессия/нутация/
    земной момент отклонения здесь не нужны);
  - орбитальная СК Oo1o2o3: o3 - в надир (-r/|r|), o2 - против нормали к
    плоскости орбиты (-r x v), o1 = o2 x o3 (по скорости на круговой орбите);
    нулевая относительная угловая скорость и C_bo = E <=> связанная СК
    совпадает с орбитальной, ось Oz1 смотрит в надир;
  - DCM орбитальной СК C_oi переводит инерциальные координаты в орбитальные:
    v_орб = C_oi @ v_инерт.
"""
import numpy as np


def cross3(a, b):
    # векторное произведение малых векторов (np.cross в цикле интегрирования слишком медленный)
    return np.array([a[1]*b[2] - a[2]*b[1],
                     a[2]*b[0] - a[0]*b[2],
                     a[0]*b[1] - a[1]*b[0]])

MU = 3.986004418e14      # гравитационный параметр Земли, м^3/с^2

# ----------------------------- чтение TLE -----------------------------

def read_tle_file(path):
    # список (имя, строка1, строка2); имя - строка перед строкой '1 ...'
    with open(path, encoding="utf-8") as f:
        lines = [ln.rstrip() for ln in f if ln.strip()]
    out, i = [], 0
    while i < len(lines) - 1:
        if lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
            out.append(("(без имени)", lines[i], lines[i + 1])); i += 2
        elif i + 2 < len(lines) and lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            out.append((lines[i].strip(), lines[i + 1], lines[i + 2])); i += 3
        else:
            i += 1
    return out

def find_tle(entries, key):
    # key: номер (с 1) или часть имени без учёта регистра
    if isinstance(key, int):
        return entries[key - 1]
    hits = [e for e in entries if key.lower() in e[0].lower()]
    if not hits:
        raise ValueError(f"в файле TLE нет КА с именем, содержащим '{key}'")
    return hits[0]

# ----------------------- положение КА по SGP4 -----------------------

class Orbit:
    """r(t), v(t) центра масс КА. SGP4 считается на сетке с шагом dt и
    между узлами интерполируется кубическим полиномом Эрмита по (r, v)."""
    def __init__(self, line1, line2, t_max, dt):
        from sgp4.api import Satrec            # pip install sgp4
        sat = Satrec.twoline2rv(line1, line2)
        self.jd0, self.fr0, self.dt = sat.jdsatepoch, sat.jdsatepochF, dt
        n = int(np.ceil(t_max / dt)) + 2
        self.r = np.zeros((n, 3)); self.v = np.zeros((n, 3))
        for k in range(n):
            tk = k * dt / 86400.0
            e, r, v = sat.sgp4(self.jd0, self.fr0 + tk)
            if e != 0:
                raise RuntimeError(f"SGP4: код ошибки {e} на t = {k*dt:.0f} с")
            self.r[k], self.v[k] = np.array(r) * 1e3, np.array(v) * 1e3
        self.n = n
        self._tc, self._rvc = None, None     # кэш последнего запроса (RK4 просит одно t дважды)

    def rv(self, t):
        if t == self._tc:
            return self._rvc
        s = min(max(t / self.dt, 0.0), self.n - 1.000001)
        k = int(s); u = s - k; h = self.dt
        r0, r1, v0, v1 = self.r[k], self.r[k+1], self.v[k], self.v[k+1]
        h00, h10 = 2*u**3 - 3*u**2 + 1, u**3 - 2*u**2 + u
        h01, h11 = -2*u**3 + 3*u**2, u**3 - u**2
        r = h00*r0 + h10*h*v0 + h01*r1 + h11*h*v1
        d00, d10 = 6*u**2 - 6*u, 3*u**2 - 4*u + 1
        d01, d11 = -6*u**2 + 6*u, 3*u**2 - 2*u
        v = (d00*r0 + d10*h*v0 + d01*r1 + d11*h*v1) / h
        self._tc, self._rvc = t, (r, v)
        return r, v

# ----------------------- орбитальная система координат -----------------------

def orbital_dcm(r, v):
    # строки C_oi - орты орбитальной СК в инерциальной
    o3 = -r / np.linalg.norm(r)
    o2 = -cross3(r, v); o2 /= np.linalg.norm(o2)
    o1 = cross3(o2, o3)
    return np.array([o1, o2, o3])

def orbital_rate(r, v):
    # угловая скорость орбитальной СК относительно инерциальной в проекциях
    # на её же оси (0, -h/r^2, 0) и её производная (0, 2 h (r.v)/r^4, 0)
    r2 = r @ r
    h = np.linalg.norm(cross3(r, v))
    w = np.array([0.0, -h / r2, 0.0])
    wd = np.array([0.0, 2.0 * h * (r @ v) / r2**2, 0.0])
    return w, wd

# ----------------------- гравитационный момент -----------------------

def gravity_torque(r_b, J, k, mu=MU):
    # M = k*mu/|r|^5 * (r x J r), r_b - радиус-вектор в связанной СК,
    # J - главные моменты (3,). k = 3 - классическое выражение для
    # гравитационного градиента (k = 1 - формула из условия без множителя 3)
    rn = np.linalg.norm(r_b)
    return k * mu / rn**5 * cross3(r_b, J * r_b)

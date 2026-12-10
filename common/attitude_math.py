# -*- coding: utf-8 -*-
"""
Модуль математики расчёта: кватернионы, матрица ориентации, угловые
параметризации и прямые кинематические уравнения. Только чистые функции.

Соглашения:
  - матрица ориентации C (DCM) переводит координаты из инерциальной СК OXYZ
    в связанную OX1Y1Z1: v_связ = C @ v_инерт;
  - угловая скорость w - проекции на оси связанной СК;
  - кватернион q = (q0, q1, q2, q3), |q| = 1, произведение Гамильтона,
    кинематическое уравнение q' = 0.5 * q (o) (0, w);
  - углы Эйлера (Z-X-Z): psi - прецессия (вокруг OZ), theta - нутация
    (вокруг линии узлов), phi - собственное вращение (вокруг Oz1);
  - углы Крылова (3-2-1): psi - курс, theta - тангаж, gamma - крен.
"""
import numpy as np

DEG = np.pi / 180.0
EPS_BAND = 0.02   # полуширина зоны вырождения угловых параметризаций, рад

# ------------------------- алгебра кватернионов -------------------------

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

def quat_rates(q, w):
    # кинематическое уравнение кватерниона, общий случай (w зависит от времени)
    return 0.5 * qmul(q, np.array([0.0, w[0], w[1], w[2]]))

# ------------------------- матрица ориентации -------------------------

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

def dcm_euler(a):      # a = (psi, theta, phi), последовательность Z-X-Z
    return A3(a[2]) @ A1(a[1]) @ A3(a[0])

def dcm_krylov(a):     # a = (psi, theta, gamma), последовательность 3-2-1
    return A1(a[2]) @ A2(a[1]) @ A3(a[0])

# ----------------- прямые кинематические уравнения углов -----------------

def euler_rates(a, w):
    psi, th, phi = a
    st = np.sin(th)
    if abs(st) < 1e-9:                      # защита от деления на ноль внутри RK4
        st = 1e-9 if st >= 0.0 else -1e-9
    thd  = w[0]*np.cos(phi) - w[1]*np.sin(phi)
    psid = (w[0]*np.sin(phi) + w[1]*np.cos(phi)) / st
    phid = w[2] - psid*np.cos(th)
    return np.array([psid, thd, phid])

def krylov_rates(a, w):
    psi, th, gam = a
    ct = np.cos(th)
    if abs(ct) < 1e-9:
        ct = 1e-9 if ct >= 0.0 else -1e-9
    thd  = w[1]*np.cos(gam) - w[2]*np.sin(gam)
    psid = (w[1]*np.sin(gam) + w[2]*np.cos(gam)) / ct
    gamd = w[0] + psid*np.sin(th)
    return np.array([psid, thd, gamd])

# ----------------- извлечение углов из матрицы ориентации -----------------

def euler_from_dcm(C):
    # theta принадлежит [0, pi] (главная ветвь)
    th  = np.arccos(np.clip(C[2, 2], -1.0, 1.0))
    psi = np.arctan2(C[2, 0], -C[2, 1])
    phi = np.arctan2(C[0, 2], C[1, 2])
    return np.array([psi, th, phi])

def krylov_from_dcm(C):
    # theta принадлежит [-pi/2, pi/2]
    th  = -np.arcsin(np.clip(C[0, 2], -1.0, 1.0))
    psi = np.arctan2(C[0, 1], C[0, 0])
    gam = np.arctan2(C[1, 2], C[2, 2])
    return np.array([psi, th, gam])

def align_2pi(a, ref):
    # сдвигает периодические углы (индексы 0 и 2) на кратное 2*pi к значению,
    # ближайшему к ref, чтобы на графиках не было скачков при смене способа вычисления
    b = np.array(a, dtype=float)
    for i in (0, 2):
        b[i] += 2.0*np.pi*np.round((ref[i] - b[i]) / (2.0*np.pi))
    return b

def in_band(kind, a):
    # признак зоны вырождения: kind 1 - углы Эйлера, 2 - углы Крылова
    if kind == 1:
        return abs(np.sin(a[1])) < EPS_BAND
    return abs(np.cos(a[1])) < EPS_BAND

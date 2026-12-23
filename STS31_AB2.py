"""Учебная модель полёта шаттла STS-31 в KSP (Кербин).
Система (2.5) отчёта. Явный метод Адамса — Бэшфорта 2-го порядка.
Установка: python -m pip install numpy scipy pandas matplotlib
Запуск: python STS31_AB2.py
Выходные CSV и рисунки сохраняются в папку model_results рядом со скриптом.
Телеметрия KSP не используется. Аэродинамика пока оценочная.
"""

from dataclasses import dataclass
from math import acos, ceil, cos, exp, hypot, pi, sin, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


# 1. Исходные данные (§ 2.1). Все внутренние величины в СИ.
R = 600_000.0
MU = 3.5316e12
G0 = 9.80665
OMEGA = 2 * pi / 21549.425
H_ATM = 70_000.0
P0 = 101_325.0
M0 = 398_397.0
H_TARGET = 150_000.0

FUEL_TT = 122_850.0
FUEL_MD = 162_000.0
FUEL_PYRO = 1_800.0
FUEL_DM = 13_900.0  # запас жидкого топлива ДМ по спецификации шаттла
DROP_TT = 33_550.0  # включает 1 800 кг ресурса отделения
DROP_TANK = 24_600.0

# Массовый закон § 2.3 даёт 55 397 кг после сброса бака:
# 55 347 кг шаттл с телескопом + 50 кг ТТ-70 (считаем оставшимся).
# Масса двух отделителей ТТ (800 кг) уже входит в DROP_TT.
M_ORBITER = M0 - FUEL_TT - FUEL_MD - DROP_TT - DROP_TANK

# Временные аэродинамические параметры: заменить данными напарника.
RHO0 = 1.225
H_SCALE = 5600.0
# Эффективная площадь Cx*S, м²; не измеренные величины.
# 0 — полная сборка, 1 — сборка без ТТ, 2 — шаттл.
CX_S = (30.0, 18.0, 12.0)

# Условия подбора: отсечка МД на 2 км выше границы атмосферы.
# Выбираем программу с минимальной оценкой импульса круговизации
# среди заданных вариантов вертикального участка.
H_CUTOFF_TARGET = H_ATM + 2000.0
VERTICAL_CANDIDATES = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
STEPS = (1.0, 0.5, 0.25, 0.125)


@dataclass(frozen=True)
class Engine:
    """Группа одинаковых двигателей (§ 2.3)."""
    count: int
    vacuum_thrust: float
    isp_ground: float
    isp_vacuum: float
    throttle: float

    @property
    def k(self):
        return self.count * self.throttle * self.vacuum_thrust / (G0 * self.isp_vacuum)

    def thrust(self, pressure):
        isp = self.isp_vacuum + (self.isp_ground - self.isp_vacuum) * pressure / P0
        return G0 * self.k * isp


TT = Engine(2, 3_200_000.0, 195.0, 220.0, 0.67)
MD = Engine(3, 1_000_000.0, 295.0, 315.0, 1.0)
DM = Engine(2, 60_000.0, 85.0, 345.0, 1.0)
T1 = FUEL_TT / TT.k
T2 = FUEL_MD / MD.k


def atmosphere_factor(h):
    """Временная экспоненциальная атмосфера с нулём на 70 км."""
    if h >= H_ATM:
        return 0.0
    edge = exp(-H_ATM / H_SCALE)
    return (exp(-max(0.0, h) / H_SCALE) - edge) / (1.0 - edge)


def pressure(h):
    return P0 * atmosphere_factor(h)


def density(h):
    return RHO0 * atmosphere_factor(h)


def drag_force(h, va, alpha, config):
    """Модуль F_D, Н. Интерфейс для будущих аэродинамических данных.

    h — м, va — м/с, alpha — рад, config — номер конфигурации.
    Временная оценка не учитывает зависимость Cx*S от alpha и числа Маха.
    """
    return 0.5 * density(h) * va**2 * CX_S[config]


def pitch(t, tv, tp):
    """Кубический закон тангажа из формулы (2.16); результат в радианах."""
    s = min(1.0, max(0.0, (t - tv) / (tp - tv)))
    return (pi / 2) * (1 - 3*s**2 + 2*s**3)


@dataclass(frozen=True)
class Phase:
    name: str
    config: int
    engines: tuple
    moving_pitch: bool = False


FULL = Phase("ТТ + МД", 0, (TT, MD), True)
WITHOUT_TT = Phase("МД", 1, (MD,), True)
COAST = Phase("Пассивный подъём", 2, ())
CIRC = Phase("Круговизация ДМ", 2, (DM,))
VACUUM_CHECK = Phase("Пассивный полёт после ДМ", 2, ())


def forces(t, y, phase, tv, tp):
    """Тяга, сопротивление, угол тяги, расход и атмосферные параметры."""
    r, _, vr, vt, m = y[:5]
    h = r - R
    ut = vt - OMEGA*r
    va = hypot(vr, ut)
    p = pressure(h)
    theta = pitch(t, tv, tp) if phase.moving_pitch else 0.0
    alpha = theta - np.arctan2(vr, ut) if va > 0 else 0.0
    resistance = drag_force(h, va, alpha, phase.config)
    thrust = sum(engine.thrust(p) for engine in phase.engines)
    k = sum(engine.k for engine in phase.engines)
    return thrust, resistance, theta, k, p, va


def derive(t, y, phase, tv, tp):
    """y = (r, phi, Vr, Vt, m, dv, dv_D).

    Первые пять производных — непосредственно система (2.5).
    Последние две — интегралы (2.14), (2.24): P/m и F_D/m.
    """
    r, _, vr, vt, m = y[:5]
    if r <= 0 or m <= 0:
        raise ValueError("Недопустимый радиус или масса.")
    P, FD, theta, k, _, va = forces(t, y, phase, tv, tp)
    ut = vt - OMEGA*r
    fd_r = -FD*vr/va if va > 0 else 0.0
    fd_t = -FD*ut/va if va > 0 else 0.0

    return np.array([
        vr,
        vt/r,
        vt**2/r - MU/r**2 + (P*sin(theta) + fd_r)/m,
        -vr*vt/r + (P*cos(theta) + fd_t)/m,
        -k,
        P/m,
        FD/m,
    ])


# 2. Численный метод. Интегрирование участка с постоянной конфигурацией.
def integrate(y, ta, tb, phase, tv, tp, max_step, history=None):
    """AB2 с первым шагом Эйлера, как в отчёте «Аполлон-11».

    Делим участок на равные шаги не длиннее max_step.
    Последний шаг попадает точно в момент отделения/отсечки.
    На новом участке f_previous обнуляется из-за скачка тяги и массы.
    """
    if tb < ta or max_step <= 0:
        raise ValueError("Неверные границы интегрирования.")
    y = np.array(y, dtype=float, copy=True)
    if history is not None:
        history.append((ta, y.copy(), phase))
    if tb == ta:
        return y

    n = ceil((tb-ta)/max_step)
    dt = (tb-ta)/n
    f_previous = None

    for j in range(n):
        t = ta + j*dt
        f_current = derive(t, y, phase, tv, tp)

        if f_previous is None:
            y = y + dt*f_current             # Эйлер
        else:
            y = y + dt*(1.5*f_current - 0.5*f_previous)  # AB2

        f_previous = f_current

        if not np.all(np.isfinite(y)) or y[0] < R-1.0 or y[4] <= 0:
            raise ValueError("Траектория пересекла поверхность или стала недопустимой.")
        if history is not None:
            history.append((ta + (j+1)*dt, y.copy(), phase))

    return y


def orbital_elements(y):
    """Оскулирующие параметры орбиты, формула (2.20)."""
    r, _, vr, vt, _ = y[:5]
    epsilon = 0.5*(vr**2 + vt**2) - MU/r
    J = r*vt
    if epsilon >= 0:
        raise ValueError("Траектория не является эллиптической.")
    a = -MU/(2*epsilon)
    e = sqrt(max(0.0, 1 + 2*epsilon*J**2/MU**2))
    return a, e, a*(1-e), a*(1+e)


def ascent(tv, tp, tc, step, history=None):
    """Разгон и разделение блоков, § 2.3 и 2.5."""
    if not (0 <= tv < tp <= tc and T1 < tc <= T2 + 1e-8):
        raise ValueError("Недопустимая программа выведения.")

    y0 = np.array([R, 0.0, 0.0, OMEGA*R, M0, 0.0, 0.0])
    y = integrate(y0, 0.0, T1, FULL, tv, tp, step, history)
    y[4] -= DROP_TT
    # Скорость при отделении не меняется (допущение отчёта).
    y = integrate(y, T1, tc, WITHOUT_TT, tv, tp, step, history)
    # При ранней отсечке остаток топлива улетает вместе с внешним баком.
    y[4] -= DROP_TANK + max(0.0, FUEL_MD - MD.k*tc)
    if not np.isclose(y[4], M_ORBITER, atol=1e-5, rtol=0):
        raise RuntimeError("Нарушен массовый баланс после отделения бака.")
    return y


def circularization(y):
    """Импульсная оценка в апоцентре, § 2.6."""
    a, e, rp, ra = orbital_elements(y)
    dv = sqrt(MU/ra) - sqrt(MU*(2/ra - 1/a))
    fuel = y[4]*(1 - exp(-dv/(G0*DM.isp_vacuum)))
    burn = fuel/DM.k
    E = acos(max(-1.0, min(1.0, (1-y[0]/a)/e)))
    coast_time = sqrt(a**3/MU)*(pi - E + e*sin(E))
    return dv, fuel, burn, coast_time


def select_program(step):
    """Подбор времени тангажа и отсечки по физической модели.

    Условия: высота отсечки 72 км и апоцентр 150 км.
    Никакие измеренные результаты полёта KSP здесь не используются.
    """
    candidates = []
    for tv in VERTICAL_CANDIDATES:
        # Параметры оптимизации: tp, tc (секунды).
        def residual(x):
            tp, tc = x
            try:
                y = ascent(tv, tp, tc, step)
                _, _, _, ra = orbital_elements(y)
                return np.array([(ra-R-H_TARGET)/1000, (y[0]-R-H_CUTOFF_TARGET)/1000])
            except ValueError:
                return np.array([1e4, 1e4])

        guess = [128.0 - 0.88*(tv-10), 141.0 + 0.36*(tv-10)]
        solution = least_squares(
            residual, guess,
            bounds=([tv+1, T1+0.001], [T2, T2]),
            xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=120,
        )
        tp, tc = solution.x
        if not solution.success or np.linalg.norm(residual(solution.x)) > 0.01:
            continue
        y = ascent(tv, tp, tc, step)
        dv, fuel, burn, coast_time = circularization(y)
        if y[2] <= 0 or y[0]-R < H_ATM or fuel > FUEL_DM or coast_time < burn/2:
            continue
        candidates.append((dv, tv, tp, tc))
    if not candidates:
        raise RuntimeError("Не найдена допустимая программа. Проверьте входные параметры.")
    return min(candidates)[1:]


# 3. Расчёт довыведения.
def simulate(program, step, keep_history=False):
    tv, tp, tc = program
    history = [] if keep_history else None
    y_cut = ascent(tv, tp, tc, step, history)
    a, e, rp, ra = orbital_elements(y_cut)
    dv_cr, fuel_cr, burn, coast_time = circularization(y_cut)
    if fuel_cr > FUEL_DM:
        raise RuntimeError("Недостаточно ресурса ДМ для довыведения.")

    t_ap = tc + coast_time
    # Проверка импульсного приближения конечной тягой: включение
    # распределено вокруг расчётного момента апоцентра (половина до,
    # половина после). Управление по телеметрии не используется.
    tb = t_ap - burn/2
    te = tb + burn
    if tb < tc:
        raise RuntimeError("Включение ДМ пересекается с активным выведением.")
    y_burn = integrate(y_cut, tc, tb, COAST, tv, tp, step, history)
    if y_burn[0]-R < H_ATM:
        raise RuntimeError("Довыведение началось в атмосфере.")
    y_end = integrate(y_burn, tb, te, CIRC, tv, tp, step, history)
    _, ef, rpf, raf = orbital_elements(y_end)

    # Проверка сохранения удельной энергии и момента в вакуумном полёте.
    a_burn, _, _, _ = orbital_elements(y_burn)
    eps_cut, eps_burn = -MU/(2*a), -MU/(2*a_burn)
    j_cut, j_burn = y_cut[0]*y_cut[3], y_burn[0]*y_burn[3]
    eps_error = abs((eps_burn-eps_cut)/eps_cut)
    j_error = abs((j_burn-j_cut)/j_cut)
    if rpf-R <= H_ATM:
        raise RuntimeError("Конечный перицентр ниже границы атмосферы.")
    fuel_main = FUEL_TT + MD.k*tc
    # Пиропатроны учитываются в расходе, но согласно отчёту их
    # импульс не действует на оставшийся аппарат.
    fuel_total = fuel_main + FUEL_PYRO + fuel_cr
    mass_drop_dry = DROP_TT-FUEL_PYRO + DROP_TANK
    tank_remainder = max(0.0, FUEL_MD-MD.k*tc)
    mass_balance = M0 - fuel_total - mass_drop_dry - tank_remainder
    if not np.isclose(y_end[4], mass_balance, atol=1e-5, rtol=0):
        raise RuntimeError("Ошибка массового баланса.")
    if not np.isclose(y_end[5]-y_burn[5], dv_cr, atol=0.1, rtol=0):
        raise RuntimeError("Интеграл P/m при круговизации не сходится с Циолковским.")
    if history is not None:
        history.append((te, y_end.copy(), VACUUM_CHECK))

    result = {
        "step": step, "tv": tv, "tp": tp, "t_cut": tc, "t_ap": t_ap,
        "t_burn": tb, "t_end": te, "burn": burn,
        "h_cut": y_cut[0]-R, "h_p_before": rp-R, "h_a_before": ra-R,
        "dv_cr": dv_cr, "dv_cr_num": y_end[5]-y_burn[5],
        "dv_main": y_cut[5], "dv_total": y_end[5], "dv_drag": y_end[6],
        "fuel_main": fuel_main, "fuel_pyro": FUEL_PYRO, "fuel_cr": fuel_cr,
        "fuel_total": fuel_total, "fuel_dm_left": FUEL_DM-fuel_cr,
        "tank_remainder": tank_remainder, "mass_end": y_end[4],
        "h_end": y_end[0]-R, "v_end": hypot(y_end[2], y_end[3]),
        "vr_end": y_end[2], "vt_end": y_end[3],
        "h_p_final": rpf-R, "h_a_final": raf-R, "e_final": ef,
        "eps_error": eps_error, "j_error": j_error,
    }
    return result, history


# 4. Таблицы и графики по образцу tablets.py.
def table_from_history(history, program):
    tv, tp, _ = program
    rows = []
    for t, y, phase in history:
        P, FD, theta, k, p, va = forces(t, y, phase, tv, tp)
        rows.append({
            "time": t, "Этап": phase.name,
            "Высота": y[0]-R, "Скорость": hypot(y[2],y[3]),
            "Воздушная скорость": va, "Vr": y[2], "Vt": y[3],
            "r": y[0], "phi": y[1], "x": y[0]*cos(y[1]), "y": y[0]*sin(y[1]),
            "Тяга": P/1000, "Давление": p, "Тангаж": theta*180/pi,
            "Масса": y[4]/1000, "Сопротивление": FD/1000,
            "Расход": k, "delta_v": y[5], "delta_v_D": y[6],
        })
    return pd.DataFrame(rows)


def plot_flight(df, result, folder):
    fig, axes = plt.subplots(6, 1, figsize=(12, 14), sharex=True)
    fields = [
        ("Скорость", "Скорость, м/с"), ("Высота", "Высота, км"),
        ("Масса", "Масса, т"), ("Тангаж", "Заданный тангаж, °"),
        ("Тяга", "Тяга, кН"), ("Давление", "Давление, Па"),
    ]
    for ax, (field, label) in zip(axes, fields):
        values = df[field]/1000 if field == "Высота" else df[field]
        ax.plot(df["time"], values, color="#4472C4", linewidth=1.6)
        ax.set_ylabel(label)
        ax.grid(True, color="#d9d9d9", linewidth=0.6)
        for t in (T1, result["t_cut"], result["t_burn"], result["t_end"]):
            ax.axvline(t, color="#888888", linestyle="--", linewidth=0.7)
    axes[0].plot(df["time"], df["Воздушная скорость"].where(df["Высота"] < H_ATM),
                 color="#ED7D31", linestyle="--", label="Относительно атмосферы")
    axes[0].lines[0].set_label("Инерциальная")
    axes[0].legend(loc="lower right")
    for t, label in ((T1, "Отделение ТТ"), (result["t_cut"], "Отсечка МД / сброс бака"),
                     (result["t_burn"], "Включение ДМ"), (result["t_end"], "Конец ДМ")):
        axes[0].annotate(label, (t, 1.0), xycoords=("data", "axes fraction"),
                         xytext=(0, 5), textcoords="offset points",
                         ha="right" if t == result["t_end"] else "center", fontsize=9)
    axes[1].axhline(H_TARGET/1000, color="#70AD47", linestyle=":", label="Цель")
    axes[1].legend(loc="lower right")
    axes[-1].set_xlabel("Время, с")
    fig.suptitle("STS-31: расчётное выведение на орбиту Кербина (AB2)\n"
                 "Аэродинамика предварительная", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(folder/"flight_plots.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["time"], df["delta_v"], label="Характеристическая скорость", color="#4472C4")
    ax.plot(df["time"], df["delta_v_D"], label="Потери на сопротивление", color="#ED7D31")
    ax.set(xlabel="Время, с", ylabel="Δv, м/с")
    ax.grid(True, color="#d9d9d9")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder/"delta_v.png", dpi=180)
    plt.close(fig)


def vacuum_descent(folder):
    """Иллюстративный сценарий § 2.6; только до границы атмосферы.

    Начальное состояние после тормозного импульса: апоцентр 150 км,
    условный перицентр 50 км. Формулы (2.19), (2.25).
    """
    ra, rp = R+H_TARGET, R+50_000.0
    a = (ra+rp)/2
    e = (ra-rp)/(2*a)
    E_atm = 2*pi-acos((1-(R+H_ATM)/a)/e)
    E = np.linspace(pi, E_atm, 400)
    t = sqrt(a**3/MU)*(E-e*np.sin(E)-pi)
    r = a*(1-e*np.cos(E))
    v = np.sqrt(MU*(2/r-1/a))
    pd.DataFrame({"time": t, "Высота": r-R, "Скорость": v}).to_csv(
        folder/"vacuum_descent.csv", sep=";", encoding="utf-8-sig", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(t, v, color="#4472C4")
    axes[0].set_ylabel("Скорость, м/с")
    axes[1].plot(t, (r-R)/1000, color="#4472C4")
    axes[1].set_ylabel("Высота, км")
    axes[1].set_xlabel("Время после импульса, с")
    for ax in axes:
        ax.grid(True, color="#d9d9d9")
    fig.suptitle("Вакуумный сход до границы атмосферы (отдельный сценарий)")
    fig.tight_layout()
    fig.savefig(folder/"vacuum_descent.png", dpi=180)
    plt.close(fig)


def main():
    folder = Path(__file__).resolve().parent/"model_results"
    folder.mkdir(exist_ok=True)
    print("Учебный расчёт KSP. Аэродинамические параметры предварительные.")
    print("Подбор программы тангажа...")
    program = select_program(STEPS[-1])

    # Программа одна и та же при всех шагах: проверяем численную сходимость,
    # а не качество нового подбора параметров.
    checks = []
    for step in STEPS:
        result, history = simulate(program, step, keep_history=(step == STEPS[-1]))
        checks.append(result)
    df = table_from_history(history, program)
    df.to_csv(folder/"model_start.csv", sep=";", encoding="utf-8-sig", index=False,
              float_format="%.8f")
    pd.DataFrame(checks).to_csv(folder/"convergence.csv", sep=";",
                                encoding="utf-8-sig", index=False)
    names = {
        "step": "Максимальный шаг, с", "tv": "Вертикальный участок, с",
        "tp": "Конец изменения тангажа, с", "t_cut": "Отсечка МД, с",
        "t_ap": "Расчётное время апоцентра без ДМ, с",
        "t_burn": "Включение ДМ, с", "t_end": "Конец выведения, с",
        "burn": "Длительность ДМ, с", "h_cut": "Высота отсечки, м",
        "h_p_before": "Перицентр до ДМ, м", "h_a_before": "Апоцентр до ДМ, м",
        "dv_cr": "Δv круговизации по импульсной оценке, м/с",
        "dv_cr_num": "Δv ДМ по интегралу P/m, м/с", "dv_main": "Δv основного разгона, м/с",
        "dv_total": "Δv всего, м/с", "dv_drag": "Потери Δv на сопротивление, м/с",
        "fuel_main": "Топливо основного разгона, кг", "fuel_pyro": "Топливо отделения, кг",
        "fuel_cr": "Топливо круговизации, кг", "fuel_total": "Всего сожжено топлива, кг",
        "fuel_dm_left": "Остаток топлива ДМ, кг", "tank_remainder": "Топливо в сброшенном баке, кг",
        "mass_end": "Конечная масса, кг", "h_end": "Конечная высота, м",
        "v_end": "Конечная скорость, м/с", "vr_end": "Конечная Vr, м/с",
        "vt_end": "Конечная Vt, м/с", "h_p_final": "Перицентр после ДМ, м",
        "h_a_final": "Апоцентр после ДМ, м", "e_final": "Конечный эксцентриситет",
        "eps_error": "Отн. изменение удельной энергии на пассивном участке",
        "j_error": "Отн. изменение удельного момента на пассивном участке",
    }
    summary = pd.DataFrame([(names[k], v) for k, v in result.items()],
                           columns=["Величина", "Значение"])
    summary.to_csv(folder/"summary.csv", sep=";", encoding="utf-8-sig", index=False)
    plot_flight(df, result, folder)
    vacuum_descent(folder)

    print(summary.to_string(index=False, float_format=lambda x: f"{x:.8g}"))
    print("\nСходимость (одна программа тангажа при всех шагах):")
    print(pd.DataFrame(checks)[["step", "h_a_before", "h_p_final", "h_a_final",
                                "dv_total", "fuel_total"]].to_string(index=False))
    print("\nВНИМАНИЕ: давление и сопротивление оценочные.")
    print("Масса после сброса по (2.12): 55 397 кг, включая оставшиеся 50 кг ТТ-70.")
    print("Отрицательный перицентр до ДМ — параметр продолженной коники,")
    print("а не реально пройденная высота.")
    print("Довыведение конечной тягой — вокруг апоцентра; орбита приближённо круговая.")
    print("Дополнительный расход именно из-за сопротивления требует сравнения")
    print("с отдельным решением без сопротивления; сейчас рассчитан интеграл F_D/m.")
    print("Таблицы и рисунки в:", folder)


if __name__ == "__main__":
    main()

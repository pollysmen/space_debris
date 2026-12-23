"""Учебная модель полёта шаттла STS-31 в KSP (Кербин).
Системы (2.2), (2.3) отчёта. Явный метод Адамса — Бэшфорта 2-го порядка.
Установка: python -m pip install numpy scipy pandas matplotlib
Запуск: python STS31_AB2.py
Выходные CSV и рисунки сохраняются в папку model_results рядом со скриптом.
Телеметрия KSP не используется.
"""

from math import acos, ceil, cos, exp, hypot, pi, sin, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, root

# ==============================================================================
# МОДЕЛЬ: данные, физика, численный метод
# ==============================================================================
# 1. Исходные данные (§ 2.1). Все внутренние величины в СИ.
R, MU, G0 = 600_000.0, 3.5316e12, 9.80665
H_ATM, P0 = 70_000.0, 101_325.0
M0, H_TARGET = 398_397.0, 117_500.0
FUEL_TT, FUEL_MD, FUEL_PYRO = 122_850.0, 162_000.0, 1_800.0
FUEL_DM = 13_900.0  # запас топлива ДМ сохраняется на орбите
DROP_TT, DROP_TANK = 33_550.0, 24_600.0  # DROP_TT включает 1 800 кг ресурса отделения
M_ORBITER = M0 - FUEL_TT - FUEL_MD - DROP_TT - DROP_TANK
# Аэродинамические параметры (§ 2.4).
RHO0, H_SCALE = 1.225, 5000.0
CD, S = 0.30, (76.0, 53.97)  # площадь миделя до и после отделения ТТ, м²
STEPS = (0.25, 0.125, 0.0625, 0.03125)


def engine(count, thrust, isp, throttle):
    """Группа одинаковых двигателей (§ 2.3); q — суммарный массовый расход."""
    T = count * throttle * thrust
    Ve = G0 * isp
    return {"T": T, "q": T/Ve, "Ve": Ve}


TT = engine(2, 3_200_000.0, 220.0, 0.67)
MD = engine(3, 1_000_000.0, 315.0, 1.0)
DM = engine(2, 60_000.0, 345.0, 1.0)
T1, T2 = FUEL_TT / TT["q"], FUEL_MD / MD["q"]


def atmosphere_factor(h):
    """Экспоненциальная атмосфера (§ 2.4); вне атмосферы плотность равна нулю."""
    return exp(-max(0.0, h) / H_SCALE) if h < H_ATM else 0.0


def drag_force(h, v, config):
    """Модуль D, Н (h — м, v — м/с, config — номер конфигурации)."""
    return 0.5 * RHO0 * atmosphere_factor(h) * v**2 * CD * S[config]


def phase_data(name, config, engines, active=False):
    return {"name": name, "config": config, "engines": engines, "active": active}


FULL = phase_data("ТТ + МД", 0, (TT, MD), True)
WITHOUT_TT = phase_data("МД", 1, (MD,), True)
COAST = phase_data("Пассивный подъём", 1, ())
CIRC = phase_data("Круговизация МД", 1, (MD,))
ORBIT = phase_data("После сброса бака", 1, ())


def forces(y, phase):
    """Тяга, сопротивление, массовый расход и давление."""
    r, _, vy, vx, m = y[:5]
    v = hypot(vy, vx)
    p = P0 * atmosphere_factor(r-R)
    T = sum(e["T"] for e in phase["engines"])
    q = sum(e["q"] for e in phase["engines"])
    return T, drag_force(r-R, v, phase["config"]), q, p, v


def derive(y, phase):
    """y = (r, phi, vy, vx, m, L, dv, dv_D).

    При подъёме используется система (2.2), при свободном полёте
    и довыведении — (2.3). Последние три производные — D*v, T/m, D/m.
    """
    r, _, vy, vx, m = y[:5]
    if r <= 0 or m <= 0:
        raise ValueError("Недопустимый радиус или масса.")
    T, D, q, _, v = forces(y, phase)
    if phase["active"]:
        # Условная связь: vy = vx = v/sqrt(2), тангаж 45°.
        vy = vx = v/sqrt(2)
        a = (T-D)/m - MU/(r**2*sqrt(2))
        ay = ax = a/sqrt(2)
    else:
        d = D/(m*v) if v > 0 else 0.0
        ay = vx**2/r - MU/r**2 - d*vy
        ax = -vy*vx/r + T/m - d*vx
    return np.array([vy, vx/r, ay, ax, -q, D*v, T/m, D/m])


# 2. Численный метод. Интегрирование участка с постоянной конфигурацией.
def integrate(y, ta, tb, phase, max_step, history=None, event=None):
    """AB2 с первым шагом Эйлера (§ 2.8).

    Последний шаг сокращается до границы участка или события.
    На новом участке f_previous обнуляется из-за смены уравнений/конфигурации.
    """
    if tb < ta or max_step <= 0:
        raise ValueError("Неверные границы интегрирования.")
    y = np.array(y, dtype=float, copy=True)
    t = ta
    f_previous, dt_previous = None, None
    if history is not None:
        history.append((t, y.copy(), phase))
    for j in range(ceil((tb-ta)/max_step)+5):
        if t >= tb-1e-10:
            break
        dt = min(max_step, tb-t)
        f_current = derive(y, phase)

        def advance(s):
            if f_previous is None:
                return y + s*f_current                          # Эйлер
            return y + s*f_current + s**2/(2*dt_previous)*(f_current-f_previous)  # AB2

        z = advance(dt)
        reached = event is not None and event(y) < 0 <= event(z)
        if reached:
            dt = brentq(lambda s: event(advance(s)), 0.0, dt, xtol=1e-12)
            z = advance(dt)
            z[0] = R+H_ATM  # точная граница атмосферы при перезапуске
        y = z
        t += dt
        f_previous, dt_previous = f_current, dt
        if not np.all(np.isfinite(y)) or y[0] < R-1.0 or y[4] <= 0:
            raise ValueError("Траектория пересекла поверхность или стала недопустимой.")
        if history is not None:
            history.append((t, y.copy(), phase))
        if reached:
            return y, t
    if event is not None:
        raise ValueError("Не достигнута граница атмосферы.")
    return y, t


def orbital_elements(y):
    """Оскулирующие параметры орбиты, § 2.5."""
    r, _, vy, vx, _ = y[:5]
    epsilon = 0.5*(vy**2 + vx**2) - MU/r
    J = r*vx
    if epsilon >= 0:
        raise ValueError("Траектория не является эллиптической.")
    a = -MU/(2*epsilon)
    e = sqrt(max(0.0, 1 + 2*epsilon*J**2/MU**2))
    return a, e, a*(1-e), a*(1+e)


def ascent(program, step, history=None):
    """Разгон, пассивный подъём и довыведение МД (§ 2.2–2.5)."""
    tc, tb, te = program
    if not (T1 < tc < tb < te and tc+te-tb <= T2):
        raise ValueError("Недопустимая программа выведения.")
    y = np.array([R, 0.0, 0.0, 0.0, M0, 0.0, 0.0, 0.0])
    y, _ = integrate(y, 0.0, T1, FULL, step, history)
    y_tt = y.copy()
    y[4] -= DROP_TT  # скорость при отделении не меняется
    y_cut, _ = integrate(y, T1, tc, WITHOUT_TT, step, history)
    y_atm, t_atm = y_cut.copy(), tc
    if y_cut[0]-R < H_ATM:
        y_atm, t_atm = integrate(y_cut, tc, tb, COAST, step, history,
                                 event=lambda z: z[0]-R-H_ATM)
        if y_atm[2] <= 0:
            raise ValueError("Аппарат не вышел из атмосферы на подъёме.")
    y_burn, _ = integrate(y_atm, t_atm, tb, COAST, step, history)
    y_end, _ = integrate(y_burn, tb, te, CIRC, step, history)
    return y_tt, y_cut, y_atm, t_atm, y_burn, y_end


def select_program(step, guess):
    """Подбор трёх моментов включения/выключения МД по условиям круговой орбиты."""
    vk = sqrt(MU/(R+H_TARGET))

    def residual(x):
        y = ascent(x, step)[-1]
        return np.array([(y[0]-R-H_TARGET)/1000, y[2]/10, (y[3]-vk)/10])

    solution = root(residual, guess, tol=1e-9)
    if np.linalg.norm(residual(solution.x)) > 1e-5:
        raise RuntimeError("Не найдена допустимая программа. Проверьте входные параметры.")
    return tuple(solution.x)


# 3. Расчёт довыведения.
def simulate(program, step, keep_history=False):
    tc, tb, te = program
    history = [] if keep_history else None
    y_tt, y_cut, y_atm, t_atm, y_burn, y_end = ascent(program, step, history)
    _, _, rp, ra = orbital_elements(y_atm)
    _, ef, rpf, raf = orbital_elements(y_end)

    # После довыведения сбрасываются бак и остаток его топлива.
    fuel_first = MD["q"]*tc
    fuel_cr = MD["q"]*(te-tb)
    fuel_main = FUEL_TT + fuel_first
    fuel_total = fuel_main + FUEL_PYRO + fuel_cr
    tank_remainder = FUEL_MD-fuel_first-fuel_cr
    if tank_remainder < 0:
        raise RuntimeError("Недостаточно топлива МД для довыведения.")
    y_final = y_end.copy()
    y_final[4] -= DROP_TANK + tank_remainder
    mass_balance = M0 - fuel_total - (DROP_TT-FUEL_PYRO+DROP_TANK) - tank_remainder
    if not np.isclose(y_final[4], mass_balance, atol=1e-5, rtol=0):
        raise RuntimeError("Ошибка массового баланса.")
    if not np.isclose(y_final[4], M_ORBITER, atol=1e-5, rtol=0):
        raise RuntimeError("Нарушен массовый баланс после отделения бака.")
    dv_cr = MD["Ve"]*np.log(y_burn[4]/y_end[4])
    if not np.isclose(y_end[6]-y_burn[6], dv_cr, atol=0.1, rtol=0):
        raise RuntimeError("Интеграл T/m при круговизации не сходится с Циолковским.")
    if rpf-R <= H_ATM:
        raise RuntimeError("Конечный перицентр ниже границы атмосферы.")
    if history is not None:
        history.append((te, y_final.copy(), ORBIT))

    # Проверка сохранения удельной энергии и момента в вакуумном полёте.
    a_atm, a_burn = orbital_elements(y_atm)[0], orbital_elements(y_burn)[0]
    eps_atm, eps_burn = -MU/(2*a_atm), -MU/(2*a_burn)
    j_atm, j_burn = y_atm[0]*y_atm[3], y_burn[0]*y_burn[3]
    result = {
        "step": step, "t_tt": T1, "h_tt": y_tt[0]-R, "v_tt": hypot(y_tt[2], y_tt[3]),
        "t_cut": tc, "t_atm": t_atm, "t_burn": tb, "t_end": te, "burn": te-tb,
        "h_cut": y_cut[0]-R, "v_cut": hypot(y_cut[2], y_cut[3]),
        "v_atm": hypot(y_atm[2], y_atm[3]), "h_p_before": rp-R, "h_a_before": ra-R,
        "dv_cr": dv_cr, "dv_cr_num": y_end[6]-y_burn[6],
        "dv_main": y_cut[6], "dv_total": y_end[6], "dv_drag": y_end[7],
        "loss_energy": y_end[5], "drag_work": -y_end[5],
        "fuel_main": fuel_main, "fuel_md_first": fuel_first, "fuel_pyro": FUEL_PYRO,
        "fuel_cr": fuel_cr, "fuel_total": fuel_total,
        "fuel_dm_left": FUEL_DM, "tank_remainder": tank_remainder,
        "mass_before_tank": y_end[4], "mass_end": y_final[4],
        "h_end": y_end[0]-R, "v_end": hypot(y_end[2], y_end[3]),
        "vy_end": y_end[2], "vx_end": y_end[3],
        "h_p_final": rpf-R, "h_a_final": raf-R, "e_final": ef,
        "eps_error": abs((eps_burn-eps_atm)/eps_atm),
        "j_error": abs((j_burn-j_atm)/j_atm),
    }
    return result, history


# ==============================================================================
# ОТЧЁТ: таблицы и графики
# ==============================================================================
# 4. Таблицы и графики по образцу tablets.py.
BLUE, ORANGE, GRID = "#4472C4", "#ED7D31", "#d9d9d9"


def save_csv(df, path, **kwargs):
    df.to_csv(path, sep=";", encoding="utf-8-sig", index=False, **kwargs)


def save_figure(fig, path, **layout):
    fig.tight_layout(**layout)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def table_from_history(history):
    rows = []
    for t, y, phase in history:
        T, D, q, p, v = forces(y, phase)
        rows.append({
            "time": t, "Этап": phase["name"],
            "Высота": y[0]-R, "Скорость": v,
            "Воздушная скорость": v, "vy": y[2], "vx": y[3],
            "r": y[0], "phi": y[1], "x": y[0]*cos(y[1]), "y": y[0]*sin(y[1]),
            "Тяга": T/1000, "Давление": p, "Тангаж": 45.0 if phase["active"] else (0.0 if T else np.nan),
            "Масса": y[4]/1000, "Сопротивление": D/1000,
            "Расход": q, "Потеря энергии": y[5], "delta_v": y[6], "delta_v_D": y[7],
        })
    return pd.DataFrame(rows)


def plot_flight(df, result, folder):
    events = [(T1, "Отделение ТТ"), (result["t_cut"], "Отсечка МД"),
              (result["t_atm"], "Граница атмосферы"), (result["t_burn"], "Включение МД"),
              (result["t_end"], "Сброс бака")]

    def plot_series(fields, name, size):
        fig, axes = plt.subplots(len(fields), 1, figsize=size, sharex=True)
        for ax, (lines, label) in zip(np.atleast_1d(axes), fields):
            for values, color, legend in lines:
                ax.plot(df["time"], values, color=color, linewidth=1.6, label=legend)
            ax.set_ylabel(label)
            ax.grid(True, color=GRID, linewidth=0.6)
            for t, _ in events:
                ax.axvline(t, color="#888888", linestyle="--", linewidth=0.7)
            if len(lines) > 1:
                ax.legend(loc="best")
        np.atleast_1d(axes)[-1].set_xlabel("Время, с")
        save_figure(fig, folder/name)

    mass = [([(df["Масса"], BLUE, "")], "Масса, т")]
    flight = [([(df["Высота"]/1000, BLUE, "")], "Высота, км"),
              ([(df["Скорость"], BLUE, "Полная"), (df["vy"], ORANGE, "Вертикальная"),
                (df["vx"], "#70AD47", "Горизонтальная")], "Скорость, м/с")]
    losses = [([(df["Сопротивление"], BLUE, "")], "Сопротивление, кН"),
              ([(df["Потеря энергии"]/1e9, ORANGE, "")], "Потеря энергии, ГДж")]
    plot_series(mass, "mass.png", (10, 4))
    plot_series(flight, "height_speed.png", (10, 6))
    plot_series(losses, "force_loss.png", (10, 6))
    plot_series(mass+flight+losses, "flight_plots.png", (12, 13))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["time"], df["delta_v"], label="Характеристическая скорость", color=BLUE)
    ax.plot(df["time"], df["delta_v_D"], label="Потери на сопротивление", color=ORANGE)
    ax.set(xlabel="Время, с", ylabel="Δv, м/с")
    ax.grid(True, color=GRID)
    ax.legend()
    save_figure(fig, folder/"delta_v.png")


def vacuum_descent(folder):
    """Иллюстративный сценарий возврата до границы атмосферы (§ 2.6).

    Начало после тормозного импульса с круговой орбиты 117,5 км;
    условный перицентр 50 км.
    """
    ra, rp = R+H_TARGET, R+50_000.0
    a = (ra+rp)/2
    e = (ra-rp)/(2*a)
    E = np.linspace(pi, 2*pi-acos((1-(R+H_ATM)/a)/e), 400)
    t = sqrt(a**3/MU)*(E-e*np.sin(E)-pi)
    r = a*(1-e*np.cos(E))
    v = np.sqrt(MU*(2/r-1/a))
    save_csv(pd.DataFrame({"time": t, "Высота": r-R, "Скорость": v}),
             folder/"vacuum_descent.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, values, label in zip(axes, (v, (r-R)/1000), ("Скорость, м/с", "Высота, км")):
        ax.plot(t, values, color=BLUE)
        ax.set_ylabel(label)
        ax.grid(True, color=GRID)
    axes[1].set_xlabel("Время после импульса, с")
    fig.suptitle("Вакуумный сход до границы атмосферы (отдельный сценарий)")
    save_figure(fig, folder/"vacuum_descent.png")
    dv = sqrt(MU/ra) - sqrt(MU*(2/ra-1/a))
    return dv, t[-1]


NAMES = {
    "step": "Максимальный шаг, с", "t_tt": "Отделение ТТ, с",
    "h_tt": "Высота отделения ТТ, м", "v_tt": "Скорость отделения ТТ, м/с",
    "t_cut": "Первая отсечка МД, с", "t_atm": "Выход из атмосферы, с",
    "t_burn": "Повторное включение МД, с", "t_end": "Конец выведения, с",
    "burn": "Длительность довыведения МД, с", "h_cut": "Высота отсечки, м",
    "v_cut": "Скорость отсечки, м/с", "v_atm": "Скорость на границе атмосферы, м/с",
    "h_p_before": "Перицентр до довыведения, м", "h_a_before": "Апоцентр до довыведения, м",
    "dv_cr": "Δv довыведения по Циолковскому, м/с",
    "dv_cr_num": "Δv довыведения по интегралу T/m, м/с", "dv_main": "Δv подъёма, м/с",
    "dv_total": "Δv всего, м/с", "dv_drag": "Потери Δv на сопротивление, м/с",
    "loss_energy": "Потери энергии на сопротивление, Дж", "drag_work": "Работа сопротивления, Дж",
    "fuel_main": "Топливо подъёма, кг", "fuel_md_first": "Топливо МД на подъём, кг",
    "fuel_pyro": "Топливо отделения, кг", "fuel_cr": "Топливо довыведения, кг",
    "fuel_total": "Всего сожжено топлива, кг", "fuel_dm_left": "Остаток топлива ДМ, кг",
    "tank_remainder": "Топливо в сброшенном баке, кг", "mass_before_tank": "Масса до сброса бака, кг",
    "mass_end": "Конечная масса, кг", "h_end": "Конечная высота, м",
    "v_end": "Конечная скорость, м/с", "vy_end": "Конечная vy, м/с",
    "vx_end": "Конечная vx, м/с", "h_p_final": "Перицентр после довыведения, м",
    "h_a_final": "Апоцентр после довыведения, м", "e_final": "Конечный эксцентриситет",
    "eps_error": "Отн. изменение удельной энергии на пассивном участке",
    "j_error": "Отн. изменение удельного момента на пассивном участке",
}

NOTES = """

Масса после сброса бака: 55 397 кг, включая оставшиеся 50 кг ТТ-70.
Отрицательный перицентр до довыведения — параметр продолженной коники.
Довыведение выполняют МД с сохранением внешнего бака до конца включения.
ДМ не расходуют топливо при выведении; расход на последующий сход не включён.
Потери энергии и Δv рассчитаны для одной траектории; дополнительный расход
топлива из-за сопротивления отдельно не определён."""


# ==============================================================================
# ЗАПУСК
# ==============================================================================
def main():
    folder = Path(__file__).resolve().parent/"model_results"
    folder.mkdir(exist_ok=True)
    print("Учебный расчёт KSP.")
    print("Подбор моментов работы МД...")

    # На каждом шаге решаем одни и те же конечные условия круговой орбиты.
    checks = []
    program = (95.0, 218.0, 273.0)
    for step in STEPS:
        program = select_program(step, program)
        result, history = simulate(program, step, keep_history=(step == STEPS[-1]))
        checks.append(result)
    df = table_from_history(history)
    save_csv(df, folder/"model_start.csv", float_format="%.8f")
    convergence = pd.DataFrame(checks)
    save_csv(convergence, folder/"convergence.csv")
    summary = pd.DataFrame([(NAMES[k], v) for k, v in result.items()],
                           columns=["Величина", "Значение"])
    save_csv(summary, folder/"summary.csv")
    plot_flight(df, result, folder)
    dv_descent, t_descent = vacuum_descent(folder)

    print(summary.to_string(index=False, float_format=lambda x: f"{x:.8g}"))
    print("\nСходимость (на каждом шаге соблюдены конечные условия):")
    print(convergence[["step", "t_end", "h_a_final", "dv_total", "fuel_total"]].to_string(index=False))
    print(f"\nСход с орбиты: Δv = {dv_descent:.2f} м/с, время до атмосферы = {t_descent:.2f} с.")
    print(NOTES)
    print("Таблицы и рисунки в:", folder)


if __name__ == "__main__":
    main()

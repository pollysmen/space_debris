from math import sqrt, hypot, exp
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Исходные данные

R, MU, G0 = 600_000, 3.5316e12, 9.80665
H_ATM, H_TARGET = 70_000, 150_000
M0 = 398_397
FUEL_TT, FUEL_MD, FUEL_DM, FUEL_PYRO = 122_850, 162_000, 13_900, 1_800
DROP_TT, DROP_TANK = 33_550, 24_600
STEP = 0.03125
FOLDER = Path(__file__).parent / "model_results"


def engine(count, thrust, isp, throttle=1):
    T = count * thrust * throttle
    Ve = G0 * isp
    return T, T / Ve, Ve


T_TT, Q_TT, VE_TT = engine(2, 3_200_000, 220, 0.67)
T_MD, Q_MD, VE_MD = engine(3, 1_000_000, 315)
T1 = FUEL_TT / Q_TT

FULL = ("ТТ + МД", T_TT + T_MD, Q_TT + Q_MD, 76)
MAIN = ("МД", T_MD, Q_MD, 53.97)
COAST = ("Пассивный подъём", 0, 0, 53.97)
FINAL = ("Конечная орбита", 0, 0, 0)


# Движение

def atmosphere_factor(h):
    if h >= H_ATM:
        return 0
    return exp(-max(h, 0) / 5000)


def drag_force(h, v, area):
    rho = 1.225 * atmosphere_factor(h)
    return 0.5 * rho * v**2 * 0.30 * area


def derive(y, phase):
    r, phi, vy, vx, m, loss, dv, dv_drag = y
    name, T, q, area = phase
    v = hypot(vy, vx)
    D = drag_force(r - R, v, area)
    g = MU / r**2

    if T > 0:
        a = (T - D) / m - g / sqrt(2)
        ay = ax = a / sqrt(2)
    else:
        d = D / (m * v) if v > 0 else 0
        ay = vx**2 / r - g - d * vy
        ax = -vy * vx / r - d * vx

    return np.array([vy, vx / r, ay, ax, -q, D * v, T / m, D / m])


def orbit(y):
    r, phi, vy, vx = y[:4]
    energy = (vy**2 + vx**2) / 2 - MU / r
    a = -MU / (2 * energy)
    e = hypot(r * vx**2 / MU - 1, r * vy * vx / MU)
    return a * (1 - e) - R, a * (1 + e) - R


# Метод Адамса — Башфорта

def integrate(y, t, phase, history, stop, step):
    previous = None
    history.append((t, y, phase))
    while stop(y, t) < 0:
        f = derive(y, phase)
        if previous is None:
            rate = f
        else:
            rate = (3 * f - previous) / 2

        dt = step
        before = stop(y, t)
        after = stop(y + dt * rate, t + dt)
        if after >= 0:
            dt *= -before / (after - before)

        y = y + dt * rate
        t += dt
        history.append((t, y, phase))
        if after >= 0:
            break
        previous = f
    return y, t


# Круговизация

def impulse(y, speed, Ve):
    new = y.copy()
    dv = hypot(y[2], speed - y[3])
    new[2] = 0
    new[3] = speed
    new[4] = y[4] * exp(-dv / Ve)
    new[6] += dv
    return new, dv, y[4] - new[4]


def simulate(step=STEP):
    history = []
    events = []
    y = np.array([R, 0, 0, 0, M0, 0, 0, 0], dtype=float)
    t = 0

    def record(name):
        hp, ha = orbit(y)
        events.append([name, t, y[0] - R, y[2], y[3], y[4], y[6], hp, ha])

    def fly(phase, stop):
        return integrate(y, t, phase, history, stop, step)

    record("Старт")
    y, t = fly(FULL, lambda y, t: t - T1)
    record("До отделения ТТ")
    y = y.copy()
    y[4] -= DROP_TT
    record("После отделения ТТ")

    y, t = fly(MAIN, lambda y, t: orbit(y)[1] - H_TARGET)
    record("Отсечка МД")
    t_cut = t
    y, t = fly(COAST, lambda y, t: y[0] - R - H_ATM)
    record("Граница атмосферы")
    y, t = fly(COAST, lambda y, t: -y[2])
    record("Апоцентр")

    y, dv, fuel = impulse(y, sqrt(MU / y[0]), VE_MD)
    history.append((t, y, FINAL))
    record("Круговизация МД")
    tank_left = FUEL_MD - Q_MD * t_cut - fuel
    y = y.copy()
    y[4] -= DROP_TANK + tank_left
    record("Сброс бака")

    history.append((t, y, FINAL))
    hp, ha = orbit(y)
    summary = {
        "Шаг, с": step,
        "Отсечка МД, с": t_cut,
        "Топливо МД до отсечки, кг": Q_MD * t_cut,
        "Δv подъёма, м/с": y[6] - dv,
        "Δv круговизации, м/с": dv,
        "Топливо круговизации, кг": fuel,
        "Эквивалентное время работы МД, с": fuel / Q_MD,
        "Остаток в сброшенном баке, кг": tank_left,
        "Запас топлива ДМ, кг": FUEL_DM,
        "Израсходовано топлива, кг": FUEL_TT + FUEL_PYRO + Q_MD * t_cut + fuel,
        "Масса на орбите, кг": y[4],
        "Время от старта, с": t,
        "Высота перицентра, м": hp,
        "Высота апоцентра, м": ha,
        "Конечная скорость, м/с": y[3],
        "Общая Δv, м/с": y[6],
        "Потери Δv, м/с": y[7],
        "Работа сопротивления, Дж": -y[5]
    }
    columns = ["Событие", "Время, с", "Высота, м", "vy, м/с", "vx, м/с",
               "Масса, кг", "Δv, м/с", "Перицентр, м", "Апоцентр, м"]
    return history, pd.DataFrame(events, columns=columns), summary


# Таблицы и графики

def table_from_history(history):
    rows = []
    for t, y, phase in history:
        r, phi, vy, vx = y[:4]
        name, T, q, area = phase
        h = r - R
        rows.append({
            "time": t,
            "Высота": h,
            "Скорость": hypot(vy, vx),
            "Давление": 101325 * atmosphere_factor(h),
            "Тяга": T / 1000
        })
    return pd.DataFrame(rows)


def plot_flight(df):
    fields = [
        ("Высота", "км", 1000, "height"),
        ("Скорость", "м/с", 1, "speed"),
        ("Давление", "кПа", 1000, "pressure"),
        ("Тяга", "кН", 1, "thrust")
    ]

    for field, unit, scale, filename in fields:
        data = df
        if field in ("Давление", "Тяга"):
            data = df[df["Высота"] <= H_ATM + 0.001]

        fig, ax = plt.subplots(figsize=(10, 4))
        values = data[field] / scale
        ax.plot(data["time"], values, color="#4472C4", linewidth=1.8)
        ax.scatter(data["time"].iloc[-1], values.iloc[-1], color="#4472C4", s=18)
        ax.set_xlabel("Время от старта, с")
        ax.set_ylabel(f"{field}, {unit}")
        ax.set_ylim(bottom=0)
        ax.grid(color="#d9d9d9", linewidth=0.7)
        fig.tight_layout()
        fig.savefig(FOLDER / (filename + ".png"), dpi=160)
        plt.close(fig)


def main():
    FOLDER.mkdir(exist_ok=True)
    history, events, summary = simulate()
    df = table_from_history(history)
    df.to_csv(FOLDER / "model_start.csv", sep=";", encoding="utf-8-sig",
              index=False, float_format="%.8f")
    events.to_csv(FOLDER / "events.csv", sep=";", encoding="utf-8-sig",
                  index=False, float_format="%.8f")
    results = pd.DataFrame(summary.items(), columns=["Величина", "Значение"])
    results.to_csv(FOLDER / "summary.csv", sep=";", encoding="utf-8-sig",
                   index=False, float_format="%.8f")
    plot_flight(df)


if __name__ == "__main__":
    main()

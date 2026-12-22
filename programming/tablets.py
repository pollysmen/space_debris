import pandas as pd
import matplotlib.pyplot as plt

# Читаем файл с учётом кодировки (если cp1251 не сработает — попробуйте utf-16 или latin-1)
df = pd.read_csv("start.csv", sep=";", encoding="cp1251")

# Переименуем колонки
df = df.rename(columns={
    "time": "t",
    "ut_s": "ut",
    "Высота": "h",
    "Скорость": "v",
    "Давление": "p",
    "Тангаж": "pitch",
    "Тяга": "thrust",
})

# Давление: убираем точки-разделители тысяч и превращаем в float
df["p"] = df["p"].astype(str).str.replace(".", "", regex=False).astype(float)

# Строим 5 графиков
fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)

axes[0].plot(df["t"], df["v"])
axes[0].set_ylabel("Скорость, м/с")
axes[0].grid(True)

axes[1].plot(df["t"], df["h"])
axes[1].set_ylabel("Высота, м")
axes[1].grid(True)

axes[2].plot(df["t"], df["thrust"])
axes[2].set_ylabel("Тяга, кН")
axes[2].grid(True)

axes[3].plot(df["t"], df["p"])
axes[3].set_ylabel("Давление, Па")
axes[3].grid(True)

axes[4].plot(df["t"], df["pitch"])
axes[4].set_ylabel("Тангаж, °")
axes[4].set_xlabel("Время, с")
axes[4].grid(True)

plt.tight_layout()
plt.savefig("flight_plots.png", dpi=150)
plt.show()
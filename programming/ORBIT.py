import csv
from datetime import datetime
import math
import time
import krpc

# ================== ПРОФИЛЬ ВЫВЕДЕНИЯ ==================
HEADING = 90                   # Курс: на восток
ROLL_START_ALTITUDE = 150      # Высота начала программы крена (м)
PITCH_KICK = 88.0              # Небольшой наклон от вертикали на время крена (задаёт ось крена)
ROLL_RATE = 10.0                # Скорость изменения ЦЕЛИ крена (°/с) — плавный разворот на 180°
TURN_START_ALTITUDE = 3500     # Начало гравитационного разворота (м) — только ПОСЛЕ завершения крена
TURN_END_ALTITUDE = 27000      # Конец разворота в горизонт (м)
MAX_PITCH_RATE = 2.0           # Макс. скорость изменения ЦЕЛИ тангажа (°/с)
TARGET_ALTITUDE = 150000       # Целевая высота орбиты (м)
REMAINING_DV_CUTOFF = 1.0      # Остаток Delta-V для отсечки (м/с)
TELEMETRY_INTERVAL = 1.0       # Интервал записи телеметрии (с)

# ================== ДОПОЛНИТЕЛЬНЫЕ АНТИ-РАСКАЧКИ ==================
USE_Q_LIMIT = True             # Сбрасывать тягу при большом скоростном напоре (Max-Q)
MAX_Q = 25000.0                # Порог скоростного напора (Па)
MIN_Q_THROTTLE = 0.6           # Минимальная тяга в зоне Max-Q
GIMBAL_LIMIT = 1.0             # Ограничение отклонения сопел (1.0 = 100%). Если шатает дальше — попробуйте 0.5
RCS_IN_ATMOSPHERE = False      # RCS шаттла в атмосфере обычно мешает автопилоту
G0 = 9.80665

# ================== ПОДКЛЮЧЕНИЕ ==================
conn = krpc.connect(name='Shuttle Auto Launch 150km')
sc = conn.space_center
vessel = sc.active_vessel
kerbin = vessel.orbit.body

ut = conn.add_stream(getattr, sc, 'ut')
surface_flight = vessel.flight(kerbin.reference_frame)
altitude = conn.add_stream(getattr, surface_flight, 'mean_altitude')
speed = conn.add_stream(getattr, surface_flight, 'speed')
pressure = conn.add_stream(getattr, surface_flight, 'static_pressure')
dyn_pressure = conn.add_stream(getattr, surface_flight, 'dynamic_pressure')
apoapsis = conn.add_stream(getattr, vessel.orbit, 'apoapsis_altitude')
periapsis = conn.add_stream(getattr, vessel.orbit, 'periapsis_altitude')

# ================== ТЕЛЕМЕТРИЯ ==================
csv_filename = f"telemetry_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
csv_file = open(csv_filename, mode='w', newline='', encoding='utf-8')
csv_writer = csv.writer(csv_file, delimiter=';')
csv_writer.writerow(['mission_time_s', 'ut_s', 'altitude_m', 'speed_ms', 'pressure_pa'])

launch_ut = ut()
last_log_ut = -999.0


def log_telemetry(force=False):
    global last_log_ut
    current_ut = ut()
    if force or (current_ut - last_log_ut) >= TELEMETRY_INTERVAL:
        csv_writer.writerow([
            round(current_ut - launch_ut, 2),
            round(current_ut, 2),
            round(altitude(), 2),
            round(speed(), 2),
            round(pressure(), 4)
        ])
        csv_file.flush()
        last_log_ut = current_ut


def get_active_srb_fuel():
    srb_count = 0
    total_solid_fuel = 0.0
    for engine in vessel.parts.engines:
        if engine.active and 'SolidFuel' in engine.propellant_names:
            srb_count += 1
            total_solid_fuel += engine.part.resources.amount('SolidFuel')
    return srb_count, total_solid_fuel


def approach(current, target, max_step):
    """Плавно двигает current к target не больше чем на max_step за шаг."""
    if target > current:
        return min(target, current + max_step)
    return max(target, current - max_step)


def setup_autopilot(ap):
    """Мягкая настройка автопилота kRPC.
    stopping_time  — МЕНЬШЕ = ниже макс. угловая скорость (в старом коде 1.2 делало повороты резче).
    deceleration_time — БОЛЬШЕ = раньше начинает тормозить вращение (было 3.0, ниже дефолта 5).
    Ручные PID-коэффициенты не задаём: при auto_tune=True они всё равно перезаписываются."""
    ap.auto_tune = True
    ap.time_to_peak = (4.0, 4.0, 4.0)
    ap.overshoot = (0.005, 0.005, 0.005)
    ap.stopping_time = (0.3, 0.3, 0.3)
    ap.deceleration_time = (6.0, 6.0, 6.0)
    ap.attenuation_angle = (3.0, 3.0, 3.0)
    ap.roll_threshold = 20.0  # крен удерживается и при небольшой ошибке направления, без рывков вкл/выкл


def set_gimbal_limit(limit):
    for engine in vessel.parts.engines:
        if engine.gimballed:
            engine.gimbal_limit = limit


# ================== СТАРТ ==================
print(f'Запись телеметрии в файл: {csv_filename}')
vessel.control.sas = False
vessel.control.rcs = RCS_IN_ATMOSPHERE
vessel.control.throttle = 1.0
set_gimbal_limit(GIMBAL_LIMIT)

ap = vessel.auto_pilot
ap.reference_frame = vessel.surface_reference_frame
setup_autopilot(ap)
ap.target_pitch_and_heading(90, HEADING)
ap.target_roll = 0
ap.engaged = True

print('Запуск через 3... 2... 1...')
time.sleep(1)
vessel.control.activate_next_stage()
launch_ut = ut()
log_telemetry(force=True)

initial_srbs, _ = get_active_srb_fuel()
srbs_separated = initial_srbs == 0
if initial_srbs > 0:
    print(f'Обнаружено активных ТТУ: {initial_srbs}')

cmd_pitch = 90.0
cmd_roll = 0.0
sent_pitch = 90.0
sent_roll = 0.0
roll_started = False
roll_done = False
turn_announced = False
current_throttle = 1.0
last_ut = ut()

while True:
    now = ut()
    dt = max(0.0, now - last_ut)
    last_ut = now
    log_telemetry()
    alt = altitude()

    # --- 1. Программа крена: только ПОКА ракета почти вертикальна ---
    if alt >= ROLL_START_ALTITUDE and not roll_done:
        if not roll_started:
            print('Начало плавной программы крена на 180°...')
            roll_started = True
        cmd_roll = approach(cmd_roll, 180.0, ROLL_RATE * dt)
        if cmd_roll >= 180.0:
            roll_done = True
            print('Крен 180° завершен.')

    # --- 2. Программа тангажа: разворот начинается только после окончания крена ---
    if alt < ROLL_START_ALTITUDE:
        target_pitch = 90.0
    elif not roll_done or alt <= TURN_START_ALTITUDE:
        target_pitch = PITCH_KICK
    else:
        if not turn_announced:
            print('Начало гравитационного разворота...')
            turn_announced = True
        frac = min(1.0, (alt - TURN_START_ALTITUDE) / (TURN_END_ALTITUDE - TURN_START_ALTITUDE))
        target_pitch = min(PITCH_KICK, 90.0 - 90.0 * frac)

    # Цель меняется непрерывно и с ограничением скорости — без ступенек
    cmd_pitch = approach(cmd_pitch, target_pitch, MAX_PITCH_RATE * dt)

    if abs(cmd_pitch - sent_pitch) > 0.05 or abs(cmd_roll - sent_roll) > 0.1:
        ap.target_pitch_and_heading(cmd_pitch, HEADING)
        ap.target_roll = cmd_roll
        sent_pitch, sent_roll = cmd_pitch, cmd_roll

    # --- 3. Сброс пустых ТТУ ---
    if not srbs_separated:
        srb_count, solid_fuel = get_active_srb_fuel()
        if srb_count > 0 and solid_fuel < 0.1:
            print('Твердотопливные ускорители пусты! Отделение ТТУ...')
            vessel.control.activate_next_stage()
            srbs_separated = True
            time.sleep(0.5)

    # --- 4. Отстрел отработавших жидкостных ступеней ---
    if vessel.thrust == 0.0:
        print('Тяга пропала, отделение ступени...')
        vessel.control.activate_next_stage()
        time.sleep(0.5)

    # --- 5. Тяга: ограничение Max-Q и дросселирование у апоцентра ---
    thr = 1.0
    if USE_Q_LIMIT:
        q = dyn_pressure()
        if q > MAX_Q:
            thr = max(MIN_Q_THROTTLE, 1.0 - (q - MAX_Q) / MAX_Q)
    if apoapsis() > TARGET_ALTITUDE * 0.96:
        thr = min(thr, 0.25)
    if abs(thr - current_throttle) > 0.02:
        vessel.control.throttle = thr
        current_throttle = thr

    if apoapsis() >= TARGET_ALTITUDE:
        print('Целевой апоцентр 150 км достигнут!')
        vessel.control.throttle = 0.0
        log_telemetry(force=True)
        break

    time.sleep(0.05)

# ================== ВЫХОД ИЗ АТМОСФЕРЫ ==================
print('Ожидание выхода из атмосферы...')
while altitude() < 70500:
    log_telemetry()
    time.sleep(0.1)

vessel.control.rcs = True  # в вакууме RCS уже не мешает

print('Переключение ступени перед маневром...')
vessel.control.activate_next_stage()
time.sleep(1.0)
log_telemetry(force=True)

print('Активация Группы действий 2...')
vessel.control.toggle_action_group(2)
time.sleep(0.5)

# ================== СКРУГЛЕНИЕ ОРБИТЫ ==================
print('Расчет маневра скругления орбиты...')
mu = kerbin.gravitational_parameter
r = vessel.orbit.apoapsis
a1 = vessel.orbit.semi_major_axis
v1 = math.sqrt(mu * ((2.0 / r) - (1.0 / a1)))
v2 = math.sqrt(mu / r)
delta_v = v2 - v1

node = vessel.control.add_node(ut() + vessel.orbit.time_to_apoapsis, prograde=delta_v)

F = vessel.available_thrust
Isp = vessel.specific_impulse * G0
m0 = vessel.mass
m1 = m0 / math.exp(delta_v / Isp)
burn_time = (m0 - m1) / (F / Isp)

print('Ориентация на маневровый узел...')
ap.reference_frame = node.reference_frame
ap.target_direction = (0, 1, 0)
ap.target_roll = float('nan')  # крен для маневра не важен — меньше лишних вращений
ap.wait()
log_telemetry(force=True)

print('Ожидание точки маневра...')
burn_ut = ut() + vessel.orbit.time_to_apoapsis - (burn_time / 2.0)
sc.warp_to(burn_ut - 5)

while ut() < burn_ut:
    log_telemetry()
    time.sleep(0.05)

print(f'Включение двигателей (остановка при остатке {REMAINING_DV_CUTOFF} м/с)...')
remaining_burn = conn.add_stream(node.remaining_burn_vector, node.reference_frame)
vessel.control.throttle = 1.0

while remaining_burn()[1] > REMAINING_DV_CUTOFF:
    log_telemetry()
    if vessel.thrust == 0.0:
        vessel.control.activate_next_stage()
    if remaining_burn()[1] < 15.0:
        vessel.control.throttle = 0.3
    time.sleep(0.02)

vessel.control.throttle = 0.0
log_telemetry(force=True)
print(f'Маневр остановлен! Остаток на узле: {round(remaining_burn()[1], 2)} м/с')

node.remove()
ap.disengage()
vessel.control.sas = True
csv_file.close()
print(f'Вывод завершен! Орбита: {round(apoapsis() / 1000, 1)} x {round(periapsis() / 1000, 1)} км')
print(f'Данные телеметрии сохранены в {csv_filename}')

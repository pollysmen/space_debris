import csv
import datetime
import math
import threading
import time
import krpc

# Координаты Космического центра и торца ВПП KSC (09)
KSC_LAT = -0.0972
KSC_LON = -74.5575
RUNWAY_LAT = -0.0486
RUNWAY_LON = -74.7244

# Параметры схода с орбиты и посадки
TARGET_ANGLE = 135.0          # Целевой фазовый угол торможения (градусы)
BURN_DURATION = 56.5          # Длительность тормозного импульса (секунды)
REENTRY_PITCH_UP = 25.0       # Угол атаки вверх от вектора движения (градусы)
SAS_HANDOFF_SPEED = 700.0     # Скорость передачи управления внутриигровому SAS (м/с)

DATA_FILE = 'deorbit_data_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.csv'
DATA_PERIOD = 1

conn = krpc.connect(name='Align Plane and Deorbit')
vessel = conn.space_center.active_vessel
kerbin = vessel.orbit.body

frame = kerbin.non_rotating_reference_frame
ut = conn.add_stream(getattr, conn.space_center, 'ut')
surface_flight = vessel.flight(kerbin.reference_frame)
altitude = conn.add_stream(getattr, surface_flight, 'mean_altitude')
surface_speed = conn.add_stream(getattr, surface_flight, 'speed')

met = conn.add_stream(getattr, vessel, 'met')
static_pressure = conn.add_stream(getattr, surface_flight, 'static_pressure')
dynamic_pressure = conn.add_stream(getattr, surface_flight, 'dynamic_pressure')

stop_logging = threading.Event()


def data_logger():
    with open(DATA_FILE, 'w', newline='', encoding='utf-8') as data_file:
        writer = csv.writer(data_file, delimiter=';')
        writer.writerow(['ut_s', 'met_s', 'altitude_m', 'speed_ms', 'static_pressure_pa', 'dynamic_pressure_pa'])
        while not stop_logging.is_set():
            try:
                writer.writerow([
                    round(ut(), 2),
                    round(met(), 2),
                    round(altitude(), 2),
                    round(surface_speed(), 3),
                    round(static_pressure(), 3),
                    round(dynamic_pressure(), 3),
                ])
                data_file.flush()
            except Exception:
                pass
            stop_logging.wait(DATA_PERIOD)


logger_thread = threading.Thread(target=data_logger, daemon=True)
logger_thread.start()
print(f'Запись данных в файл: {DATA_FILE}')


def vec_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    )


def vec_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_norm(a):
    m = math.sqrt(vec_dot(a, a))
    return (a[0] / m, a[1] / m, a[2] / m) if m > 0 else (0.0, 0.0, 0.0)


def rotate_y(v, angle_rad):
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return (v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c)


def get_phase_angle_at(t_ut):
    """Вычисляет фазовый угол между KSC и кораблем и статус сближения в момент t_ut."""
    dt = t_ut - ut()
    kerbin_rot_speed = (2 * math.pi) / kerbin.rotational_period

    v_ksc_now = kerbin.surface_position(KSC_LAT, KSC_LON, frame)
    v_ksc = rotate_y(v_ksc_now, -kerbin_rot_speed * dt)
    v_ship = vessel.orbit.position_at(t_ut, frame)

    cos_a = max(-1.0, min(1.0, vec_dot(vec_norm(v_ksc), vec_norm(v_ship))))
    angle_deg = math.degrees(math.acos(cos_a))

    v_ksc_next = rotate_y(v_ksc_now, -kerbin_rot_speed * (dt + 5.0))
    v_ship_next = vessel.orbit.position_at(t_ut + 5.0, frame)
    cos_next = max(-1.0, min(1.0, vec_dot(vec_norm(v_ksc_next), vec_norm(v_ship_next))))
    approaching = math.degrees(math.acos(cos_next)) < angle_deg

    return angle_deg, approaching


# ==============================================================================
# ЭТАП 1: РАСЧЕТ И СОВМЕЩЕНИЕ ПЛОСКОСТИ ОРБИТЫ С ВПП KSC (ТОЧНОСТЬ 0.1 М/С)
# ==============================================================================
print('Этап 1: Расчет узла для совмещения плоскости с ВПП KSC...')

now_ut = ut()
period = vessel.orbit.period
min_prep_time = 900.0
deorbit_ut = None

for dt in range(int(min_prep_time), int(period * 2.5), 5):
    t_check = now_ut + dt
    ang, app = get_phase_angle_at(t_check)
    if app and abs(ang - TARGET_ANGLE) <= 1.0:
        deorbit_ut = t_check
        break

if deorbit_ut is None:
    deorbit_ut = now_ut + period

landing_ut = deorbit_ut + (period * 0.375)
dt_to_landing = landing_ut - now_ut

kerbin_rot_speed = (2 * math.pi) / kerbin.rotational_period
r_rwy_now = kerbin.surface_position(RUNWAY_LAT, RUNWAY_LON, frame)
r_rwy_landing = vec_norm(rotate_y(r_rwy_now, -kerbin_rot_speed * dt_to_landing))

r_ship = vessel.position(frame)
v_ship = vessel.velocity(frame)
h_ship = vec_norm(vec_cross(r_ship, v_ship))

sin_err = max(-1.0, min(1.0, vec_dot(h_ship, r_rwy_landing)))
plane_error_deg = math.degrees(math.asin(sin_err))
print(f'Расчетное время до касания ВПП: {dt_to_landing / 60:.1f} мин')
print(f'Прогнозируемое отклонение траектории от оси ВПП: {plane_error_deg:.2f}°')

if abs(plane_error_deg) >= 0.1:
    dot_hr = vec_dot(h_ship, r_rwy_landing)
    h_target = vec_norm((
        h_ship[0] - dot_hr * r_rwy_landing[0],
        h_ship[1] - dot_hr * r_rwy_landing[1],
        h_ship[2] - dot_hr * r_rwy_landing[2]
    ))
    node_line = vec_norm(vec_cross(h_ship, h_target))

    best_node_ut = None
    min_dist = 1e9
    max_search_dt = int(deorbit_ut - now_ut - 180)

    for dt in range(30, max(60, max_search_dt), 2):
        pos_f = vec_norm(vessel.orbit.position_at(now_ut + dt, frame))
        dist = abs(vec_dot(pos_f, h_target))
        if dist < min_dist:
            min_dist = dist
            best_node_ut = now_ut + dt
        elif best_node_ut is not None and dist > min_dist and min_dist < 0.02:
            break

    r_node_vec = vessel.orbit.position_at(best_node_ut, frame)
    r_node = math.sqrt(vec_dot(r_node_vec, r_node_vec))
    v_node = math.sqrt(kerbin.gravitational_parameter * ((2.0 / r_node) - (1.0 / vessel.orbit.semi_major_axis)))

    delta_i = math.acos(max(-1.0, min(1.0, vec_dot(h_ship, h_target))))
    sign = -1.0 if vec_dot(r_node_vec, node_line) > 0 else 1.0

    normal_dv = sign * v_node * math.sin(delta_i)
    prograde_dv = -v_node * (1.0 - math.cos(delta_i))
    total_dv = math.sqrt(normal_dv**2 + prograde_dv**2)

    print(f'Узел коррекции через {(best_node_ut - ut()) / 60:.1f} мин | Импульс: {total_dv:.1f} м/с')

    node = vessel.control.add_node(best_node_ut, prograde=prograde_dv, normal=normal_dv)
    F = vessel.available_thrust
    Isp = vessel.specific_impulse * 9.82
    m0 = vessel.mass
    m1 = m0 / math.exp(total_dv / Isp)
    burn_time = (m0 - m1) / (F / Isp)

    vessel.control.sas = False
    vessel.control.rcs = True
    vessel.auto_pilot.reference_frame = node.reference_frame
    vessel.auto_pilot.target_direction = (0, 1, 0)
    vessel.auto_pilot.engaged = True
    vessel.auto_pilot.wait()

    burn_start = best_node_ut - (burn_time / 2.0)
    if burn_start - ut() > 15:
        print('Перемотка времени до узла коррекции плоскости...')
        conn.space_center.warp_to(burn_start - 10)

    while ut() < burn_start:
        vessel.auto_pilot.target_direction = (0, 1, 0)
        time.sleep(0.05)

    print('Выполнение коррекции плоскости (точность 0.1 м/с)...')
    rem_burn = conn.add_stream(node.remaining_burn_vector, node.reference_frame)

    while True:
        rem = rem_burn()[1]
        if rem <= 0.1:
            break
        elif rem < 5.0:
            vessel.control.throttle = 0.1
        else:
            vessel.control.throttle = 1.0
        time.sleep(0.02)

    vessel.control.throttle = 0.0
    node.remove()
    print('Плоскость орбиты совмещена с ВПП KSC!')
else:
    print('Плоскость орбиты уже в створе ВПП, коррекция не требуется.')

# ==============================================================================
# ЭТАП 2: РАЗВОРОТ ПРОТИВ ДВИЖЕНИЯ И ОЖИДАНИЕ УГЛА 135°
# ==============================================================================
print('Этап 2: Разворот шаттла против движения (ретроградно)...')
vessel.control.sas = False
vessel.control.rcs = True
vessel.auto_pilot.reference_frame = vessel.orbital_reference_frame
vessel.auto_pilot.target_direction = (0.0, -1.0, 0.0)
vessel.auto_pilot.engaged = True
vessel.auto_pilot.wait()

print('Ожидание угла 135° перед KSC (можете включить ускорение времени)...')
warp_dropped_early = False

while True:
    angle, approaching = get_phase_angle_at(ut())
    status = 'Подлет к KSC' if approaching else 'Удаление от KSC'
    print(f'\rТекущий угол: {angle:6.2f}° | Статус: {status}   ', end='', flush=True)

    if approaching and not warp_dropped_early and TARGET_ANGLE < angle <= TARGET_ANGLE + 15.0:
        if conn.space_center.rails_warp_factor > 0:
            conn.space_center.rails_warp_factor = 0
            print('\nСброс ускорения времени для точной стабилизации перед маневром...')
        warp_dropped_early = True

    if approaching and abs(angle - TARGET_ANGLE) <= 0.5:
        conn.space_center.rails_warp_factor = 0
        print(f'\n\n[СИГНАЛ] Достигнут угол {angle:.2f}° перед KSC! Запуск двигателей!')
        break

    time.sleep(0.05)

# ==============================================================================
# ЭТАП 3: ТОРМОЗНОЙ ИМПУЛЬС (60 СЕК) И ВХОД В АТМОСФЕРУ (+25° ВВЕРХ ДО 700 М/С)
# ==============================================================================
print(f'Этап 3: Тормозной импульс на 100% тяги ({BURN_DURATION} сек)...')
start_ut = ut()
end_ut = start_ut + BURN_DURATION
vessel.control.throttle = 1.0

while ut() < end_ut:
    remaining = end_ut - ut()
    print(f'\rТормозной импульс... Осталось: {remaining:5.1f} сек   ', end='', flush=True)
    if vessel.thrust == 0.0 and vessel.available_thrust == 0.0:
        vessel.control.activate_next_stage()
    time.sleep(0.05)

vessel.control.throttle = 0.0
print('\n\nТорможение завершено! Двигатели выключены.')

vessel.control.speed_mode = conn.space_center.SpeedMode.surface

print(f'Удержание угла атаки +{REENTRY_PITCH_UP}° ВВЕРХ по потоку (5 Гц) до {SAS_HANDOFF_SPEED} м/с...')
rad = math.radians(REENTRY_PITCH_UP)
# В surface_velocity_reference_frame: +X = вверх от планеты, +Y = поверхностный Prograde
surf_vel_dir = (math.sin(rad), math.cos(rad), 0.0)

vessel.auto_pilot.reference_frame = vessel.surface_reference_frame
vessel.auto_pilot.target_roll = 0.0
vessel.auto_pilot.engaged = True

while True:
    spd = surface_speed()
    alt_km = altitude() / 1000.0

    if spd <= SAS_HANDOFF_SPEED and alt_km < 50.0:
        vessel.auto_pilot.engaged = False
        vessel.control.speed_mode = conn.space_center.SpeedMode.surface
        vessel.control.sas = True
        time.sleep(0.05)
        vessel.control.sas_mode = conn.space_center.SASMode.prograde
        print(f'\n\n[СИГНАЛ] Скорость {spd:.1f} м/с <= {SAS_HANDOFF_SPEED} м/с! Автопилот выключен, SAS включен в режим «По движению» (Prograde)!')
        break

    target_dir = conn.space_center.transform_direction(
        surf_vel_dir,
        vessel.surface_velocity_reference_frame,
        vessel.surface_reference_frame
    )
    vessel.auto_pilot.target_direction = target_dir
    vessel.auto_pilot.target_roll = 0.0
    print(f'\rВысота: {alt_km:5.2f} км | Скорость: {spd:6.1f} м/с | Угол атаки: +{REENTRY_PITCH_UP}°   ', end='', flush=True)
    time.sleep(0.2)

print('Управление передано пилоту. Запись данных продолжается (остановка: Ctrl+C или после посадки).')
landed_since = None
try:
    while True:
        situation = str(vessel.situation).lower()
        if ('landed' in situation or 'splashed' in situation) and surface_speed() < 1.0:
            if landed_since is None:
                landed_since = ut()
            elif ut() - landed_since > 10.0:
                print('Посадка зафиксирована, запись остановлена.')
                break
        else:
            landed_since = None
        time.sleep(1.0)
except KeyboardInterrupt:
    print('\nЗапись остановлена пользователем.')
except Exception as exc:
    print(f'\nСвязь с кораблем потеряна ({exc}), запись остановлена.')
finally:
    stop_logging.set()
    logger_thread.join(timeout=DATA_PERIOD + 2)
    print(f'Данные сохранены: {DATA_FILE}')
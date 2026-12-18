"""
Полная миссия шаттла в KSP через kRPC:
  1) ORBIT   — выведение на орбиту 150 км
  2) CARGO   — открытие отсека, отделение груза, возврат на шаттл
  3) LANDING — совмещение плоскости с ВПП, сход с орбиты, вход в атмосферу
Этапы выполняются последовательно в одном подключении.
"""
import csv
import datetime
import math
import threading
import time
import krpc

# ================== УПРАВЛЕНИЕ ЭТАПАМИ ==================
RUN_ORBIT = True
RUN_CARGO = True
RUN_LANDING = True
PAUSE_BETWEEN_PHASES = 10.0    # Пауза между этапами (с) для стабилизации

G0 = 9.80665

# ================== ПАРАМЕТРЫ: ORBIT ==================
HEADING = 90
ROLL_START_ALTITUDE = 150
PITCH_KICK = 88.0
ROLL_RATE = 10.0
TURN_START_ALTITUDE = 3500
TURN_END_ALTITUDE = 27000
MAX_PITCH_RATE = 2.0
TARGET_ALTITUDE = 150000
REMAINING_DV_CUTOFF = 1.0
TELEMETRY_INTERVAL = 1.0
USE_Q_LIMIT = True
MAX_Q = 25000.0
MIN_Q_THROTTLE = 0.6
GIMBAL_LIMIT = 1.0
RCS_IN_ATMOSPHERE = False

# ================== ПАРАМЕТРЫ: CARGO ==================
TARGET_BAY_NAME = 'mk3CargoBayL'
PITCH_UP_DEGREES = 30.0

# ================== ПАРАМЕТРЫ: LANDING ==================
KSC_LAT = -0.0972
KSC_LON = -74.5575
RUNWAY_LAT = -0.0486
RUNWAY_LON = -74.7244
TARGET_ANGLE = 135.0
BURN_DURATION = 64.9
REENTRY_PITCH_UP = 30.0
SAS_HANDOFF_SPEED = 700.0
DATA_PERIOD = 1

conn = krpc.connect(name='Shuttle Full Mission')
sc = conn.space_center


def approach(current, target, max_step):
    if target > current:
        return min(target, current + max_step)
    return max(target, current - max_step)


def phase_header(title):
    print('\n' + '=' * 70)
    print(f'  {title}')
    print('=' * 70)


# ==============================================================================
# ЭТАП 1: ВЫВЕДЕНИЕ НА ОРБИТУ
# ==============================================================================
def run_orbit():
    phase_header('ЭТАП ORBIT: выведение на орбиту 150 км')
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

    csv_filename = f"telemetry_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    csv_file = open(csv_filename, mode='w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file, delimiter=';')
    csv_writer.writerow(['mission_time_s', 'ut_s', 'altitude_m', 'speed_ms', 'pressure_pa'])

    state = {'launch_ut': ut(), 'last_log_ut': -999.0}

    def log_telemetry(force=False):
        current_ut = ut()
        if force or (current_ut - state['last_log_ut']) >= TELEMETRY_INTERVAL:
            csv_writer.writerow([
                round(current_ut - state['launch_ut'], 2),
                round(current_ut, 2),
                round(altitude(), 2),
                round(speed(), 2),
                round(pressure(), 4)
            ])
            csv_file.flush()
            state['last_log_ut'] = current_ut

    def get_active_srb_fuel():
        srb_count = 0
        total_solid_fuel = 0.0
        for engine in vessel.parts.engines:
            if engine.active and 'SolidFuel' in engine.propellant_names:
                srb_count += 1
                total_solid_fuel += engine.part.resources.amount('SolidFuel')
        return srb_count, total_solid_fuel

    try:
        print(f'Запись телеметрии в файл: {csv_filename}')
        vessel.control.sas = False
        vessel.control.rcs = RCS_IN_ATMOSPHERE
        vessel.control.throttle = 1.0
        for engine in vessel.parts.engines:
            if engine.gimballed:
                engine.gimbal_limit = GIMBAL_LIMIT

        ap = vessel.auto_pilot
        ap.reference_frame = vessel.surface_reference_frame
        ap.auto_tune = True
        ap.time_to_peak = (4.0, 4.0, 4.0)
        ap.overshoot = (0.005, 0.005, 0.005)
        ap.stopping_time = (0.3, 0.3, 0.3)
        ap.deceleration_time = (6.0, 6.0, 6.0)
        ap.attenuation_angle = (3.0, 3.0, 3.0)
        ap.roll_threshold = 20.0
        ap.target_pitch_and_heading(90, HEADING)
        ap.target_roll = 0
        ap.engaged = True

        print('Запуск через 3... 2... 1...')
        time.sleep(1)
        vessel.control.activate_next_stage()
        state['launch_ut'] = ut()
        log_telemetry(force=True)

        initial_srbs, _ = get_active_srb_fuel()
        srbs_separated = initial_srbs == 0
        if initial_srbs > 0:
            print(f'Обнаружено активных ТТУ: {initial_srbs}')

        cmd_pitch, cmd_roll = 90.0, 0.0
        sent_pitch, sent_roll = 90.0, 0.0
        roll_started = roll_done = turn_announced = False
        current_throttle = 1.0
        last_ut = ut()

        while True:
            now = ut()
            dt = max(0.0, now - last_ut)
            last_ut = now
            log_telemetry()
            alt = altitude()

            if alt >= ROLL_START_ALTITUDE and not roll_done:
                if not roll_started:
                    print('Начало плавной программы крена на 180°...')
                    roll_started = True
                cmd_roll = approach(cmd_roll, 180.0, ROLL_RATE * dt)
                if cmd_roll >= 180.0:
                    roll_done = True
                    print('Крен 180° завершен.')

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

            cmd_pitch = approach(cmd_pitch, target_pitch, MAX_PITCH_RATE * dt)

            if abs(cmd_pitch - sent_pitch) > 0.05 or abs(cmd_roll - sent_roll) > 0.1:
                ap.target_pitch_and_heading(cmd_pitch, HEADING)
                ap.target_roll = cmd_roll
                sent_pitch, sent_roll = cmd_pitch, cmd_roll

            if not srbs_separated:
                srb_count, solid_fuel = get_active_srb_fuel()
                if srb_count > 0 and solid_fuel < 0.1:
                    print('Твердотопливные ускорители пусты! Отделение ТТУ...')
                    vessel.control.activate_next_stage()
                    srbs_separated = True
                    time.sleep(0.5)

            if vessel.thrust == 0.0:
                print('Тяга пропала, отделение ступени...')
                vessel.control.activate_next_stage()
                time.sleep(0.5)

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

        print('Ожидание выхода из атмосферы...')
        while altitude() < 70500:
            log_telemetry()
            time.sleep(0.1)

        vessel.control.rcs = True

        print('Переключение ступени перед маневром...')
        vessel.control.activate_next_stage()
        time.sleep(1.0)
        log_telemetry(force=True)

        print('Активация Группы действий 2...')
        vessel.control.toggle_action_group(2)
        time.sleep(0.5)

        print('Расчет маневра скругления орбиты...')
        mu = kerbin.gravitational_parameter
        r = vessel.orbit.apoapsis
        a1 = vessel.orbit.semi_major_axis
        delta_v = math.sqrt(mu / r) - math.sqrt(mu * ((2.0 / r) - (1.0 / a1)))

        node = vessel.control.add_node(ut() + vessel.orbit.time_to_apoapsis, prograde=delta_v)

        F = vessel.available_thrust
        Isp = vessel.specific_impulse * G0
        m0 = vessel.mass
        m1 = m0 / math.exp(delta_v / Isp)
        burn_time = (m0 - m1) / (F / Isp)

        print('Ориентация на маневровый узел...')
        ap.reference_frame = node.reference_frame
        ap.target_direction = (0, 1, 0)
        ap.target_roll = float('nan')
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
        remaining_burn.remove()

        node.remove()
        ap.disengage()
        vessel.control.sas = True
        print(f'Вывод завершен! Орбита: {round(apoapsis() / 1000, 1)} x {round(periapsis() / 1000, 1)} км')
    finally:
        csv_file.close()
        for s in (ut, altitude, speed, pressure, dyn_pressure, apoapsis, periapsis):
            s.remove()
        print(f'Данные телеметрии сохранены в {csv_filename}')
    return True


# ==============================================================================
# ЭТАП 2: ВЫГРУЗКА ПОЛЕЗНОЙ НАГРУЗКИ
# ==============================================================================
def run_cargo():
    phase_header('ЭТАП CARGO: выгрузка полезной нагрузки')
    shuttle = sc.active_vessel

    print(f'Поиск и открытие грузового отсека {TARGET_BAY_NAME}...')
    target_bay = None
    for bay in shuttle.parts.cargo_bays:
        if TARGET_BAY_NAME.lower() in bay.part.title.lower() or TARGET_BAY_NAME.lower() in bay.part.name.lower():
            target_bay = bay
            target_bay.open = True
            print(f'Отсек найден и открывается: {bay.part.title}')
            break

    if target_bay is None:
        print(f'Внимание: отсек {TARGET_BAY_NAME} не найден! Этап выгрузки пропущен.')
        return False

    time.sleep(4.0)

    print('Отстыковка полезной нагрузки...')
    payload_vessel = None
    for port in shuttle.parts.docking_ports:
        if port.state == sc.DockingPortState.docked:
            print(f'Отстыковка от порта: {port.part.title}')
            payload_vessel = port.undock()
            break

    if payload_vessel is None:
        for decoupler in shuttle.parts.decouplers:
            if not decoupler.decoupled:
                print(f'Активация отделителя: {decoupler.part.title}')
                payload_vessel = decoupler.decouple()
                break

    if payload_vessel is None:
        print('Ошибка: груз не найден! Закрываю отсек и пропускаю этап выгрузки.')
        target_bay.open = False
        time.sleep(4.0)
        return False

    time.sleep(2.0)

    print(f'Переключение на аппарат: {payload_vessel.name}')
    sc.active_vessel = payload_vessel
    time.sleep(2.0)

    print(f'Поворот аппарата вверх по тангажу на {PITCH_UP_DEGREES}°...')
    payload_vessel.control.sas = False
    payload_vessel.control.rcs = True
    current_heading = payload_vessel.flight().heading

    pap = payload_vessel.auto_pilot
    pap.reference_frame = payload_vessel.surface_reference_frame
    pap.engaged = True
    pap.target_pitch_and_heading(PITCH_UP_DEGREES, current_heading)
    pap.wait()
    pap.engaged = False
    payload_vessel.control.sas = True
    time.sleep(2.0)

    print('Выход из грузового отсека (импульс РСУ вперед на 1 сек)...')
    payload_vessel.control.forward = 1.0
    time.sleep(1.0)
    payload_vessel.control.forward = 0.0

    print('Ожидание 5 секунд после отхода...')
    time.sleep(5.0)

    print('Активация Группы действий 1 на грузе...')
    payload_vessel.control.toggle_action_group(1)

    print('Ожидание 5 секунд (раскрытие систем)...')
    time.sleep(5.0)

    print(f'Возврат управления на шаттл: {shuttle.name}')
    sc.active_vessel = shuttle
    time.sleep(2.0)

    print(f'Закрытие грузового отсека {target_bay.part.title}...')
    target_bay.open = False
    time.sleep(4.0)
    print('Выгрузка завершена, грузовой отсек закрыт!')
    return True


# ==============================================================================
# ЭТАП 3: СХОД С ОРБИТЫ И ПОСАДКА
# ==============================================================================
def run_landing():
    phase_header('ЭТАП LANDING: сход с орбиты и посадка на ВПП KSC')
    vessel = sc.active_vessel
    kerbin = vessel.orbit.body
    frame = kerbin.non_rotating_reference_frame

    ut = conn.add_stream(getattr, sc, 'ut')
    surface_flight = vessel.flight(kerbin.reference_frame)
    altitude = conn.add_stream(getattr, surface_flight, 'mean_altitude')
    surface_speed = conn.add_stream(getattr, surface_flight, 'speed')
    met = conn.add_stream(getattr, vessel, 'met')
    static_pressure = conn.add_stream(getattr, surface_flight, 'static_pressure')
    dynamic_pressure = conn.add_stream(getattr, surface_flight, 'dynamic_pressure')

    data_file_name = 'deorbit_data_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.csv'
    stop_logging = threading.Event()

    def data_logger():
        with open(data_file_name, 'w', newline='', encoding='utf-8') as data_file:
            writer = csv.writer(data_file, delimiter=';')
            writer.writerow(['ut_s', 'met_s', 'altitude_m', 'speed_ms', 'static_pressure_pa', 'dynamic_pressure_pa'])
            while not stop_logging.is_set():
                try:
                    writer.writerow([
                        round(ut(), 2), round(met(), 2), round(altitude(), 2),
                        round(surface_speed(), 3), round(static_pressure(), 3), round(dynamic_pressure(), 3),
                    ])
                    data_file.flush()
                except Exception:
                    pass
                stop_logging.wait(DATA_PERIOD)

    logger_thread = threading.Thread(target=data_logger, daemon=True)
    logger_thread.start()
    print(f'Запись данных в файл: {data_file_name}')

    def vec_cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    def vec_dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def vec_norm(a):
        m = math.sqrt(vec_dot(a, a))
        return (a[0] / m, a[1] / m, a[2] / m) if m > 0 else (0.0, 0.0, 0.0)

    def rotate_y(v, angle_rad):
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        return (v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c)

    kerbin_rot_speed = (2 * math.pi) / kerbin.rotational_period

    def get_phase_angle_at(t_ut):
        dt = t_ut - ut()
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

    try:
        # ---------- 3.1 Совмещение плоскости орбиты с ВПП ----------
        print('Расчет узла для совмещения плоскости с ВПП KSC...')
        now_ut = ut()
        period = vessel.orbit.period
        deorbit_ut = None

        for dt in range(900, int(period * 2.5), 5):
            t_check = now_ut + dt
            ang, app = get_phase_angle_at(t_check)
            if app and abs(ang - TARGET_ANGLE) <= 1.0:
                deorbit_ut = t_check
                break
        if deorbit_ut is None:
            deorbit_ut = now_ut + period

        landing_ut = deorbit_ut + (period * 0.375)
        dt_to_landing = landing_ut - now_ut

        r_rwy_now = kerbin.surface_position(RUNWAY_LAT, RUNWAY_LON, frame)
        r_rwy_landing = vec_norm(rotate_y(r_rwy_now, -kerbin_rot_speed * dt_to_landing))
        h_ship = vec_norm(vec_cross(vessel.position(frame), vessel.velocity(frame)))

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
            total_dv = math.sqrt(normal_dv ** 2 + prograde_dv ** 2)
            print(f'Узел коррекции через {(best_node_ut - ut()) / 60:.1f} мин | Импульс: {total_dv:.1f} м/с')

            node = vessel.control.add_node(best_node_ut, prograde=prograde_dv, normal=normal_dv)
            F = vessel.available_thrust
            Isp = vessel.specific_impulse * G0
            m0 = vessel.mass
            m1 = m0 / math.exp(total_dv / Isp)
            burn_time = (m0 - m1) / (F / Isp)

            vessel.control.sas = False
            vessel.control.rcs = True
            vessel.auto_pilot.reference_frame = node.reference_frame
            vessel.auto_pilot.target_direction = (0, 1, 0)
            vessel.auto_pilot.target_roll = float('nan')
            vessel.auto_pilot.engaged = True
            vessel.auto_pilot.wait()

            burn_start = best_node_ut - (burn_time / 2.0)
            if burn_start - ut() > 15:
                print('Перемотка времени до узла коррекции плоскости...')
                sc.warp_to(burn_start - 10)
            while ut() < burn_start:
                time.sleep(0.05)

            print('Выполнение коррекции плоскости (точность 0.1 м/с)...')
            rem_burn = conn.add_stream(node.remaining_burn_vector, node.reference_frame)
            while True:
                rem = rem_burn()[1]
                if rem <= 0.1:
                    break
                vessel.control.throttle = 0.1 if rem < 5.0 else 1.0
                time.sleep(0.02)
            vessel.control.throttle = 0.0
            rem_burn.remove()
            node.remove()
            print('Плоскость орбиты совмещена с ВПП KSC!')
        else:
            print('Плоскость орбиты уже в створе ВПП, коррекция не требуется.')

        # ---------- 3.2 Разворот ретроградно и ожидание угла ----------
        print('Разворот шаттла против движения (ретроградно)...')
        vessel.control.sas = False
        vessel.control.rcs = True
        vessel.auto_pilot.reference_frame = vessel.orbital_reference_frame
        vessel.auto_pilot.target_direction = (0.0, -1.0, 0.0)
        vessel.auto_pilot.engaged = True
        vessel.auto_pilot.wait()

        print(f'Ожидание угла {TARGET_ANGLE}° перед KSC (можно включить ускорение времени)...')
        warp_dropped_early = False
        while True:
            angle, approaching = get_phase_angle_at(ut())
            status = 'Подлет к KSC' if approaching else 'Удаление от KSC'
            print(f'\rТекущий угол: {angle:6.2f}° | Статус: {status}   ', end='', flush=True)

            if approaching and not warp_dropped_early and TARGET_ANGLE < angle <= TARGET_ANGLE + 15.0:
                if sc.rails_warp_factor > 0:
                    sc.rails_warp_factor = 0
                    print('\nСброс ускорения времени для точной стабилизации перед маневром...')
                warp_dropped_early = True

            if approaching and abs(angle - TARGET_ANGLE) <= 0.5:
                sc.rails_warp_factor = 0
                print(f'\n\n[СИГНАЛ] Достигнут угол {angle:.2f}° перед KSC! Запуск двигателей!')
                break
            time.sleep(0.05)

        # ---------- 3.3 Тормозной импульс и вход в атмосферу ----------
        print(f'Тормозной импульс на 100% тяги ({BURN_DURATION} сек)...')
        end_ut = ut() + BURN_DURATION
        vessel.control.throttle = 1.0
        while ut() < end_ut:
            print(f'\rТормозной импульс... Осталось: {end_ut - ut():5.1f} сек   ', end='', flush=True)
            if vessel.thrust == 0.0 and vessel.available_thrust == 0.0:
                vessel.control.activate_next_stage()
            time.sleep(0.05)
        vessel.control.throttle = 0.0
        print('\n\nТорможение завершено! Двигатели выключены.')

        vessel.control.speed_mode = sc.SpeedMode.surface
        print(f'Удержание угла атаки +{REENTRY_PITCH_UP}° до {SAS_HANDOFF_SPEED} м/с...')
        rad = math.radians(REENTRY_PITCH_UP)
        surf_vel_dir = (math.sin(rad), math.cos(rad), 0.0)

        vessel.auto_pilot.reference_frame = vessel.surface_reference_frame
        vessel.auto_pilot.target_roll = 0.0
        vessel.auto_pilot.engaged = True

        while True:
            spd = surface_speed()
            alt_km = altitude() / 1000.0
            if spd <= SAS_HANDOFF_SPEED and alt_km < 50.0:
                vessel.auto_pilot.engaged = False
                vessel.control.speed_mode = sc.SpeedMode.surface
                vessel.control.sas = True
                time.sleep(0.05)
                vessel.control.sas_mode = sc.SASMode.prograde
                print(f'\n\n[СИГНАЛ] Скорость {spd:.1f} м/с! Автопилот выключен, SAS в режиме Prograde.')
                break
            target_dir = sc.transform_direction(
                surf_vel_dir, vessel.surface_velocity_reference_frame, vessel.surface_reference_frame)
            vessel.auto_pilot.target_direction = target_dir
            vessel.auto_pilot.target_roll = 0.0
            print(f'\rВысота: {alt_km:5.2f} км | Скорость: {spd:6.1f} м/с | Угол атаки: +{REENTRY_PITCH_UP}°   ',
                  end='', flush=True)
            time.sleep(0.2)

        print('Управление передано пилоту. Запись данных продолжается до посадки (Ctrl+C — остановить).')
        landed_since = None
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
        print(f'Данные сохранены: {data_file_name}')
    return True


# ==============================================================================
# ЗАПУСК МИССИИ
# ==============================================================================
if __name__ == '__main__':
    phases = [('ORBIT', RUN_ORBIT, run_orbit),
              ('CARGO', RUN_CARGO, run_cargo),
              ('LANDING', RUN_LANDING, run_landing)]
    enabled = [p for p in phases if p[1]]

    for i, (name, _, func) in enumerate(enabled):
        func()
        if i < len(enabled) - 1:
            print(f'\nЭтап {name} завершен. Пауза {PAUSE_BETWEEN_PHASES:.0f} с перед следующим этапом...')
            time.sleep(PAUSE_BETWEEN_PHASES)

    print('\nМИССИЯ ЗАВЕРШЕНА.')
    conn.close()

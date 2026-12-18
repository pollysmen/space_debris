import time
import krpc

TARGET_BAY_NAME = 'mk3CargoBayL'
PITCH_UP_DEGREES = 30.0  # Угол подъема носа вверх от горизонта (градусы)

conn = krpc.connect(name='Deploy Payload')
shuttle = conn.space_center.active_vessel

# 1. Ищем и открываем только грузовой отсек Mk3 CRG-100 (mk3CargoBayL)
print(f'Поиск и открытие грузового отсека {TARGET_BAY_NAME}...')
target_bay = None

for bay in shuttle.parts.cargo_bays:
    if TARGET_BAY_NAME.lower() in bay.part.title.lower() or TARGET_BAY_NAME.lower() in bay.part.name.lower():
        target_bay = bay
        target_bay.open = True
        print(f'Отсек найден и открывается: {bay.part.title}')
        break

if target_bay is None:
    print(f'Внимание: отсек {TARGET_BAY_NAME} не найден!')
    exit()

# Ждем полного открытия створок
time.sleep(4.0)

# 2. Отстыковываем полезную нагрузку
print('Отстыковка полезной нагрузки...')
payload_vessel = None

for port in shuttle.parts.docking_ports:
    if port.state == conn.space_center.DockingPortState.docked:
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
    print('Ошибка: не найден пристыкованный аппарат или активный отделитель!')
    exit()

time.sleep(2.0)

# 3. Переключаемся на отстыкованный аппарат
print(f'Переключение на аппарат: {payload_vessel.name}')
conn.space_center.active_vessel = payload_vessel
time.sleep(2.0)

# 4. Поднимаем нос аппарата строго вверх на 15 градусов относительно горизонта
print(f'Поворот аппарата вверх по тангажу на {PITCH_UP_DEGREES}°...')
payload_vessel.control.sas = False
payload_vessel.control.rcs = True

current_heading = payload_vessel.flight().heading

payload_vessel.auto_pilot.reference_frame = payload_vessel.surface_reference_frame
payload_vessel.auto_pilot.engaged = True
payload_vessel.auto_pilot.target_pitch_and_heading(PITCH_UP_DEGREES, current_heading)
payload_vessel.auto_pilot.wait()

# Фиксируем новое положение через SAS
payload_vessel.auto_pilot.engaged = False
payload_vessel.control.sas = True
time.sleep(2.0)

# 5. Даем импульс РСУ вперед на 1 секунду, чтобы выплыть из отсека вверх
print('Выход из грузового отсека (импульс РСУ вперед на 1 сек)...')
payload_vessel.control.forward = 1.0
time.sleep(1.0)
payload_vessel.control.forward = 0.0

# 6. Пауза 5 секунд, активация Группы действий 1 и еще 5 секунд ожидания
print('Ожидание 5 секунд после отхода...')
time.sleep(5.0)

print('Активация Группы действий 1 на грузе...')
payload_vessel.control.toggle_action_group(1)

print('Ожидание 5 секунд (раскрытие систем)...')
time.sleep(5.0)

# 7. Возвращаем управление обратно на шаттл
print(f'Возврат управления на шаттл: {shuttle.name}')
conn.space_center.active_vessel = shuttle
time.sleep(2.0)

# 8. Закрываем дверь грузового отсека Mk3 CRG-100
print(f'Закрытие грузового отсека {target_bay.part.title}...')
target_bay.open = False
time.sleep(4.0)

print('Операция полностью завершена, грузовой отсек закрыт!')

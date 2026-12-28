"""Русские пояснения к причинам остановки. Один источник для журнала, пульта и отчёта."""

# Причины, которые публикует узел lane_control (стадия после остановки).
REASON_RU = {
    'obstacle': 'Лидар: препятствие в защитной зоне перед роботом',
    'rear_obstacle': 'Лидар: препятствие сзади при движении назад',
    'scan_invalid': 'Лидар: недостоверные данные в переднем секторе',
    'scan_missing': 'Лидар: сканов ещё не было',
    'scan_stale': 'Лидар: сканы перестали приходить',
    'lane_lost': 'Камера потеряла полосу',
    'camera_obscured': 'Камера: кадр без деталей, объектив закрыт или засвечен',
    'camera_missing': 'Камера: кадров ещё не было',
    'camera_stale': 'Камера: кадры перестали приходить',
    'camera_pitch': 'Наклон камеры не подтверждён по двум линиям на старте',
    'camera_stamp': 'Камера: метка времени кадра не выросла',
    'odom_missing': 'Одометрия: данных ещё не было',
    'odom_stale': 'Одометрия: данные перестали приходить',
    'operator': 'Остановка оператором',
    'operator_timeout': 'Нет сигнала присутствия оператора',
    'ap_status_stale': 'Pixhawk: статус не обновляется',
    'autopilot_not_ready': 'Pixhawk: нет Armed, снятой Safety или нужного режима',
    'runtime_timeout': 'Runtime не ответил на запрос за 2 с',
    'runtime_service_error': 'Runtime: вызов сервиса завершился ошибкой',
    'guided_switch_failed': 'Pixhawk отклонил переход в Guided',
    'runtime_enable_failed': 'Runtime отказал во включении управления',
    'mode_timeout': 'Pixhawk не подтвердил Guided за 2 с',
    'mode_service_unavailable': 'Сервис смены режима Pixhawk недоступен',
    'runtime_service_unavailable': 'Сервис включения runtime недоступен',
    'resume_interrupted': 'Нулевая команда пришла во время возобновления движения',
    'invalid_command': 'Миссия выдала недопустимую команду',
    'restart_stack_required': 'После остановки нужен перезапуск стека',
    'waiting_for_enable': 'Ожидание кнопки СТАРТ',
    'mission_stop': 'Миссия остановила робота',
    'mission_error': 'Проверка миссии не выполнена',
    'time_limit': 'Истёк лимит времени попытки 240 с',
    'finished': 'Финиш: остановка за створом',
    'finish_unconfirmed': 'Остановка. Положение относительно финишной линии не подтверждено',
}

# Первичные причины миссии (TrackMission.stop_info['code']).
PRIMARY_RU = {
    'park_incomplete': 'неполный въезд в клетку',
    'park_side_margin': 'мало места до расчётной боковой границы клетки',
    'slalom_too_tight': 'недостаточно места для манёвра между блоками',
    'launch_stalled': 'нет продвижения после попыток тронуться',
    'front_corridor': 'перед бампером препятствие ближе порога',
    'vision_timeout': 'разметка не видна дольше допустимого',
    'gate_timeout': 'шлагбаум не открылся',
    'time_limit': 'истёк лимит 240 с',
    'mission_error': 'не выполнена проверка',
}

# Тексты require() из bibika.py.
CHECK_RU = {
    "invalid park_left_only": "Для выбора первой клетки укажите true или false в bibika10.yaml",
    "invalid skip_parking": "Для пропуска парковки укажите true или false в bibika10.yaml",
    'unconfirmed lane after stripes': 'после полос полоса не подтверждена на 0,48 м',
    'excess rotation before bumps': 'перед неровностями поворот ушёл дальше 120°',
    'no progress on bumps': 'нет продвижения на неровностях 2 с',
    'slalom exit rim': 'после коробок видна только узкая окантовка, полоса не подтверждена',
    'unconfirmed slalom exit': 'выход из стройки не подтверждён',
    'slalom entry timeout': 'не удалось выровнять курс перед первой коробкой за 10 с',
    'slalom footprint blocked': 'контур робота на стройке упирается в препятствие',
    'slalom swept corner blocked': 'на повороте угол корпуса может задеть коробку',
    'parking box not confirmed': 'занятая клетка не подтверждена лидаром',
    'parking turn missed': 'точка поворота в клетку пропущена',
    'parking bay blocked': 'выбранная клетка занята',
    'parking markers disagree': 'белая метка на дороге и разделитель синих мест расходятся',
    'parking divider not visible': 'разделитель синих клеток не виден или смещается относительно одометрии',
    'parking projection outside calibration': 'поправка проекции парковки вне диапазона калибровки',
    'parking paint lost': 'нет устойчивых границ синей клетки',
    'parking outside paint': 'корпус или заднее колесо за границей синей клетки',
    'parking not centred': 'слишком большое смещение от середины клетки',
    'parking search limit': 'поиск парковки длиннее 1,2 м',
    'parking progress inconsistent': 'въезд в клетку длиннее расчётного',
    'parking axis out of bounds': 'робот ушёл от оси клетки больше 12 см',
    'parking entrance blocked': 'въезд в клетку перекрыт',
    'parking return outside bounds': 'расчёт выезда из клетки вне пределов',
    'parking reverse limit': 'выезд задним ходом длиннее предела',
    'parking Hold timeout': 'на парковке нет Hold за 3 с',
    'parking Hold lost': 'на парковке Hold сорвался или робот покатился',
    'stripe Hold timeout': 'на полосах нет Hold за 3 с',
    'stripe Hold lost': 'на полосах Hold сорвался или робот покатился',
    'lane missing after stripes': 'после паузы на полосах камера не видит полосу',
    'axle outside stop zone': 'ось остановилась вне зоны торможения',
    'Hold timeout': 'нет Hold за 3 с',
    'Hold lost': 'Hold сорвался во время паузы',
    'Hold lost at gate': 'у шлагбаума Hold сорвался',
    'invalid inputs': 'кадр не 640x480 или нет одометрии',
    'scan mount': 'лидар задан не развёрнутым на 180°',
    'invalid velocity': 'команда не число',
    'mission ended without finish': 'миссия закончилась без финиша',
}


def describe(reason, primary=None):
    """Одна строка для оператора: общая причина и, если есть, первичная."""
    text = REASON_RU.get(reason, reason)
    if not primary:
        return text
    code = primary.get('code')
    part = PRIMARY_RU.get(code, code or '')
    if code == 'mission_error':
        check = primary.get('check', '')
        part = CHECK_RU.get(check, check)
    elif code == 'park_incomplete':
        part += f" (глубина {primary.get('park_depth_m')} м, нужно {primary.get('park_min_m')} м)"
    elif code == 'park_side_margin':
        part += f" (запас {primary.get('park_margin_m')} м, смещение {primary.get('park_offset_m')} м)"
    elif code == 'launch_stalled':
        part += f" (попыток {primary.get('attempts')}, ожидание {primary.get('waited_s')} с)"
    elif code == 'slalom_too_tight':
        part += f" (блок №{primary.get('box')}, шаг {primary.get('spacing_m')} м)"
    elif code == 'front_corridor':
        part += f" ({primary.get('distance_m')} м при пороге {primary.get('limit_m')} м)"
    elif code == 'vision_timeout':
        part += (f" (без оценки {primary.get('blind_s')} с, из них в движении "
                 f"{primary.get('moving_s')} с, путь {primary.get('path_m')} м)")
    elif code == 'gate_timeout':
        part += f" за {primary.get('waited_s')} с"
        if primary.get('saw_closed') is False:
            # Без флажка в лидаре подъём стрелы подтвердить нечем, робот не едет.
            part += ('; лидар флажок опущенной стрелы не видел'
                     + (', камера красное видела' if primary.get('saw_red') else ', камера красного не видела'))
        elif primary.get('body_points'):
            part += f"; лидар видел опущенную стрелу, в коридоре корпуса осталось точек: {primary['body_points']}"
        elif primary.get('saw_closed') and primary.get('lift_confirmed') is False:
            part += ', нет подтверждения подъёма стрелы'
        elif primary.get('saw_closed'):
            part += '; лидар видел опущенную стрелу, её флажок с места не ушёл'
    stage = primary.get('stage')
    return f"{text}: {part}" + (f" [этап {stage}]" if stage else '')

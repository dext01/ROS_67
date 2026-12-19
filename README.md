# ROS_67 · AutoRace 2026

Контроллер дифференциального robocar для ROS 2 Lyrical и Gazebo Jetty. Учебный режим ПР13 ведёт машину по разметке, режим заезда добавляет светофор, торможение и остальные станции.

## Результаты

В Gazebo одна версия контроллера прошла все четыре расстановки с полным циклом светофора. По одной попытке на расстановку, **50/50 по телеметрии** в каждой. Время круга — от 199,25 до 201,10 с при лимите 240 с. На физической трассе эта версия ещё не проверена.

[Результаты по станциям, кадры и траектории](evidence/gazebo/full-cycle/README.md)

![Сигналы светофора, шлагбаум и финиш в заезде с первым блоком справа и занятой левой клеткой](evidence/gazebo/full-cycle/right-left.jpg)

Предыдущие серии · [Проверка стройки и парковки](evidence/gazebo/2026-12-11-construction/README.md) · [Первые четыре попытки](evidence/gazebo/2026-12-11/README.md)

## Запуск

### Сборка

На Linux с ROS 2 Lyrical и Gazebo Jetty соберите учебный симулятор один раз. Заезды записаны на указанной ревизии. [Симулятор AutoRace 2026](https://github.com/virusapex/my_robot/tree/6422b6f069e86c0125b67d6358e99c36fb731168)

```bash
source /opt/ros/lyrical/setup.bash
mkdir -p ~/autorace-sim/src
git clone --branch competition https://github.com/virusapex/my_robot.git ~/autorace-sim/src/my_robot
git -C ~/autorace-sim/src/my_robot checkout 6422b6f069e86c0125b67d6358e99c36fb731168
cd ~/autorace-sim
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
```

Перейдите в корень `ROS_67` и соберите контроллер.

```bash
source ~/autorace-sim/install/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select autorace_67
source install/setup.bash
```

### Симулятор

На одном компьютере можно выставить `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`. Если запускаете Gazebo и ROS внутри одного контейнера Docker Desktop, используйте `--network none --shm-size 1g` и задайте следующие переменные во всех терминалах контейнера. На них проверены четыре заезда. [Замер доставки камеры](evidence/gazebo/2026-12-11/README.md#камера)

```bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT
export FASTDDS_BUILTIN_TRANSPORTS='LARGE_DATA?max_msg_size=2MB&sockets_size=8MB&non_blocking=false'
```

Для учебного проезда запустите симулятор и контроллер.

```bash
ros2 launch autorace_67 robocar_lane.launch.py sim:=true
```

Для полного заезда без окон Gazebo и RViz используйте режим станций.

```bash
ros2 launch autorace_67 robocar_lane.launch.py race:=true sim:=true rviz:=false gz_args:='-r -s -z 600 --headless-rendering autorace_2026.sdf'
```

Если мир уже открыт, замените `sim:=true` на `use_sim_time:=true`. Для отдельного файла настроек добавьте `params_file:=/путь/к/lane.yaml`.

### Старт и шлагбаум

Во втором терминале подключите те же окружения и настройки ROS. Для учебного проезда разрешите движение командой `ros2 service call /lane_control/enable std_srvs/srv/SetBool '{data: true}'`.

В режиме станций сначала выставьте расстановку и закройте шлагбаум. Дождитесь ответа `success=True` от сервиса разрешения движения перед запуском светофора.

```bash
ros2 run referee_console sim_track_control layout --first left --occupied right
ros2 run referee_console sim_track_control gate close
ros2 run referee_console sim_track_control light red
ros2 service call /lane_control/enable std_srvs/srv/SetBool '{data: true}'
ros2 run referee_console sim_track_control light cycle --seed 68
```

Параметр `--first` задаёт сторону первого блока, `--occupied` — занятую клетку. Значение `--seed` задаёт выдержки красного и жёлтого сигналов. Для случайных выдержек уберите этот параметр. Когда робот остановится у шлагбаума, выждите 3–4 секунды и откройте стрелу командой `ros2 run referee_console sim_track_control gate open`.

Стадию заезда можно читать через `ros2 topic echo /lane_control/stage`. Для ручного останова передайте сервису `{data: false}`. Для следующей попытки перезапустите симулятор и контроллер со стартовой позиции.

## Как устроено управление

```mermaid
flowchart LR
    camera["/camera/image_raw"] --> lane["lane_control"]
    scan["/scan"] --> lane
    odom["/odom · режим заезда"] --> lane
    imu["/imu · проекция дороги"] --> lane
    lane -->|TwistStamped| drive["/cmd_vel"]
```

В Gazebo контроллер проецирует жёлтую и белую ленты на плоскость дороги и компенсирует тангаж по IMU. На физическом роботе по умолчанию используется разметка в нижней части кадра. PD-регулятор работает с `kp=1.4` и `kd=0.05`. Скорость на стартовой прямой задана до 0,26 м/с, на учебном участке — до 0,14 м/с. [Настройки](src/autorace_67/config/lane.yaml)

В режиме заезда контроллер отсчитывает по одометрии участок от 4,20 до 5,55 м после старта. На нём скорость ограничена до 0,10 м/с, чтобы обе неровности прошли и ведущие колёса, и задняя опора. При снижении скорости сохраняется кривизна траектории. После торможения робот стоит минимум 1,5 с, в парковочной клетке — 2,5 с. На финише он проезжает 0,48 м от первого подтверждённого наблюдения шахматной разметки.

Кадр, скан или одометрия заезда старше 0,4 с вызывают защитный останов. Базовый порог препятствия — 0,35 м в переднем секторе ±30°. На стройке в Gazebo, после локализации по блокам, контроллер проверяет, попадают ли точки лидара в габарит шасси и колёс на текущей траектории. После защитного останова нужно повторно разрешить движение.

| Участок | Код |
| --- | --- |
| Разметка, регулятор и лидарный watchdog | [control.py](src/autorace_67/autorace_67/control.py) |
| Светофор, разгон и торможение | [start.py](src/autorace_67/autorace_67/start.py) |
| Объезд блоков и парковка | [middle.py](src/autorace_67/autorace_67/middle.py) |
| Шлагбаум и финиш | [end.py](src/autorace_67/autorace_67/end.py) |
| Переходы между станциями и одометрия | [race.py](src/autorace_67/autorace_67/race.py) |

## Проверка

```bash
colcon test --packages-select autorace_67 --event-handlers console_direct+
colcon test-result --verbose
```

Для сравнения кадров до и после моста запустите `python3 tools/gazebo_camera_timing.py` рядом с работающим симулятором. Скрипт использует метки времени Gazebo и ROS.

На физическом роботе сначала проверьте `ROS_DOMAIN_ID` команды, направления лидара, частоты датчиков и аппаратный останов. Для ПР13 с бортовыми драйверами используйте `ros2 launch autorace_67 robocar_lane.launch.py`. Штатный привод после нулевого Twist переходит в Hold. Возврат в Guided и возобновление движения после штатной остановки нужно проверить с преподавателем на стенде. [Руководство robocar](https://ros.lms.ci.nsu.ru/robocar/student_handbook.html)

```bash
mkdir -p bags
ros2 bag record -o bags/run01 --topics /camera/image_raw /scan /odom /cmd_vel /lane_control/stage
```

[ПР13](https://ros.lms.ci.nsu.ru/practices/pr13) · [ПР14](https://ros.lms.ci.nsu.ru/practices/pr14) · [Регламент](https://ros.lms.ci.nsu.ru/project/autorace-2026)

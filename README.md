# CI-05 + CTAG2F90-C · ROS 2 Lyrical

```bash
cd ci05_robot
pixi shell
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/local_setup.bash
```

В каждом новом терминале: `cd ci05_robot && pixi shell`, затем
`source install/local_setup.bash`.

## Запуск

```bash
# Просмотр модели в RViz
ros2 launch ci05_manipulator manipulator.launch.py
# Mock — имитация оборудования
ros2 launch ci05_manipulator manipulator.launch.py mode:=mock enable_motion:=true
# Реальное оборудование, только чтение
ros2 launch ci05_manipulator manipulator.launch.py mode:=hardware
```

Для движения добавь `enable_motion:=true` — в общем запуске это разрешает **оба устройства**.

## Захват: ползунок + RViz

Запускай отдельно от общего драйвера, команды ниже — в трёх терминалах.
Ползунок сразу двигает реальный захват; пальцы должны быть свободны.

```bash
ros2 launch ctag2f90_driver gripper.launch.py enable_motion:=true allow_retarget:=true
ros2 run rqt_gui rqt_gui --standalone ctag2f90_rqt.plugin.GripperPlugin
ros2 launch ctag2f90_description display.launch.py gui:=false
```

0 — открыт, 9000 — закрыт. Цели отправляются до 5 Гц; RViz показывает обратную связь.
Известная проблема: после полного раскрытия наблюдался `alarm=32`, блокирующий драйвер.
Перезапуск драйвера не сбрасывает ошибку устройства.

## Конфигурация и интерфейсы

- IP руки: [driver.yaml](src/iimt_ros2_driver/config/driver.yaml).
- Serial, скорость и усилие захвата: [driver.yaml](src/ctag2f90_driver/config/driver.yaml).
- Крепление: [mount.yaml](src/ci05_manipulator/config/mount.yaml). Нулевое смещение нужно заменить измеренным.
- Состояние: `/joint_states` — `joint1`–`joint6`, `gripper_joint`.
- Рука: `/iimt_group_controller/follow_joint_trajectory`.
- Захват: `/ctag2f90_driver/command` — `std_msgs/msg/UInt16`, 0–9000.

Экспорт URDF с mesh: `ros2 run ci05_manipulator export_urdf /tmp/ci05_with_gripper`.
Тесты без оборудования: `bash tools/test.sh`.
Кинематика захвата приближённая; физика в Isaac ещё не проверена.

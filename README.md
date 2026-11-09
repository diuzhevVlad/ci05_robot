# CI-05 · ROS 2 Lyrical

```bash
cd ci05_robot
pixi shell
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/local_setup.bash

# Просмотр
ros2 launch ci05_description ci05.launch.py

# IP — в src/iimt_ros2_driver/config/driver.yaml
ros2 launch ci05_description ci05.launch.py mode:=hardware
```

Движение руки по умолчанию отключено; разрешение — `enable_motion:=true`.

Захват CTAG2F90-C (в `pixi shell`):

```bash
ros2 launch ctag2f90_description display.launch.py
# ROS-драйвер отдельно; параметры serial — ctag2f90_driver/config/driver.yaml
ros2 launch ctag2f90_driver gripper.launch.py
# Для отображения обратной связи вместо ползунка: display.launch.py gui:=false
# После разрешения движения enable_motion:=true, из другого терминала:
ros2 topic pub --once /ctag2f90_driver/command std_msgs/msg/UInt16 '{data: 9000}'
# 0 — открыть, 9000 — закрыть. Альтернатива без ROS (драйвер должен быть остановлен):
python tools/gripper.py status
python tools/gripper.py close
python tools/gripper.py open
```

URDF: `src/ci05_description/urdf/ci05.urdf`.
Настройки драйвера: `src/iimt_ros2_driver/config/driver.yaml`.
URDF захвата: `src/ctag2f90_description/urdf/ctag2f90.urdf`.
Mimic и отображение угла захвата приближённые; физика в Isaac ещё не проверена.

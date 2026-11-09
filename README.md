# CI-05 · ROS 2 Lyrical

```bash
cd ci05_robot
pixi shell
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/local_setup.bash

# Просмотр
ros2 launch ci05_description ci05.launch.py

# Левая рука; правая — 192.168.50.163
ros2 launch ci05_description ci05.launch.py mode:=hardware robot_ip:=192.168.50.95
```

Движение руки по умолчанию отключено; разрешение — `enable_motion:=true`.

Захват CTAG2F90-C (в `pixi shell`):

```bash
python tools/gripper.py status
python tools/gripper.py close
python tools/gripper.py open
```

URDF: `src/ci05_description/urdf/ci05.urdf`.
Настройки драйвера: `src/iimt_ros2_driver/config/driver.yaml`.
Геометрия захвата пока не добавлена; физика в Isaac ещё не проверена.

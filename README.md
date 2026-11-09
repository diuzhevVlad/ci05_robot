# CI-05 + CTAG2F90-C · ROS 2 Lyrical

```bash
cd ci05_robot
pixi shell
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/local_setup.bash

# Общая модель
ros2 launch ci05_manipulator manipulator.launch.py
# Mock обоих устройств
ros2 launch ci05_manipulator manipulator.launch.py mode:=mock enable_motion:=true
# Реальное оборудование; движение по умолчанию отключено
ros2 launch ci05_manipulator manipulator.launch.py mode:=hardware
```

IP: `src/iimt_ros2_driver/config/driver.yaml`.
Serial: `src/ctag2f90_driver/config/driver.yaml`.
Крепление flange → gripper_base: `src/ci05_manipulator/config/mount.yaml`;
нулевое смещение — предположение, переходник нужно измерить.
Разрешение движения обоих устройств: `enable_motion:=true`.

Общее состояние: `/joint_states` (joint1–6 + gripper_joint).
Рука: `/iimt_group_controller/follow_joint_trajectory`.
Захват: `/ctag2f90_driver/command`, UInt16, 0 открыть / 9000 закрыть:

```bash
ros2 topic pub --once /ctag2f90_driver/command std_msgs/msg/UInt16 '{data: 9000}'
# CLI без ROS-драйвера, который должен освободить serial-порт:
python tools/gripper.py status
python tools/gripper.py close
python tools/gripper.py open
# Самостоятельная общая URDF + mesh для импорта:
ros2 run ci05_manipulator export_urdf /tmp/ci05_with_gripper
```

Исходные URDF — в `ci05_description` и `ctag2f90_description`;
пакет объединения их не дублирует. Mimic и угол захвата приближённые;
физика в Isaac ещё не проверена. Отдельные launch доступны в пакетах компонентов.

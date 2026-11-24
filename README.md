# CI-05 + CTAG2F90-C · ROS 2 Lyrical

```bash
cd ci05_robot
pixi shell
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/local_setup.bash
```

В новых терминалах запускайте `pixi shell` из каталога проекта. Pixi подключает собранные ROS-пакеты автоматически.

## Запуск

```bash
# Просмотр модели с D405 в RViz
ros2 launch ci05_manipulator manipulator.launch.py
# Mock — имитация оборудования
ros2 launch ci05_manipulator manipulator.launch.py mode:=mock enable_motion:=true
# Реальное оборудование, только чтение
ros2 launch ci05_manipulator manipulator.launch.py mode:=hardware
```

Для движения добавь `enable_motion:=true` — в общем запуске это разрешает **оба устройства**.

## Манипулятор и живая D405 в RViz

Из каталога проекта запустите:

```bash
pixi run ros2 launch ci05_manipulator manipulator.launch.py mode:=hardware camera:=true
```

В основной 3D-сцене RViz дисплей **D405 RGB-D** показывает цветное облако точек рядом с моделью робота. Топик — `/camera/d405/depth/color/points` (PointCloud2), общая система координат — `base_link`. Поза манипулятора обновляется по обратной связи. Для просмотра изображений включите **D405 RGB** и **D405 Depth** в панели **Displays**. Камера публикует цвет и глубину 640 × 480 при 30 кадр/с в `/camera/d405/color/image_raw` и `/camera/d405/depth/image_rect_raw`. Привязка камеры к запястью номинальная. Управление движением выключено по умолчанию. Для просмотра живого изображения с моделью на ползунках опустите `mode:=hardware`. Остановите запуск через Ctrl+C.

## Модель запястья

Коннектор v2.1 охватывает фланец на 5,78 мм. Между коннектором и корпусом захвата стоит проставка толщиной 12,6 мм. Её диаметр принят равным 75 мм. Начало `gripper_base` находится в 57,51 мм от торца фланца, захват повёрнут на +90° вокруг Z. Посадка и размеры проставки заданы в [mount.yaml](src/ci05_manipulator/config/mount.yaml).

В режиме просмотра на выступе показана D405 с объективами в сторону пальцев. За базу для винтов принята верхняя плоскость усиления. Линия винтов проходит на 27,6 мм выше неё. Середина пары смещена на 0,69 мм к левой кромке при взгляде со стороны головок. [Поза камеры](src/ci05_manipulator/config/d405_preview.urdf) · [Вид сборки и ракурс камеры](docs/d405-preview.png)

Для планирования на роботе требуется проверить посадку и привязку TCP. Кинематика захвата приближённая, вид камеры расчётный, физика в Isaac ещё не проверена.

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
- Состояние: `/joint_states` — `joint1`–`joint6`, `gripper_joint`.
- Рука: `/iimt_group_controller/follow_joint_trajectory`.
- Захват: `/ctag2f90_driver/command` — `std_msgs/msg/UInt16`, 0–9000.

Экспорт руки, коннектора, проставки и захвата в пустой каталог: `ros2 run ci05_manipulator export_urdf /tmp/ci05_with_gripper`.
Тесты без оборудования: `bash tools/test.sh`.

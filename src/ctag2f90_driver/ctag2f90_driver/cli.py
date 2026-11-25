"""Command-line interface; hardware movement is explicit."""
import argparse
import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import serial
import yaml
from .modbus import Gripper

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['status', 'open', 'close', 'move'], nargs='?', default='status')
    parser.add_argument('--port', default='/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0')
    parser.add_argument('--slave', type=int, choices=range(1, 248), default=1)
    parser.add_argument('--position', type=int)
    parser.add_argument('--speed', type=int)
    parser.add_argument('--torque', type=int, default=20)
    args = parser.parse_args()
    if args.command == 'move' and args.position is None:
        parser.error('move requires --position 0..9000')
    if args.command != 'move' and args.position is not None:
        parser.error('--position is only supported with move')
    try:
        with serial.Serial(args.port, 115200, timeout=.3, write_timeout=.3, exclusive=True) as port:
            gripper = Gripper(port, args.slave)
            if args.command == 'status':
                result = gripper.status()
            else:
                target = {'open': 0, 'close': 9000}.get(args.command, args.position)
                speed = args.speed
                if speed is None:
                    config = Path(get_package_share_directory('ctag2f90_driver')) / 'config/driver.yaml'
                    params = yaml.safe_load(config.read_text())['/ctag2f90_driver']['ros__parameters']
                    closing = target > gripper.status()['position']
                    speed = params['closing_speed_percent' if closing else 'speed_percent']
                result = gripper.move(target, speed, args.torque)
            print(json.dumps(result), flush=True)
    except (RuntimeError, ValueError, serial.SerialException) as error:
        parser.exit(1, f'{error}\n')


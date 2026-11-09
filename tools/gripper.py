#!/usr/bin/env python3
"""CTAG2F90-C Modbus RTU CLI. Default operation is read-only status."""
import argparse
import json
import struct
import time

import serial


def crc(data):
    value = 0xffff
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = (value >> 1) ^ 0xa001 if value & 1 else value >> 1
    return struct.pack('<H', value)


class Gripper:
    def __init__(self, port, slave=1):
        self.port, self.slave = port, slave

    def _exact(self, count):
        data = b''
        while len(data) < count:
            chunk = self.port.read(count - len(data))
            if not chunk:
                raise RuntimeError('Modbus response timeout; no automatic retry')
            data += chunk
        return data

    def exchange(self, function, payload):
        packet = bytes([self.slave, function]) + payload
        self.port.reset_input_buffer()
        wire = packet + crc(packet)
        if self.port.write(wire) != len(wire):
            raise RuntimeError('Incomplete Modbus write')
        self.port.flush()
        head = self._exact(2)
        if head[1] & 0x80:
            response = head + self._exact(3)
        elif head[1] == 3:
            count = self._exact(1)
            response = head + count + self._exact(count[0] + 2)
        else:
            response = head + self._exact(6)
        if crc(response[:-2]) != response[-2:] or response[0] != self.slave:
            raise RuntimeError('Invalid response CRC or slave address')
        if response[1] == (function | 0x80):
            raise RuntimeError(f'Modbus exception {response[2]} for FC{function:02d}')
        if response[1] != function:
            raise RuntimeError('Unexpected Modbus function')
        return response[2:-2]

    def read(self, address, count=1):
        payload = self.exchange(3, struct.pack('>HH', address, count))
        if payload[0] != count * 2:
            raise RuntimeError('Unexpected register count')
        return list(struct.unpack('>' + 'H' * count, payload[1:]))

    def write(self, address, value):
        payload = struct.pack('>HH', address, value)
        if self.exchange(6, payload) != payload:
            raise RuntimeError('Write acknowledgement mismatch')

    def status(self):
        high, low = self.read(1549, 2)
        return {'position': (high << 16) | low, 'enabled': self.read(256)[0],
                'alarm': self.read(1554)[0], 'position_reached': self.read(1538)[0],
                'torque_reached': self.read(1537)[0],
                'speed_percent': self.read(260)[0], 'torque_percent': self.read(261)[0]}

    def move(self, target, speed=10, torque=20, timeout=15):
        if not 0 <= target <= 9000 or not 1 <= speed <= 100 or not 1 <= torque <= 100 or timeout <= 0:
            raise ValueError('Position 0..9000, speed/torque 1..100, timeout > 0 required')
        initial = self.status()
        if initial['enabled'] != 1 or initial['alarm']:
            raise RuntimeError(f'Drive not ready: {initial}; no reset or enable sent')
        if not (initial['position_reached'] or initial['torque_reached']):
            raise RuntimeError('Gripper has not completed its previous motion')
        self.write(260, speed)
        self.write(261, torque)
        if self.exchange(16, struct.pack('>HHBHH', 258, 2, 4, 0, target)) != struct.pack('>HH', 258, 2):
            raise RuntimeError('Target acknowledgement mismatch; not triggered')
        if self.read(258, 4) != [0, target, speed, torque]:
            raise RuntimeError('Target readback mismatch; not triggered')
        self.write(264, 1)
        start = time.monotonic()
        stable = 0
        while time.monotonic() - start < timeout:
            state = self.status()
            print(json.dumps(state), flush=True)
            if state['alarm']:
                raise RuntimeError('Drive alarm; inspect hardware, no reset/retry sent')
            if time.monotonic() - start > 1 and (state['position_reached'] or state['torque_reached']):
                stable += 1
                if stable >= 5:
                    # Torque contact does not imply that the requested position was reached.
                    return {**state, 'target': target,
                            'completion': 'position' if state['position_reached'] else 'torque_contact'}
            else:
                stable = 0
            time.sleep(.1)
        raise RuntimeError('Completion timeout; hardware motion may continue, no return command sent')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['status', 'open', 'close', 'move'], nargs='?', default='status')
    parser.add_argument('--port', default='/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0')
    parser.add_argument('--slave', type=int, choices=range(1, 248), default=1)
    parser.add_argument('--position', type=int)
    parser.add_argument('--speed', type=int, default=10)
    parser.add_argument('--torque', type=int, default=20)
    args = parser.parse_args()
    if args.command == 'move' and args.position is None:
        parser.error('move requires --position 0..9000')
    if args.command != 'move' and args.position is not None:
        parser.error('--position is only supported with move')
    try:
        with serial.Serial(args.port, 115200, timeout=.3, exclusive=True) as port:
            gripper = Gripper(port, args.slave)
            if args.command == 'status':
                result = gripper.status()
            else:
                target = {'open': 0, 'close': 9000}.get(args.command, args.position)
                result = gripper.move(target, args.speed, args.torque)
            print(json.dumps(result), flush=True)
    except (RuntimeError, ValueError, serial.SerialException) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

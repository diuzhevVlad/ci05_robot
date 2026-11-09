#!/usr/bin/env python3
"""CTAG2F90-C Modbus RTU CLI. Default operation is read-only status."""
import json
import math
import struct
import time



def crc(data):
    value = 0xffff
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = (value >> 1) ^ 0xa001 if value & 1 else value >> 1
    return struct.pack('<H', value)


class Gripper:
    def __init__(self, port, slave=1, response_timeout=None):
        self.port, self.slave = port, slave
        self.timeout = response_timeout if response_timeout is not None else getattr(port, 'timeout', .3)
        if self.timeout is None or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('A finite positive serial timeout is required')

    def _exact(self, count, deadline):
        data = b''
        while len(data) < count:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError('Modbus transaction deadline exceeded; no automatic retry')
            self.port.timeout = remaining
            chunk = self.port.read(count - len(data))
            if not chunk:
                raise RuntimeError('Modbus response timeout; no automatic retry')
            data += chunk
        return data

    def exchange(self, function, payload):
        deadline = time.monotonic() + self.timeout
        packet = bytes([self.slave, function]) + payload
        self.port.reset_input_buffer()
        wire = packet + crc(packet)
        if self.port.write(wire) != len(wire):
            raise RuntimeError('Incomplete Modbus write')
        # Do not tcdrain/flush: it can block indefinitely on a failed serial link.
        head = self._exact(2, deadline)
        if head[1] & 0x80:
            response = head + self._exact(3, deadline)
        elif head[1] == 3:
            count = self._exact(1, deadline)
            response = head + count + self._exact(count[0] + 2, deadline)
        else:
            response = head + self._exact(6, deadline)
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

    def start_move(self, target, speed=10, torque=20, cancelled=None, allow_retarget=False):
        if not 0 <= target <= 9000 or not 1 <= speed <= 100 or not 1 <= torque <= 100:
            raise ValueError('Position 0..9000, speed/torque 1..100 required')
        initial = self.status()
        if initial['enabled'] != 1 or initial['alarm']:
            raise RuntimeError(f'Drive not ready: {initial}; no reset or enable sent')
        if not allow_retarget and not (initial['position_reached'] or initial['torque_reached']):
            raise RuntimeError('Gripper has not completed its previous motion')
        def check_cancelled():
            if cancelled is not None and cancelled():
                raise RuntimeError('Motion preparation canceled; no trigger sent')

        check_cancelled()
        self.write(260, speed)
        check_cancelled()
        self.write(261, torque)
        check_cancelled()
        if self.exchange(16, struct.pack('>HHBHH', 258, 2, 4, 0, target)) != struct.pack('>HH', 258, 2):
            raise RuntimeError('Target acknowledgement mismatch; not triggered')
        if self.read(258, 4) != [0, target, speed, torque]:
            raise RuntimeError('Target readback mismatch; not triggered')
        check_cancelled()
        self.write(264, 1)

    def move(self, target, speed=10, torque=20, timeout=15):
        if timeout <= 0:
            raise ValueError('Timeout must be positive')
        self.start_move(target, speed, torque)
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


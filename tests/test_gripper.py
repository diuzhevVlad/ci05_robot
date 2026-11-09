import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from gripper import Gripper


class Port:
    def __init__(self, response):
        self.response = response
        self.written = b''

    def reset_input_buffer(self):
        pass

    def write(self, data):
        self.written += data
        return len(data)

    def flush(self):
        pass

    def read(self, count):
        # Exercise fragmented serial reads.
        result, self.response = self.response[:1], self.response[1:]
        return result


class ProtocolTest(unittest.TestCase):
    def test_disabled_or_faulted_drive_never_writes(self):
        class Device(Gripper):
            def status(self):
                return self.state
        for state in [dict(enabled=0, alarm=0), dict(enabled=1, alarm=8),
                      dict(enabled=1, alarm=0, position_reached=0, torque_reached=0)]:
            port = Port(b'')
            device = Device(port)
            device.state = state
            with self.assertRaises(RuntimeError):
                device.start_move(1000)
            self.assertEqual(port.written, b'')

    def test_real_feedback_packet(self):
        port = Port(bytes.fromhex('01 03 04 00 00 00 00 fa 33'))
        self.assertEqual(Gripper(port).read(1549, 2), [0, 0])
        self.assertEqual(port.written.hex(), '0103060d00025540')

    def test_exception_and_corruption_abort(self):
        for packet in ['01 83 02 c0 f1', '01 03 04 00 00 00 00 00 00', '']:
            port = Port(bytes.fromhex(packet))
            with self.assertRaises(RuntimeError):
                Gripper(port).read(1549, 2)
            self.assertEqual(len(port.written), 8)  # no retry or reset command

    def test_invalid_target_never_writes(self):
        port = Port(b'')
        for target in [-1, 9001]:
            with self.assertRaises(ValueError):
                Gripper(port).move(target)
        self.assertEqual(port.written, b'')


if __name__ == '__main__':
    unittest.main()

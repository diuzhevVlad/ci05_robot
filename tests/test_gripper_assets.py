import math
import struct
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / 'src/ctag2f90_description/urdf/ctag2f90.urdf'


def mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    matrices = [
        [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]],
        [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]],
        [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    ]
    return matrices[axis]


def frames(robot, q):
    result = {'gripper_base': rotation(0, 0)}
    remaining = list(robot.findall('joint'))
    while remaining:
        previous = len(remaining)
        for joint in list(remaining):
            parent = joint.find('parent').get('link')
            if parent not in result:
                continue
            origin = joint.find('origin')
            xyz = list(map(float, origin.get('xyz', '0 0 0').split()))
            r, p, y = map(float, origin.get('rpy', '0 0 0').split())
            T = mul(mul(rotation(2, y), rotation(1, p)), rotation(0, r))
            for i in range(3):
                T[i][3] = xyz[i]
            if joint.get('type') != 'fixed':
                mimic = joint.find('mimic')
                angle = q if mimic is None else q * float(mimic.get('multiplier', '1')) + float(mimic.get('offset', '0'))
                axis = list(map(float, joint.find('axis').get('xyz').split()))
                index = next(i for i, v in enumerate(axis) if v)
                T = mul(T, rotation(index, angle * axis[index]))
            result[joint.find('child').get('link')] = mul(result[parent], T)
            remaining.remove(joint)
        if previous == len(remaining):
            raise AssertionError('Disconnected or cyclic model')
    return result


class GripperAssets(unittest.TestCase):
    def test_portability_mimic_and_opening_direction(self):
        root = ET.parse(MODEL).getroot()
        links = root.findall('link')
        self.assertEqual(len({l.get('name') for l in links}), 12)
        active = [j for j in root.findall('joint') if j.get('type') != 'fixed' and j.find('mimic') is None]
        self.assertEqual([j.get('name') for j in active], ['gripper_joint'])
        self.assertEqual(len(root.findall('.//mimic')), 7)
        for mimic in root.findall('.//mimic'):
            self.assertEqual(mimic.get('joint'), 'gripper_joint')
        for mesh in root.findall('.//mesh'):
            path = (MODEL.parent / mesh.get('filename')).resolve()
            self.assertTrue(path.is_relative_to(MODEL.parents[1].resolve()))
            data = path.read_bytes()
            self.assertEqual(len(data), 84 + 50 * struct.unpack_from('<I', data, 80)[0])
        gaps = []
        for q in [0., .25, .5, .75, 1.]:
            pose = frames(root, q)
            gaps.append(abs(pose['gripper_left_pad_link'][1][3] - pose['gripper_right_pad_link'][1][3]))
        self.assertTrue(all(a < b for a, b in zip(gaps, gaps[1:])))
        self.assertGreater(gaps[-1], .08)
        self.assertLess(gaps[0], .005)


if __name__ == '__main__':
    unittest.main()

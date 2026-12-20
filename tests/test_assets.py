import json
import math

import yaml
import struct
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION = ROOT / 'src/ci05_description'


class AssetTest(unittest.TestCase):
    def test_wrist_operating_range_matches_driver(self):
        joint = ET.parse(DESCRIPTION / 'urdf/ci05.urdf').find("joint[@name='joint6']/limit")
        config = yaml.safe_load((ROOT / 'src/iimt_ros2_driver/config/driver.yaml').read_text())
        limits = config['/iimt_ros2_driver']['ros__parameters']['limits']
        roll = math.radians(95)
        for attr, key, value in [('lower', 'min_position', -roll), ('upper', 'max_position', roll)]:
            self.assertEqual(float(joint.get(attr)), value)
            self.assertEqual(limits[key][5], value)

    def test_portable_tree_and_meshes(self):
        path = DESCRIPTION / 'urdf/ci05.urdf'
        robot = ET.parse(path).getroot()
        names = {l.get('name') for l in robot.findall('link')}
        children = []
        for j in robot.findall('joint'):
            self.assertIn(j.find('parent').get('link'), names)
            children.append(j.find('child').get('link'))
        self.assertEqual(len(children), len(set(children)))
        self.assertEqual(names - set(children), {'base_link'})
        provenance = json.loads((DESCRIPTION / 'asset_provenance.json').read_text())
        active = robot.findall("joint[@type='revolute']")
        self.assertEqual([j.get('name') for j in active], [f'joint{i}' for i in range(1, 7)])
        self.assertEqual([j.get('name') for j in active], provenance['joint_order'])
        self.assertEqual(active[-1].find('axis').get('xyz'), '0 0 1')
        self.assertEqual(robot.find("joint[@name='flange_fixed']/origin").get('xyz'), '0 0 0.109')
        for j in active:
            limit = j.find('limit')
            self.assertLess(float(limit.get('lower')), float(limit.get('upper')))
            self.assertGreater(float(limit.get('velocity')), 0)
            self.assertGreater(float(limit.get('effort')), 0)
        self.assertEqual(len(robot.findall('.//inertial')), 7)
        self.assertAlmostEqual(sum(float(m.get('value')) for m in robot.findall('.//mass')), 22.15693)
        for mesh in robot.findall('.//mesh'):
            resolved = (path.parent / mesh.get('filename')).resolve()
            self.assertTrue(resolved.is_relative_to(DESCRIPTION.resolve()))
            data = resolved.read_bytes()
            count = struct.unpack_from('<I', data, 80)[0]
            self.assertGreater(count, 0)
            self.assertEqual(len(data), 84 + 50 * count)
        self.assertEqual(len(robot.findall('.//visual')), 7)
        self.assertEqual(len(robot.findall('.//collision')), 7)


if __name__ == '__main__':
    unittest.main()

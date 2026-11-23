import math
import os
import sys
import unittest
import xml.etree.ElementTree as ET
import yaml
from pathlib import Path
from urllib.parse import unquote, urlparse

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC / 'ci05_manipulator'))
from ci05_manipulator.model import assemble


class AssemblyTest(unittest.TestCase):
    def test_single_tree_preserves_both_models(self):
        arm, gripper = SRC / 'ci05_description', SRC / 'ctag2f90_description'
        mount = dict(xyz=[.01, .02, .03], rpy=[0, 0, math.pi / 2])
        root = assemble(arm, gripper, mount)
        links = {l.get('name') for l in root.findall('link')}
        joints = root.findall('joint')
        children = [j.find('child').get('link') for j in joints]
        self.assertEqual(len(links), 20)
        self.assertEqual(len(joints), 19)
        self.assertEqual(len(set(children)), 19)
        self.assertEqual(links - set(children), {'base_link'})
        reachable = {'base_link'}
        for _ in range(len(joints)):
            for joint in joints:
                if joint.find('parent').get('link') in reachable:
                    reachable.add(joint.find('child').get('link'))
        self.assertEqual(reachable, links)
        active = [j.get('name') for j in joints if j.get('type') != 'fixed' and j.find('mimic') is None]
        self.assertEqual(active, [f'joint{i}' for i in range(1, 7)] + ['gripper_joint'])
        for share, filename in [(arm, 'ci05.urdf'), (gripper, 'ctag2f90.urdf')]:
            for joint in ET.parse(share / 'urdf' / filename).getroot().findall('joint'):
                actual = root.find(f"joint[@name='{joint.get('name')}']")
                self.assertEqual(actual.attrib, joint.attrib)
                self.assertEqual([(c.tag, c.attrib) for c in actual], [(c.tag, c.attrib) for c in joint])
        joint = root.find("joint[@name='gripper_mount']")
        self.assertEqual(joint.find('parent').get('link'), 'flange')
        self.assertEqual(joint.find('child').get('link'), 'gripper_base')
        self.assertEqual(joint.find('origin').get('xyz'), '0.01 0.02 0.03')
        for mesh in root.findall('.//mesh'):
            self.assertTrue(Path(unquote(urlparse(mesh.get('filename')).path)).is_file())

    def test_default_connector_geometry(self):
        mount = yaml.safe_load((SRC / 'ci05_manipulator/config/mount.yaml').read_text())
        root = assemble(SRC / 'ci05_description', SRC / 'ctag2f90_description', mount)
        flange = root.find("link[@name='flange']")
        for kind in ('visual', 'collision'):
            element = flange.find(f"{kind}[@name='connector_v2_1']")
            mesh = element.find('geometry/mesh')
            self.assertEqual(mesh.get('scale'), '0.001 0.001 0.001')
            self.assertTrue(Path(unquote(urlparse(mesh.get('filename')).path)).is_file())
            x, y, z = map(float, element.find('origin').get('xyz').split())
            self.assertEqual((x, y), (0, 0))
            # CAD +Y points into the wrist. Place the shoulder on the flange
            # face and let the rim surround the projecting end of link6.
            self.assertAlmostEqual(z - 0.01507443, 0.0)
            self.assertAlmostEqual(z - 0.02085443, -0.00578)
            roll, pitch, yaw = map(float, element.find('origin').get('rpy').split())
            self.assertAlmostEqual(roll, -math.pi / 2)
            self.assertAlmostEqual(pitch, 0)
            self.assertAlmostEqual(yaw, math.pi)
        origin = root.find("joint[@name='gripper_mount']/origin")
        self.assertAlmostEqual(float(origin.get('rpy').split()[2]), math.pi / 2)
        base_z = float(origin.get('xyz').split()[2])
        for kind in ('visual', 'collision'):
            spacer = root.find(f"link[@name='gripper_base']/{kind}[@name='metal_spacer']")
            center = base_z + float(spacer.find('origin').get('xyz').split()[2])
            length = float(spacer.find('geometry/cylinder').get('length'))
            self.assertAlmostEqual(center - length / 2, 0.03091)
            self.assertAlmostEqual(center + length / 2, base_z - 0.014)
            self.assertAlmostEqual(length, 0.0126)

    def test_invalid_mount_rejected(self):
        for mount in [dict(xyz=[0, 0], rpy=[0, 0, 0]), dict(xyz=[0, 0, 0], rpy=[0, float('nan'), 0])]:
            with self.assertRaises(ValueError):
                assemble(SRC / 'ci05_description', SRC / 'ctag2f90_description', mount)


class MergerTest(unittest.TestCase):
    def test_requires_both_fresh_sources(self):
        import rclpy
        from sensor_msgs.msg import JointState
        from ci05_manipulator.joint_states import StateMerger
        os.environ['ROS_LOCALHOST_ONLY'] = '1'
        rclpy.init(domain_id=215)
        node = StateMerger()

        class Sink:
            messages = []

            def publish(self, message):
                self.messages.append(message)

        sink = Sink()
        node.publisher = sink
        try:
            def message(names, values):
                msg = JointState()
                msg.header.stamp = node.get_clock().now().to_msg()
                msg.name, msg.position = names, values
                return msg

            node.receive('arm', message([f'joint{i}' for i in range(6, 0, -1)], [float(i) for i in range(6, 0, -1)]))
            node.publish()
            self.assertEqual(len(sink.messages), 0)
            node.receive('gripper', message(['gripper_joint'], [.8]))
            node.publish()
            self.assertEqual(list(sink.messages[-1].position), [1., 2., 3., 4., 5., 6., .8])
            count = len(sink.messages)
            node.publish()  # same pair must not receive a new timestamp
            self.assertEqual(len(sink.messages), count)
            stale = message(['gripper_joint'], [.9])
            stale.header.stamp.sec -= 2
            node.receive('gripper', stale)
            node.publish()
            self.assertEqual(len(sink.messages), count)
            invalid = message(['gripper_joint'], [float('nan')])
            node.receive('gripper', invalid)
            node.publish()
            self.assertEqual(len(sink.messages), count)
        finally:
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    unittest.main()

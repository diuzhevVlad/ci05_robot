"""Compose the two source URDFs without duplicating geometry or kinematics."""
import argparse
import copy
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlparse

import yaml


def assemble(arm_share, gripper_share, mount):
    robot = ET.Element('robot', name='ci05_ctag2f90')
    robot.append(ET.Comment('Composed CI-05 + CTAG2F90-C; mount transform is configured separately.'))
    for share, filename in [(arm_share, 'ci05.urdf'), (gripper_share, 'ctag2f90.urdf')]:
        path = Path(share) / 'urdf' / filename
        package_root = path.resolve().parent.parent
        source = ET.parse(path).getroot()
        for element in source:
            element = copy.deepcopy(element)
            for mesh in element.findall('.//mesh'):
                filename = mesh.get('filename')
                if '://' in filename:
                    raise ValueError('Source model must use relative mesh paths')
                resolved = (path.parent / filename).resolve()
                if not resolved.is_relative_to(package_root) or not resolved.is_file():
                    raise ValueError('Mesh outside description package or missing: ' + str(resolved))
                mesh.set('filename', resolved.as_uri())
            robot.append(element)
    for kind in ['link', 'joint']:
        names = [e.get('name') for e in robot.findall(kind)]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate ' + kind + ' name')
    vectors = {}
    for name in ['xyz', 'rpy']:
        values = mount[name]
        if len(values) != 3 or not all(math.isfinite(float(v)) for v in values):
            raise ValueError('Mount ' + name + ' requires three finite numbers')
        vectors[name] = ' '.join(format(float(v), '.12g') for v in values)
    joint = ET.SubElement(robot, 'joint', name='gripper_mount', type='fixed')
    ET.SubElement(joint, 'parent', link='flange')
    ET.SubElement(joint, 'child', link='gripper_base')
    ET.SubElement(joint, 'origin', **vectors)
    ET.indent(robot, space='  ')
    return robot


def installed_model(mount_file=None):
    from ament_index_python.packages import get_package_share_directory
    arm = Path(get_package_share_directory('ci05_description'))
    gripper = Path(get_package_share_directory('ctag2f90_description'))
    mount_file = mount_file or Path(get_package_share_directory('ci05_manipulator')) / 'config/mount.yaml'
    mount = yaml.safe_load(Path(mount_file).read_text())
    return assemble(arm, gripper, mount), mount, arm, gripper


def export(destination, mount_file=None):
    robot, mount, arm, gripper = installed_model(mount_file)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    # Never overwrite an existing model/mesh directory accidentally.
    if any(destination.iterdir()):
        raise ValueError('Export directory must be empty')
    for mesh in robot.findall('.//mesh'):
        source = Path(unquote(urlparse(mesh.get('filename')).path))
        for label, share, filename in [('arm', arm, 'ci05.urdf'), ('gripper', gripper, 'ctag2f90.urdf')]:
            package_root = (share / 'urdf' / filename).resolve().parent.parent
            if source.is_relative_to(package_root):
                relative = Path(label) / source.relative_to(package_root)
                break
        else:
            raise ValueError('Unexpected mesh source')
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        mesh.set('filename', relative.as_posix())
    for label, share in [('arm', arm), ('gripper', gripper)]:
        (destination / label).mkdir(exist_ok=True)
        for filename in ['LICENSE', 'asset_provenance.json']:
            if (share / filename).is_file():
                shutil.copyfile(share / filename, destination / label / filename)
    (destination / 'mount.json').write_text(json.dumps(mount, indent=2) + '\n')
    ET.ElementTree(robot).write(destination / 'robot.urdf', encoding='utf-8', xml_declaration=True)
    return destination / 'robot.urdf'


def main():
    parser = argparse.ArgumentParser(description='Export portable arm + gripper URDF and meshes.')
    parser.add_argument('directory', help='Empty destination directory')
    parser.add_argument('--mount-file')
    args = parser.parse_args()
    print(export(args.directory, args.mount_file))

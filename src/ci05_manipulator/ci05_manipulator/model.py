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


def origin_attributes(pose):
    vectors = {}
    for name in ['xyz', 'rpy']:
        values = pose[name]
        if len(values) != 3 or not all(math.isfinite(float(v)) for v in values):
            raise ValueError('Mount ' + name + ' requires three finite numbers')
        vectors[name] = ' '.join(format(float(v), '.12g') for v in values)
    return vectors


def assemble(arm_share, gripper_share, mount, package_uris=False):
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
                mesh.set('filename', f'package://{Path(share).name}/{resolved.relative_to(package_root)}'
                         if package_uris else resolved.as_uri())
            robot.append(element)
    for kind in ['link', 'joint']:
        names = [e.get('name') for e in robot.findall(kind)]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate ' + kind + ' name')
    if 'connector' in mount:
        mesh_path = (Path(arm_share) / 'meshes/accessories/connector_v2_1.stl').resolve(strict=True)
        flange = robot.find("link[@name='flange']")
        pose = origin_attributes(mount['connector'])
        for kind in ('visual', 'collision'):
            element = ET.SubElement(flange, kind, name='connector_v2_1')
            ET.SubElement(element, 'origin', **pose)
            geometry = ET.SubElement(element, 'geometry')
            ET.SubElement(geometry, 'mesh', filename=(
                'package://ci05_description/meshes/accessories/connector_v2_1.stl' if package_uris else mesh_path.as_uri()), scale='0.001 0.001 0.001')
    if 'spacer' in mount:
        spacer = mount['spacer']
        base = robot.find("link[@name='gripper_base']")
        dimensions = {k: float(spacer[k]) for k in ('radius', 'length')}
        if not all(math.isfinite(v) and v > 0 for v in dimensions.values()):
            raise ValueError('Spacer dimensions must be positive and finite')
        for kind in ('visual', 'collision'):
            element = ET.SubElement(base, kind, name='metal_spacer')
            ET.SubElement(element, 'origin', **origin_attributes(spacer))
            geometry = ET.SubElement(element, 'geometry')
            ET.SubElement(geometry, 'cylinder', **{k: str(v) for k, v in dimensions.items()})
            if kind == 'visual':
                material = ET.SubElement(element, 'material', name='spacer_silver')
                ET.SubElement(material, 'color', rgba='0.80 0.82 0.84 1')
    joint = ET.SubElement(robot, 'joint', name='gripper_mount', type='fixed')
    ET.SubElement(joint, 'parent', link='flange')
    ET.SubElement(joint, 'child', link='gripper_base')
    ET.SubElement(joint, 'origin', **origin_attributes(mount))
    if 'zed2i' in mount:
        camera = mount['zed2i']
        raw = 'zed_left_raw_optical_frame'
        rectified = 'zed_left_rectified_optical_frame'
        for parent, child, pose in [('flange', raw, camera['flange_from_left_raw']),
                                    (raw, rectified, camera['raw_from_rectified'])]:
            ET.SubElement(robot, 'link', name=child)
            joint = ET.SubElement(robot, 'joint', name=child + '_joint', type='fixed')
            ET.SubElement(joint, 'parent', link=parent)
            ET.SubElement(joint, 'child', link=child)
            ET.SubElement(joint, 'origin', **origin_attributes(pose))
        # Stereolabs zed_description: express the CAD mesh origin in the left optical frame.
        body = robot.find(f"link[@name='{raw}']")
        visual = ET.SubElement(body, 'visual', name='zed2i_housing')
        ET.SubElement(visual, 'origin', xyz='0.060 0 -0.005', rpy='1.57079632679 -1.57079632679 0')
        mesh_path = (Path(arm_share) / 'meshes/accessories/zed2i.stl').resolve(strict=True)
        ET.SubElement(ET.SubElement(visual, 'geometry'), 'mesh', filename=(
            'package://ci05_description/meshes/accessories/zed2i.stl' if package_uris else mesh_path.as_uri()))
        material = ET.SubElement(visual, 'material', name='zed2i_housing_color')
        ET.SubElement(material, 'color', rgba='0.25 0.25 0.25 1')
        # Bounding box of the same mesh in raw optical axes, rounded outward.
        collision = ET.SubElement(body, 'collision', name='zed2i_housing')
        ET.SubElement(collision, 'origin', xyz='0.060 -0.00019 -0.00141', rpy='0 0 0')
        ET.SubElement(ET.SubElement(collision, 'geometry'), 'box', size='0.176 0.031 0.044')
    ET.indent(robot, space='  ')
    return robot


def installed_model(mount_file=None, d405_preview=False, package_uris=False):
    from ament_index_python.packages import get_package_share_directory
    arm = Path(get_package_share_directory('ci05_description'))
    gripper = Path(get_package_share_directory('ctag2f90_description'))
    mount_file = mount_file or Path(get_package_share_directory('ci05_manipulator')) / 'config/mount.yaml'
    mount = yaml.safe_load(Path(mount_file).read_text())
    robot = assemble(arm, gripper, mount, package_uris)
    if d405_preview and 'connector' in mount and 'zed2i' not in mount:
        share = Path(get_package_share_directory('ci05_manipulator'))
        frame = 'd405_preview_connector_frame'
        ET.SubElement(robot, 'link', name=frame)
        joint = ET.SubElement(robot, 'joint', name='d405_preview_connector', type='fixed')
        ET.SubElement(joint, 'parent', link='flange')
        ET.SubElement(joint, 'child', link=frame)
        ET.SubElement(joint, 'origin', **origin_attributes(mount['connector']))
        robot.extend(ET.parse(share / 'config/d405_preview.urdf').getroot())
    return robot, mount, arm, gripper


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
        asset_license = source.with_suffix('.LICENSE')
        if asset_license.is_file():
            shutil.copyfile(asset_license, target.with_suffix('.LICENSE'))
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

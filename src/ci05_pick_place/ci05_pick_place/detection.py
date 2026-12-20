"""Tabletop objects in base_link: centre (metres) and edge yaw (radians)."""
import cv2
import numpy as np

from .surface import as_surface


CUBE = 0.040
PAPER_SIDE = .106
TARGET = 0.090
POSE_WINDOW = 10


def rays(pixels, k, distortion):
    xy = cv2.undistortPoints(np.asarray(pixels, np.float64).reshape(-1, 1, 2),
                             k, distortion).reshape(-1, 2)
    return np.column_stack((xy, np.ones(len(xy))))


def white_target_center(bgr, k, distortion, rotation, translation, table, bounds):
    """Centroid of the largest visible white component on the taught table plane."""
    white = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), (0, 0, 165), (179, 60, 255))
    y, x = np.nonzero(white)
    plane = as_surface(table)
    distance = plane.distance(translation)
    if not len(x) or distance <= 0.:
        return None
    directions = rays(np.column_stack((x, y)), k, distortion) @ rotation.T
    denom = directions @ plane.normal
    down = denom < -1e-6
    directions = directions[down]
    xy = translation[:2] + directions[:, :2] * (-distance / denom[down, None])
    center, half, _, axes = bounds
    inside = np.all(np.abs((xy-center) @ axes.T) <= half, axis=1)
    white.fill(0)
    white[y[down][inside], x[down][inside]] = 255
    count, _, stats, centroids = cv2.connectedComponentsWithStats(white, connectivity=8)
    if count < 2:
        return None
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[largest, cv2.CC_STAT_AREA] < 9:
        return None
    ray = rotation @ rays(centroids[largest], k, distortion)[0]
    denom = ray @ plane.normal
    return translation - ray * (distance / denom) if denom < -1e-6 else None


def unique(candidates):
    return candidates[0] if len(candidates) == 1 else None


def nearby_table_height(bounds, depth_mm, k, distortion, rotation, translation):
    # Sample the textured tabletop around the object. A blank sheet or glossy
    # cube face can give coherent depth errors across a whole patch.
    x, y, w, h = bounds
    margin = max(5, min(w, h) // 3)
    rows, cols = depth_mm.shape
    yy, xx = np.mgrid[max(0, y-margin):min(rows, y+h+margin):2,
                      max(0, x-margin):min(cols, x+w+margin):2]
    ring = (xx < x-2) | (xx >= x+w+2) | (yy < y-2) | (yy >= y+h+2)
    yy, xx = yy[ring], xx[ring]
    valid = depth_mm[yy, xx] > 0
    yy, xx = yy[valid], xx[valid]
    if len(xx) < 30:
        return None
    depths = depth_mm[yy, xx] * .001
    heights = (rays(np.column_stack((xx, yy)), k, distortion) @ rotation[2]) * depths + translation[2]
    local_height = np.median(heights)
    if np.median(np.abs(heights - local_height)) > .010:
        return None
    return local_height


def square_on_table(corners, depth_mm, k, distortion, rotation, translation, side, height, surface=None):
    local_height = nearby_table_height(cv2.boundingRect(corners.astype(np.int32)), depth_mm,
                                  k, distortion, rotation, translation)
    if local_height is None:
        return None
    directions = rays(corners, k, distortion) @ rotation.T
    plane = as_surface(local_height) if surface is None else surface
    den = directions @ plane.normal
    if np.any(den >= -.1):
        return None
    distance = (height - plane.distance(translation)) / den
    vertices = translation + directions * distance[:, None]
    edges = np.roll(vertices, -1, axis=0) - vertices
    if np.all(distance > 0) and np.all(np.abs(np.linalg.norm(edges, axis=1) - side) < min(side * .20, .010)):
        center = vertices.mean(axis=0)
        center -= plane.normal * (height / 2)
        return center, np.arctan2(edges[0, 1], edges[0, 0])
    return None


def red_mask(hsv):
    # The illuminated top of the red cube reached H=23 in close D405 views.
    return cv2.inRange(hsv, (0, 95, 45), (24, 255, 255)) | cv2.inRange(hsv, (168, 95, 45), (179, 255, 255))


def approach_center(bgr, depth_mm, k, distortion, rotation, translation, *, on_table=None):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red = red_mask(hsv)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red)
    for label in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1:
        x, y, w, h, _ = stats[label]
        depth = depth_mm[y:y+h, x:x+w]
        v, u = np.nonzero((labels[y:y+h, x:x+w] == label) & (depth > 0))
        if len(u) < 9:
            continue
        points = rays(np.c_[u+x, v+y], k, distortion) * (depth[v, u, None] * .001)
        center = np.median(points @ rotation.T + translation, axis=0) - [0, 0, CUBE / 2]
        if on_table is None or on_table(center):
            return center
    return None


def find_cube(bgr, depth_mm, k, distortion, rotation, translation, surface=None):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red = red_mask(hsv)
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cubes = []
    for contour in contours:
        if cv2.contourArea(contour) < 60:
            continue
        x, y, w, h = bounds = cv2.boundingRect(contour)
        table = nearby_table_height(bounds, depth_mm, k, distortion, rotation, translation)
        if table is None:
            continue
        plane = as_surface(table) if surface is None else surface
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [contour - (x, y)], 0, 255, cv2.FILLED)
        mask &= red[y:y+h, x:x+w]
        value = hsv[y:y+h, x:x+w, 2]
        cutoff, _ = cv2.threshold(value[mask != 0], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        # The lit top is usually brighter than the visible side. A uniformly
        # lit face can also be fitted directly from the whole red region.
        best = None
        best_error = CUBE * .20
        # With high ZED exposure the red channel can saturate on both faces.
        # R + (G - B) retains the warm top's contrast against the shaded side
        # even on white paper. Apply the same red, metric size and depth checks.
        b, g, r = cv2.split(bgr[y:y+h, x:x+w].astype(np.float32))
        warm = cv2.normalize(r + g - b, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        warm_cut, _ = cv2.threshold(warm[mask != 0], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        for index, face in enumerate((mask & np.uint8(value > cutoff) * 255, mask,
                                      mask & np.uint8(warm > warm_cut) * 255)):
            if index == 2 and best is not None:
                break
            parts, _ = cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not parts:
                continue
            outline = max(parts, key=cv2.contourArea)
            directions = rays(outline + (x, y), k, distortion) @ rotation.T
            den = directions @ plane.normal
            camera_height = plane.distance(translation)
            if np.any(den >= -.1) or camera_height <= CUBE:
                continue
            top = translation + directions * ((CUBE - camera_height) / den[:, None])
            center, size, angle = cv2.minAreaRect(top[:, :2].astype(np.float32))
            error = max(abs(np.asarray(size) - CUBE))
            if error >= best_error:
                continue
            component = np.zeros_like(mask)
            cv2.drawContours(component, [outline], 0, 255, cv2.FILLED)
            iy, ix = np.nonzero((component & face) & (depth_mm[y:y+h, x:x+w] > 0))
            if len(ix) < 20:
                continue
            world = translation + (rays(np.c_[ix+x, iy+y], k, distortion) @ rotation.T
                                   * (depth_mm[iy+y, ix+x, None] * .001))
            if abs(np.median(plane.distance(world)) - CUBE) <= .024:
                face_center = np.r_[center, plane.height(center) + CUBE / plane.normal[2]]
                best = face_center - plane.normal * (CUBE / 2), np.deg2rad(angle)
                best_error = error
        if best is not None:
            cubes.append(best)
    return unique(cubes)


def cutout_target(gray, depth, k, distortion, rotation, translation, surface=None):
    # An overexposed border may be open in the threshold image. Use the
    # 106 mm cutout outline, then verify the printed band on all four sides.
    side = PAPER_SIDE
    bright = cv2.inRange(gray, int(gray.max() * .70), 255)
    # Bridge thin print gaps before opening so the narrow white rim survives.
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for contour in contours:
        if cv2.contourArea(contour) < 150:
            continue
        corners = cv2.approxPolyDP(contour, .03 * cv2.arcLength(contour, True), True)
        if len(corners) != 4 or not cv2.isContourConvex(corners):
            continue
        pixels = corners.reshape(4, 2).astype(np.float32)
        lines = []
        for start, end in zip(pixels, np.roll(pixels, -1, axis=0)):
            delta = end - start
            relative = contour.reshape(-1, 2) - start
            u = (relative @ delta) / (delta @ delta)
            points = contour[(u > .2) & (u < .8) & (np.linalg.norm(relative - u[:, None]*delta, axis=1) < 4)]
            if len(points) < 4:
                break
            vx, vy, x, y = cv2.fitLine(points, cv2.DIST_L2, 0, .01, .01).ravel()
            lines.append([-vy, vx, vy*x - vx*y])
        if len(lines) != 4:
            continue
        vertices = np.cross(np.roll(lines, 1, axis=0), lines)
        if np.any(abs(vertices[:, 2]) < .2):
            continue
        pixels = (vertices[:, :2] / vertices[:, 2, None]).astype(np.float32)
        warp = cv2.getPerspectiveTransform(pixels, np.float32([[0, 0], [105, 0], [105, 105], [0, 105]]))
        patch = cv2.warpPerspective(gray, warp, (106, 106))
        for edge in (patch, patch[::-1], patch.T, patch.T[::-1]):
            profile = edge[:18, 22:84].mean(axis=1)
            if profile[3:10].min() + 6 > min(profile[:3].max(), profile[12:].mean()):
                break
        else:
            directions = rays(pixels, k, distortion) @ rotation.T
            if np.any(directions[:, 2] >= -.1):
                continue
            if surface is not None:
                candidate = square_on_table(pixels, depth, k, distortion, rotation, translation, side, 0., surface)
                if candidate is not None:
                    candidates.append(candidate)
                continue
            unit = directions / directions[:, 2, None]
            edges = np.linalg.norm(np.roll(unit, -1, axis=0) - unit, axis=1)
            height = side / edges.mean()
            if np.max(np.abs(edges * height - side)) > .010:
                continue
            x, y, w, h = cv2.boundingRect(corners)
            margin = max(5, min(w, h) // 3)
            yy, xx = np.mgrid[max(0, y-margin):min(depth.shape[0], y+h+margin):2,
                              max(0, x-margin):min(depth.shape[1], x+w+margin):2]
            z = translation[2] + (rays(np.c_[xx.ravel(), yy.ravel()], k, distortion) @ rotation[2]
                                  * depth[yy, xx].ravel() * .001)
            near = z[(depth[yy, xx].ravel() > 0) & (abs(z - (translation[2] - height)) < .08)]
            if len(near) < 30:
                continue
            vertices = translation + unit * (np.median(near) - translation[2])
            edge = vertices[1] - vertices[0]
            candidates.append((vertices.mean(axis=0), np.arctan2(edge[1], edge[0])))
    return unique(candidates)


def find_target(bgr, depth_mm, k, distortion, rotation, translation, surface=None):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 10)
    contours, hierarchy = cv2.findContours(dark, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    targets = {}
    for i, inner in enumerate(contours):
        parent = hierarchy[0, i, 3]
        area = cv2.contourArea(inner)
        if parent < 0 or area < 100 or not .76 < area / max(1, cv2.contourArea(contours[parent])) < .97:
            continue
        corners = cv2.approxPolyDP(inner, .02 * cv2.arcLength(inner, True), True)
        if len(corners) != 4 or not cv2.isContourConvex(corners):
            continue
        candidate = square_on_table(corners, depth_mm, k, distortion, rotation, translation, TARGET, 0., surface)
        if candidate is not None:
            targets[i] = candidate
    # Adaptive thresholding can trace multiple nested edges of the same frame.
    # Keep its innermost valid square; separate frames remain ambiguous.
    inner_targets = targets.copy()
    for i in targets:
        parent = hierarchy[0, i, 3]
        while parent >= 0:
            inner_targets.pop(parent, None)
            parent = hierarchy[0, parent, 3]
    if inner_targets:
        return unique(list(inner_targets.values()))
    return cutout_target(gray, depth_mm, k, distortion, rotation, translation, surface)


def stable_pose(samples):
    positions, angles = zip(*samples)
    center = np.median(positions, axis=0)
    if np.linalg.norm(positions[-1] - center) > .006 or np.median(
            np.linalg.norm(np.asarray(positions) - center, axis=1)) > .004:
        return None
    # All four edge directions describe the same square.
    direction = np.mean(np.exp(4j * np.asarray(angles)))
    if abs(direction) < .8:
        return None
    return center, np.angle(direction) / 4

"""Fixed wrist crop for the TurboVLA pickup specialist."""
import cv2

MIN_PICKUP_OPENING = .75


# The robot's jaw tips enter the bottom of the camera image.
# Express the crop in normalized coordinates for both wrist streams.
def pickup_crop(rgb):
    height, width = rgb.shape[:2]
    x0, x1 = round(width * .29), round(width * .83)
    y0 = round(height * .04)
    # Analyze a small image before cropping native pixels. The cube location
    # gates the crop without moving it relative to the jaws.
    small = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 130, 65), (15, 255, 255)),
                          cv2.inRange(hsv, (165, 130, 65), (179, 255, 255)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if len(stats) < 2:
        return None
    x, y, w, h, area = stats[1:][stats[1:, cv2.CC_STAT_AREA].argmax()]
    if not (area >= 55 and min(w, h) >= 6 and
            48 <= x and x+w <= 131 and 5 <= y and y+h < 90):
        return None
    return cv2.resize(rgb[y0:, x0:x1], (224, 224), interpolation=cv2.INTER_AREA)

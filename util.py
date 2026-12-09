def calculate_iou(box1, box2):
    """Intersection over Union as a fraction between 0 and 1."""

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def filter_detections(detections, threshold=0.8):
    """ Class-agnostic Non-Maximum Suppression """

    detections = sorted(
        detections, key=lambda d: d[2], reverse=True
    )

    kept = []

    for detection in detections:
        box, _, _ = detection

        if any(
            calculate_iou(box, kept_box) >= threshold
            for kept_box, _, _ in kept
        ):
            continue

        kept.append(detection)

    return kept

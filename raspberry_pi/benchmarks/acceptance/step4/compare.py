import collections
import csv
import pathlib
import sys


def group_csv(path):
    rows = collections.defaultdict(list)
    with path.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            rows[row.pop('image')].append(row)
    return rows


def outcome(text):
    return tuple(line.split('，偏差=', 1)[0] for line in text.splitlines()
                 if line.startswith(('位置判断失败：', '总判定：'))
                 or any(status in line for status in ('：缺失', '：位置错误', '：位置正确')))


def summarize_boxes(rows):
    fields = ('class_id', 'x', 'y', 'width', 'height', 'center_x', 'center_y')
    return sorted(tuple(int(row[key]) for key in fields) for row in rows)


def main(ref, candidate, list_path, output):
    names = list_path.read_text(encoding='utf-8').splitlines()
    assert len(names) == len(set(names)) == 15
    old_boards = group_csv(ref / 'image_results.csv')
    new_boards = group_csv(candidate / 'image_results.csv')
    old_corners = group_csv(ref / 'board_corners.csv')
    new_corners = group_csv(candidate / 'board_corners.csv')
    old_detections = group_csv(ref / 'detections.csv')
    new_detections = group_csv(candidate / 'detections.csv')
    assert set(old_boards) == set(new_boards) == set(names)

    required = ('board_localization', 'corners', 'rectified_pixels', 'detection_boxes', 'classes', 'business_decisions')
    results = []
    for i, name in enumerate(names):
        old_dir, new_dir = ref / f'i{i}', candidate / f'i{i}'
        old, new = old_boards[name][0], new_boards[name][0]
        board_fields = ('board_ok', 'rectified_width', 'rectified_height')
        before = old_corners[name]
        after = new_corners[name]
        assert len(before) == len(after) == 4
        assert [point['corner'] for point in before] == [point['corner'] for point in after] == list('0123')
        max_coordinate_delta = max(abs(float(a[axis]) - float(b[axis]))
                                   for a, b in zip(before, after) for axis in ('x', 'y'))
        old_pixels = (old_dir / 'rectified.bgr').read_bytes()
        new_pixels = (new_dir / 'rectified.bgr').read_bytes()
        assert len(old_pixels) == len(new_pixels) == 800 * 800 * 3

        old_boxes = summarize_boxes(old_detections[name])
        new_boxes = summarize_boxes(new_detections[name])
        old_text = (old_dir / 'business_judgment.txt').read_text(encoding='utf-8')
        new_text = (new_dir / 'business_judgment.txt').read_text(encoding='utf-8')
        old_decisions, new_decisions = outcome(old_text), outcome(new_text)
        assert old_decisions and new_decisions

        results.append(dict(
            image=name,
            board_localization=all(old[key] == new[key] for key in board_fields),
            corners=before == after,
            distinct_corners=len({(point['x'], point['y']) for point in after}) == 4,
            rectified_pixels=old_pixels == new_pixels,
            preview_pixels=(old_dir / 'preview.bgr').read_bytes() == (new_dir / 'preview.bgr').read_bytes(),
            detection_boxes=sorted(box[1:] for box in old_boxes) == sorted(box[1:] for box in new_boxes),
            classes=sorted(box[0] for box in old_boxes) == sorted(box[0] for box in new_boxes),
            business_decisions=old_decisions == new_decisions,
            class_and_box_pairs=old_boxes == new_boxes,
            business_text_exact=old_text == new_text,
            max_corner_coordinate_delta_px=f'{max_coordinate_delta:.6f}',
            baseline_corners=' '.join(f"({point['x']},{point['y']})" for point in before),
            candidate_corners=' '.join(f"({point['x']},{point['y']})" for point in after),
            baseline_detections=len(old_boxes),
            candidate_detections=len(new_boxes),
            baseline_decisions=' | '.join(old_decisions),
            candidate_decisions=' | '.join(new_decisions),
        ))

    checks = (*required, 'distinct_corners', 'class_and_box_pairs', 'business_text_exact', 'preview_pixels')
    for row in results:
        row['pass'] = all(row[key] for key in checks)
    with output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    for key in checks:
        print(f"{key}={sum(row[key] for row in results)}/15")
    for row in results:
        if not row['pass']:
            print(f"{row['image']}: {', '.join(key for key in checks if not row[key])}; "
                  f"max_corner_coordinate_delta_px={row['max_corner_coordinate_delta_px']}")
        if not row['business_decisions']:
            print(f"  baseline={row['baseline_decisions']}\n  candidate={row['candidate_decisions']}")
    count = sum(row['pass'] for row in results)
    print(f"{'PASS' if count == 15 else 'FAIL'} exact_regression={count}/15")
    return 0 if count == 15 else 2


if __name__ == '__main__':
    sys.exit(main(*(pathlib.Path(arg) for arg in sys.argv[1:])))

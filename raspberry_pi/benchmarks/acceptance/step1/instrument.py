"""Insert Step 1 timing and verification hooks into build-directory copies."""

import pathlib
import re
import sys


def insert(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(f"Expected one instrumentation anchor: {anchor.strip()}")
    return text.replace(anchor, replacement, 1)


def time_drawing(text, expected_calls):
    # Wrap whole call statements so drawing arguments (including labels) are timed.
    calls = re.compile(r"^( +)(cv::(?:rectangle|circle|putText)\(\n.*?^\1\);)", re.M | re.S)
    text, count = calls.subn(
        lambda match: match[1] + "step1::draw([&] {\n"
        + "\n".join(match[1] + "    " + line.removeprefix(match[1]) for line in match[2].splitlines())
        + "\n" + match[1] + "});",
        text,
    )
    if count != expected_calls:
        raise ValueError(f"Expected {expected_calls} drawing calls, found {count}")
    return text


def main(source, output):
    output.mkdir(parents=True, exist_ok=True)
    board = (source / "image_preprocessor.hpp").read_text(encoding="utf-8")
    board = insert(board, "#pragma once", '#pragma once\n#include "capture.hpp"')
    anchor = "        rectified = rectifyBoard(original, corners);"
    board = insert(board, anchor, "        if (acceptance_capture_enabled) acceptance_corners = corners;\n" + anchor)
    anchor = "        return mask;"
    board = insert(board, anchor, "        if (acceptance_capture_enabled) acceptance_mask = mask.clone();\n" + anchor)
    (output / "image_preprocessor_measured.hpp").write_text(board, encoding="utf-8")

    detector = (source / "yolo_detector.hpp").read_text(encoding="utf-8")
    detector = insert(detector, "#pragma once", '#pragma once\n#include "capture.hpp"\n#include "timing.hpp"')
    detector = insert(detector, "        preview = image.clone();",
                      "        step1::draw([&] { preview = image.clone(); });\n"
                      "        step1::frame.preprocess_start = step1::Clock::now();")
    anchor = "        auto output_tensors = session_->Run("
    detector = insert(detector, anchor, "        step1::frame.run_start = step1::Clock::now();\n" + anchor)
    anchor = "        const float* output = output_tensors[0].GetTensorData<float>();"
    detector = insert(detector, anchor, "        step1::frame.run_end = step1::Clock::now();\n" + anchor + "\n"
                      "        if (acceptance_capture_enabled) {\n"
                      "            acceptance_tensor.assign(output, output +\n"
                      "                output_tensors[0].GetTensorTypeAndShapeInfo().GetElementCount());\n"
                      "        }")
    (output / "yolo_detector_measured.hpp").write_text(time_drawing(detector, 3), encoding="utf-8")

    rules = (source / "position_rules.hpp").read_text(encoding="utf-8")
    rules = insert(rules, '#include "yolo_detector.hpp"', '#include "yolo_detector_measured.hpp"')
    (output / "position_rules_measured.hpp").write_text(time_drawing(rules, 2), encoding="utf-8")


if __name__ == "__main__":
    main(*(pathlib.Path(arg) for arg in sys.argv[1:]))

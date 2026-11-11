# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from vllm.transformers_utils.processors.kimi_k25_vision_fused import KimiK25FusedVisionProcessor

args = argparse.ArgumentParser()
args.add_argument("--model", required=True)
args.add_argument("--dataset", required=True)
a = args.parse_args()
r = Path(a.dataset)
cfg = json.loads((Path(a.model) / "preprocessor_config.json").read_text())["media_proc_cfg"]
processor = KimiK25FusedVisionProcessor(cfg)
manifest = json.loads((r / "manifest.json").read_text())
counts = Counter()
requests = []
for row in manifest["rows"]:
    images = []
    for name in row["images"]:
        with Image.open(r / name) as im:
            resize = processor.get_resize_config({"type": "image", "image": im})
            n = (resize["new_width"] + resize["pad_width"]) * (resize["new_height"] + resize["pad_height"]) // 196
            images.append({"path": name, "width": im.width, "height": im.height, "patches": n, "resize": resize})
            counts[n] += 1
    requests.append({"id": row["id"], "patches": sum(x["patches"] for x in images), "images": images})
out = {
    "samples": len(requests),
    "images": sum(counts.values()),
    "unique_image_shapes": len(counts),
    "patch_count_quantiles": {
        str(p): float(np.percentile([x["patches"] for x in requests], p)) for p in [0, 10, 50, 90, 95, 99, 100]
    },
    "shape_counts": dict(counts),
    "requests": requests,
}
(r / "dataset-shapes.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: v for k, v in out.items() if k not in ["requests", "shape_counts"]}))

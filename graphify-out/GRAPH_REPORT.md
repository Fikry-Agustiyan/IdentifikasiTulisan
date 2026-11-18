# Graph Report - Handwriting-Identification  (2026-11-19)

## Corpus Check
- 16 files · ~4,479 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 4 file(s) not represented in the graph (top: (none) 1, .toml 1, .ipynb 1)

## Summary
- 94 nodes · 194 edges · 8 communities (5 shown, 3 thin omitted)
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f0949a69`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_validation.py
- convert_tflite.py
- test_inference.py
- test_image_utils.py
- identify.py

## God Nodes (most connected - your core abstractions)
1. `validate_uploaded_image()` - 14 edges
2. `ensure_model_available()` - 9 edges
3. `predict_writer()` - 9 edges
4. `apply_exif_transpose()` - 8 edges
5. `rotate_clockwise()` - 8 edges
6. `render()` - 8 edges
7. `preprocess_image()` - 8 edges
8. `topk_chart()` - 7 edges
9. `load_resources()` - 6 edges
10. `load_inference_model()` - 6 edges

## Surprising Connections (you probably didn't know these)
- `test_apply_exif_transpose_orientation_6()` --calls--> `apply_exif_transpose()`  [EXTRACTED]
  tests/test_image_utils.py → src/image_utils.py
- `test_apply_exif_transpose_without_exif_keeps_size()` --calls--> `apply_exif_transpose()`  [EXTRACTED]
  tests/test_image_utils.py → src/image_utils.py
- `render()` --calls--> `apply_exif_transpose()`  [EXTRACTED]
  views/identify.py → src/image_utils.py
- `test_rotate_clockwise_four_times_restores_dimensions()` --calls--> `rotate_clockwise()`  [EXTRACTED]
  tests/test_image_utils.py → src/image_utils.py
- `test_rotate_clockwise_swaps_dimensions()` --calls--> `rotate_clockwise()`  [EXTRACTED]
  tests/test_image_utils.py → src/image_utils.py

## Import Cycles
- None detected.

## Communities (8 total, 3 thin omitted)

### Community 1 - "test_validation.py"
Cohesion: 0.32
Nodes (9): validate_uploaded_image(), _png_bytes(), test_accepts_valid_png(), test_rejects_corrupt_image(), test_rejects_empty_file(), test_rejects_oversized_file(), test_rejects_too_many_pixels(), test_rejects_too_small_image() (+1 more)

### Community 2 - "convert_tflite.py"
Cohesion: 0.21
Nodes (8): collect_samples(), main(), predict_writer(), preprocess_image(), test_end_to_end_validate_then_predict(), test_low_confidence_flag(), test_predict_writer_contract(), test_preprocess_image_shape_and_range()

### Community 3 - "test_inference.py"
Cohesion: 0.16
Nodes (8): ensure_model_available(), load_class_names(), class_names(), interpreter(), test_ensure_model_available_downloads(), test_ensure_model_available_missing_raises(), test_ensure_model_available_rejects_small_download(), test_ensure_model_available_returns_existing()

### Community 4 - "test_image_utils.py"
Cohesion: 0.23
Nodes (8): apply_exif_transpose(), make_thumbnail(), rotate_clockwise(), test_apply_exif_transpose_orientation_6(), test_apply_exif_transpose_without_exif_keeps_size(), test_make_thumbnail_respects_max_side_and_returns_png(), test_rotate_clockwise_four_times_restores_dimensions(), test_rotate_clockwise_swaps_dimensions()

### Community 5 - "identify.py"
Cohesion: 0.17
Nodes (8): load_inference_model(), get_model_url(), load_resources(), topk_chart(), confidence_level(), render(), render_result(), render()

## Knowledge Gaps
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `validate_uploaded_image()` connect `test_validation.py` to `convert_tflite.py`, `test_inference.py`, `identify.py`?**
  _High betweenness centrality (0.145) - this node is a cross-community bridge._
- **Why does `apply_exif_transpose()` connect `test_image_utils.py` to `identify.py`?**
  _High betweenness centrality (0.047) - this node is a cross-community bridge._
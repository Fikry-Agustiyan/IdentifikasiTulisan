# Graph Report - Handwriting-Identification  (2026-11-19)

## Corpus Check
- 14 files · ~4,002 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 4 file(s) not represented in the graph (top: (none) 1, .toml 1, .ipynb 1)

## Summary
- 75 nodes · 156 edges · 8 communities (5 shown, 3 thin omitted)
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f80aa02b`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_validation.py
- convert_tflite.py
- test_inference.py
- load_class_names
- common.py

## God Nodes (most connected - your core abstractions)
1. `validate_uploaded_image()` - 14 edges
2. `ensure_model_available()` - 9 edges
3. `predict_writer()` - 9 edges
4. `preprocess_image()` - 8 edges
5. `render()` - 7 edges
6. `load_resources()` - 6 edges
7. `load_inference_model()` - 6 edges
8. `load_class_names()` - 6 edges
9. `main()` - 5 edges
10. `_png_bytes()` - 4 edges

## Surprising Connections (you probably didn't know these)
- `load_resources()` --calls--> `load_class_names()`  [EXTRACTED]
  views/common.py → src/inference.py
- `load_resources()` --calls--> `load_inference_model()`  [EXTRACTED]
  views/common.py → src/inference.py
- `render()` --calls--> `predict_writer()`  [EXTRACTED]
  views/studio.py → src/inference.py
- `render()` --calls--> `validate_uploaded_image()`  [EXTRACTED]
  views/studio.py → src/validation.py
- `test_end_to_end_validate_then_predict()` --calls--> `validate_uploaded_image()`  [EXTRACTED]
  tests/test_inference.py → src/validation.py

## Import Cycles
- None detected.

## Communities (8 total, 3 thin omitted)

### Community 1 - "test_validation.py"
Cohesion: 0.32
Nodes (9): validate_uploaded_image(), _png_bytes(), test_accepts_valid_png(), test_rejects_corrupt_image(), test_rejects_empty_file(), test_rejects_oversized_file(), test_rejects_too_many_pixels(), test_rejects_too_small_image() (+1 more)

### Community 2 - "convert_tflite.py"
Cohesion: 0.20
Nodes (8): collect_samples(), main(), predict_writer(), preprocess_image(), test_end_to_end_validate_then_predict(), test_low_confidence_flag(), test_predict_writer_contract(), test_preprocess_image_shape_and_range()

### Community 3 - "test_inference.py"
Cohesion: 0.21
Nodes (5): ensure_model_available(), test_ensure_model_available_downloads(), test_ensure_model_available_missing_raises(), test_ensure_model_available_rejects_small_download(), test_ensure_model_available_returns_existing()

### Community 4 - "load_class_names"
Cohesion: 0.25
Nodes (4): load_class_names(), load_inference_model(), class_names(), interpreter()

### Community 5 - "common.py"
Cohesion: 0.35
Nodes (6): format_pct(), get_model_url(), load_resources(), render(), render(), render_result()

## Knowledge Gaps
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `validate_uploaded_image()` connect `test_validation.py` to `convert_tflite.py`, `test_inference.py`, `common.py`?**
  _High betweenness centrality (0.176) - this node is a cross-community bridge._
- **Why does `predict_writer()` connect `convert_tflite.py` to `test_inference.py`, `common.py`?**
  _High betweenness centrality (0.056) - this node is a cross-community bridge._
- **Why does `preprocess_image()` connect `convert_tflite.py` to `test_inference.py`?**
  _High betweenness centrality (0.049) - this node is a cross-community bridge._
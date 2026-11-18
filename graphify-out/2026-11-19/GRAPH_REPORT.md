# Graph Report - Handwriting-Identification  (2026-11-19)

## Corpus Check
- 10 files · ~3,447 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 1, .ipynb 1, .ini 1)

## Summary
- 68 nodes · 132 edges · 8 communities (4 shown, 4 thin omitted)
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `c77796ce`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- TensorFlow Image Training
- test_validation.py
- convert_tflite.py
- test_inference.py
- app.py

## God Nodes (most connected - your core abstractions)
1. `validate_uploaded_image()` - 13 edges
2. `ensure_model_available()` - 9 edges
3. `preprocess_image()` - 8 edges
4. `predict_writer()` - 8 edges
5. `load_class_names()` - 6 edges
6. `load_inference_model()` - 6 edges
7. `main()` - 5 edges
8. `load_resources()` - 4 edges
9. `_png_bytes()` - 4 edges
10. `interpreter()` - 3 edges

## Surprising Connections (you probably didn't know these)
- `load_resources()` --calls--> `load_class_names()`  [EXTRACTED]
  app.py → src/inference.py
- `test_ensure_model_available_downloads()` --calls--> `ensure_model_available()`  [EXTRACTED]
  tests/test_inference.py → src/inference.py
- `test_ensure_model_available_missing_raises()` --calls--> `ensure_model_available()`  [EXTRACTED]
  tests/test_inference.py → src/inference.py
- `test_ensure_model_available_rejects_small_download()` --calls--> `ensure_model_available()`  [EXTRACTED]
  tests/test_inference.py → src/inference.py
- `test_ensure_model_available_returns_existing()` --calls--> `ensure_model_available()`  [EXTRACTED]
  tests/test_inference.py → src/inference.py

## Import Cycles
- None detected.

## Communities (8 total, 4 thin omitted)

### Community 1 - "test_validation.py"
Cohesion: 0.36
Nodes (9): validate_uploaded_image(), _png_bytes(), test_accepts_valid_png(), test_rejects_corrupt_image(), test_rejects_empty_file(), test_rejects_oversized_file(), test_rejects_too_many_pixels(), test_rejects_too_small_image() (+1 more)

### Community 2 - "convert_tflite.py"
Cohesion: 0.20
Nodes (8): collect_samples(), main(), predict_writer(), preprocess_image(), test_end_to_end_validate_then_predict(), test_low_confidence_flag(), test_predict_writer_contract(), test_preprocess_image_shape_and_range()

### Community 3 - "test_inference.py"
Cohesion: 0.23
Nodes (7): ensure_model_available(), class_names(), interpreter(), test_ensure_model_available_downloads(), test_ensure_model_available_missing_raises(), test_ensure_model_available_rejects_small_download(), test_ensure_model_available_returns_existing()

### Community 5 - "app.py"
Cohesion: 0.32
Nodes (3): load_resources(), render_result(), load_inference_model()

## Knowledge Gaps
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `validate_uploaded_image()` connect `test_validation.py` to `convert_tflite.py`, `test_inference.py`, `validation.py`, `app.py`?**
  _High betweenness centrality (0.179) - this node is a cross-community bridge._
- **Why does `preprocess_image()` connect `convert_tflite.py` to `TensorFlow Image Training`?**
  _High betweenness centrality (0.053) - this node is a cross-community bridge._
- **Why does `load_inference_model()` connect `app.py` to `TensorFlow Image Training`, `test_inference.py`?**
  _High betweenness centrality (0.052) - this node is a cross-community bridge._
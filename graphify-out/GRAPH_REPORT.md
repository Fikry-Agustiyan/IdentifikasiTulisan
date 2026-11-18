# Graph Report - Handwriting-Identification  (2026-11-19)

## Corpus Check
- 10 files · ~3,111 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 1, .ipynb 1, .ini 1)

## Summary
- 58 nodes · 108 edges · 5 communities (3 shown, 2 thin omitted)
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `2193d2fc`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- TensorFlow Image Training
- test_validation.py
- convert_tflite.py
- test_inference.py

## God Nodes (most connected - your core abstractions)
1. `validate_uploaded_image()` - 11 edges
2. `preprocess_image()` - 8 edges
3. `ensure_model_available()` - 6 edges
4. `predict_writer()` - 6 edges
5. `load_inference_model()` - 5 edges
6. `main()` - 5 edges
7. `_png_bytes()` - 4 edges
8. `load_class_names()` - 4 edges
9. `class_names()` - 3 edges
10. `interpreter()` - 3 edges

## Surprising Connections (you probably didn't know these)
- `test_preprocess_image_shape_and_range()` --calls--> `preprocess_image()`  [EXTRACTED]
  tests/test_inference.py → src/inference.py
- `class_names()` --calls--> `load_class_names()`  [EXTRACTED]
  tests/test_inference.py → src/inference.py
- `test_rejects_corrupt_image()` --calls--> `validate_uploaded_image()`  [EXTRACTED]
  tests/test_validation.py → src/validation.py
- `test_rejects_empty_file()` --calls--> `validate_uploaded_image()`  [EXTRACTED]
  tests/test_validation.py → src/validation.py
- `test_rejects_oversized_file()` --calls--> `validate_uploaded_image()`  [EXTRACTED]
  tests/test_validation.py → src/validation.py

## Import Cycles
- None detected.

## Communities (5 total, 2 thin omitted)

### Community 1 - "test_validation.py"
Cohesion: 0.32
Nodes (9): validate_uploaded_image(), _png_bytes(), test_accepts_valid_png(), test_rejects_corrupt_image(), test_rejects_empty_file(), test_rejects_oversized_file(), test_rejects_too_many_pixels(), test_rejects_too_small_image() (+1 more)

### Community 2 - "convert_tflite.py"
Cohesion: 0.24
Nodes (6): collect_samples(), main(), predict_writer(), preprocess_image(), test_low_confidence_flag(), test_predict_writer_contract()

### Community 3 - "test_inference.py"
Cohesion: 0.20
Nodes (8): ensure_model_available(), load_inference_model(), class_names(), interpreter(), test_ensure_model_available_downloads(), test_ensure_model_available_missing_raises(), test_ensure_model_available_returns_existing(), test_preprocess_image_shape_and_range()

## Knowledge Gaps
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `preprocess_image()` connect `convert_tflite.py` to `TensorFlow Image Training`, `test_inference.py`?**
  _High betweenness centrality (0.069) - this node is a cross-community bridge._
- **Why does `validate_uploaded_image()` connect `test_validation.py` to `validation.py`?**
  _High betweenness centrality (0.066) - this node is a cross-community bridge._
- **Why does `load_inference_model()` connect `test_inference.py` to `TensorFlow Image Training`?**
  _High betweenness centrality (0.050) - this node is a cross-community bridge._
# Graph Report - Handwriting-Identification  (2026-11-18)

## Corpus Check
- 9 files · ~2,894 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 1, .ipynb 1, .ini 1)

## Summary
- 56 nodes · 105 edges · 5 communities (4 shown, 1 thin omitted)
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `ba1dcd55`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_validation.py
- convert_tflite.py
- test_inference.py
- inference.py

## God Nodes (most connected - your core abstractions)
1. `validate_uploaded_image()` - 10 edges
2. `preprocess_image()` - 8 edges
3. `ensure_model_available()` - 6 edges
4. `predict_writer()` - 6 edges
5. `main()` - 5 edges
6. `load_inference_model()` - 5 edges
7. `load_class_names()` - 4 edges
8. `_png_bytes()` - 4 edges
9. `collect_samples()` - 3 edges
10. `interpreter()` - 3 edges

## Surprising Connections (you probably didn't know these)
- `test_preprocess_image_shape_and_range()` --calls--> `preprocess_image()`  [EXTRACTED]
  tests/test_inference.py → src/inference.py
- `test_ensure_model_available_downloads()` --calls--> `ensure_model_available()`  [EXTRACTED]
  tests/test_inference.py → src/inference.py
- `test_ensure_model_available_missing_raises()` --calls--> `ensure_model_available()`  [EXTRACTED]
  tests/test_inference.py → src/inference.py
- `test_ensure_model_available_returns_existing()` --calls--> `ensure_model_available()`  [EXTRACTED]
  tests/test_inference.py → src/inference.py
- `class_names()` --calls--> `load_class_names()`  [EXTRACTED]
  tests/test_inference.py → src/inference.py

## Import Cycles
- None detected.

## Communities (5 total, 1 thin omitted)

### Community 1 - "test_validation.py"
Cohesion: 0.29
Nodes (9): validate_uploaded_image(), _png_bytes(), test_accepts_valid_png(), test_rejects_corrupt_image(), test_rejects_empty_file(), test_rejects_oversized_file(), test_rejects_too_many_pixels(), test_rejects_too_small_image() (+1 more)

### Community 2 - "convert_tflite.py"
Cohesion: 0.24
Nodes (6): collect_samples(), main(), predict_writer(), preprocess_image(), test_low_confidence_flag(), test_predict_writer_contract()

### Community 3 - "test_inference.py"
Cohesion: 0.22
Nodes (3): class_names(), interpreter(), test_preprocess_image_shape_and_range()

### Community 4 - "inference.py"
Cohesion: 0.25
Nodes (6): ensure_model_available(), load_class_names(), load_inference_model(), test_ensure_model_available_downloads(), test_ensure_model_available_missing_raises(), test_ensure_model_available_returns_existing()

## Knowledge Gaps
- **1 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `preprocess_image()` connect `convert_tflite.py` to `test_inference.py`, `inference.py`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._
- **Why does `load_inference_model()` connect `inference.py` to `test_inference.py`?**
  _High betweenness centrality (0.052) - this node is a cross-community bridge._
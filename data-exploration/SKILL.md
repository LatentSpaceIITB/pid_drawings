---
name: data-exploration
description: This skill should be used when the user asks to "explore data", "analyze dataset", "data exploration", "inspect dataset", "check data quality", "visualize dataset", "analyze annotations", "check augmentations", or discusses object detection/segmentation dataset analysis, image statistics, class distributions, or bounding box analysis.
version: 1.0.0
---

# Data Exploration for Object Detection and Image Segmentation

This skill provides systematic guidance for exploring object detection and image segmentation datasets, based on industry best practices. It emphasizes step-by-step analysis in Jupyter notebooks, focusing on understanding data quality, distributions, and potential issues before training.

## Overview

Data exploration is critical for object detection and image segmentation projects. This skill helps you:
- Assess data quality and identify common problems
- Understand image and object dimensions/distributions
- Validate preprocessing and augmentation pipelines
- Make informed modeling decisions based on data characteristics

## When This Skill Applies

Use this skill when working with:
- Object detection datasets (bounding boxes)
- Image segmentation datasets (masks, polygons)
- Custom annotation formats (COCO, YOLO, Pascal VOC, GraphML, etc.)
- Pre-training data quality checks
- Augmentation pipeline validation
- Results analysis and error inspection

## Core Principles

### 1. Work Step-by-Step in Jupyter Notebooks
- **Never do everything at once** - break analysis into manageable steps
- Create separate cells for each analysis aspect
- Allow user to review results before proceeding
- Build understanding progressively

### 2. Always Visualize
- Metrics alone don't tell the full story
- Use HTML rendering for large image grids (better than matplotlib for 100+ images)
- Overlay bounding boxes/masks on images for validation
- Create histograms and distribution plots for all statistics

### 3. Start Simple, Add Complexity Gradually
- Begin with basic statistics (counts, means, ranges)
- Progress to distributions (histograms, box plots)
- Then move to complex analysis (correlations, per-class breakdowns)
- Finally validate augmentations and preprocessing

## Step-by-Step Exploration Workflow

### Phase 0: Dataset Structure Understanding (For Complex Datasets)

**When to use Phase 0:**

Phase 0 is essential when your dataset has any of these characteristics:
- Multiple folders/subdirectories with different purposes
- Non-standard annotation formats (not COCO/YOLO/Pascal VOC)
- Unclear which data to use for training (multiple versions, splits, or variants)
- Need to understand dataset organization strategy before proceeding
- Custom formats like `.graphml`, `.npy`, `.h5`, `.pkl`, etc.

**When to skip Phase 0:**

You can skip directly to Phase 1 if:
- Dataset has standard structure (single folder with images + annotations)
- Format is well-known (COCO JSON, YOLO txt files, Pascal VOC XML)
- Clear documentation exists about dataset organization
- You already understand the dataset structure

---

#### Step 0.1: Directory Organization Analysis

**Purpose:** Understand the full dataset structure before diving into individual files.

**What to do:**
1. List all subdirectories and their file counts
2. Identify patterns in folder naming (train/val/test, original/synthetic, v1/v2)
3. Compare file types and formats across folders
4. Create a visual tree structure

**Example code:**

```python
import os
from pathlib import Path
from collections import defaultdict

def analyze_directory_structure(root_path):
    """
    Analyze dataset directory structure and file distribution.

    Returns detailed breakdown of folders, file counts, and formats.
    """
    root = Path(root_path)

    # Collect file counts by directory
    dir_stats = {}

    for dirpath, dirnames, filenames in os.walk(root):
        rel_path = Path(dirpath).relative_to(root)

        if len(filenames) > 0:  # Only include directories with files
            # Count files by extension
            extensions = defaultdict(int)
            for f in filenames:
                ext = Path(f).suffix.lower()
                extensions[ext] += 1

            dir_stats[str(rel_path)] = {
                'total_files': len(filenames),
                'extensions': dict(extensions)
            }

    return dir_stats

# Run analysis
root_path = '/path/to/your/dataset'
structure = analyze_directory_structure(root_path)

# Display results
print("=" * 80)
print("DATASET DIRECTORY STRUCTURE")
print("=" * 80)

for folder, stats in sorted(structure.items()):
    print(f"\n📁 {folder}/")
    print(f"   Total files: {stats['total_files']}")
    print(f"   File types:")
    for ext, count in sorted(stats['extensions'].items()):
        print(f"      {ext}: {count}")
```

**Key patterns to identify:**

1. **Train/Val/Test Splits:**
   - Folders named: `train/`, `val/`, `test/`
   - Or: `training/`, `validation/`, `testing/`
   - Action: Use as-is for model training

2. **Original vs Processed:**
   - Folders like: `original/`, `processed/`, `augmented/`
   - Or: `raw/`, `cleaned/`, `normalized/`
   - Action: Understand processing pipeline, usually use processed version

3. **Versioning:**
   - Folders like: `v1/`, `v2/`, `latest/`
   - Or: `complete/`, `patched/`, `corrected/`
   - Action: Identify most recent/correct version, understand changes

4. **Data Source Types:**
   - Folders like: `real/`, `synthetic/`, `simulated/`
   - Or: `manual_annotations/`, `auto_annotations/`
   - Action: Understand quality differences, may need to treat differently

5. **Hierarchical Organization:**
   - Parent folders with consistent subdirectory structure
   - Example: `complete/{dataset1, dataset2}`, `patched/{dataset1, dataset2}`
   - Action: Recognize pipeline stages (complete → patched)

**Example output interpretation:**

```
Dataset/
├── complete/
│   ├── dataset_A/     (500 .graphml + 500 .png)  ← Original real data
│   ├── open100/       (12 .graphml + 12 .png)    ← Curated subset
│   └── synthetic/     (250 .graphml + 250 .jpg)  ← Generated data
└── patched/
    ├── dataset_A/     (19,462 .graphml)          ← Post-processed (39x larger!)
    ├── open100/       (...)
    └── synthetic/     (...)

Interpretation:
- Hierarchical pipeline: complete → patched
- Patched version is significantly expanded (data augmentation?)
- Different image formats (.png vs .jpg) suggest different sources
- open100 is small curated set (quality benchmark?)
- Action: Likely use 'patched' for training (larger, corrected)
```

**Decision framework:**

After analyzing structure, answer these questions:

| Question | Answer guides next steps |
|----------|--------------------------|
| Are there multiple versions? | Use latest/patched version unless documentation says otherwise |
| Are splits pre-defined? | Use existing train/val/test folders |
| Is there synthetic + real data? | Analyze separately first, may need different treatment |
| Are folders very different in size? | Understand why (augmentation, correction, subsets) |
| Are file formats consistent? | If not, may need format-specific parsing (see Step 0.2) |

---

#### Step 0.2: File Format Deep Dive (For Non-Standard Formats)

**Purpose:** Understand custom annotation formats before attempting to parse them.

**When to use this step:**
- Annotation files are NOT in COCO JSON, YOLO txt, or Pascal VOC XML
- Extensions like `.graphml`, `.npy`, `.h5`, `.pkl`, `.mat`, `.json` (custom schema)
- No clear documentation about format structure

**What to do:**
1. Identify all unique file extensions
2. For each non-standard format, explain it at high level
3. Parse 3-5 sample files to understand schema/structure
4. Document coordinate systems, data types, and special fields
5. Check for format variations/inconsistencies across files

**Step 0.2a: Identify All File Formats**

```python
from pathlib import Path
from collections import Counter

def identify_file_formats(root_path):
    """Find all unique file extensions in dataset."""
    root = Path(root_path)

    all_extensions = []
    for file_path in root.rglob('*'):
        if file_path.is_file():
            all_extensions.append(file_path.suffix.lower())

    extension_counts = Counter(all_extensions)

    # Categorize by type
    image_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.gif'}
    annotation_formats = {'.json', '.xml', '.txt', '.csv'}

    results = {
        'images': {},
        'annotations': {},
        'other': {}
    }

    for ext, count in extension_counts.items():
        if ext in image_formats:
            results['images'][ext] = count
        elif ext in annotation_formats:
            results['annotations'][ext] = count
        elif ext:  # Non-empty extension
            results['other'][ext] = count

    return results

formats = identify_file_formats('/path/to/dataset')

print("IMAGE FORMATS:")
for ext, count in formats['images'].items():
    print(f"  {ext}: {count} files")

print("\nANNOTATION FORMATS:")
for ext, count in formats['annotations'].items():
    print(f"  {ext}: {count} files")

print("\nOTHER FORMATS (may be annotations):")
for ext, count in formats['other'].items():
    print(f"  {ext}: {count} files")
```

**Step 0.2b: Format-Specific Deep Dives**

For each non-standard annotation format, follow this process:

##### Format: GraphML (Graph Markup Language)

**High-level explanation:**
- XML-based format for graph structures
- Common in: P&ID diagrams, flowcharts, network diagrams
- Contains: Nodes (objects) with attributes, Edges (connections between objects)
- Use case: When objects have relationships/connections, not just bounding boxes

**Schema discovery:**

```python
import xml.etree.ElementTree as ET

def analyze_graphml_structure(file_path):
    """
    Parse GraphML file and extract schema information.
    """
    tree = ET.parse(file_path)
    root = tree.getroot()

    # GraphML uses namespace
    ns = {'graphml': 'http://graphml.graphdrawing.org/xmlns'}

    # Extract key definitions (schema)
    keys = {}
    for key in root.findall('graphml:key', ns):
        key_id = key.get('id')
        key_for = key.get('for')  # 'node' or 'edge'
        attr_name = key.get('attr.name')
        attr_type = key.get('attr.type')

        keys[key_id] = {
            'target': key_for,
            'name': attr_name,
            'type': attr_type
        }

    # Sample node structure
    sample_nodes = []
    for node in root.findall('.//graphml:node', ns)[:3]:  # First 3 nodes
        node_id = node.get('id')
        node_data = {}
        for data in node.findall('graphml:data', ns):
            key = data.get('key')
            value = data.text
            node_data[keys[key]['name']] = value
        sample_nodes.append({'id': node_id, 'data': node_data})

    # Sample edge structure
    sample_edges = []
    for edge in root.findall('.//graphml:edge', ns)[:3]:  # First 3 edges
        edge_data = {
            'source': edge.get('source'),
            'target': edge.get('target')
        }
        for data in edge.findall('graphml:data', ns):
            key = data.get('key')
            value = data.text
            edge_data[keys[key]['name']] = value
        sample_edges.append(edge_data)

    return {
        'keys': keys,
        'sample_nodes': sample_nodes,
        'sample_edges': sample_edges,
        'total_nodes': len(root.findall('.//graphml:node', ns)),
        'total_edges': len(root.findall('.//graphml:edge', ns))
    }

# Analyze a sample file
sample_file = 'path/to/sample.graphml'
structure = analyze_graphml_structure(sample_file)

print("=" * 80)
print("GRAPHML FORMAT SCHEMA")
print("=" * 80)

print("\nKey Definitions (Schema):")
for key_id, info in structure['keys'].items():
    print(f"  {key_id}: {info['name']} ({info['type']}) for {info['target']}")

print(f"\nSample Node:")
for node in structure['sample_nodes'][:1]:
    print(f"  ID: {node['id']}")
    for attr, value in node['data'].items():
        print(f"    {attr}: {value}")

print(f"\nSample Edge:")
for edge in structure['sample_edges'][:1]:
    print(f"  {edge['source']} → {edge['target']}")
    for key, value in edge.items():
        if key not in ['source', 'target']:
            print(f"    {key}: {value}")

print(f"\nTotals: {structure['total_nodes']} nodes, {structure['total_edges']} edges")
```

**Common GraphML patterns for object detection:**

1. **Dual Coordinate Systems** (Critical!):
   - Some datasets store BOTH float and integer coordinates
   - Example: `d1-d4` (xmin, ymin, xmax, ymax as doubles), `d5-d8` (same as longs)
   - Reason: Normalized coordinates vs pixel coordinates
   - **Action:** Check which coordinate set to use, may need to handle partial data

2. **Node ID Patterns**:
   - Often: `{label}{sequential_number}` (e.g., `pump1`, `valve25`, `connector100`)
   - Use: Quick validation of data integrity

3. **Edge Labels**:
   - Common: `solid` vs `non-solid` (for dashed connections)
   - May indicate: Flow direction, connection type, relationship strength

4. **Format Inconsistencies**:
   - Key definition order may vary across files
   - Some nodes may have only float OR int coordinates, not both
   - **Action:** Write robust parser that doesn't assume order or completeness

**Example GraphML node with dual coordinates:**

```xml
<node id="pump1">
  <data key="d0">pump</data>           <!-- label -->
  <data key="d1">5692.0</data>         <!-- xmin (float) -->
  <data key="d2">3630.0</data>         <!-- ymin (float) -->
  <data key="d3">5798.0</data>         <!-- xmax (float) -->
  <data key="d4">3727.0</data>         <!-- ymax (float) -->
  <data key="d5">5692</data>           <!-- xmin (int) -->
  <data key="d6">3630</data>           <!-- ymin (int) -->
  <data key="d7">5798</data>           <!-- xmax (int) -->
  <data key="d8">3727</data>           <!-- ymax (int) -->
</node>
```

**Critical format quirks to document:**
- Which coordinate system is "ground truth"? (Usually integer/pixel coordinates)
- Are coordinates absolute or normalized?
- Do all nodes have all fields, or are some optional?
- Are there nodes without bounding boxes (structural elements)?

##### Format: NumPy Arrays (.npy)

**High-level explanation:**
- Binary format for NumPy arrays
- Common in: Pre-processed datasets, masks, embeddings
- Contains: N-dimensional arrays (images, masks, coordinates, features)
- Use case: Fast loading of pre-computed data

**Schema discovery:**

```python
import numpy as np

def analyze_npy_file(file_path):
    """Understand structure of .npy annotation file."""
    data = np.load(file_path, allow_pickle=True)

    info = {
        'shape': data.shape,
        'dtype': data.dtype,
        'size_mb': data.nbytes / (1024 * 1024),
    }

    # Try to infer structure
    if data.dtype == np.object_:
        # Likely dictionary or structured data
        if isinstance(data.item(), dict):
            info['type'] = 'dictionary'
            info['keys'] = list(data.item().keys())
            info['sample'] = {k: type(v).__name__ for k, v in list(data.item().items())[:5]}
    elif len(data.shape) == 2:
        # Likely array of bounding boxes
        info['type'] = 'bbox_array'
        info['format_guess'] = 'Possible: [x, y, w, h, class_id] or [xmin, ymin, xmax, ymax, class_id]'
        info['sample_row'] = data[0]
    elif len(data.shape) == 1:
        # Likely list of annotations
        info['type'] = 'list'
        info['sample_items'] = data[:3]

    return info

# Analyze sample
npy_info = analyze_npy_file('path/to/annotations.npy')

print("NPY FILE STRUCTURE:")
print(f"  Shape: {npy_info['shape']}")
print(f"  Data type: {npy_info['dtype']}")
print(f"  Size: {npy_info['size_mb']:.2f} MB")
print(f"  Inferred type: {npy_info.get('type', 'unknown')}")

if 'sample_row' in npy_info:
    print(f"  Sample row: {npy_info['sample_row']}")
    print(f"  Format guess: {npy_info['format_guess']}")
```

**Common .npy patterns:**
- **2D array (N, 5)**: N bounding boxes with [x, y, w, h, class_id]
- **2D array (N, 4)**: N bounding boxes, class info stored separately
- **Object array**: Dictionary with keys like 'boxes', 'labels', 'masks'
- **3D array (H, W, C)**: Segmentation masks with C classes

##### Format: HDF5 (.h5, .hdf5)

**High-level explanation:**
- Hierarchical data format (like a filesystem in a file)
- Common in: Large-scale datasets, scientific data
- Contains: Multiple datasets, groups, metadata
- Use case: Efficient storage of large arrays with metadata

**Schema discovery:**

```python
import h5py

def analyze_h5_structure(file_path):
    """Explore HDF5 file structure."""
    def print_structure(name, obj):
        """Recursively print HDF5 structure."""
        indent = "  " * name.count('/')
        if isinstance(obj, h5py.Dataset):
            print(f"{indent}📄 {name.split('/')[-1]}: shape={obj.shape}, dtype={obj.dtype}")
        elif isinstance(obj, h5py.Group):
            print(f"{indent}📁 {name.split('/')[-1]}/")

    with h5py.File(file_path, 'r') as f:
        print("HDF5 STRUCTURE:")
        f.visititems(print_structure)

        # Try to find annotation data
        print("\nSearching for annotation datasets:")
        for key in f.keys():
            if 'annot' in key.lower() or 'bbox' in key.lower() or 'label' in key.lower():
                print(f"  Found: {key}")
                print(f"    Shape: {f[key].shape}")
                print(f"    Sample: {f[key][:3]}")

analyze_h5_structure('path/to/annotations.h5')
```

##### Format: Pickle (.pkl)

**High-level explanation:**
- Python object serialization
- Common in: Custom datasets, pre-computed results
- Contains: Arbitrary Python objects (dicts, lists, custom classes)
- Use case: Flexible storage of complex data structures

**Schema discovery:**

```python
import pickle

def analyze_pickle_file(file_path):
    """Understand pickled annotation structure."""
    with open(file_path, 'rb') as f:
        data = pickle.load(f)

    info = {
        'type': type(data).__name__,
    }

    if isinstance(data, dict):
        info['keys'] = list(data.keys())
        info['sample'] = {k: type(v).__name__ for k, v in list(data.items())[:5]}

        # Check if it's image_id → annotations mapping
        first_key = list(data.keys())[0]
        first_value = data[first_key]
        if isinstance(first_value, list) and len(first_value) > 0:
            info['structure'] = 'image_id → list of annotations'
            info['sample_annotation'] = first_value[0]

    elif isinstance(data, list):
        info['length'] = len(data)
        info['item_types'] = type(data[0]).__name__ if data else 'empty'
        info['sample_item'] = data[0] if data else None

    return info

pkl_info = analyze_pickle_file('path/to/annotations.pkl')
print("PICKLE FILE STRUCTURE:")
for key, value in pkl_info.items():
    print(f"  {key}: {value}")
```

**Step 0.2c: Check Format Consistency Across Files**

Critical step: Ensure all files follow the same schema.

```python
from pathlib import Path
import xml.etree.ElementTree as ET

def check_graphml_consistency(folder_path):
    """
    Check if all GraphML files have consistent schema.
    """
    graphml_files = list(Path(folder_path).rglob('*.graphml'))

    if not graphml_files:
        print("No GraphML files found")
        return

    print(f"Checking {len(graphml_files)} GraphML files for consistency...")

    # Extract schema from first file
    first_file = graphml_files[0]
    ns = {'graphml': 'http://graphml.graphdrawing.org/xmlns'}
    tree = ET.parse(first_file)
    root = tree.getroot()

    reference_keys = set()
    for key in root.findall('graphml:key', ns):
        key_id = key.get('id')
        key_name = key.get('attr.name')
        reference_keys.add((key_id, key_name))

    print(f"Reference schema ({first_file.name}): {len(reference_keys)} keys")

    # Check other files
    inconsistent_files = []
    for gml_file in graphml_files[1:]:
        tree = ET.parse(gml_file)
        root = tree.getroot()

        file_keys = set()
        for key in root.findall('graphml:key', ns):
            key_id = key.get('id')
            key_name = key.get('attr.name')
            file_keys.add((key_id, key_name))

        if file_keys != reference_keys:
            inconsistent_files.append({
                'file': gml_file.name,
                'missing': reference_keys - file_keys,
                'extra': file_keys - reference_keys
            })

    if inconsistent_files:
        print(f"\n⚠️  Found {len(inconsistent_files)} files with different schema:")
        for item in inconsistent_files[:5]:  # Show first 5
            print(f"  {item['file']}")
            if item['missing']:
                print(f"    Missing: {item['missing']}")
            if item['extra']:
                print(f"    Extra: {item['extra']}")
    else:
        print("✅ All files have consistent schema")

# Run consistency check
check_graphml_consistency('/path/to/dataset/')
```

**Step 0.2d: Document Coordinate Systems**

Critical for bounding box formats:

```python
def document_coordinate_system(sample_file):
    """
    Determine and document the coordinate system used.
    """
    # Parse sample annotation
    # ... (format-specific parsing)

    checks = {
        'coordinate_format': None,  # 'xywh', 'xyxy', 'cxcywh'
        'normalized': None,  # True if coordinates in [0, 1], False if pixels
        'origin': None,  # 'top-left', 'bottom-left', 'center'
        'coordinate_type': None,  # 'float', 'int'
    }

    # Example checks for GraphML
    # If coordinates > 1 and integers, likely pixel coordinates
    # If coordinates < 1 and floats, likely normalized

    # If format is xmin, ymin, xmax, ymax → 'xyxy'
    # If format is x, y, width, height → 'xywh'
    # If format is center_x, center_y, width, height → 'cxcywh'

    return checks

# Document findings
coord_info = document_coordinate_system('path/to/sample')
print("COORDINATE SYSTEM:")
for key, value in coord_info.items():
    print(f"  {key}: {value}")
```

**Typical coordinate systems:**

| Format | Description | Example | Common in |
|--------|-------------|---------|-----------|
| **xyxy** | (xmin, ymin, xmax, ymax) | (100, 50, 200, 150) | COCO, Pascal VOC, GraphML |
| **xywh** | (x, y, width, height) | (100, 50, 100, 100) | COCO (absolute), YOLO (relative) |
| **cxcywh** | (center_x, center_y, w, h) | (150, 100, 100, 100) | YOLO format |
| **Normalized** | Coordinates ÷ image dimensions | (0.1, 0.05, 0.2, 0.15) | YOLO, TensorFlow |
| **Pixel** | Absolute pixel coordinates | (100, 50, 200, 150) | Most formats |

**Critical questions to answer:**
- ✅ What coordinate format is used?
- ✅ Are coordinates normalized or in pixels?
- ✅ Where is the origin (top-left vs bottom-left)?
- ✅ What data type (int vs float)?
- ✅ Are coordinates consistent across all files?

---

#### Step 0.3: Cross-File Label Discovery

**Purpose:** Build a complete inventory of all labels across the entire dataset.

**Why this matters:**
- Single-file inspection may miss rare labels
- Different folders may have different label sets
- Some labels may be deprecated or structural (not detection targets)
- Understanding label distribution is critical for training strategy

**What to do:**
1. Parse ALL annotation files (not just samples)
2. Build complete label inventory with counts and frequencies
3. Compare labels across different folders
4. Identify rare, deprecated, and problematic labels
5. Check for data quality issues (null labels, typos, invalid values)

**Step 0.3a: Parse All Files and Build Label Inventory**

```python
from pathlib import Path
from collections import Counter, defaultdict
import json
from tqdm import tqdm

def build_label_inventory(root_path, file_pattern='*.graphml'):
    """
    Parse all annotation files and build complete label inventory.

    Works for any format - just customize the parse_file function.
    """
    root = Path(root_path)
    annotation_files = list(root.rglob(file_pattern))

    print(f"Found {len(annotation_files)} annotation files")
    print("Parsing all files... (this may take a while)")

    # Global label counts
    all_labels = Counter()

    # Track which files contain each label
    label_to_files = defaultdict(set)

    # Track labels by folder
    folder_labels = defaultdict(Counter)

    # Parse all files
    for file_path in tqdm(annotation_files):
        folder = file_path.parent.name

        # Parse file (format-specific)
        labels = parse_annotation_file(file_path)

        # Update counts
        for label in labels:
            all_labels[label] += 1
            label_to_files[label].add(str(file_path))
            folder_labels[folder][label] += 1

    return {
        'all_labels': all_labels,
        'label_to_files': label_to_files,
        'folder_labels': folder_labels,
        'total_files': len(annotation_files),
        'total_annotations': sum(all_labels.values())
    }

def parse_annotation_file(file_path):
    """
    Parse single annotation file and return list of labels.

    Customize this function for your format.
    """
    # Example for GraphML
    if file_path.suffix == '.graphml':
        import xml.etree.ElementTree as ET
        tree = ET.parse(file_path)
        root = tree.getroot()
        ns = {'graphml': 'http://graphml.graphdrawing.org/xmlns'}

        labels = []
        for node in root.findall('.//graphml:node', ns):
            for data in node.findall('graphml:data', ns):
                if data.get('key') == 'd0':  # Assuming d0 is label key
                    labels.append(data.text)
        return labels

    # Example for COCO JSON
    elif file_path.suffix == '.json':
        with open(file_path) as f:
            coco_data = json.load(f)

        # Build category_id → name mapping
        categories = {cat['id']: cat['name'] for cat in coco_data['categories']}

        # Extract labels from annotations
        labels = [categories[ann['category_id']] for ann in coco_data['annotations']]
        return labels

    # Example for YOLO txt (requires class names file)
    elif file_path.suffix == '.txt':
        # YOLO format: class_id x_center y_center width height
        # Need to map class_id → class_name using external file
        with open(file_path) as f:
            lines = f.readlines()

        # Extract class IDs
        class_ids = [int(line.split()[0]) for line in lines if line.strip()]

        # Map to names (need class_names list)
        # labels = [class_names[cid] for cid in class_ids]
        # For now, return class IDs as strings
        return [str(cid) for cid in class_ids]

    else:
        raise ValueError(f"Unsupported format: {file_path.suffix}")

# Run complete label inventory
inventory = build_label_inventory('/path/to/dataset', file_pattern='*.graphml')

print("\n" + "=" * 80)
print("COMPLETE LABEL INVENTORY")
print("=" * 80)
print(f"Total annotation files: {inventory['total_files']}")
print(f"Total annotations: {inventory['total_annotations']}")
print(f"Unique labels: {len(inventory['all_labels'])}")
```

**Step 0.3b: Analyze Label Distribution**

```python
import pandas as pd
import matplotlib.pyplot as plt

def analyze_label_distribution(inventory):
    """Create comprehensive label distribution analysis."""

    all_labels = inventory['all_labels']
    total_annotations = inventory['total_annotations']
    total_files = inventory['total_files']
    label_to_files = inventory['label_to_files']

    # Create DataFrame for analysis
    label_stats = []
    for rank, (label, count) in enumerate(all_labels.most_common(), 1):
        num_files = len(label_to_files[label])
        label_stats.append({
            'rank': rank,
            'label': label,
            'count': count,
            'percentage': (count / total_annotations) * 100,
            'files_containing': num_files,
            'file_coverage': (num_files / total_files) * 100
        })

    df = pd.DataFrame(label_stats)

    # Display table
    print("\nLABEL DISTRIBUTION TABLE:")
    print(df.to_string(index=False))

    # Identify categories
    print("\n" + "=" * 80)
    print("LABEL CATEGORIES")
    print("=" * 80)

    core_labels = df[df['file_coverage'] >= 90]['label'].tolist()
    common_labels = df[(df['file_coverage'] >= 50) & (df['file_coverage'] < 90)]['label'].tolist()
    rare_labels = df[(df['file_coverage'] >= 10) & (df['file_coverage'] < 50)]['label'].tolist()
    very_rare_labels = df[df['file_coverage'] < 10]['label'].tolist()

    print(f"\n✅ Core labels (>90% file coverage): {len(core_labels)}")
    print(f"   {core_labels}")

    print(f"\n⚠️  Common labels (50-90% coverage): {len(common_labels)}")
    print(f"   {common_labels}")

    print(f"\n⚠️  Rare labels (10-50% coverage): {len(rare_labels)}")
    print(f"   {rare_labels}")

    print(f"\n🚨 Very rare labels (<10% coverage): {len(very_rare_labels)}")
    print(f"   {very_rare_labels}")

    # Class imbalance
    if len(df) > 1:
        max_count = df.iloc[0]['count']
        min_count = df.iloc[-1]['count']
        imbalance_ratio = max_count / min_count

        print(f"\n📊 Class Imbalance Ratio: {imbalance_ratio:.1f}:1")
        print(f"   (Most common vs least common)")

        if imbalance_ratio > 100:
            print("   ⚠️  SEVERE imbalance - will need special handling")
        elif imbalance_ratio > 10:
            print("   ⚠️  Significant imbalance - consider class weights")

    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart
    ax1 = axes[0]
    ax1.bar(range(len(df)), df['count'])
    ax1.set_xlabel('Label (sorted by frequency)')
    ax1.set_ylabel('Count')
    ax1.set_title('Label Distribution (All Labels)')
    ax1.set_xticks(range(len(df)))
    ax1.set_xticklabels(df['label'], rotation=45, ha='right')

    # Cumulative percentage
    ax2 = axes[1]
    cumulative_pct = df['percentage'].cumsum()
    ax2.plot(range(len(df)), cumulative_pct, marker='o')
    ax2.axhline(y=80, color='r', linestyle='--', label='80% threshold')
    ax2.set_xlabel('Number of classes')
    ax2.set_ylabel('Cumulative percentage (%)')
    ax2.set_title('Cumulative Label Coverage')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return df

# Analyze distribution
label_df = analyze_label_distribution(inventory)
```

**Step 0.3c: Compare Labels Across Folders**

Critical for understanding dataset organization:

```python
def compare_labels_across_folders(inventory):
    """Compare label distributions across different folders."""

    folder_labels = inventory['folder_labels']

    if len(folder_labels) <= 1:
        print("Only one folder found - skipping comparison")
        return

    print("\n" + "=" * 80)
    print("CROSS-FOLDER LABEL COMPARISON")
    print("=" * 80)

    # Get all unique labels
    all_labels = set()
    for labels in folder_labels.values():
        all_labels.update(labels.keys())

    # Create comparison table
    comparison = []
    for label in sorted(all_labels):
        row = {'label': label}
        for folder, labels in sorted(folder_labels.items()):
            row[folder] = labels.get(label, 0)
        comparison.append(row)

    df = pd.DataFrame(comparison)

    # Calculate percentages
    for folder in folder_labels.keys():
        total = df[folder].sum()
        df[f'{folder}_pct'] = (df[folder] / total * 100).round(1)

    print("\nLabel counts by folder:")
    print(df.to_string(index=False))

    # Identify folder-specific labels
    print("\n" + "=" * 80)
    print("FOLDER-SPECIFIC LABELS")
    print("=" * 80)

    for folder in folder_labels.keys():
        folder_only_labels = [
            label for label in all_labels
            if df[df['label'] == label][folder].values[0] > 0 and
            sum([df[df['label'] == label][f].values[0] for f in folder_labels.keys() if f != folder]) == 0
        ]

        if folder_only_labels:
            print(f"\n📁 {folder}/ ONLY:")
            print(f"   {folder_only_labels}")
        else:
            print(f"\n📁 {folder}/: (no unique labels)")

    # Identify label migrations (renamed labels)
    print("\n" + "=" * 80)
    print("POTENTIAL LABEL MIGRATIONS")
    print("=" * 80)
    print("(Labels that appear in some folders but not others)")

    for label in all_labels:
        folders_with = [f for f in folder_labels.keys() if label in folder_labels[f]]
        folders_without = [f for f in folder_labels.keys() if label not in folder_labels[f]]

        if len(folders_without) > 0 and len(folders_with) > 0:
            print(f"\n'{label}':")
            print(f"   Present in: {folders_with}")
            print(f"   Absent in: {folders_without}")
            print(f"   → Possible migration or folder-specific annotation style")

    # Visualize comparison
    fig, ax = plt.subplots(figsize=(12, 6))

    x = range(len(all_labels))
    width = 0.8 / len(folder_labels)

    for i, folder in enumerate(sorted(folder_labels.keys())):
        counts = [df[df['label'] == label][folder].values[0] for label in sorted(all_labels)]
        ax.bar([xi + i * width for xi in x], counts, width, label=folder)

    ax.set_xlabel('Labels')
    ax.set_ylabel('Count')
    ax.set_title('Label Distribution by Folder')
    ax.set_xticks([xi + width * (len(folder_labels) - 1) / 2 for xi in x])
    ax.set_xticklabels(sorted(all_labels), rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.show()

    return df

# Compare across folders
folder_comparison_df = compare_labels_across_folders(inventory)
```

**Step 0.3d: Identify Problematic Labels**

```python
def identify_problematic_labels(inventory, label_df):
    """Identify labels that may cause issues during training."""

    print("\n" + "=" * 80)
    print("PROBLEMATIC LABEL DETECTION")
    print("=" * 80)

    issues = []

    # 1. Extremely rare labels (< 0.1% of dataset)
    rare_threshold = 0.1
    rare_labels = label_df[label_df['percentage'] < rare_threshold]
    if len(rare_labels) > 0:
        issues.append({
            'type': 'Extremely Rare Labels',
            'severity': 'HIGH',
            'labels': rare_labels['label'].tolist(),
            'recommendation': 'Consider removing, merging with similar class, or heavy oversampling'
        })

    # 2. Labels with suspicious names
    suspicious_patterns = ['background', 'border', 'unknown', 'other', 'misc', 'temp', 'test']
    suspicious_labels = [
        label for label in inventory['all_labels'].keys()
        if any(pattern in label.lower() for pattern in suspicious_patterns)
    ]
    if suspicious_labels:
        issues.append({
            'type': 'Suspicious Label Names',
            'severity': 'MEDIUM',
            'labels': suspicious_labels,
            'recommendation': 'Verify if these are detection targets or structural/metadata elements'
        })

    # 3. Very low file coverage (< 5% of files)
    low_coverage_labels = label_df[label_df['file_coverage'] < 5]
    if len(low_coverage_labels) > 0:
        issues.append({
            'type': 'Very Low File Coverage',
            'severity': 'HIGH',
            'labels': low_coverage_labels['label'].tolist(),
            'recommendation': 'These labels appear in very few files - may cause overfitting'
        })

    # 4. Check for null/empty labels
    if '' in inventory['all_labels'] or None in inventory['all_labels']:
        issues.append({
            'type': 'Null/Empty Labels',
            'severity': 'CRITICAL',
            'labels': ['<empty>'],
            'recommendation': 'Fix annotation files - all objects must have valid labels'
        })

    # 5. Potential typos (similar names)
    from difflib import SequenceMatcher

    labels_list = list(inventory['all_labels'].keys())
    potential_typos = []
    for i, label1 in enumerate(labels_list):
        for label2 in labels_list[i+1:]:
            similarity = SequenceMatcher(None, label1.lower(), label2.lower()).ratio()
            if 0.7 < similarity < 1.0:  # Similar but not identical
                potential_typos.append((label1, label2, similarity))

    if potential_typos:
        issues.append({
            'type': 'Potential Typos/Duplicates',
            'severity': 'MEDIUM',
            'labels': [f"{l1} ↔ {l2} ({sim:.2f})" for l1, l2, sim in potential_typos],
            'recommendation': 'Check if these are typos or legitimately different classes'
        })

    # Display issues
    if issues:
        for issue in issues:
            print(f"\n{'🚨' if issue['severity'] == 'CRITICAL' else '⚠️'}  {issue['type']} ({issue['severity']})")
            print(f"   Labels: {issue['labels']}")
            print(f"   → {issue['recommendation']}")
    else:
        print("\n✅ No obvious label issues detected")

    return issues

# Identify issues
issues = identify_problematic_labels(inventory, label_df)
```

**Step 0.3e: Data Quality Checks**

```python
def check_label_data_quality(inventory):
    """Check for data quality issues in labels."""

    print("\n" + "=" * 80)
    print("LABEL DATA QUALITY CHECKS")
    print("=" * 80)

    all_labels = inventory['all_labels']

    # Check for whitespace issues
    whitespace_issues = [label for label in all_labels.keys() if label != label.strip()]
    if whitespace_issues:
        print(f"\n⚠️  Labels with leading/trailing whitespace: {len(whitespace_issues)}")
        print(f"   {whitespace_issues[:5]}")
    else:
        print("\n✅ No whitespace issues")

    # Check for case inconsistencies
    case_issues = {}
    lowercase_map = {}
    for label in all_labels.keys():
        lower = label.lower()
        if lower in lowercase_map and lowercase_map[lower] != label:
            if lower not in case_issues:
                case_issues[lower] = []
            case_issues[lower].append(label)
        lowercase_map[lower] = label

    if case_issues:
        print(f"\n⚠️  Potential case inconsistencies: {len(case_issues)}")
        for lower, variants in list(case_issues.items())[:5]:
            print(f"   '{lower}' appears as: {variants}")
    else:
        print("✅ No case inconsistencies")

    # Check for special characters
    special_char_labels = [
        label for label in all_labels.keys()
        if not label.replace('_', '').replace('-', '').replace('/', '').replace(' ', '').isalnum()
    ]
    if special_char_labels:
        print(f"\n⚠️  Labels with special characters: {len(special_char_labels)}")
        print(f"   {special_char_labels[:5]}")
        print("   → May cause issues with some frameworks")
    else:
        print("✅ No unusual special characters")

    # Check for numeric labels
    numeric_labels = [label for label in all_labels.keys() if label.isdigit()]
    if numeric_labels:
        print(f"\n⚠️  Numeric labels found: {numeric_labels}")
        print("   → Ensure these are intentional class names, not IDs")
    else:
        print("✅ No numeric-only labels")

    print("\n" + "=" * 80)

check_label_data_quality(inventory)
```

**Summary: What Phase 0.3 Should Produce**

At the end of Step 0.3, you should have:

1. ✅ Complete list of ALL unique labels in dataset
2. ✅ Frequency distribution (count, percentage, file coverage)
3. ✅ Label comparison across different folders
4. ✅ Identification of rare/problematic labels
5. ✅ Data quality assessment
6. ✅ Recommended label strategy for training

---

#### Step 0.4: Dataset Organization Strategy

**Purpose:** Make informed decisions about which data to use for training.

**What to do:**
1. Synthesize findings from Steps 0.1-0.3
2. Determine purpose of each folder
3. Decide which folders to use for training
4. Plan train/val/test split strategy
5. Document special handling needed

**Step 0.4a: Folder Purpose Analysis**

Based on Steps 0.1-0.3, categorize each folder:

```python
def determine_folder_purposes(inventory, structure):
    """
    Analyze findings to determine purpose of each folder.
    """
    folder_labels = inventory['folder_labels']

    print("=" * 80)
    print("FOLDER PURPOSE ANALYSIS")
    print("=" * 80)

    folder_purposes = {}

    for folder, stats in structure.items():
        purpose = {
            'name': folder,
            'file_count': stats['total_files'],
            'extensions': stats['extensions'],
            'unique_labels': len(folder_labels.get(folder, {})),
            'purpose_guess': [],
            'recommendations': []
        }

        folder_lower = folder.lower()

        # Pattern matching for purpose
        if 'train' in folder_lower:
            purpose['purpose_guess'].append('Training data')
        elif 'val' in folder_lower or 'valid' in folder_lower:
            purpose['purpose_guess'].append('Validation data')
        elif 'test' in folder_lower:
            purpose['purpose_guess'].append('Test data')

        if 'synthetic' in folder_lower or 'generated' in folder_lower:
            purpose['purpose_guess'].append('Synthetic/generated data')
            purpose['recommendations'].append('May have different characteristics than real data')

        if 'original' in folder_lower or 'raw' in folder_lower:
            purpose['purpose_guess'].append('Original/unprocessed data')

        if 'patched' in folder_lower or 'corrected' in folder_lower or 'fixed' in folder_lower:
            purpose['purpose_guess'].append('Post-processed/corrected version')
            purpose['recommendations'].append('Likely prefer this over original')

        if 'augment' in folder_lower:
            purpose['purpose_guess'].append('Augmented data')

        # Check if significantly larger than others
        avg_size = sum(s['total_files'] for s in structure.values()) / len(structure)
        if purpose['file_count'] > avg_size * 10:
            purpose['purpose_guess'].append('Expanded/augmented version')

        folder_purposes[folder] = purpose

    # Display analysis
    for folder, info in folder_purposes.items():
        print(f"\n📁 {folder}/")
        print(f"   Files: {info['file_count']}")
        print(f"   Labels: {info['unique_labels']} unique")
        print(f"   Purpose: {', '.join(info['purpose_guess']) or 'Unknown - needs investigation'}")
        if info['recommendations']:
            print(f"   💡 {', '.join(info['recommendations'])}")

    return folder_purposes

folder_purposes = determine_folder_purposes(inventory, structure)
```

**Step 0.4b: Dataset Selection Decision**

Make explicit decisions about which data to use:

```python
def recommend_dataset_selection(folder_purposes, folder_comparison_df):
    """
    Provide recommendations on which folders to use for training.
    """
    print("\n" + "=" * 80)
    print("DATASET SELECTION RECOMMENDATIONS")
    print("=" * 80)

    # Decision tree
    folders = list(folder_purposes.keys())

    # Check for pre-defined splits
    has_train = any('train' in f.lower() for f in folders)
    has_val = any('val' in f.lower() for f in folders)
    has_test = any('test' in f.lower() for f in folders)

    if has_train and has_val:
        print("\n✅ PRE-DEFINED SPLITS DETECTED")
        print("   Recommendation: Use existing train/val/test splits")
        print("   Action: Load each folder separately")
        return

    # Check for version hierarchy
    has_original = any('original' in f.lower() or 'complete' in f.lower() for f in folders)
    has_processed = any('patched' in f.lower() or 'corrected' in f.lower() or 'processed' in f.lower() for f in folders)

    if has_original and has_processed:
        print("\n✅ VERSION HIERARCHY DETECTED (original → processed)")
        print("   Recommendation: Use PROCESSED version for training")
        print("   Reason: Likely contains corrections and improvements")

        processed_folders = [f for f in folders if 'patched' in f.lower() or 'corrected' in f.lower() or 'processed' in f.lower()]
        print(f"   Action: Combine these folders: {processed_folders}")
        return

    # Check for real + synthetic
    has_real = any('real' in f.lower() or 'original' in f.lower() for f in folders)
    has_synthetic = any('synthetic' in f.lower() or 'generated' in f.lower() for f in folders)

    if has_real and has_synthetic:
        print("\n⚠️  MIXED REAL + SYNTHETIC DATA")
        print("   Recommendation: Analyze separately first")
        print("   Options:")
        print("   1. Train on real only (safer, may be smaller dataset)")
        print("   2. Train on both (more data, but may have domain gap)")
        print("   3. Pre-train on synthetic, fine-tune on real")
        print("   Action: Compare label distributions and image characteristics")
        return

    # Default: combine all folders
    print("\n📊 NO CLEAR ORGANIZATION DETECTED")
    print("   Recommendation: Combine all folders and create custom split")
    print(f"   Total folders: {len(folders)}")
    print("   Action: Merge all data and use stratified split (80/10/10)")

recommend_dataset_selection(folder_purposes, folder_comparison_df)
```

**Step 0.4c: Train/Val/Test Split Strategy**

```python
def recommend_split_strategy(inventory, folder_purposes):
    """
    Recommend how to split data into train/val/test.
    """
    print("\n" + "=" * 80)
    print("TRAIN/VAL/TEST SPLIT STRATEGY")
    print("=" * 80)

    total_files = inventory['total_files']
    num_labels = len(inventory['all_labels'])

    # Check if any labels are very rare
    label_df = pd.DataFrame([
        {'label': label, 'count': count}
        for label, count in inventory['all_labels'].most_common()
    ])
    label_df['percentage'] = (label_df['count'] / label_df['count'].sum()) * 100

    rare_labels = label_df[label_df['percentage'] < 1.0]
    has_rare_labels = len(rare_labels) > 0

    print(f"\nDataset characteristics:")
    print(f"   Total files: {total_files}")
    print(f"   Unique labels: {num_labels}")
    print(f"   Rare labels (< 1%): {len(rare_labels)}")

    # Recommend split ratios
    if total_files < 100:
        print("\n⚠️  VERY SMALL DATASET (< 100 files)")
        print("   Recommended split: 70/15/15 or 80/10/10")
        print("   Consider: Cross-validation instead of fixed split")
    elif total_files < 1000:
        print("\n📊 SMALL DATASET (100-1000 files)")
        print("   Recommended split: 80/10/10")
    else:
        print("\n📊 LARGE DATASET (> 1000 files)")
        print("   Recommended split: 80/10/10 or 85/10/5")
        print("   (Can use fixed validation/test sizes, e.g., 1000 images each)")

    # Stratification recommendation
    if has_rare_labels:
        print("\n✅ STRATIFICATION REQUIRED")
        print("   Reason: Rare labels detected")
        print("   Method: Use stratified split to ensure rare labels in all sets")
        print("   Code: sklearn.model_selection.train_test_split(stratify=labels)")
    else:
        print("\n✅ SIMPLE RANDOM SPLIT ACCEPTABLE")
        print("   Reason: No severe class imbalance")

    # Folder-based stratification
    folder_labels = inventory['folder_labels']
    if len(folder_labels) > 1:
        print("\n💡 FOLDER-BASED STRATIFICATION")
        print("   Recommendation: Ensure all folders represented in each split")
        print("   Reason: Different folders may have different characteristics")
        print("   Method: Stratify by folder, then by label within folder")

recommend_split_strategy(inventory, folder_purposes)
```

**Step 0.4d: Special Handling Requirements**

```python
def identify_special_handling(inventory, issues):
    """
    Document any special handling needed during training.
    """
    print("\n" + "=" * 80)
    print("SPECIAL HANDLING REQUIREMENTS")
    print("=" * 80)

    special_handling = []

    # Check for class imbalance
    label_counts = list(inventory['all_labels'].values())
    if max(label_counts) / min(label_counts) > 50:
        special_handling.append({
            'issue': 'Severe class imbalance (> 50:1)',
            'handling': [
                'Use class weights in loss function',
                'Apply focal loss',
                'Oversample rare classes',
                'Consider removing very rare classes'
            ]
        })

    # Check for structural labels
    structural_keywords = ['background', 'border', 'unknown']
    structural_labels = [
        label for label in inventory['all_labels'].keys()
        if any(kw in label.lower() for kw in structural_keywords)
    ]
    if structural_labels:
        special_handling.append({
            'issue': f'Structural/metadata labels: {structural_labels}',
            'handling': [
                'Verify if these should be detection targets',
                'Consider removing if they are not detection targets',
                'If keeping, ensure they have sufficient examples'
            ]
        })

    # Check for graph/relationship data
    # (This would be detected in format analysis)
    # If GraphML with edges, mention relationship handling

    # Check for multi-folder complexity
    if len(inventory['folder_labels']) > 1:
        # Check if label distributions are very different
        folder_labels = inventory['folder_labels']
        # Calculate similarity between folders
        # If very different, mention potential domain adaptation

        special_handling.append({
            'issue': 'Multiple folders with different characteristics',
            'handling': [
                'Train separate models per folder if distributions differ significantly',
                'Or use domain adaptation techniques',
                'Monitor per-folder performance separately'
            ]
        })

    # Display special handling
    if special_handling:
        for i, item in enumerate(special_handling, 1):
            print(f"\n{i}. {item['issue']}")
            print("   Recommended handling:")
            for action in item['handling']:
                print(f"   ✓ {action}")
    else:
        print("\n✅ No special handling required - standard training approach should work")

identify_special_handling(inventory, issues)
```

**Step 0.4e: Document Final Decisions**

Create a summary of all decisions:

```python
def document_final_decisions():
    """
    Create a summary document of all Phase 0 findings and decisions.
    """
    print("\n" + "=" * 80)
    print("PHASE 0 SUMMARY - DATASET UNDERSTANDING COMPLETE")
    print("=" * 80)

    summary = """

DATASET STRUCTURE:
{folder_structure}

FILE FORMATS:
{format_summary}

LABEL INVENTORY:
- Total unique labels: {num_labels}
- Label distribution: {label_distribution}
- Rare labels: {rare_labels}
- Problematic labels: {problematic_labels}

DATASET SELECTION:
{dataset_selection}

SPLIT STRATEGY:
{split_strategy}

SPECIAL HANDLING:
{special_handling}

NEXT STEPS:
1. Proceed to Phase 1: Load selected folders
2. Apply recommended split strategy
3. Implement special handling during training

---
Phase 0 complete. Ready to proceed with standard exploration workflow.
    """

    print(summary)

    # Optionally save to file
    # with open('dataset_understanding_summary.txt', 'w') as f:
    #     f.write(summary)

document_final_decisions()
```

---

### Phase 0 Complete: When to Move to Phase 1

You should move to Phase 1 when you have:

✅ **Directory structure understood** - Know what each folder contains
✅ **File formats documented** - Understand all annotation formats and coordinate systems
✅ **Complete label inventory** - Found ALL labels across entire dataset
✅ **Folder purposes identified** - Understand dataset organization strategy
✅ **Dataset selection decided** - Know which folders to use for training
✅ **Split strategy planned** - Know how to create train/val/test splits
✅ **Special handling documented** - Aware of any issues that need attention

**Phase 0 output should be:**
- Summary tables and visualizations
- Written documentation of decisions
- Clear plan for loading data in Phase 1

Now proceed to Phase 1 with confidence that you understand your dataset!

---

### Phase 1: Dataset Loading and Initial Inspection

**Step 1.1: Load and Parse Annotations**
- Load annotation files and understand the format
- Count total images, annotations, and classes
- Check for missing files or broken references
- Report basic dataset statistics

**Step 1.2: Visual Sanity Check**
- Display a random sample of 10-20 images
- Use HTML rendering or matplotlib grid
- Check for obvious corruption or artifacts
- Verify all images are readable

```python
# Example: HTML rendering for fast visualization
from IPython.display import HTML

def display_image_grid(image_paths, max_images=50):
    html = '<div style="display: flex; flex-wrap: wrap;">'
    for img_path in image_paths[:max_images]:
        html += f'<img src="{img_path}" style="width: 150px; margin: 5px;">'
    html += '</div>'
    return HTML(html)
```

### Phase 2: Image Statistics

**Step 2.1: Image Dimensions**
- Calculate width, height, and aspect ratio for all images
- Create histograms showing distribution
- Identify extreme values (outliers)
- Calculate mean, median, std dev

**Key Questions to Answer:**
- Are images uniform or varied in size?
- What's the aspect ratio distribution? (Uniform, bimodal, or extreme)
- Do we have very large images (4K+) that need special handling?
- Can we use non-destructive resizing, or do we need destructive?

**Step 2.2: Aspect Ratio Analysis**
- Plot histogram of aspect ratios (width/height)
- Identify three common patterns:
  - **Uniform**: Most images same dimensions → simple resize
  - **Slightly bimodal** (0.7-1.5 range): Non-destructive resize + pad
  - **Extreme values**: Consider batch sampling by aspect ratio

```python
# Example: Categorize aspect ratios
import numpy as np

aspect_ratios = widths / heights
uniform = np.sum((aspect_ratios > 0.9) & (aspect_ratios < 1.1)) / len(aspect_ratios)
moderate = np.sum((aspect_ratios > 0.7) & (aspect_ratios < 1.5)) / len(aspect_ratios)
extreme = 1 - moderate

print(f"Uniform (0.9-1.1): {uniform:.1%}")
print(f"Moderate (0.7-1.5): {moderate:.1%}")
print(f"Extreme values: {extreme:.1%}")
```

### Phase 3: Annotation Statistics

**Step 3.1: Class Distribution**
- Count annotations per class
- Create bar chart showing distribution
- Calculate class imbalance ratios
- Identify underrepresented classes

**Important:** Co-occurring classes make balancing difficult:
- Can't simply oversample without affecting other classes
- Consider loss weighting or custom cropping strategies
- Be aware that resampling images affects multiple classes

**Step 3.2: Bounding Box/Object Dimensions**
- Calculate area (width × height) for each annotation
- Calculate aspect ratios for bounding boxes
- Plot distributions per class
- Identify small vs large objects

**Critical Insights:**
- **Small objects** (< 32×32 pixels after resize) may be problematic
- Check if objects fall within model's anchor size ranges
- Large objects often inversely correlated with class count
- Extreme aspect ratios may need special anchor configurations

```python
# Example: Analyze object sizes
areas = bbox_widths * bbox_heights
small_objects = np.sum(areas < 32*32) / len(areas)
medium_objects = np.sum((areas >= 32*32) & (areas < 96*96)) / len(areas)
large_objects = np.sum(areas >= 96*96) / len(areas)

print(f"Small (< 32×32): {small_objects:.1%}")
print(f"Medium (32×32 to 96×96): {medium_objects:.1%}")
print(f"Large (> 96×96): {large_objects:.1%}")
```

**Step 3.3: Per-Class Analysis**
- Break down object sizes by class
- Plot mean area per category
- Identify classes with predominantly small/large objects
- Look for correlations between size and class

**Step 3.4: Cross-Folder Label Comparison** (For Multi-Folder Datasets)

If your dataset has multiple folders (explored in Phase 0), compare label distributions across them:

```python
import pandas as pd
import matplotlib.pyplot as plt

def compare_labels_across_folders(annotations_by_folder):
    """
    Compare label distributions across different dataset folders.

    Args:
        annotations_by_folder: dict mapping folder_name → list of annotations
    """
    # Count labels per folder
    folder_label_counts = {}

    for folder, annotations in annotations_by_folder.items():
        label_counts = {}
        for ann in annotations:
            label = ann['class_name']  # or however your annotations store class
            label_counts[label] = label_counts.get(label, 0) + 1
        folder_label_counts[folder] = label_counts

    # Get all unique labels
    all_labels = set()
    for label_counts in folder_label_counts.values():
        all_labels.update(label_counts.keys())

    # Create comparison DataFrame
    comparison_data = []
    for label in sorted(all_labels):
        row = {'label': label}
        for folder in sorted(folder_label_counts.keys()):
            count = folder_label_counts[folder].get(label, 0)
            row[folder] = count
        comparison_data.append(row)

    df = pd.DataFrame(comparison_data)

    # Calculate percentages
    for folder in folder_label_counts.keys():
        total = df[folder].sum()
        df[f'{folder}_pct'] = (df[folder] / total * 100).round(1)

    return df

# Run comparison
folder_comparison = compare_labels_across_folders(annotations_by_folder)
print("\nLabel Distribution by Folder:")
print(folder_comparison.to_string(index=False))

# Visualize comparison
fig, ax = plt.subplots(figsize=(12, 6))
folders = [col for col in folder_comparison.columns if not col.endswith('_pct') and col != 'label']
x = range(len(folder_comparison))
width = 0.8 / len(folders)

for i, folder in enumerate(folders):
    counts = folder_comparison[folder]
    ax.bar([xi + i * width for xi in x], counts, width, label=folder)

ax.set_xlabel('Labels')
ax.set_ylabel('Count')
ax.set_title('Label Distribution Across Folders')
ax.set_xticks([xi + width * (len(folders) - 1) / 2 for xi in x])
ax.set_xticklabels(folder_comparison['label'], rotation=45, ha='right')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()
```

**Key insights to look for:**

1. **Folder-specific labels**: Labels that appear in only one folder
   - May indicate different annotation standards
   - Could be specialized subsets (e.g., "rare classes" folder)

2. **Label migrations**: Labels present in some folders but not others
   - Example: `background` → `border_node` in processed versions
   - Indicates annotation guideline changes

3. **Distribution shifts**: Same labels with very different percentages
   - Example: Folder A is 60% "connector", Folder B is 30% "connector"
   - May need to train separate models or use domain adaptation

4. **Deprecated labels**: Labels with very low counts in newer folders
   - Should likely be excluded from training
   - Document why they were deprecated

**Decision points:**

| Finding | Recommended Action |
|---------|-------------------|
| Identical distributions | Safe to combine all folders |
| Minor differences (< 20% shift) | Combine but stratify split by folder |
| Major differences (> 50% shift) | Train separate models or investigate carefully |
| Deprecated labels found | Exclude from training or map to new labels |
| Folder-specific labels | Decide if these are valid targets or metadata |

**Step 3.5: Rare and Deprecated Label Handling**

Identify and make decisions about rare or problematic labels:

```python
def analyze_rare_and_problematic_labels(label_counts, total_annotations):
    """
    Identify rare, deprecated, or problematic labels that may need special handling.

    Args:
        label_counts: dict mapping label_name → count
        total_annotations: total number of annotations
    """
    # Calculate percentages
    label_stats = []
    for label, count in label_counts.items():
        percentage = (count / total_annotations) * 100
        label_stats.append({
            'label': label,
            'count': count,
            'percentage': percentage
        })

    df = pd.DataFrame(label_stats).sort_values('count', ascending=False)

    # Categorize labels
    print("=" * 80)
    print("LABEL RARITY ANALYSIS")
    print("=" * 80)

    # Very rare labels (< 0.1%)
    very_rare = df[df['percentage'] < 0.1]
    if len(very_rare) > 0:
        print(f"\n🚨 VERY RARE LABELS (< 0.1% of dataset):")
        print(very_rare.to_string(index=False))
        print("\n   Recommendations:")
        print("   • Consider removing - insufficient data to learn")
        print("   • Or merge with similar class (e.g., 'inlet' + 'outlet' → 'port')")
        print("   • Or apply 50-100x oversampling (high risk of overfitting)")

    # Rare labels (0.1% - 1%)
    rare = df[(df['percentage'] >= 0.1) & (df['percentage'] < 1.0)]
    if len(rare) > 0:
        print(f"\n⚠️  RARE LABELS (0.1% - 1% of dataset):")
        print(rare.to_string(index=False))
        print("\n   Recommendations:")
        print("   • Apply class weights (10-30x)")
        print("   • Oversample rare classes (5-10x)")
        print("   • Use focal loss to down-weight easy examples")
        print("   • Monitor per-class metrics closely")

    # Suspicious/structural labels
    suspicious_patterns = ['background', 'border', 'unknown', 'other', 'misc']
    suspicious = df[df['label'].str.lower().str.contains('|'.join(suspicious_patterns))]
    if len(suspicious) > 0:
        print(f"\n⚠️  SUSPICIOUS LABEL NAMES (may be structural, not targets):")
        print(suspicious.to_string(index=False))
        print("\n   Recommendations:")
        print("   • Verify if these are actual detection targets")
        print("   • 'background'/'border' often = structural metadata → remove")
        print("   • 'unknown'/'other' = annotation uncertainty → investigate")

    # Class imbalance ratio
    if len(df) > 1:
        max_count = df.iloc[0]['count']
        min_count = df.iloc[-1]['count']
        imbalance_ratio = max_count / min_count

        print(f"\n📊 CLASS IMBALANCE RATIO: {imbalance_ratio:.1f}:1")
        print(f"   ({df.iloc[0]['label']} vs {df.iloc[-1]['label']})")

        if imbalance_ratio > 100:
            print("   🚨 SEVERE IMBALANCE - Critical issue")
            print("   → Must use class weights, focal loss, or heavy oversampling")
        elif imbalance_ratio > 50:
            print("   ⚠️  HIGH IMBALANCE - Needs attention")
            print("   → Use class weights or moderate oversampling")
        elif imbalance_ratio > 10:
            print("   ⚠️  MODERATE IMBALANCE")
            print("   → Consider class weights")
        else:
            print("   ✅ ACCEPTABLE BALANCE")

    return df

# Run analysis
rare_labels_df = analyze_rare_and_problematic_labels(label_counts, total_annotations)
```

**Recommended label strategies based on findings:**

1. **Core classes (> 10% of dataset)**:
   - Use as-is
   - Primary focus for model performance

2. **Common classes (1-10% of dataset)**:
   - Use as-is or with light class weighting (2-5x)
   - Should perform well with standard training

3. **Rare classes (0.1-1% of dataset)**:
   - **Option A**: Remove if not critical
   - **Option B**: Merge with similar class
   - **Option C**: Heavy class weighting (10-30x) + oversampling (5-10x)

4. **Very rare classes (< 0.1% of dataset)**:
   - **Strongly recommend removal** - insufficient data
   - Or: Collect more data for these classes
   - Or: Extreme oversampling (50-100x) with careful validation

5. **Structural/metadata labels** (`background`, `border_node`, etc.):
   - **Remove if they are not detection targets**
   - Keep only if they represent actual objects to detect
   - Document decision clearly

**Example label strategy document:**

```python
# Document your label strategy
label_strategy = {
    'keep_as_is': ['connector', 'crossing', 'valve', 'general'],  # > 5%
    'apply_class_weights': ['instrumentation', 'arrow'],  # 1-5%
    'oversample_5x': ['tank', 'pump'],  # 0.5-1%
    'remove': ['background', 'border_node'],  # Structural, not targets
    'merge': {'inlet/outlet': 'port'},  # Too rare (< 0.1%)
}

print("FINAL LABEL STRATEGY:")
print(f"  Training on {len(label_strategy['keep_as_is']) + len(label_strategy['apply_class_weights']) + len(label_strategy['oversample_5x'])} classes")
print(f"  Removed: {len(label_strategy['remove'])} structural labels")
print(f"  Merged: {len(label_strategy['merge'])} rare labels")
```

**Important notes:**

- **Always validate decisions visually** - Look at sample images for rare classes
- **Document all changes** - Future you will thank present you
- **Monitor per-class metrics** - Rare class performance may still be poor despite weighting
- **Be prepared to iterate** - First training run will reveal if strategy needs adjustment

### Phase 4: Data Quality Checks

**Step 4.1: Missing or Partial Annotations**
- Check for images without annotations (if unexpected)
- Look for suspiciously empty areas that might contain unlabeled objects
- Visualize samples with very few annotations

**Critical Warning:**
- False negatives in ground truth are devastating for training
- Background regions must truly be background
- Can't mix datasets with non-overlapping classes without special handling

**Step 4.2: Annotation Validity**
- Check for zero-area bounding boxes
- Verify coordinates are within image bounds
- Look for duplicate annotations
- Validate class labels are in expected set

### Phase 5: Preprocessing and Augmentation

**Step 5.1: Define Minimal Preprocessing**
Start with the simplest approach:
- Disable all augmentation initially
- Use non-destructive resizing (preserve aspect ratio)
- Apply minimal padding

```python
# Example: Albumentations basic pipeline
import albumentations as A

transform = A.Compose([
    A.LongestMaxSize(max_size=512),  # Based on your avg image size
    A.PadIfNeeded(512, 512, border_mode=0, value=0),
], bbox_params=A.BboxParams(format='coco', label_fields=['class_labels']))
```

**Step 5.2: Validate Preprocessing Visually**
- Apply preprocessing to 20-30 sample images
- Visualize results with bounding boxes overlaid
- Check that annotations transform correctly
- Look for excessive padding or distortion

**Step 5.3: Add Augmentations Gradually**
Safe augmentations to start with:
- Horizontal flip (if domain-appropriate)
- Brightness/contrast adjustments
- JPEG compression simulation
- Cutout/random erasing

**Dangerous augmentations to be cautious with:**
- **Rotations**: Increase bounding box area, create false positives
- **Reflection padding**: Can create false negatives (reflected objects without labels)
- **Aggressive cropping**: May cut through objects
- **Spatial transforms**: Must transform both image and annotations

**Step 5.4: Test Full Data Loading Pipeline**
```python
%%timeit -n 1 -r 1
for batch in dataloader:
    pass
```

This simple test will:
- Catch corrupted files before training
- Identify transform errors
- Reveal performance bottlenecks
- Ensure the entire pipeline works end-to-end

### Phase 6: Results Analysis (Post-Training)

**Step 6.1: Per-Class Metrics**
- Calculate AP/AR per class (not just overall average)
- Identify underperforming classes
- Look for correlations with data statistics

**Actionable Insights:**
- Add more data to low-performing classes
- Downsample high-performing classes to balance
- Adjust augmentation strategies per class needs

**Step 6.2: Visual Error Analysis**
- Calculate per-image scores (AP, Recall, Precision)
- Sort images by score (lowest first)
- Visualize predictions on worst-performing images

**What to Look For:**
- False positives: Model detecting wrong classes
- False negatives: Missing obvious objects
- Localization errors: Poor bounding box alignment
- Confusion patterns: Specific class pairs confused

**Step 6.3: Visualize Predictions**
Use color coding to distinguish:
- **Green**: Ground truth
- **Red**: Predictions
- **Orange**: Overlapping predictions/ground truth (true positives)
- **Dashed boxes**: False positives (predictions without match)

---

## Special Topics

This section covers advanced topics that apply to specific types of datasets or specialized analysis needs.

### Topic 1: Working with Graph/Relationship Data

**Applies to:** Datasets where objects have connections/relationships (e.g., flowcharts, circuit diagrams, P&ID diagrams, network graphs)

**Common formats:** GraphML, JSON with edge lists, custom graph formats

**When your dataset includes edges/connections between objects:**

#### Understanding Graph Structure

```python
def analyze_graph_structure(annotations_with_edges):
    """
    Analyze graph properties of annotated objects with connections.

    Args:
        annotations_with_edges: list of dicts with 'nodes' and 'edges'
    """
    import networkx as nx
    from collections import Counter

    all_node_degrees = []
    all_edge_types = []
    graph_sizes = []

    for sample in annotations_with_edges:
        # Build graph
        G = nx.Graph()

        # Add nodes
        for node in sample['nodes']:
            G.add_node(node['id'], label=node['label'])

        # Add edges
        for edge in sample['edges']:
            G.add_edge(edge['source'], edge['target'])
            if 'edge_type' in edge:
                all_edge_types.append(edge['edge_type'])

        # Calculate metrics
        graph_sizes.append(len(G.nodes()))
        degrees = [degree for node, degree in G.degree()]
        all_node_degrees.extend(degrees)

    # Summary statistics
    print("=" * 80)
    print("GRAPH STRUCTURE ANALYSIS")
    print("=" * 80)

    print(f"\nGraph Size:")
    print(f"  Average nodes per graph: {np.mean(graph_sizes):.1f}")
    print(f"  Min nodes: {np.min(graph_sizes)}")
    print(f"  Max nodes: {np.max(graph_sizes)}")

    print(f"\nNode Connectivity:")
    print(f"  Average degree: {np.mean(all_node_degrees):.2f}")
    print(f"  Max degree: {np.max(all_node_degrees)}")
    print(f"  Isolated nodes (degree=0): {sum(1 for d in all_node_degrees if d == 0)}")

    if all_edge_types:
        edge_type_counts = Counter(all_edge_types)
        print(f"\nEdge Types:")
        for edge_type, count in edge_type_counts.most_common():
            print(f"  {edge_type}: {count} ({count/len(all_edge_types)*100:.1f}%)")

    # Visualize degree distribution
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.hist(all_node_degrees, bins=range(max(all_node_degrees)+1))
    plt.xlabel('Node Degree')
    plt.ylabel('Count')
    plt.title('Node Degree Distribution')

    plt.subplot(1, 2, 2)
    plt.hist(graph_sizes, bins=20)
    plt.xlabel('Number of Nodes')
    plt.ylabel('Count')
    plt.title('Graph Size Distribution')
    plt.tight_layout()
    plt.show()

# Run analysis
analyze_graph_structure(graph_annotations)
```

#### Key Graph Metrics to Track

1. **Node Degree Distribution**
   - Hub nodes (high degree): Important connection points
   - Leaf nodes (degree=1): Endpoints
   - Isolated nodes (degree=0): May indicate annotation errors

2. **Graph Density**
   - Sparse graphs (few edges): Simple structures
   - Dense graphs (many edges): Complex interconnections

3. **Edge Type Distribution** (if applicable)
   - Example: `solid` vs `non-solid` edges in P&ID diagrams
   - Different edge types may have semantic meaning

#### Training Considerations for Graph Data

**Standard object detection approaches:**
- Treat nodes as individual objects (ignore edges)
- Works well for node detection
- Loses relationship information

**Graph-aware approaches:**
- Detect nodes + predict edges
- Two-stage: (1) detect nodes, (2) classify edges
- Requires custom loss functions

**Recommendation:** Start with standard object detection for nodes, add graph prediction only if needed.

#### Visualizing Graph Annotations

```python
def visualize_graph_annotation(image, nodes, edges):
    """Visualize image with nodes and edges overlaid."""
    import cv2

    img_display = image.copy()

    # Draw edges first (so they appear behind nodes)
    for edge in edges:
        # Find source and target node positions
        source_node = next(n for n in nodes if n['id'] == edge['source'])
        target_node = next(n for n in nodes if n['id'] == edge['target'])

        # Calculate center points of bounding boxes
        source_center = (
            int((source_node['xmin'] + source_node['xmax']) / 2),
            int((source_node['ymin'] + source_node['ymax']) / 2)
        )
        target_center = (
            int((target_node['xmin'] + target_node['xmax']) / 2),
            int((target_node['ymin'] + target_node['ymax']) / 2)
        )

        # Draw edge line
        edge_type = edge.get('edge_type', 'solid')
        if edge_type == 'solid':
            cv2.line(img_display, source_center, target_center, (255, 165, 0), 2)  # Orange
        else:
            # Dashed line for non-solid
            cv2.line(img_display, source_center, target_center, (255, 165, 0), 1, cv2.LINE_AA)

    # Draw nodes (bounding boxes)
    for node in nodes:
        cv2.rectangle(img_display,
                     (node['xmin'], node['ymin']),
                     (node['xmax'], node['ymax']),
                     (0, 255, 0), 2)  # Green
        cv2.putText(img_display, node['label'],
                   (node['xmin'], node['ymin']-5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return img_display

# Use for visual sanity checks
plt.figure(figsize=(15, 10))
sample_viz = visualize_graph_annotation(sample_image, sample_nodes, sample_edges)
plt.imshow(sample_viz)
plt.axis('off')
plt.title('Graph Annotation Visualization')
plt.show()
```

---

### Topic 2: Multi-Version Dataset Strategy

**Applies to:** Datasets with multiple versions (original/patched, v1/v2, complete/processed, etc.)

**Common patterns:**
- `complete/` vs `patched/` (corrections applied)
- `v1/` vs `v2/` (version iterations)
- `raw/` vs `processed/` (preprocessing pipeline)
- `original/` vs `augmented/` (data augmentation)

#### Comparing Dataset Versions

```python
def compare_dataset_versions(version1_annotations, version2_annotations, version1_name, version2_name):
    """
    Compare two versions of a dataset to understand changes.
    """
    print("=" * 80)
    print(f"COMPARING: {version1_name} vs {version2_name}")
    print("=" * 80)

    # File counts
    v1_files = set(ann['image_id'] for ann in version1_annotations)
    v2_files = set(ann['image_id'] for ann in version2_annotations)

    print(f"\nFile Counts:")
    print(f"  {version1_name}: {len(v1_files)} images")
    print(f"  {version2_name}: {len(v2_files)} images")
    print(f"  Added in v2: {len(v2_files - v1_files)}")
    print(f"  Removed in v2: {len(v1_files - v2_files)}")
    print(f"  Common: {len(v1_files & v2_files)}")

    # Annotation counts
    v1_count = len(version1_annotations)
    v2_count = len(version2_annotations)
    print(f"\nAnnotation Counts:")
    print(f"  {version1_name}: {v1_count}")
    print(f"  {version2_name}: {v2_count}")
    print(f"  Change: {v2_count - v1_count:+d} ({(v2_count/v1_count - 1)*100:+.1f}%)")

    # Label distribution changes
    from collections import Counter
    v1_labels = Counter(ann['label'] for ann in version1_annotations)
    v2_labels = Counter(ann['label'] for ann in version2_annotations)

    all_labels = set(v1_labels.keys()) | set(v2_labels.keys())
    new_labels = set(v2_labels.keys()) - set(v1_labels.keys())
    removed_labels = set(v1_labels.keys()) - set(v2_labels.keys())

    if new_labels:
        print(f"\n✨ New labels in {version2_name}:")
        for label in new_labels:
            print(f"  + {label}: {v2_labels[label]} instances")

    if removed_labels:
        print(f"\n🗑️  Removed labels in {version2_name}:")
        for label in removed_labels:
            print(f"  - {label}: (was {v1_labels[label]} instances)")

    # Label changes for common labels
    print(f"\n📊 Label Count Changes (common labels):")
    for label in sorted(all_labels - new_labels - removed_labels):
        v1_c = v1_labels.get(label, 0)
        v2_c = v2_labels.get(label, 0)
        change_pct = (v2_c / v1_c - 1) * 100 if v1_c > 0 else 0
        if abs(change_pct) > 10:  # Only show significant changes
            print(f"  {label}: {v1_c} → {v2_c} ({change_pct:+.1f}%)")

compare_dataset_versions(complete_anns, patched_anns, "Complete", "Patched")
```

#### Decision Framework: Which Version to Use?

| Scenario | Recommendation | Reason |
|----------|---------------|---------|
| **Patched/corrected version exists** | Use patched version | Contains bug fixes and corrections |
| **V2 is superset of V1** (more data) | Use V2 | More data = better model |
| **V2 has major label changes** | Investigate carefully | May indicate annotation standard change |
| **Original vs augmented** | Use original, apply augmentation during training | More control over augmentation |
| **Multiple independent versions** | Combine all if compatible | Maximum data diversity |

#### Tracking Version Changes

Create a version changelog document:

```python
version_changelog = {
    'complete': {
        'date': '2023-01',
        'files': 762,
        'labels': ['connector', 'crossing', 'valve', 'general', 'instrumentation', 'arrow', 'background'],
        'notes': 'Original annotations from manual labeling'
    },
    'patched': {
        'date': '2023-06',
        'files': 36561,
        'labels': ['connector', 'crossing', 'valve', 'general', 'instrumentation', 'arrow', 'border_node'],
        'changes': [
            'Expanded dataset 47x through data augmentation',
            'Renamed "background" → "border_node"',
            'Added more balanced label distribution',
            'Fixed annotation errors from complete version'
        ],
        'notes': 'Post-processed and expanded version - use for training'
    }
}

# Save as JSON for documentation
import json
with open('dataset_version_history.json', 'w') as f:
    json.dump(version_changelog, f, indent=2)
```

---

### Topic 3: Format-Specific Best Practices

#### Working with GraphML Format

**Key considerations:**

1. **Dual Coordinate Systems**: Many GraphML datasets have BOTH float and integer coordinates
   ```python
   def extract_coords_from_graphml_node(node, prefer='int'):
       """
       Extract bounding box coordinates from GraphML node.

       Args:
           node: XML node element
           prefer: 'int' or 'float' - which coordinate system to prefer
       """
       # GraphML often has d1-d4 (float) and d5-d8 (int) for same box
       float_coords = {
           'xmin': node.find("data[@key='d1']"),
           'ymin': node.find("data[@key='d2']"),
           'xmax': node.find("data[@key='d3']"),
           'ymax': node.find("data[@key='d4']")
       }
       int_coords = {
           'xmin': node.find("data[@key='d5']"),
           'ymin': node.find("data[@key='d6']"),
           'xmax': node.find("data[@key='d7']"),
           'ymax': node.find("data[@key='d8']")
       }

       # Prefer integer (pixel) coordinates when available
       if prefer == 'int' and all(c is not None for c in int_coords.values()):
           return {k: int(v.text) for k, v in int_coords.items()}
       elif all(c is not None for c in float_coords.values()):
           return {k: float(v.text) for k, v in float_coords.items()}
       else:
           # Fall back to whichever is available
           available = int_coords if any(c is not None for c in int_coords.values()) else float_coords
           return {k: (int(v.text) if v is not None else 0) for k, v in available.items()}
   ```

2. **Handle Edges**: Don't ignore edge information if present
   - Edges may be useful for post-processing
   - Can validate predictions (e.g., valves should connect to pipes)

3. **Namespace Handling**: Always use namespaces in XPath queries
   ```python
   ns = {'graphml': 'http://graphml.graphdrawing.org/xmlns'}
   nodes = root.findall('.//graphml:node', ns)  # Correct
   # nodes = root.findall('.//node')  # May fail!
   ```

#### Working with .npy Annotation Files

**Key considerations:**

1. **Determine Structure First**: .npy can contain anything
   ```python
   data = np.load('annotations.npy', allow_pickle=True)

   if data.dtype == np.object_:
       # Likely dict or custom structure
       print("Type:", type(data.item()))
       if isinstance(data.item(), dict):
           print("Keys:", data.item().keys())
   else:
       # Numeric array
       print("Shape:", data.shape)
       print("Sample:", data[0] if len(data) > 0 else "empty")
   ```

2. **Coordinate Format**: Check if normalized or absolute
   ```python
   sample_bbox = data[0]  # Assuming data is array of bboxes
   if np.all(sample_bbox <= 1.0):
       print("Coordinates are NORMALIZED (0-1 range)")
       # Need to multiply by image dimensions
   else:
       print("Coordinates are ABSOLUTE (pixels)")
   ```

3. **Class Encoding**: Determine if class IDs or names
   - If IDs: Need separate class_names list
   - If names: Can use directly

#### Working with HDF5 (.h5) Files

**Key considerations:**

1. **Hierarchical Structure**: Explore full tree before parsing
   ```python
   import h5py

   with h5py.File('annotations.h5', 'r') as f:
       def print_tree(name, obj):
           print(name)
       f.visititems(print_tree)
   ```

2. **Lazy Loading**: HDF5 doesn't load everything into memory
   ```python
   # Good: Load only what you need
   with h5py.File('data.h5', 'r') as f:
       sample = f['images'][0:10]  # Load first 10 images

   # Bad: Load everything
   # all_data = f['images'][:]  # May exceed memory!
   ```

3. **Multiple Datasets**: May have separate arrays for boxes, labels, masks
   ```python
   with h5py.File('annotations.h5', 'r') as f:
       image_ids = f['image_ids'][:]
       bboxes = f['bounding_boxes'][:]
       labels = f['labels'][:]
       # Zip together by image_id
   ```

---

### Topic 4: Handling Annotation Tool-Specific Quirks

Different annotation tools produce different formats with their own quirks:

#### CVAT (Computer Vision Annotation Tool)

- Exports to multiple formats (COCO, YOLO, Pascal VOC, CVAT XML)
- **Quirk**: CVAT XML has attributes that may not convert to other formats
- **Solution**: Export to COCO JSON for maximum compatibility

#### LabelImg

- Produces Pascal VOC XML format
- **Quirk**: One XML file per image (not single JSON)
- **Solution**: Write parser to collect all XMLs into single dataset object

#### RectLabel (Mac)

- Exports to COCO JSON or YOLO
- **Quirk**: May create empty "annotations" list for images without objects
- **Solution**: Filter out images with empty annotations (if unexpected)

#### VGG Image Annotator (VIA)

- Produces custom JSON format
- **Quirk**: Coordinates may be polygons, not rectangles
- **Solution**: Convert polygons to bounding boxes: `[min(x), min(y), max(x), max(y)]`

#### Supervisely

- Custom JSON format with extensive metadata
- **Quirk**: Complex nested structure
- **Solution**: Use Supervisely SDK for parsing, or write custom parser

---

## Common Pitfalls and Solutions

### Problem: Model Can't Train on Custom Dataset

**Possible Causes:**
1. Objects too small for model's anchor sizes
2. Extreme aspect ratios not covered by anchor configuration
3. Image size too small for model's backbone (e.g., ResNet50 needs minimum 32×32)

**Solutions:**
- Adjust anchor sizes/ratios to match your data
- Resize images larger (if objects are small)
- Use crop→resize approach to maintain object size
- Consider different model architecture

### Problem: Class Imbalance Hurts Performance

**Possible Causes:**
1. Some classes have 100× more examples than others
2. Oversampling affects co-occurring classes

**Solutions:**
- Weight the loss function to give rare classes more importance
- Custom cropping to rebalance on object level (not image level)
- Focal loss to down-weight easy examples
- Consider if all classes are truly necessary

### Problem: Augmentation Introduces Errors

**Possible Causes:**
1. Reflective padding creates unlabeled objects
2. Rotation makes bounding boxes less efficient
3. Crop cuts through objects

**Solutions:**
- Start without spatial augmentations
- Stick to safe augmentations (flip, brightness, contrast, cutout)
- Always validate augmentation outputs visually
- Use 90°/180°/270° rotations instead of arbitrary angles

### Problem: Poor Performance Despite Good Metrics

**Possible Causes:**
1. Metrics averaged across all classes hide class-specific issues
2. High IoU threshold hiding localization problems
3. Model finding spurious correlations in data

**Solutions:**
- Always look at per-class metrics
- Examine multiple IoU thresholds (0.5, 0.75, 0.9)
- Manually inspect predictions on diverse samples
- Check if model exploits annotation biases

## Best Practices Summary

1. **Always load the entire dataset once** to catch issues early
2. **Visualize extensively** - metrics alone are insufficient
3. **Start simple** - minimal preprocessing, no augmentation
4. **Add complexity gradually** - validate each change visually
5. **Think step-by-step** - don't try to analyze everything at once
6. **Document findings** - note patterns and decisions
7. **Consider model constraints** - anchor sizes, minimum image size, memory limits
8. **Check per-class metrics** - averages hide important details
9. **Validate augmentations** - spatial transforms are dangerous
10. **Do manual error analysis** - sort by per-image scores

## Adaptation for Custom Formats

When working with non-standard annotation formats (like GraphML for P&ID diagrams):

1. **First understand the format**:
   - What fields contain bounding boxes?
   - What coordinate system is used? (xmin/ymin/xmax/ymax, center-width-height, etc.)
   - How are classes/labels encoded?
   - Are there relationships/edges between objects?

2. **Convert to a standard format** (optional but recommended):
   - COCO format for compatibility with existing tools
   - Or create custom parsing functions

3. **Apply same analysis principles**:
   - Image statistics
   - Annotation statistics
   - Quality checks
   - Preprocessing validation

## Jupyter Notebook Workflow

Structure your exploration notebook with these sections:

```
# 1. Setup and Imports
# 2. Load Dataset
# 3. Basic Statistics
# 4. Image Analysis
# 5. Annotation Analysis
# 6. Quality Checks
# 7. Preprocessing Design
# 8. Augmentation Validation
# 9. Summary and Decisions
```

Each section should:
- Have clear markdown explanations
- Show one analysis at a time
- Include visualizations
- End with key takeaways

## Tools and Libraries

Recommended Python libraries:
- **matplotlib**: Basic plotting and visualization
- **seaborn**: Statistical visualizations
- **pandas**: Data analysis and aggregation
- **numpy**: Numerical computations
- **PIL/cv2**: Image loading and manipulation
- **albumentations**: Augmentation pipeline (with bbox/mask support)
- **imgaug**: Alternative augmentation library
- **pycocotools**: COCO format utilities (if applicable)

## When to Proceed to Training

Only proceed to training when:
1. ✅ You understand your data distributions
2. ✅ No data quality issues found (or acceptable tradeoffs made)
3. ✅ Preprocessing validated visually
4. ✅ Augmentation pipeline tested and safe
5. ✅ Full dataset loads without errors
6. ✅ You've documented decisions and potential issues

## Remember

> "The effort we make at the data exploration stage pays off in the long run. The knowledge we gather allows us to make better-informed modeling decisions, avoid multiple training pitfalls, and gives us more confidence in the training process and the predictions our model produces."

**Take your time. Understand your data. Train with confidence.**

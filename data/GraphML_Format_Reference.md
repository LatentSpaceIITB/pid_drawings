# GraphML Format Reference for Object Detection Datasets

**Document Purpose:** Technical specification and parsing guide for GraphML annotation files used in object detection and graph-based vision tasks.

**Primary Use Case:** P&ID (Process & Instrumentation Diagram) object detection with relationship data.

**Last Updated:** January 2026

---

## Table of Contents

1. [GraphML Overview](#graphml-overview)
2. [File Structure](#file-structure)
3. [Key Schema Definition](#key-schema-definition)
4. [Node Structure](#node-structure)
5. [Edge Structure](#edge-structure)
6. [Coordinate Systems](#coordinate-systems)
7. [Parsing GraphML Files](#parsing-graphml-files)
8. [Common Pitfalls](#common-pitfalls)
9. [Validation and Quality Checks](#validation-and-quality-checks)
10. [Converting to Standard Formats](#converting-to-standard-formats)

---

## GraphML Overview

### What is GraphML?

GraphML is an **XML-based file format** for representing graph structures. It was developed by the graph drawing community and is widely used for storing:
- **Nodes** (vertices) with attributes
- **Edges** (connections) between nodes
- **Graph metadata** and properties

### Why GraphML for Object Detection?

Traditional object detection formats (COCO, YOLO, Pascal VOC) store:
- Bounding boxes
- Class labels
- Image associations

GraphML extends this by also storing:
- **Relationships between objects** (edges)
- **Rich node attributes** (beyond just class and bbox)
- **Graph structure** (connectivity, topology)

This is valuable for:
- Diagrams (flowcharts, P&IDs, circuit diagrams)
- Scene graphs
- Document structure analysis
- Any task where object relationships matter

### GraphML Specification

**Official Specification:** http://graphml.graphdrawing.org/specification.html

**XML Namespace:** `http://graphml.graphdrawing.org/xmlns`

**File Extension:** `.graphml`

---

## File Structure

### Basic Template

```xml
<?xml version='1.0' encoding='utf-8'?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns
                             http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">

  <!-- Key Definitions (Schema) -->
  <key id="d0" for="node" attr.name="label" attr.type="string" />
  <key id="d1" for="node" attr.name="xmin" attr.type="double" />
  <!-- ... more keys ... -->

  <!-- Graph Definition -->
  <graph edgedefault="undirected">

    <!-- Nodes -->
    <node id="node1">
      <data key="d0">pump</data>
      <data key="d1">100.0</data>
      <!-- ... more attributes ... -->
    </node>

    <!-- Edges -->
    <edge source="node1" target="node2">
      <data key="d9">solid</data>
    </edge>

  </graph>
</graphml>
```

### Structure Hierarchy

```
graphml (root)
├── key (schema definitions)
├── key
├── ...
└── graph
    ├── node (object 1)
    │   ├── data (attribute 1)
    │   ├── data (attribute 2)
    │   └── ...
    ├── node (object 2)
    ├── ...
    └── edge (connection)
        └── data (edge attributes)
```

---

## Key Schema Definition

### Key Element Syntax

```xml
<key id="{unique_id}"
     for="{target_type}"
     attr.name="{attribute_name}"
     attr.type="{data_type}" />
```

**Attributes:**
- `id`: Unique identifier (used in `<data key="...">` references)
- `for`: Target element type (`"node"` or `"edge"`)
- `attr.name`: Human-readable attribute name
- `attr.type`: Data type (`string`, `int`, `long`, `float`, `double`, `boolean`)

### Example Key Definitions

```xml
<!-- Object class label -->
<key id="d0" for="node" attr.name="label" attr.type="string" />

<!-- Bounding box coordinates (float) -->
<key id="d1" for="node" attr.name="xmin" attr.type="double" />
<key id="d2" for="node" attr.name="ymin" attr.type="double" />
<key id="d3" for="node" attr.name="xmax" attr.type="double" />
<key id="d4" for="node" attr.name="ymax" attr.type="double" />

<!-- Bounding box coordinates (integer) -->
<key id="d5" for="node" attr.name="xmin" attr.type="long" />
<key id="d6" for="node" attr.name="ymin" attr.type="long" />
<key id="d7" for="node" attr.name="xmax" attr.type="long" />
<key id="d8" for="node" attr.name="ymax" attr.type="long" />

<!-- Edge type -->
<key id="d9" for="edge" attr.name="edge_label" attr.type="string" />
```

### Standard Key Schema for Object Detection

| Key ID | For | Attribute Name | Type | Purpose |
|--------|-----|----------------|------|---------|
| d0 | node | label | string | Object class/category |
| d1 | node | xmin | double | Bounding box left (float) |
| d2 | node | ymin | double | Bounding box top (float) |
| d3 | node | xmax | double | Bounding box right (float) |
| d4 | node | ymax | double | Bounding box bottom (float) |
| d5 | node | xmin | long | Bounding box left (int) |
| d6 | node | ymin | long | Bounding box top (int) |
| d7 | node | xmax | long | Bounding box right (int) |
| d8 | node | ymax | long | Bounding box bottom (int) |
| d9 | edge | edge_label | string | Connection type |

---

## Node Structure

### Basic Node Syntax

```xml
<node id="{unique_node_id}">
  <data key="{key_id}">{value}</data>
  <data key="{key_id}">{value}</data>
  ...
</node>
```

### Full Node Example (With Dual Coordinates)

```xml
<node id="pump1">
  <data key="d0">pump</data>           <!-- Class label -->

  <!-- Float coordinates -->
  <data key="d1">5692.0</data>         <!-- xmin -->
  <data key="d2">3630.0</data>         <!-- ymin -->
  <data key="d3">5798.0</data>         <!-- xmax -->
  <data key="d4">3727.0</data>         <!-- ymax -->

  <!-- Integer coordinates -->
  <data key="d5">5692</data>           <!-- xmin -->
  <data key="d6">3630</data>           <!-- ymin -->
  <data key="d7">5798</data>           <!-- xmax -->
  <data key="d8">3727</data>           <!-- ymax -->
</node>
```

### Node ID Conventions

**Common patterns:**

1. **Label + Number:**
   ```xml
   <node id="pump1">
   <node id="valve25">
   <node id="connector100">
   ```

2. **Sequential Numbering:**
   ```xml
   <node id="node_0">
   <node id="node_1">
   ```

3. **UUID/GUID:**
   ```xml
   <node id="a1b2c3d4-e5f6-7890-abcd-ef1234567890">
   ```

**Recommendation:** Use label + number for human readability (e.g., `pump1`, `valve3`).

**Requirements:**
- Node IDs **MUST** be unique within each file
- Node IDs **MUST** be valid XML identifiers (alphanumeric, underscore, hyphen)
- Node IDs **MUST NOT** start with a number (XML restriction)

### Partial Coordinate Data

**Important:** Not all nodes have all coordinate data!

**Scenario 1:** Only float coordinates

```xml
<node id="general1">
  <data key="d0">general</data>
  <data key="d1">4374.0</data>
  <data key="d2">3649.0</data>
  <data key="d3">4529.0</data>
  <data key="d4">3812.0</data>
  <!-- No d5-d8 (integer coords) -->
</node>
```

**Scenario 2:** Only integer coordinates

```xml
<node id="crossing2">
  <data key="d0">crossing</data>
  <data key="d5">1910</data>
  <data key="d6">3727</data>
  <data key="d7">1918</data>
  <data key="d8">3735</data>
  <!-- No d1-d4 (float coords) -->
</node>
```

**Parser Requirements:**
- Check which coordinate set is available
- Have fallback logic (prefer int, use float if int missing)
- Handle missing coordinates gracefully

---

## Edge Structure

### Basic Edge Syntax

```xml
<edge source="{source_node_id}" target="{target_node_id}">
  <data key="{key_id}">{value}</data>
</edge>
```

### Edge Examples

**Simple edge (no attributes):**

```xml
<edge source="pump1" target="connector25" />
```

**Edge with type:**

```xml
<edge source="valve3" target="crossing10">
  <data key="d9">solid</data>
</edge>
```

**Multiple edge attributes:**

```xml
<edge source="instrumentation5" target="valve8">
  <data key="d9">non-solid</data>    <!-- Type -->
  <data key="d10">control</data>     <!-- Semantic role -->
  <data key="d11">0.95</data>        <!-- Confidence -->
</edge>
```

### Edge Directionality

GraphML supports both directed and undirected graphs, specified in the `<graph>` element:

**Undirected graph:**

```xml
<graph edgedefault="undirected">
  <edge source="node1" target="node2" />
  <!-- Edge has no inherent direction -->
</graph>
```

**Directed graph:**

```xml
<graph edgedefault="directed">
  <edge source="node1" target="node2" />
  <!-- Edge goes FROM node1 TO node2 -->
</graph>
```

**For P&ID diagrams:** Typically **undirected** (connections don't have inherent direction, flow direction is determined by arrow symbols).

### Common Edge Types

| Edge Type | Meaning | Use Case |
|-----------|---------|----------|
| **solid** | Physical connection | Pipes, wires, flow paths |
| **non-solid** / **dashed** | Logical connection | Control signals, data flow |
| **control** | Control relationship | Sensor to valve |
| **flow** | Material flow | Fluid through pipes |

---

## Coordinate Systems

### Dual Coordinate Representation

Many GraphML datasets use **two coordinate systems simultaneously**:

1. **Float/Double Coordinates (d1-d4)**
   - Type: `double` (64-bit floating-point)
   - Range: Arbitrary (can be > image dimensions)
   - Use cases:
     - Normalized coordinates (divided by image dimensions)
     - Sub-pixel precision
     - Coordinate transforms (scaling, rotation)

2. **Integer Coordinates (d5-d8)**
   - Type: `long` (64-bit integer)
   - Range: Typically 0 to image dimensions
   - Use cases:
     - Pixel-accurate bounding boxes
     - Raster coordinates
     - Direct indexing into image arrays

### Coordinate Format: xyxy (Bounding Box)

GraphML typically uses **xyxy format** (also known as "corner format"):

```
(xmin, ymin) = top-left corner
(xmax, ymax) = bottom-right corner
```

**Visual:**

```
Image
┌─────────────────────────────┐
│                             │
│    (xmin, ymin)             │
│         ┌───────────┐       │
│         │  Object   │       │
│         │           │       │
│         └───────────┘       │
│              (xmax, ymax)   │
│                             │
└─────────────────────────────┘
```

### Coordinate Origin

**Standard:** Top-left corner (0, 0)

```
(0,0)──────────────► X (width)
│
│
│
│
▼
Y (height)
```

### Width and Height Calculation

```python
width = xmax - xmin
height = ymax - ymin
area = width * height
```

### Normalized vs Absolute Coordinates

**Absolute (Pixel) Coordinates:**
```python
xmin, ymin, xmax, ymax = 100, 200, 300, 400  # Pixels
# For 1000x1000 image
```

**Normalized Coordinates (0-1 range):**
```python
xmin, ymin, xmax, ymax = 0.1, 0.2, 0.3, 0.4  # Normalized
# Need to multiply by image dimensions:
xmin_px = xmin * image_width
```

**How to detect:**
```python
if all(coord <= 1.0 for coord in [xmin, ymin, xmax, ymax]):
    print("Normalized coordinates")
else:
    print("Absolute coordinates")
```

### Coordinate Validation

```python
def validate_bbox(xmin, ymin, xmax, ymax, img_width, img_height):
    """Validate bounding box coordinates."""

    # Check order
    assert xmin < xmax, f"xmin ({xmin}) must be < xmax ({xmax})"
    assert ymin < ymax, f"ymin ({ymin}) must be < ymax ({ymax})"

    # Check bounds
    assert 0 <= xmin < img_width, f"xmin out of bounds"
    assert 0 <= xmax <= img_width, f"xmax out of bounds"
    assert 0 <= ymin < img_height, f"ymin out of bounds"
    assert 0 <= ymax <= img_height, f"ymax out of bounds"

    # Check non-zero area
    width = xmax - xmin
    height = ymax - ymin
    assert width > 0 and height > 0, f"Zero-area bbox"

    return True
```

---

## Parsing GraphML Files

### Python Parsing (xml.etree.ElementTree)

**Basic parser:**

```python
import xml.etree.ElementTree as ET

def parse_graphml(file_path):
    """
    Parse GraphML file and extract nodes and edges.

    Returns:
        nodes: list of dict with 'id', 'label', 'bbox'
        edges: list of dict with 'source', 'target', 'type'
    """
    tree = ET.parse(file_path)
    root = tree.getroot()

    # GraphML namespace
    ns = {'graphml': 'http://graphml.graphdrawing.org/xmlns'}

    # Parse key definitions to build schema
    keys = {}
    for key in root.findall('graphml:key', ns):
        key_id = key.get('id')
        attr_name = key.get('attr.name')
        keys[key_id] = attr_name

    # Parse nodes
    nodes = []
    for node in root.findall('.//graphml:node', ns):
        node_id = node.get('id')
        node_data = {'id': node_id}

        for data in node.findall('graphml:data', ns):
            key_id = data.get('key')
            attr_name = keys.get(key_id, key_id)
            value = data.text
            node_data[attr_name] = value

        nodes.append(node_data)

    # Parse edges
    edges = []
    for edge in root.findall('.//graphml:edge', ns):
        edge_data = {
            'source': edge.get('source'),
            'target': edge.get('target')
        }

        for data in edge.findall('graphml:data', ns):
            key_id = data.get('key')
            attr_name = keys.get(key_id, key_id)
            value = data.text
            edge_data[attr_name] = value

        edges.append(edge_data)

    return nodes, edges

# Usage
nodes, edges = parse_graphml('annotation.graphml')
print(f"Found {len(nodes)} nodes and {len(edges)} edges")
```

### Handling Dual Coordinates

```python
def extract_bbox(node_data, prefer='int'):
    """
    Extract bounding box from node data.

    Args:
        node_data: dict with coordinate attributes
        prefer: 'int' or 'float' - which to prefer if both exist

    Returns:
        (xmin, ymin, xmax, ymax) as tuple
    """
    # Try integer coordinates (d5-d8)
    int_coords = None
    if all(k in node_data for k in ['d5', 'd6', 'd7', 'd8']):
        int_coords = (
            int(node_data['d5']),
            int(node_data['d6']),
            int(node_data['d7']),
            int(node_data['d8'])
        )

    # Try float coordinates (d1-d4)
    float_coords = None
    if all(k in node_data for k in ['d1', 'd2', 'd3', 'd4']):
        float_coords = (
            float(node_data['d1']),
            float(node_data['d2']),
            float(node_data['d3']),
            float(node_data['d4'])
        )

    # Return preferred or available
    if prefer == 'int' and int_coords:
        return int_coords
    elif prefer == 'float' and float_coords:
        return float_coords
    elif int_coords:
        return int_coords
    elif float_coords:
        return float_coords
    else:
        raise ValueError(f"No coordinates found in node")

# Usage
for node in nodes:
    label = node.get('label')
    bbox = extract_bbox(node, prefer='int')
    print(f"{label}: {bbox}")
```

### Python Parsing (NetworkX)

**For graph analysis:**

```python
import networkx as nx

def load_graphml_as_graph(file_path):
    """
    Load GraphML as NetworkX graph.

    Returns:
        G: NetworkX graph object
    """
    G = nx.read_graphml(file_path)

    # Access node attributes
    for node_id, data in G.nodes(data=True):
        print(f"Node {node_id}: {data}")

    # Access edge attributes
    for source, target, data in G.edges(data=True):
        print(f"Edge {source} → {target}: {data}")

    # Graph statistics
    print(f"Nodes: {G.number_of_nodes()}")
    print(f"Edges: {G.number_of_edges()}")
    print(f"Average degree: {sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}")

    return G

# Usage
G = load_graphml_as_graph('annotation.graphml')
```

### Robust Parser with Error Handling

```python
def robust_parse_graphml(file_path):
    """
    Parse GraphML with comprehensive error handling.
    """
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
    except ET.ParseError as e:
        raise ValueError(f"Invalid XML: {e}")

    ns = {'graphml': 'http://graphml.graphdrawing.org/xmlns'}

    # Build key schema
    keys = {}
    for key in root.findall('graphml:key', ns):
        key_id = key.get('id')
        if key_id is None:
            continue  # Skip malformed keys
        keys[key_id] = {
            'name': key.get('attr.name', key_id),
            'type': key.get('attr.type', 'string'),
            'for': key.get('for', 'node')
        }

    # Parse nodes with validation
    nodes = []
    for node in root.findall('.//graphml:node', ns):
        node_id = node.get('id')
        if not node_id:
            print(f"Warning: Node without ID, skipping")
            continue

        node_data = {'id': node_id}

        for data in node.findall('graphml:data', ns):
            key_id = data.get('key')
            if key_id not in keys:
                print(f"Warning: Unknown key {key_id}")
                continue

            value = data.text
            if value is None:
                value = ""  # Handle empty data tags

            # Type conversion
            key_info = keys[key_id]
            try:
                if key_info['type'] in ['int', 'long']:
                    value = int(value)
                elif key_info['type'] in ['float', 'double']:
                    value = float(value)
                elif key_info['type'] == 'boolean':
                    value = value.lower() in ('true', '1')
            except ValueError:
                print(f"Warning: Type conversion failed for {key_id}={value}")

            node_data[key_info['name']] = value

        nodes.append(node_data)

    # Parse edges
    edges = []
    for edge in root.findall('.//graphml:edge', ns):
        source = edge.get('source')
        target = edge.get('target')

        if not source or not target:
            print(f"Warning: Edge without source/target, skipping")
            continue

        edge_data = {'source': source, 'target': target}

        for data in edge.findall('graphml:data', ns):
            key_id = data.get('key')
            if key_id in keys and keys[key_id]['for'] == 'edge':
                value = data.text if data.text else ""
                edge_data[keys[key_id]['name']] = value

        edges.append(edge_data)

    return nodes, edges

# Usage with error handling
try:
    nodes, edges = robust_parse_graphml('annotation.graphml')
    print(f"Successfully parsed: {len(nodes)} nodes, {len(edges)} edges")
except Exception as e:
    print(f"Parsing failed: {e}")
```

---

## Common Pitfalls

### 1. Forgetting XML Namespaces

**❌ WRONG:**

```python
nodes = root.findall('.//node')  # Will return empty!
```

**✅ CORRECT:**

```python
ns = {'graphml': 'http://graphml.graphdrawing.org/xmlns'}
nodes = root.findall('.//graphml:node', ns)
```

### 2. Assuming Coordinate Order

**❌ WRONG:**

```python
# Assuming keys are always in order d1, d2, d3, d4
coords = [data.text for data in node.findall('data')]
```

**✅ CORRECT:**

```python
# Use key ID to identify coordinates
for data in node.findall('data'):
    key_id = data.get('key')
    if key_id == 'd1':
        xmin = float(data.text)
    # ...
```

### 3. Not Handling Partial Coordinates

**❌ WRONG:**

```python
xmin = float(node_data['d5'])  # May not exist!
```

**✅ CORRECT:**

```python
if 'd5' in node_data:
    xmin = float(node_data['d5'])
elif 'd1' in node_data:
    xmin = float(node_data['d1'])
else:
    raise ValueError("No xmin coordinate found")
```

### 4. Ignoring Data Types

**❌ WRONG:**

```python
# All values are strings by default
xmin = node_data['d5']  # Returns "100" not 100
```

**✅ CORRECT:**

```python
xmin = int(node_data['d5'])  # Convert to int
```

### 5. Not Validating Edge References

**❌ WRONG:**

```python
# Assume source/target nodes exist
edge_data = {'source': edge.get('source'), 'target': edge.get('target')}
```

**✅ CORRECT:**

```python
node_ids = {node['id'] for node in nodes}

for edge in edges:
    if edge['source'] not in node_ids:
        print(f"Warning: Edge references unknown node {edge['source']}")
    if edge['target'] not in node_ids:
        print(f"Warning: Edge references unknown node {edge['target']}")
```

---

## Validation and Quality Checks

### Node Validation

```python
def validate_node(node, image_width, image_height):
    """Validate a single node."""
    errors = []

    # Check required fields
    if 'id' not in node:
        errors.append("Missing node ID")
    if 'label' not in node:
        errors.append("Missing label")

    # Check coordinates exist
    has_int_coords = all(k in node for k in ['d5', 'd6', 'd7', 'd8'])
    has_float_coords = all(k in node for k in ['d1', 'd2', 'd3', 'd4'])

    if not has_int_coords and not has_float_coords:
        errors.append("Missing coordinates")
        return errors

    # Extract and validate bbox
    try:
        if has_int_coords:
            xmin, ymin, xmax, ymax = [int(node[k]) for k in ['d5', 'd6', 'd7', 'd8']]
        else:
            xmin, ymin, xmax, ymax = [float(node[k]) for k in ['d1', 'd2', 'd3', 'd4']]

        # Check ordering
        if xmin >= xmax:
            errors.append(f"Invalid bbox: xmin ({xmin}) >= xmax ({xmax})")
        if ymin >= ymax:
            errors.append(f"Invalid bbox: ymin ({ymin}) >= ymax ({ymax})")

        # Check bounds
        if xmin < 0 or xmax > image_width:
            errors.append(f"X coordinates out of bounds: [{xmin}, {xmax}] vs image width {image_width}")
        if ymin < 0 or ymax > image_height:
            errors.append(f"Y coordinates out of bounds: [{ymin}, {ymax}] vs image height {image_height}")

    except (ValueError, KeyError) as e:
        errors.append(f"Coordinate parsing error: {e}")

    return errors
```

### Edge Validation

```python
def validate_edges(edges, node_ids):
    """Validate all edges reference valid nodes."""
    errors = []

    for i, edge in enumerate(edges):
        if 'source' not in edge or 'target' not in edge:
            errors.append(f"Edge {i}: Missing source or target")
            continue

        if edge['source'] not in node_ids:
            errors.append(f"Edge {i}: Unknown source node '{edge['source']}'")

        if edge['target'] not in node_ids:
            errors.append(f"Edge {i}: Unknown target node '{edge['target']}'")

        if edge['source'] == edge['target']:
            errors.append(f"Edge {i}: Self-loop (source == target)")

    return errors
```

### Full File Validation

```python
def validate_graphml_file(file_path, image_width=None, image_height=None):
    """Comprehensive GraphML file validation."""

    print(f"Validating {file_path}...")

    try:
        nodes, edges = robust_parse_graphml(file_path)
    except Exception as e:
        print(f"✗ Parsing failed: {e}")
        return False

    all_errors = []

    # Validate nodes
    node_ids = set()
    for i, node in enumerate(nodes):
        node_id = node.get('id', f'<unknown_{i}>')
        node_ids.add(node_id)

        if image_width and image_height:
            errors = validate_node(node, image_width, image_height)
            if errors:
                all_errors.extend([f"Node {node_id}: {err}" for err in errors])

    # Check for duplicate IDs
    if len(node_ids) != len(nodes):
        all_errors.append("Duplicate node IDs detected")

    # Validate edges
    edge_errors = validate_edges(edges, node_ids)
    all_errors.extend(edge_errors)

    # Report
    if all_errors:
        print(f"✗ Found {len(all_errors)} errors:")
        for err in all_errors[:10]:  # Show first 10
            print(f"  - {err}")
        if len(all_errors) > 10:
            print(f"  ... and {len(all_errors) - 10} more")
        return False
    else:
        print(f"✓ Valid: {len(nodes)} nodes, {len(edges)} edges")
        return True
```

---

## Converting to Standard Formats

### GraphML to COCO JSON

```python
import json
from pathlib import Path

def graphml_to_coco(graphml_dir, image_dir, output_json):
    """
    Convert GraphML annotations to COCO format.

    Args:
        graphml_dir: Directory containing .graphml files
        image_dir: Directory containing images
        output_json: Output path for COCO JSON file
    """
    from PIL import Image

    coco = {
        'images': [],
        'annotations': [],
        'categories': []
    }

    # Collect all labels
    all_labels = set()
    graphml_files = list(Path(graphml_dir).glob('*.graphml'))

    # First pass: collect labels
    for gml_file in graphml_files:
        nodes, _ = robust_parse_graphml(gml_file)
        for node in nodes:
            if 'label' in node:
                all_labels.add(node['label'])

    # Create categories
    label_to_id = {}
    for i, label in enumerate(sorted(all_labels), 1):
        coco['categories'].append({
            'id': i,
            'name': label,
            'supercategory': 'object'
        })
        label_to_id[label] = i

    # Second pass: convert annotations
    annotation_id = 1
    for image_id, gml_file in enumerate(graphml_files, 1):
        # Find corresponding image
        image_stem = gml_file.stem
        image_path = None
        for ext in ['.png', '.jpg', '.jpeg']:
            candidate = Path(image_dir) / f"{image_stem}{ext}"
            if candidate.exists():
                image_path = candidate
                break

        if not image_path:
            print(f"Warning: No image for {gml_file.name}")
            continue

        # Get image dimensions
        img = Image.open(image_path)
        width, height = img.size

        # Add image entry
        coco['images'].append({
            'id': image_id,
            'file_name': image_path.name,
            'width': width,
            'height': height
        })

        # Parse annotations
        nodes, _ = robust_parse_graphml(gml_file)

        for node in nodes:
            if 'label' not in node:
                continue

            # Extract bbox (prefer int coords)
            try:
                bbox_coords = extract_bbox(node, prefer='int')
                xmin, ymin, xmax, ymax = bbox_coords
            except ValueError:
                print(f"Warning: No coords for {node.get('id')} in {gml_file.name}")
                continue

            # Convert to COCO format (xywh)
            bbox_width = xmax - xmin
            bbox_height = ymax - ymin

            coco['annotations'].append({
                'id': annotation_id,
                'image_id': image_id,
                'category_id': label_to_id[node['label']],
                'bbox': [xmin, ymin, bbox_width, bbox_height],
                'area': bbox_width * bbox_height,
                'iscrowd': 0
            })
            annotation_id += 1

    # Write COCO JSON
    with open(output_json, 'w') as f:
        json.dump(coco, f, indent=2)

    print(f"Converted {len(coco['images'])} images with {len(coco['annotations'])} annotations")
    print(f"Categories: {len(coco['categories'])}")

# Usage
graphml_to_coco(
    graphml_dir='/path/to/graphml/files',
    image_dir='/path/to/images',
    output_json='annotations.json'
)
```

### GraphML to YOLO Format

```python
def graphml_to_yolo(graphml_dir, image_dir, output_dir, class_names):
    """
    Convert GraphML to YOLO format.

    Creates:
    - One .txt file per image in output_dir
    - classes.txt with class names

    YOLO format per line:
    class_id center_x center_y width height (all normalized 0-1)
    """
    from PIL import Image

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Create class mapping
    class_to_id = {name: i for i, name in enumerate(class_names)}

    graphml_files = list(Path(graphml_dir).glob('*.graphml'))

    for gml_file in graphml_files:
        # Find image
        image_stem = gml_file.stem
        image_path = None
        for ext in ['.png', '.jpg', '.jpeg']:
            candidate = Path(image_dir) / f"{image_stem}{ext}"
            if candidate.exists():
                image_path = candidate
                break

        if not image_path:
            continue

        # Get image dimensions
        img = Image.open(image_path)
        img_width, img_height = img.size

        # Parse annotations
        nodes, _ = robust_parse_graphml(gml_file)

        # Write YOLO txt file
        yolo_lines = []
        for node in nodes:
            label = node.get('label')
            if label not in class_to_id:
                continue

            try:
                xmin, ymin, xmax, ymax = extract_bbox(node, prefer='int')
            except ValueError:
                continue

            # Convert to YOLO format (normalized center + width/height)
            center_x = ((xmin + xmax) / 2) / img_width
            center_y = ((ymin + ymax) / 2) / img_height
            width = (xmax - xmin) / img_width
            height = (ymax - ymin) / img_height

            class_id = class_to_id[label]

            yolo_lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")

        # Write to file
        output_file = output_dir / f"{image_stem}.txt"
        with open(output_file, 'w') as f:
            f.write('\n'.join(yolo_lines))

    # Write classes.txt
    with open(output_dir / 'classes.txt', 'w') as f:
        f.write('\n'.join(class_names))

    print(f"Converted {len(graphml_files)} files to YOLO format")

# Usage
class_names = ['connector', 'crossing', 'valve', 'general', 'instrumentation']
graphml_to_yolo(
    graphml_dir='/path/to/graphml/files',
    image_dir='/path/to/images',
    output_dir='/path/to/yolo/labels',
    class_names=class_names
)
```

---

## Summary

### Key Takeaways

1. **GraphML = XML + Graph Structure**
   - Nodes (objects) + Edges (relationships)
   - More powerful than standard bbox formats

2. **Always Use Namespaces**
   - `ns = {'graphml': 'http://graphml.graphdrawing.org/xmlns'}`
   - Required for XPath queries

3. **Handle Dual Coordinates**
   - Prefer integer coords when available
   - Fall back to float coords
   - Not all nodes have both!

4. **Validate Everything**
   - Node IDs unique
   - Edges reference valid nodes
   - Bounding boxes within image bounds
   - Coordinates ordered correctly (min < max)

5. **Convert to Standard Formats**
   - GraphML → COCO for wider tool support
   - GraphML → YOLO for YOLO models
   - Keep edges if needed for downstream tasks

### Best Practices

- ✅ Parse with robust error handling
- ✅ Validate files before training
- ✅ Document coordinate systems clearly
- ✅ Use NetworkX for graph analysis
- ✅ Convert to COCO/YOLO for ML training
- ✅ Keep original GraphML for edge information

---

**Document Version:** 1.0
**Format Version:** GraphML 1.0 (http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd)
**Last Updated:** January 2026


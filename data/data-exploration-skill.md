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

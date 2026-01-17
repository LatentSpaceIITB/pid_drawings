# Data Exploration Skill for Claude Code

This skill provides comprehensive guidance for exploring object detection and image segmentation datasets, based on the blog post by an AI researcher on Neptune.ai.

## What This Skill Does

When you invoke this skill (or when Claude detects you're working on data exploration), it will guide you through a systematic, step-by-step process to:

1. **Assess Data Quality**: Check for corrupt files, missing annotations, and obvious artifacts
2. **Analyze Image Statistics**: Understand dimensions, aspect ratios, and size distributions
3. **Analyze Annotations**: Examine class distributions, object sizes, and bounding box characteristics
4. **Validate Preprocessing**: Design and test minimal preprocessing pipelines
5. **Test Augmentations**: Safely add and validate augmentation transforms
6. **Analyze Results**: Perform error analysis on model predictions

## How to Use

### Automatic Activation

The skill automatically activates when you use phrases like:
- "explore the dataset"
- "analyze my data"
- "check data quality"
- "inspect annotations"
- "validate augmentations"

### Manual Invocation

You can explicitly invoke the skill by saying:
```
/data-exploration
```

## Key Principles

1. **Step-by-Step**: Never try to do everything at once
2. **Visualize Everything**: Metrics alone don't tell the full story
3. **Start Simple**: Begin with basic preprocessing, no augmentation
4. **Validate Visually**: Always inspect transformation outputs
5. **Work in Jupyter**: Interactive notebook workflow for best results

## Workflow Overview

```
Phase 1: Dataset Loading
├── Parse annotations
├── Basic statistics
└── Visual sanity check

Phase 2: Image Statistics
├── Dimensions analysis
└── Aspect ratio distribution

Phase 3: Annotation Statistics
├── Class distribution
├── Object sizes
└── Per-class breakdown

Phase 4: Quality Checks
├── Missing annotations
└── Annotation validity

Phase 5: Preprocessing & Augmentation
├── Minimal preprocessing
├── Visual validation
├── Add augmentations gradually
└── Test full pipeline

Phase 6: Results Analysis (Post-Training)
├── Per-class metrics
├── Visual error analysis
└── Prediction visualization
```

## Adapted for Your Workflow

This skill is specifically designed to work:
- ✅ **Step-by-step in Jupyter notebooks** - not all at once
- ✅ **With any annotation format** - COCO, YOLO, GraphML, custom
- ✅ **With your P&ID dataset** - handles custom GraphML format
- ✅ **Interactively** - Claude will guide you through each phase

## Based On

This skill is based on the comprehensive blog post about data exploration for object detection and image segmentation, covering:
- Image and object dimension analysis
- Small object detection challenges
- Class imbalance strategies
- Augmentation pitfalls
- Results visualization and error analysis

## Source Material

Original blog: `/home/pinak/MedClip/drawings/data/blog.md`

## Examples

### Example 1: Starting Exploration
```
User: "Let's explore the PID2Graph dataset"
Claude: [Activates data-exploration skill]
        "I'll help you explore this dataset systematically.
        Let's start with Phase 1: Loading and understanding the data format..."
```

### Example 2: Checking Augmentations
```
User: "I want to validate my augmentation pipeline"
Claude: [Activates data-exploration skill]
        "Let's validate your augmentation pipeline step by step.
        First, let's apply it to a sample batch and visualize..."
```

### Example 3: Analyzing Results
```
User: "My model is trained, help me analyze the errors"
Claude: [Activates data-exploration skill]
        "Let's do a systematic error analysis.
        I'll help you calculate per-image scores and identify problematic cases..."
```

## Tips

- **Trust the process**: Follow the phases in order
- **Don't skip visualization**: It reveals issues metrics miss
- **Start minimal**: Simple preprocessing first, add complexity later
- **Document decisions**: Note why you chose certain preprocessing steps
- **Test the full pipeline**: Load the entire dataset before training

## Support

For issues or suggestions, see the main Claude Code documentation or repository.

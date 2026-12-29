# Biohub - Cell Tracking During Development

Work for the Kaggle competition [Biohub - Cell Tracking During Development](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development).

The goal is to detect fluorescently labelled cells in 3D videos of zebrafish embryos, link them from frame to frame, and identify when they divide.

## Data

The data is about 82 GB and is not stored in this repository. Download it from the [competition data page](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/data) (you need a Kaggle account and must accept the competition rules), or use the [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
kaggle competitions download -c biohub-cell-tracking-during-development
```

Extract it into a folder named `Data` in the repository root so that it looks like this:

```
.
└── Data/
    ├── train/
    │   ├── {name}.zarr         # video
    │   └── {name}.geff         # ground-truth tracks
    ├── test/
    │   └── {name}.zarr         # video only
    └── sample_submission.csv
```

| Split | Videos | Ground truth | Size |
|-------|--------|--------------|------|
| `train/` | 199 | Yes | 80 GB |
| `test/` | 4 | No | 1.8 GB |

The four videos in `test/` are examples copied from `train/`, so they can't be used to measure performance. When a notebook is submitted, Kaggle reruns it on a hidden test set of about the same size as the training set.

### Embryos and validation

Names follow the pattern `{embryo_id}_{field_of_view}`. The training videos come from two embryos:

| Embryo | Videos |
|--------|--------|
| `44b6` | 71 |
| `6bba` | 128 |

No embryo appears in both the training set and the hidden test set. Validation should therefore also be split by embryo (train on one, validate on the other), because a random split would put the same embryo on both sides.

### Videos (`.zarr`)

Each video is an OME-Zarr (Zarr v3) `uint16` array, stored at path `0` inside the `.zarr` folder.

| Axis | Size | Scale |
|------|------|-------|
| T | 100 frames | - |
| Z | 64 | 1.625 µm |
| Y | 256 | 0.40625 µm |
| X | 256 | 0.40625 µm |

Voxels are four times larger along Z than along Y and X, so convert coordinates to µm before measuring distances. There is one chunk per frame, so single frames can be loaded efficiently.

### Ground-truth tracks (`.geff`)

Tracks are directed graphs in GEFF format, which is also based on Zarr:

- **Nodes** are approximate cell centres, with `t`, `z`, `y`, `x` in voxel coordinates.
- **Edges** link a cell to itself in the next frame.
- **Divisions** are nodes with two outgoing edges, one to each daughter cell.

**The annotations are sparse.** The training set has 133,318 annotated nodes and 128,883 edges, against an estimated 4.7 million cells across all frames (about 3%). An unannotated cell is therefore not a background example. Each file's estimated total is stored in its metadata as `estimated_number_of_nodes`.

### Submission format

`sample_submission.csv` holds nodes and edges in one table, separated by `row_type`. Fields that don't apply to a row are set to `-1`.

| Column | Description |
|--------|-------------|
| `id` | Row number |
| `dataset` | Video name, without `.zarr` |
| `row_type` | `node` or `edge` |
| `node_id` | Node identifier, numbered from 1 for each video in the sample file |
| `t`, `z`, `y`, `x` | Node position |
| `source_id`, `target_id` | The `node_id` values joined by an edge |

```csv
id,dataset,row_type,node_id,t,z,y,x,source_id,target_id
0,44b6_0113de3b,node,1,0,32,128,128,-1,-1
1,44b6_0113de3b,node,2,1,32,128,128,-1,-1
3,44b6_0113de3b,edge,-1,-1,-1,-1,-1,1,2
```

## Evaluation

```
score = adjusted_edge_jaccard + 0.1 * division_jaccard
```

- **Edge Jaccard** measures how well cells are linked over time. Predicted nodes are matched to ground-truth nodes within 7 µm. The score is adjusted by the number of predicted nodes relative to the estimated total, which penalises over-detection.
- **Division Jaccard** measures how well divisions are found, allowing a split to be one frame early or late.

The organisers' [metric description](https://github.com/royerlab/kaggle-cell-tracking-competition/blob/main/metrics.md) has the full definition.

## Resources

- [Competition page](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development)
- [Organisers' baseline and evaluation code](https://github.com/royerlab/kaggle-cell-tracking-competition)

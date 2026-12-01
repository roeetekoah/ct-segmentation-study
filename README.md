# CT lung and skeleton segmentation

On one CT scan, a skeleton mask scored **0.833 Dice** while recovering just **40% of the reference rib region**. This study compares segmentation methods on eleven CT volumes and traces that failure to a requirement that the skeleton form one connected component.

![Synthetic illustration of rib fragments removed by a largest-component filter. Orange marks the removed pieces.](figures/synthetic-rib-phantom.png)

*A synthetic 3D phantom makes the connectivity failure reproducible. The figure shows projections of the candidate mask and the output of the same component filter used in the study.*

[Read the study and results](docs/study.md) · [Skeleton pipeline](src/bone_segmentation.py) · [Lung pipeline](src/lung_segmentation.py) · [Evaluation metrics](src/metrics.py)

## Run the synthetic example

Tested with Python 3.13. From the repository root, in a Python environment:

```sh
python -m pip install -r requirements.txt
python src/synthetic_demo.py
python -m unittest discover -s src/tests
```

The example writes `outputs/synthetic-rib-phantom.png`. The tests use generated volumes and a stand-in for lung-model predictions.

## Run on your own CT

The skeleton pipeline accepts a 3D NIfTI volume with intensities in Hounsfield units. It writes a binary mask, the threshold sweep and its plot to the output directory.

```sh
python src/main.py skeleton scan.nii.gz --output-dir outputs/skeleton
```

For lung inference, install the optional model dependencies. TotalSegmentator downloads its pretrained weights on first use.

```sh
python -m pip install -r requirements-lungs.txt
python src/main.py lungs scan.nii.gz --output-dir outputs/lungs
```

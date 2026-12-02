# Where a whole-skeleton score misses a local failure

I compared skeleton-segmentation variants across eleven CT volumes, using a course-provided skeleton reference for each one. Global overlap rewards the large structures, so I also measured how much of the reference skeleton was recovered near the ribs.

## Finding a useful threshold

For each scan the pipeline tested 25 lower thresholds from 150 to 486 Hounsfield units, with an upper bound of 1,300. It selected the first local minimum in the connected-component count, falling back to 192 HU for a curve with no minimum. High-intensity bone and contrast-enhanced soft tissue can both pass that threshold.

The next stages filtered candidates by proximity to dense tissue, component size and component intensity. Filtering **before** region growth helped keep nearby contrast from joining the skeleton. A small, thin component could survive the intensity filter to preserve rib fragments. Closing and filling worked within axial slices before a final filter retained the single largest 3D component.

## Development-set results

These are means across the eleven course scans. Dice measures whole-mask overlap. Rib recall is the proportion recovered of the reference skeleton within 2 mm of independently generated TotalSegmentator rib labels. HD95 is the 95th-percentile Hausdorff distance between mask surfaces in millimetres.

| Skeleton variant | Dice | Precision | Recall | Rib recall | HD95 (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Threshold alone | 0.529 | 0.575 | 0.524 | 0.64 | 83.4 |
| Distance gating with cleanup | 0.737 | 0.712 | 0.792 | 0.79 | 58.0 |
| Filter before growth | 0.817 | 0.777 | 0.864 | 0.82 | 34.3 |
| Add thin-rib exception (final) | 0.816 | 0.771 | 0.871 | 0.84 | 31.1 |

The thin-rib exception raised average rib recall from 0.82 to 0.84, while average Dice moved from 0.817 to 0.816. The same eleven scans guided these choices. An independent cohort would be needed to estimate generalization.

### A rib failure hidden by Dice

One case scored 0.833 Dice but only 0.40 rib recall. Parts of the ribs survived thresholding and cleanup as disconnected fragments. The final largest-component filter then discarded them. Keeping the five largest components raised rib recall to 0.65 on that scan, at the cost of the single-component requirement. The accompanying [synthetic experiment](../src/synthetic_demo.py) isolates this mechanism using generated shapes.

## Lung segmentation

The lung pipeline unions five pretrained lobe masks from [TotalSegmentator](https://doi.org/10.1148/ryai.230024). It can remove isolated components smaller than 10 mL and fill enclosed 3D holes. The course data supplied no lung-reference masks. Lung evaluation therefore used volume, visual inspection and overlap with the predicted skeleton as plausibility checks.

## Credits

Roee Tekoah completed this project for Medical Image Processing at the Hebrew University of Jerusalem. Codex assisted with the development environment and initial threshold implementation. Claude Code assisted with the lung implementation, tests, experiments, figures and report preparation. The public illustration uses a newly generated geometric phantom. The reported measurements come from the original coursework.

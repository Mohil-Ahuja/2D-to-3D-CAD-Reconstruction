# 2D-to-3D CAD reconstruction

Turns a three-view drawing of a part into a 3D model, then draws the model again to check that it matches.

You give it a DXF file with front, top and right views. You get a STEP file and a short [build123d](https://github.com/gumyr/build123d) script you can edit. It runs on an ordinary CPU and needs no training.

```console
$ python -m drawing2part plate.dxf
Saved plate.step and plate.py (1 steps)
Verified: drawing the part again gives the same lines.
```

## Results

Each part was drawn, rebuilt from the drawing alone, and compared with the original.

| 1,005 generated parts | |
|:--|--:|
| Rebuilt exactly (IoU above 0.9999) | 1,003 |
| Passed the redraw check | 1,002 |
| Passed the check but wrong | 0 |
| Median time per part | 0.2 s |

These are simple parts from ten families, such as plates with holes, brackets and flanges. They are the easy case, and results on real-world parts have not been measured yet. The result for each part is in [`results/exact_generated_parts.json`](results/exact_generated_parts.json).

## How it works

1. **Cut space into cells.** A face seen edge-on is drawn as a line. So for the parts described below, material can only start or stop along the drawn lines, and extending those lines through space gives a small set of cells.
2. **Work out which cells are solid.** Every line, visible or hidden, becomes a rule about the cells behind it, and so does every place where a line is absent. A constraint solver ([OR-Tools](https://developers.google.com/optimization)) finds the cells that satisfy all of them.
3. **Write it as CAD steps.** The solid cells become a short list of extrudes and cuts.
4. **Check it.** The finished part is drawn again and compared with the input line by line.

If more than one part fits the drawing, the solver returns the others too. If the drawing contradicts itself, it reports the lines that don't fit.

## What it can't do yet

- **Shapes:** every face must be edge-on in at least one view. That covers extrudes, cuts, holes and rounded edges along the three main directions. Cones, spheres, countersinks and faces tilted in two directions don't work, and fail the check.
- **Drawings:** the DXF must be to scale, in third-angle layout, with hidden lines on their own layer or linetype. Remove borders, dimensions and notes first. Scans and photos don't work.
- **Section views** are not read.

## Install

You need Python 3.12.

```bash
git clone https://github.com/Mohil-Ahuja/2D-to-3D-CAD-Reconstruction
cd 2D-to-3D-CAD-Reconstruction
pip install -r requirements.txt
```

To try it without a drawing, make one from a STEP file first:

```bash
python -m drawing2part data/parts/part_000214.step --draw -o plate.dxf
python -m drawing2part plate.dxf
```

| To do this | Run |
|:--|:--|
| Repeat the benchmark | `python scripts/evaluate_exact.py data/parts` |
| Run the tests | `python -m pytest` |

## The earlier neural network

This project began as a neural network that reads pictures of the three views and writes CAD operations. The code and trained model are still here, but it isn't accurate. On 100 test parts it had not been trained on:

| | Unrestricted output | Valid sequences only |
|:--|--:|--:|
| Parts that build | 0% | 70% |
| Average overlap with the true part (IoU) | 0.00 | 0.11 |
| Exactly right | 0% | 0% |

These numbers can't be compared directly with the table at the top. The network gets small pictures with no scale, while the solver gets exact lines at true size.

**Correction, December 2026:** earlier versions of this page and `data/eval_results.json` gave much higher scores for the network. Those numbers can't be reproduced with this model, so they have been removed. The numbers above come from `scripts/evaluate_model.py`.

## Related work

- [Ortho2CAD](https://arxiv.org/abs/2607.08891) and [Drawing2CAD](https://arxiv.org/abs/2508.18733) train neural networks to turn drawings into CAD models.
- [ICAD](https://arxiv.org/abs/2611.37246) rebuilds CAD models from 3D meshes by search, without training.
- [Solid reconstruction using two-stage extrusion](https://www.sciencedirect.com/science/article/abs/pii/S0010448500000798) is an earlier geometric method for three-view drawings.

## License

MIT

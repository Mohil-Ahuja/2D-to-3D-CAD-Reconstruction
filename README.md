# 2D-to-3D CAD reconstruction

Turns a three-view drawing of a part into a 3D model, then draws the model again to check that it matches.

![A three-view drawing on the left and the 3D part rebuilt from it on the right](docs/example.png)

You give it a DXF file with front, top and right views. You get a STEP file and a short [build123d](https://github.com/gumyr/build123d) script you can edit. It runs on an ordinary CPU and needs no training.

```console
$ python -m drawing2part plate.dxf
Saved plate.step and plate.py (1 steps)
Verified: drawing the part again gives the same lines.
```

## Results

Each part was drawn, rebuilt from the drawing alone, and compared with the original.

| | Blind test | Development set | Generated parts |
|:--|--:|--:|--:|
| Parts | 441 | 430 | 1,005 |
| Rebuilt exactly (IoU above 0.9999) | **319 (72%)** | 312 (73%) | 1,003 (99.8%) |
| Passed the redraw check | 314 | 307 | 1,003 |
| Passed as the only possible part, but wrong | 0 | 0 | 0 |
| Ran out of time (60 s) | 75 | 71 | 0 |
| Median time per part | 1.3 s | 1.2 s | 0.2 s |

- **Blind test:** 441 Autodesk parts the solver had never seen, run once with the code already published. They are every part in the second test file of [Zero-To-CAD](https://huggingface.co/datasets/ADSKAILab/Zero-To-CAD-100k), and include cones, spheres, fillets and freeform surfaces. Of the 250 with only flat and cylindrical faces, 227 were rebuilt exactly.
- **Development set:** every part in the first test file. Some of these were used to find and fix bugs.
- **Generated parts:** simple shapes from ten families, such as plates with holes, brackets and flanges. They are the easy case.
- **Parts that could not be compared:** the CAD kernel failed to compare 9 blind and 7 development parts with their originals, so they don't count as exact. Three of the blind ones had passed as the only possible part. Checked separately by volume or by sampling points, all three match.
- **Several answers:** three views don't always describe just one part. For 34 of the 314 blind parts that passed, other parts fit the drawing too, or the search stopped before ruling them out.

The result for each part is in [`results/`](results).

## How it works

1. **Cut space into cells.** A face seen edge-on is drawn as a line. So for the parts described below, material can only start or stop along the drawn lines, and extending those lines through space gives a small set of cells.
2. **Work out which cells are solid.** Every line, visible or hidden, becomes a rule about the cells behind it, and so does every place where a line is absent. A constraint solver ([OR-Tools](https://developers.google.com/optimization)) finds the cells that satisfy all of them.
3. **Write it as CAD steps.** The solid cells become a short list of extrudes and cuts.
4. **Check it.** The finished part is drawn again and compared with the input line by line.

If more than one part fits the drawing, the solver returns the others too. If the drawing contradicts itself, it reports the lines that don't fit.

## What it can and can't do

- **Shapes that work:** extrudes, cuts, holes and rounded edges along the three main directions, sloped faces, chamfers, countersinks, cones, spheres, and fillets on turned parts.
- **Shapes that don't:** freeform surfaces, most fillets that run around corners, and faces tilted in ways the three views don't show edge-on. Parts with many cones often run out of time.
- **Drawings:** the DXF must be to scale, in third-angle layout (top view above the front view, right view beside it), with hidden lines on their own layer or linetype. Borders, title blocks, dimensions, notes and centre lines are ignored. Scans and photos don't work.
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
| Try it in the browser | `streamlit run drawing2part/app/streamlit_app.py` |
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

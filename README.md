# 2D-to-3D CAD reconstruction

Turns three drawing views of a part (front, top and right) into an editable 3D model, saved as a STEP file.

A neural network reads the views and writes a list of CAD operations: draw a rectangle, extrude it, cut a hole, round the edges. [build123d](https://github.com/gumyr/build123d) then runs those operations to build the solid. The result is a sequence of steps you can change, not a mesh.

This is an early research project. **It does not reconstruct parts accurately yet.** The measured results are below.

## Results

Measured on the 100 test parts, none of which were used in training. A part that fails to build counts as zero overlap.

| | Unrestricted output | Valid sequences only |
|:--|--:|--:|
| Parts that build | 0% | 70% |
| Right list of operations | 0% | 29% |
| Average overlap with the true part (IoU) | 0.00 | 0.11 |
| Average overlap, ignoring size | 0.00 | 0.17 |
| Exactly right | 0% | 0% |

Both columns use the same trained model. Training ignores the blank slots inside each operation, so the model never learned to write them and lost its place after the first operation. The decoder now fills those slots in and only allows values that are valid at each position.

**Correction, December 2026:** earlier versions of this page and `data/eval_results.json` gave much higher scores. Those numbers can't be reproduced with this model, so they have been removed. Every number above comes from `scripts/evaluate_model.py`, and the result for each part is in [`results/`](results).

## Why it is hard for this model

- **The drawings leave out the size.** Each view is scaled to fit its image and has no dimensions, so a 20 mm block and a 40 mm block can look the same.
- **Hidden edges look like visible ones.** Both are solid lines, so a hole and a boss can be hard to tell apart.
- **Detail is lost early.** The three views are squeezed into a single vector before any operation is written.
- **There is little training data:** 800 generated parts from 10 families.

## Next

1. Draw real engineering views, with dashed hidden lines and dimensions.
2. Let the model look at each region of the drawing instead of one summary vector.
3. Check each answer by drawing the finished part again and comparing it with the input.

## Try it

You need Python 3.12 and [Git LFS](https://git-lfs.com), which downloads the trained model (123 MB).

```bash
git clone https://github.com/Mohil-Ahuja/2D-to-3D-CAD-Reconstruction
cd 2D-to-3D-CAD-Reconstruction
pip install -r requirements.txt

python scripts/run_inference.py --model models/best_model.pt \
  --views data/views/part_000930_front.png data/views/part_000930_top.png data/views/part_000930_right.png \
  --output part.step
```

| To do this | Run |
|:--|:--|
| Open the demo in a browser | `streamlit run drawing2part/app/streamlit_app.py` |
| Repeat the evaluation | `python scripts/evaluate_model.py --split test` |
| Make a new dataset | `python scripts/generate_dataset.py --num-parts 1000 --output-dir data/` |
| Train | `python scripts/train_model.py --data-dir data/ --epochs 50` |
| Run the tests | `python -m pytest` |

The demo also lists holes that are hard to drill and gives a rough cost. The cost uses fixed example rates, so don't quote from it.

## Related work

- [DeepCAD](https://arxiv.org/abs/2105.09492), which introduced generating CAD models as a sequence of operations
- [Drawing2CAD](https://github.com/lllssc/Drawing2CAD), which generates CAD models from vector drawings

## License

MIT

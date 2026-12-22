"""From a drawing to checked CAD models."""

import itertools
import math
from dataclasses import dataclass

from build123d import CenterOf

from drawing2part.exact.build import Planner, to_script, to_solid
from drawing2part.exact.check import differences
from drawing2part.exact.drawing import draw
from drawing2part.exact.solve import Solver


@dataclass
class Answer:
    part: object  # build123d solid
    script: str  # build123d source that makes the same solid
    steps: int
    differences: list  # lines that differ when the part is drawn again

    @property
    def verified(self):
        """True if drawing the part again gives exactly the input."""
        return not self.differences


@dataclass
class Result:
    answers: list  # verified answers first, and of those the fullest first
    complete: bool  # True if there are no further answers
    conflicts: list  # lines in the drawing that contradict the rest


def _measure(part):
    """Volume, area and centre as lengths: the same for two equal solids."""
    solids = part.solids()
    volume = sum(s.volume for s in solids)
    center = [
        sum(s.volume * tuple(s.center(CenterOf.MASS))[n] for s in solids) / volume
        for n in range(3)
    ]
    size = volume ** (1 / 3)
    return size, math.sqrt(sum(s.area for s in solids)), *center


def _build(drawing, plans, attempts=4):
    """The first list of steps that the CAD kernel turns into the drawn part."""
    best = None
    for steps in itertools.islice(plans, attempts):
        try:
            part = to_solid(steps)
            if part.volume <= 0:
                continue
            wrong = differences(drawing, draw(part))
        except Exception:  # the kernel can't build or draw this
            continue
        if best is None or len(wrong) < len(best.differences):
            best = Answer(part, to_script(steps), len(steps), wrong)
        if not wrong:
            break
    return best


def reconstruct(drawing, max_answers=8):
    """Find the parts that a three-view drawing describes."""
    solver = Solver(drawing, max_answers)
    answers, shapes = [], []
    for solution in solver.solve():
        answer = _build(drawing, Planner(solver.cells, solution).plans())
        if answer is None:
            continue
        shape = _measure(answer.part)
        if any(math.dist(shape, other) < 1e-7 * shape[0] for other in shapes):
            continue
        shapes.append(shape)
        answers.append(answer)
    answers.sort(key=lambda a: len(a.differences))
    return Result(answers, solver.complete, solver.conflicts)

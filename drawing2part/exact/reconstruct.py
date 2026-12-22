"""From a drawing to checked CAD models."""

from dataclasses import dataclass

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
    answers: list  # verified answers first
    complete: bool  # True if there are no further answers
    conflicts: list  # lines in the drawing that contradict the rest


def reconstruct(drawing, max_answers=8):
    """Find the parts that a three-view drawing describes."""
    solver = Solver(drawing, max_answers)
    answers = []
    for solution in solver.solve():
        prisms = Planner(solver.cells, solution).plan()
        if not prisms:
            continue
        part = to_solid(prisms)
        answers.append(
            Answer(part, to_script(prisms), len(prisms), differences(drawing, draw(part)))
        )
    answers.sort(key=lambda a: len(a.differences))
    return Result(answers, solver.complete, solver.conflicts)

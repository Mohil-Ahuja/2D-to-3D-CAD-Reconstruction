"""Demo: streamlit run drawing2part/app/streamlit_app.py"""

import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from build123d import export_step, import_step  # noqa: E402

from drawing2part.exact.drawing import draw  # noqa: E402
from drawing2part.exact.dxf import read_dxf  # noqa: E402
from drawing2part.exact.picture import drawing_to_svg, part_to_image  # noqa: E402
from drawing2part.exact.reconstruct import reconstruct  # noqa: E402

EXAMPLES = ROOT / "data" / "parts"


@st.cache_data(show_spinner="Rebuilding the part...")
def rebuild(name, data):
    """Everything the page shows for one file, as plain values."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"input{Path(name).suffix.lower()}"
        path.write_bytes(data)
        drawing = read_dxf(path) if path.suffix == ".dxf" else draw(import_step(path))
        result = reconstruct(drawing)
        answers = []
        for answer in result.answers:
            export_step(answer.part, Path(folder) / "part.step")
            answers.append({
                "step": (Path(folder) / "part.step").read_bytes(),
                "script": answer.script,
                "picture": part_to_image(answer.part),
                "differences": len(answer.differences),
            })
    return drawing_to_svg(drawing), answers, result.complete


def main():
    st.set_page_config(page_title="Drawing to part", layout="wide")
    st.title("From a three-view drawing to a 3D part")
    upload = st.file_uploader(
        "DXF drawing, or a STEP file to draw first", type=["dxf", "step", "stp"]
    )
    if upload:
        name, data = upload.name, upload.getvalue()
    else:
        examples = sorted(EXAMPLES.glob("*.step"))
        if not examples:
            return
        path = st.selectbox("Or pick an example", examples, format_func=lambda p: p.stem)
        name, data = path.name, path.read_bytes()

    try:
        svg, answers, complete = rebuild(name, data)
    except ValueError as error:
        st.error(f"Could not read the drawing: {error}")
        return
    left, right = st.columns(2)
    left.subheader("Drawing")
    left.image(svg)
    right.subheader("Rebuilt part")
    if not answers:
        right.error("No part fits this drawing.")
        return
    good = [a for a in answers if not a["differences"]]
    shown = answers[0]
    if len(good) > 1:
        more = "" if complete else " or more"
        right.warning(f"{len(good)}{more} different parts fit this drawing.")
        shown = good[right.radio(
            "Part", range(len(good)), format_func=lambda n: n + 1, horizontal=True
        )]
    elif good:
        right.success("Verified: drawing the part again gives the same lines.")
    else:
        right.error(
            f"Not verified: {shown['differences']} lines differ when the part is drawn again."
        )
    right.image(shown["picture"])
    stem = Path(name).stem
    a, b = right.columns(2)
    a.download_button("Download STEP", shown["step"], f"{stem}.step")
    b.download_button("Download script", shown["script"], f"{stem}.py")
    st.subheader("build123d script")
    st.code(shown["script"], language="python")


main()

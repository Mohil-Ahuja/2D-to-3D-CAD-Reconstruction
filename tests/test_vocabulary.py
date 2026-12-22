import random

import pytest

from drawing2part.data_gen.op_vocabulary import allowed_tokens, decode_sequence, encode_sequence
from drawing2part.data_gen.templates import TEMPLATES


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_reference_sequences_follow_the_grammar(template):
    rng = random.Random(0)
    for _ in range(5):
        _, ops = TEMPLATES[template](rng)
        tokens = encode_sequence(ops)
        for i in range(1, len(tokens)):
            assert tokens[i] in allowed_tokens(tokens[:i])


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_encoding_keeps_every_operation(template):
    _, ops = TEMPLATES[template](random.Random(1))
    assert [o["type"] for o in decode_sequence(encode_sequence(ops))] == [o["type"] for o in ops]

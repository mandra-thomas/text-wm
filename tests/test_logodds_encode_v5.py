"""X1-D7: LogoddsScorer._encode returns the ids tensor whether apply_chat_template returns a tensor (transformers 4) or a
BatchEncoding-like mapping (transformers 5, return_dict defaulting to True)."""
import pytest

torch = pytest.importorskip("torch")


class _Tok:
    def __init__(self, as_dict):
        self.as_dict = as_dict

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, return_tensors, **kw):
        ids = torch.tensor([[1, 2, 3]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)} if self.as_dict else ids


@pytest.mark.parametrize("as_dict", [False, True])
def test_encode_returns_ids_tensor(as_dict):
    from wf.scoring.logodds import LogoddsScorer

    s = LogoddsScorer.__new__(LogoddsScorer)
    s._tok = _Tok(as_dict)
    s.template_kwargs = {}
    out = s._encode([{"role": "user", "content": "x"}])
    assert hasattr(out, "shape") and out.tolist() == [[1, 2, 3]]
    assert torch.cat([out, torch.tensor([[4]])], dim=1).tolist() == [[1, 2, 3, 4]]

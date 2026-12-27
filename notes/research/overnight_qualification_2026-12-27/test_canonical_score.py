import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from canonical_score import canonical_tokens, measure, paired_sign_range, REVISION


class TestAdapter(unittest.TestCase):
    def test_left_pad_preserves_real_token_equal_to_pad(self):
        self.assertEqual(canonical_tokens([0,0,7,0,9],[0,0,1,1,1],0),[7,0,9])

    def test_invalid_inputs_fail(self):
        for tokens,mask in [([],[]),([1],[0]),([1,1],[1]),([0,7],[2,1]),
                            ([8,7],[0,1]),([1,0],[1,0]),([8,0,7],[1,0,1])]:
            with self.assertRaises(ValueError):
                canonical_tokens(tokens,mask,0)

    def test_real_token_length_singletons(self):
        calls=[]
        def pad(sequences,pad_id,extra):
            self.assertEqual(len(sequences),1)
            real=sequences[0]
            return [[pad_id]*extra+real], [[0]*extra+[1]*len(real)], [[0]*extra+list(range(len(real)))]
        def forward(model, tokens, masks, positions, candidates):
            calls.append((tokens,masks,positions))
            return [[float(len(tokens[0])),1.0,-.1,-2.4]]
        backend=SimpleNamespace(__file__=__file__, MODELS={"gemma":("Gemma",REVISION)},
                                CANDIDATES={"gemma":(10784,3771)}, encode=lambda *_:([4,5],""),
                                left_pad=pad,forward=forward)
        model=SimpleNamespace(training=False,dtype="torch.bfloat16")
        tok=SimpleNamespace(pad_token_id=0)
        import hashlib
        with patch("canonical_score.INFERENCE_SHA",hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
            rows=[measure(backend,model,tok,[],[0]*n+[4,5],[0]*n+[1,1],"bf16") for n in (0,1,7,32)]
            self.assertTrue(all(r["primary"]["score"]==1.0 and r["stress"]["score"]==8.0 for r in rows))
            self.assertEqual(len({r["token_sha256"] for r in rows}),1)
            self.assertEqual(calls[0],([[4,5]],[[1,1]],[[0,1]]))
            for i in range(0,len(calls),3):
                self.assertEqual(calls[i:i+3],calls[:3])
            with self.assertRaises(ValueError):
                measure(backend,model,tok,[],[1,2],[1,1],"bf16")
            backend.forward=lambda *_:[[float("nan"),1,1,1]]
            with self.assertRaises(ValueError):
                measure(backend,model,tok,[],[4,5],[1,1],"bf16")
            responses=iter([[[1.,1.,1.,1.]],[[1.,1.01,1.,1.]]])
            backend.forward=lambda *_:next(responses)
            with self.assertRaises(ValueError):
                measure(backend,model,tok,[],[4,5],[1,1],"bf16")

    def test_strict_joint_bounds(self):
        self.assertEqual(paired_sign_range(0,1),(False,True))
        self.assertEqual(paired_sign_range(-1,-2),(False,False))
        with self.assertRaises(ValueError):
            paired_sign_range(0,float("inf"))


if __name__=="__main__":
    unittest.main()

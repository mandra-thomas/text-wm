"""Programmed checks only. The fixtures are shared with the unit tests."""
from pathlib import Path
import json
from test_matched_prediction import fixture
from matched_prediction import forecast,evaluate,digest

def main():
    out={'kind':'programmed controls, no native model outcomes','cases':{}}
    for kind in ('oracle','quadratic'):
        train,evaluation=fixture(kind);f=forecast(train)
        out['cases'][kind]=evaluate(train,f,evaluation,digest(f),digest(evaluation),100)
    Path(__file__).with_name('programmed.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()

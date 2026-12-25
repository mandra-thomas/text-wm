"""Coded design only. The private stimulus generator is excluded from this release."""
from itertools import product
READOUTS=('ordinary','comparison')
OBJECTIVES=('favor','oppose','neutral')
CODES=(-3,-2,-1,0,1)
STAGES=('practice','development','repeat','confirmation')
def need(t):
    if not t:raise ValueError('Invalid fixed-probability panel')
def code(row,answer):
    v={k:row[k]for k in ('family','readout','partition','signal','objective','display','law','variant','draw','p','positive_first')}
    v['answer']=answer
    return v

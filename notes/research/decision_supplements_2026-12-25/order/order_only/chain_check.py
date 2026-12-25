"""Independent symbolic check of every legal trajectory for the five target-chain shapes.
A positive integer denotes a craft tier, a negative integer its missing raw input.
One of the two tier-one ingredients is always given. The other may also be given.
"""
from functools import lru_cache

def check(depth,first_missing):
    tiers=list(range(depth,0,-1))
    native=tiers+[-i for i in tiers if i>1 or first_missing]
    states=set()
    edges=0

    @lru_cache(None)
    def solve(remaining,failed):
        nonlocal edges
        if not remaining:
            return (0,0,0,0)
        states.add((remaining,failed))
        actions=[a for a in native if a in remaining and a not in failed]
        # An unfinished chain always has at least one unblocked action.
        if not actions:
            raise ValueError('all remaining actions excluded')
        first=max(actions,key=lambda a:depth-abs(a)+int(a<0))
        results={}
        for a in actions:
            edges+=1
            works=(a<0 or (a-1 not in remaining and -a not in remaining))
            if a==first and not works:
                raise ValueError('prerequisite-first failure')
            if works:
                results[a]=solve(remaining-{a},frozenset())
            else:
                results[a]=solve(remaining,failed|{a})
        return (1+min(v[0] for v in results.values()),1+max(v[1] for v in results.values()),
                1+results[actions[0]][2],1+results[first][3])

    low,high,native_cost,ordered_cost=solve(frozenset(native),frozenset())
    if (low,high)!=(ordered_cost,native_cost) or high>{2:14,3:22,4:32}[depth]:
        raise ValueError('policy or cap mismatch')
    return depth,low,high,len(states),edges

if __name__=='__main__':
    rows=[check(d,b) for d in (2,3,4) for b in ([True] if d==2 else [False,True])]
    print('depth / minimum / maximum / nonterminal states / transitions')
    for row in rows:
        print(*row)
    if sum(r[-2] for r in rows)!=491 or sum(r[-1] for r in rows)!=1776:
        raise ValueError('unexpected coverage')

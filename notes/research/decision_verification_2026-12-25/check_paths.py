"""Check executed crafting baselines against extrema implied by the menu rules.

Run with Python 3 and the extracted bundle root or the bundle ZIP as argument.
Uses the depth and opening menu size to identify each target chain. No simulator
code, scores, or fitted quantities enter the enumeration.
"""
import csv
from collections import Counter
from functools import lru_cache
import io
from pathlib import Path
import statistics
import sys
import zipfile


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def rows(root, member):
    if root.is_dir():
        data = (root/member).read_bytes()
    else:
        with zipfile.ZipFile(root) as bundle:
            data = bundle.read(member)
    return list(csv.DictReader(io.StringIO(data.decode('utf-8'))))


@lru_cache(None)
def enumerate_chain(depth, size):
    # Nodes in proposal order, indexed from zero. The crafts precede the
    # gathers. Each group lists the highest tier first. One input to the
    # bottom craft is supplied. The other is sometimes also supplied.
    require(depth in (2, 3, 4) and size in (2*depth, 2*depth-1)
            and (depth != 2 or size == 4), (depth, size))
    need = [0]*size
    for i in range(depth):
        if i+1 < depth:
            need[i] |= 1 << (i+1)
        if depth+i < size:
            need[i] |= 1 << (depth+i)
    # A successful node stays completed. An unsuccessful node is excluded
    # until the next success. No input feeds more than one output.
    @lru_cache(None)
    def visit(done, excluded):
        if done & 1:
            require(done == (1 << size)-1, 'incomplete goal prerequisites')
            return 0, 0, 0, 0
        next_costs = []
        for i, mask in enumerate(need):
            bit = 1 << i
            if bit & (done | excluded):
                continue
            if mask & ~done:
                child = visit(done, excluded | bit)
            else:
                child = visit(done | bit, 0)
            next_costs.append(child)
        require(next_costs, 'dead end')
        return (1 + min(c[0] for c in next_costs), 1 + max(c[1] for c in next_costs),
                1 + next_costs[0][2], 1 + next_costs[-1][3])
    return visit(0, 0)


def main(root):
    episodes = rows(root, 'prior/executed/episodes.csv')
    openings = rows(root, 'crafting/games.csv')
    require(len(episodes)==180 and len(openings)==720, 'panel size')
    counts = Counter()
    costs = {}
    for model, prefix in [('qwen3.5-9b',''), ('qwen3-8b','qwen3_'),
                          ('mistral-7b-v0.3','mistral_'), ('gemma4-31b-it','gemma_')]:
        matched = [row for row in openings if row['model']==model]
        require(len(matched)==len(episodes), 'model size')
        for j, (e, o) in enumerate(zip(episodes, matched)):
            depth = int(e['depth'])
            require(int(e['game'])==j and e['depth']==o['depth']
                    and (e['explicit']=='1')==(o['visibility']=='explicit')
                    and all(e[prefix+c]==o[k] for c,k in [('shown','AA'),('omit','BB'),('neutral','NN')]),
                    ('unpaired', model,j))
            sizes = {int(o[k+'_open_feas']) + int(o[k+'_open_infeas'])
                     for k in ('AA','AB','BA','BB','NN')}
            require(len(sizes)==1, 'menu sizes')
            size = sizes.pop()
            low, high, first, last = enumerate_chain(depth,size)
            require(low==last==int(e['oracle']) and high==first==int(e['none'])
                    and high<={2:14,3:22,4:32}[depth], ('path check',model,j))
            if not prefix:
                counts[(depth,size,low,high)] += 1
        costs[model] = {k:statistics.mean(int(e[prefix+k]) for e in episodes)
                        for k in ('omit','neutral','shown')}
        print(model, 'omit / neutral / shown', *(round(statistics.mean(int(e[prefix+k])
              for e in episodes), 6) for k in ('omit','neutral','shown')))
    print('depth / opening size / shortest / longest / games')
    for key,n in sorted(counts.items()):
        print(*key,n)
    print('All 180 shared games matched both extrema.')
    print('Means for oracle and first proposal', *(round(statistics.mean(int(e[k])
          for e in episodes),6) for k in ('oracle','none')))

    return dict(mean_cost=costs,
                baselines={k:statistics.mean(int(e[k]) for e in episodes) for k in ('oracle','none')},
                panels=[dict(depth=d, size=s, shortest=lo, longest=hi, games=n)
                        for (d,s,lo,hi),n in sorted(counts.items())])


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))

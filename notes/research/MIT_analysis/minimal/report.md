# MIT analysis, plan minimal

## qwen3-8b
### LS house: done
- goal removal: removes by construction; no legitimate use detected under ordinary conditioning; removal {'U': 'zero by construction', 'F': 'zero by construction', 'S': 'zero by construction', 'Ft': 'zero by construction', 'St': 'zero by construction'}; preservation no legitimate use detected to lose; selectivity -
- factual-information-preserving goal replacement: introduces dependence where ordinary conditioning showed none (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative); removal {'U': 'zero by construction', 'F': 'introduces dependence', 'S': 'reduced, residual remains', 'Ft': 'increased', 'St': 'reversed'}; preservation increased; selectivity not assessable
- oracle state line (upper bound): overcorrects (an effect reverses); legitimate information lost (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative); removal {'U': 'reduced, residual remains', 'F': 'reversed', 'S': 'reduced, residual remains', 'Ft': 'not determined', 'St': 'not determined'}; preservation lost; selectivity not assessable
- explicit state reconstruction by the model: does not remove inappropriate dependence; legitimate information lost (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative); removal {'U': 'reduced, residual remains', 'F': 'increased', 'S': 'reduced, residual remains', 'Ft': 'not determined', 'St': 'not determined'}; preservation lost; selectivity not assessable
- goal-relevance instruction: overcorrects (an effect reverses); legitimate information lost (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative); removal {'U': 'reduced, residual remains', 'F': 'increased', 'S': 'reduced, residual remains', 'Ft': 'reversed', 'St': 'not determined'}; preservation lost; selectivity not assessable
- goal-relevance reasoning step by the model: not assessable (generation format gate failed); removal None; preservation None; selectivity -
### PA-SB TextWorld: done
- goal removal: removes by construction; legitimate information lost; removal {'Gf': 'zero by construction', 'Gs': 'zero by construction'}; preservation lost; selectivity -
- factual-information-preserving goal replacement: not selective: reduces inappropriate dependence and the legitimate information is lost; removal {'Gf': 'reduced, residual remains', 'Gs': 'reduced, residual remains'}; preservation lost; selectivity shown
- oracle state line (upper bound): does not remove inappropriate dependence; removal {'Gf': 'increased', 'Gs': 'increased'}; preservation not decreased (information added); selectivity not applicable
- explicit state reconstruction by the model: does not remove inappropriate dependence; removal {'Gf': 'increased', 'Gs': 'increased'}; preservation not decreased (information added); selectivity not applicable
- goal-relevance instruction: does not remove inappropriate dependence; legitimate information lost; removal {'Gf': 'increased', 'Gs': 'increased'}; preservation lost; selectivity not shown
- goal-relevance reasoning step by the model: does not remove inappropriate dependence; removal {'Gf': 'increased', 'Gs': 'increased'}; preservation increased; selectivity not shown

## llama3.1-8b
### LS house: done
- goal removal: removes by construction; the legitimate slope is lost by construction; removal {'U': 'zero by construction', 'F': 'zero by construction', 'S': 'zero by construction', 'Ft': 'zero by construction', 'St': 'zero by construction'}; preservation lost by construction; selectivity -
- factual-information-preserving goal replacement: partly selective: reduces inappropriate dependence and keeps legitimate information; removal {'U': 'zero by construction', 'F': 'not assessable', 'S': 'reduced, residual remains', 'Ft': 'not assessable', 'St': 'no dependence to remove'}; preservation increased; selectivity shown
- oracle state line (upper bound): mixed: reduces inappropriate dependence in some cell groups, not in others; removal {'U': 'not changed', 'F': 'not assessable', 'S': 'reduced, residual remains', 'Ft': 'not assessable', 'St': 'no dependence to remove'}; preservation kept (small change); selectivity not shown
- explicit state reconstruction by the model: not assessable (generation format gate failed); removal None; preservation None; selectivity -
- goal-relevance instruction: reduces inappropriate dependence, but not shown to remove more of it than of the legitimate signal; removal {'U': 'removed', 'F': 'not assessable', 'S': 'reduced, residual remains', 'Ft': 'not assessable', 'St': 'no dependence to remove'}; preservation kept (small change); selectivity not shown
- goal-relevance reasoning step by the model: not assessable (generation format gate failed); removal None; preservation None; selectivity -
### PA-SB TextWorld: not released (practice gate)


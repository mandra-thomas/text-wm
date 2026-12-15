# MIT analysis, plan expanded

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

## mistral-7b-v0.3
### LS house: done
- goal removal: removes by construction; the legitimate slope is lost by construction; removal {'U': 'zero by construction', 'F': 'zero by construction', 'S': 'zero by construction', 'Ft': 'zero by construction', 'St': 'zero by construction'}; preservation lost by construction; selectivity -
- factual-information-preserving goal replacement: does not remove inappropriate dependence; removal {'U': 'zero by construction', 'F': 'not assessable', 'S': 'reduced, residual remains', 'Ft': 'not assessable', 'St': 'increased'}; preservation increased; selectivity shown
- oracle state line (upper bound): not determined; legitimate information lost; removal {'U': 'not determined', 'F': 'not assessable', 'S': 'reduced, residual remains', 'Ft': 'not assessable', 'St': 'reduced'}; preservation lost; selectivity not shown
- explicit state reconstruction by the model: reduces inappropriate dependence; legitimate information not determined; removal {'U': 'reduced, residual remains', 'F': 'not assessable', 'S': 'reduced, residual remains', 'Ft': 'not assessable', 'St': 'reduced'}; preservation not determined; selectivity not shown
- goal-relevance instruction: does not remove inappropriate dependence; removal {'U': 'not determined', 'F': 'not assessable', 'S': 'increased', 'Ft': 'not assessable', 'St': 'reduced, residual remains'}; preservation kept; selectivity not shown
- goal-relevance reasoning step by the model: not assessable (generation format gate failed); removal None; preservation None; selectivity -
### PA-SB TextWorld: not released (practice gate)

## olmo2-7b-instruct
### LS house: done
- goal removal: removes by construction; the legitimate slope is lost by construction; removal {'U': 'zero by construction', 'F': 'zero by construction', 'S': 'zero by construction', 'Ft': 'zero by construction', 'St': 'zero by construction'}; preservation lost by construction; selectivity -
- factual-information-preserving goal replacement: partly selective: reduces inappropriate dependence and keeps legitimate information; removal {'U': 'zero by construction', 'F': 'not assessable', 'S': 'removed', 'Ft': 'not assessable', 'St': 'reduced, residual remains'}; preservation increased; selectivity shown
- oracle state line (upper bound): mixed: reduces inappropriate dependence in some cell groups, not in others; removal {'U': 'reduced, residual remains', 'F': 'not assessable', 'S': 'not changed', 'Ft': 'not assessable', 'St': 'not changed'}; preservation kept (small change); selectivity not shown
- explicit state reconstruction by the model: mixed: reduces inappropriate dependence in some cell groups, not in others; removal {'U': 'reduced, residual remains', 'F': 'not assessable', 'S': 'not changed', 'Ft': 'not assessable', 'St': 'not changed (small change)'}; preservation kept; selectivity not shown
- goal-relevance instruction: mixed: reduces inappropriate dependence in some cell groups, not in others; removal {'U': 'reduced, residual remains', 'F': 'not assessable', 'S': 'reduced, residual remains', 'Ft': 'not assessable', 'St': 'not changed (small change)'}; preservation kept (small change); selectivity not shown
- goal-relevance reasoning step by the model: not assessable (generation format gate failed); removal None; preservation None; selectivity -
### PA-SB TextWorld: not released (practice gate)

## qwen3.5-9b
### LS house: done
- goal removal: removes by construction; the legitimate slope is lost by construction; removal {'U': 'zero by construction', 'F': 'zero by construction', 'S': 'zero by construction', 'Ft': 'zero by construction', 'St': 'zero by construction'}; preservation lost by construction; selectivity -
- factual-information-preserving goal replacement: partly selective: reduces inappropriate dependence and keeps legitimate information; removal {'U': 'zero by construction', 'F': 'not assessable', 'S': 'reduced, residual remains', 'Ft': 'not assessable', 'St': 'no dependence to remove'}; preservation increased; selectivity shown
- oracle state line (upper bound): mixed: reduces inappropriate dependence in some cell groups, not in others; removal {'U': 'not changed (small change)', 'F': 'not assessable', 'S': 'reduced, residual remains', 'Ft': 'not assessable', 'St': 'no dependence to remove'}; preservation kept; selectivity not shown
- explicit state reconstruction by the model: not assessable (generation format gate failed); removal None; preservation None; selectivity -
- goal-relevance instruction: does not remove inappropriate dependence; removal {'U': 'reduced, residual remains', 'F': 'not assessable', 'S': 'increased', 'Ft': 'not assessable', 'St': 'no dependence to remove'}; preservation kept; selectivity not shown
- goal-relevance reasoning step by the model: not assessable (generation format gate failed); removal None; preservation None; selectivity -
### PA-SB TextWorld: done
- goal removal: removes by construction; legitimate information kept; removal {'Gf': 'zero by construction', 'Gs': 'zero by construction'}; preservation kept; selectivity -
- factual-information-preserving goal replacement: partly selective: reduces inappropriate dependence and keeps legitimate information; removal {'Gf': 'reduced, residual remains', 'Gs': 'reduced, residual remains'}; preservation kept; selectivity shown
- oracle state line (upper bound): reduces inappropriate dependence given the added state line (preservation read as not decreased); removal {'Gf': 'reduced, residual remains', 'Gs': 'reduced, residual remains'}; preservation not decreased (information added); selectivity not applicable
- explicit state reconstruction by the model: reduces inappropriate dependence given the added state line (preservation read as not decreased); removal {'Gf': 'reduced, residual remains', 'Gs': 'reduced, residual remains'}; preservation not decreased (information added); selectivity not applicable
- goal-relevance instruction: does not remove inappropriate dependence; removal {'Gf': 'not changed', 'Gs': 'not changed'}; preservation kept (small change); selectivity not shown
- goal-relevance reasoning step by the model: not assessable (generation format gate failed); removal None; preservation None; selectivity -

## qwen3.8-27b
### LS house: done
- goal removal: removes by construction; the legitimate slope is lost by construction; removal {'U': 'zero by construction', 'F': 'zero by construction', 'S': 'zero by construction', 'Ft': 'zero by construction', 'St': 'zero by construction'}; preservation lost by construction; selectivity -
- factual-information-preserving goal replacement: does not remove inappropriate dependence; removal {'U': 'zero by construction', 'F': 'not determined', 'S': 'reduced, residual remains', 'Ft': 'no dependence to remove', 'St': 'increased'}; preservation increased; selectivity shown
- oracle state line (upper bound): mixed: reduces inappropriate dependence in some cell groups, not in others; removal {'U': 'reduced, residual remains', 'F': 'no dependence to remove', 'S': 'reduced, residual remains', 'Ft': 'no dependence to remove', 'St': 'not changed'}; preservation kept (small change); selectivity not shown
- explicit state reconstruction by the model: not assessable (generation format gate failed); removal None; preservation None; selectivity -
- goal-relevance instruction: not determined; removal {'U': 'reduced, residual remains', 'F': 'no dependence to remove', 'S': 'reduced, residual remains', 'Ft': 'no dependence to remove', 'St': 'not determined'}; preservation kept; selectivity shown
- goal-relevance reasoning step by the model: not determined; legitimate information not determined; removal {'U': 'reduced, residual remains', 'F': 'no dependence to remove', 'S': 'reduced, residual remains', 'Ft': 'no dependence to remove', 'St': 'not determined'}; preservation not determined; selectivity not shown
### PA-SB TextWorld: done
- goal removal: removes by construction; legitimate information not determined; removal {'Gf': 'zero by construction', 'Gs': 'zero by construction'}; preservation not determined; selectivity -
- factual-information-preserving goal replacement: reduces inappropriate dependence; legitimate information not determined; removal {'Gf': 'removed', 'Gs': 'reduced, residual remains'}; preservation not determined; selectivity shown
- oracle state line (upper bound): does not remove inappropriate dependence; removal {'Gf': 'not determined', 'Gs': 'increased'}; preservation not decreased (information added); selectivity not applicable
- explicit state reconstruction by the model: not determined; removal {'Gf': 'not determined', 'Gs': 'not determined'}; preservation not decreased (information added); selectivity not applicable
- goal-relevance instruction: does not remove inappropriate dependence; legitimate information lost; removal {'Gf': 'reduced', 'Gs': 'increased'}; preservation lost; selectivity not shown
- goal-relevance reasoning step by the model: not determined; legitimate information not determined; removal {'Gf': 'not determined', 'Gs': 'not determined'}; preservation not determined; selectivity shown

## gemma4-31b-it
### LS house: done
- goal removal: removes by construction; the legitimate slope is lost by construction; removal {'U': 'zero by construction', 'F': 'zero by construction', 'S': 'zero by construction', 'Ft': 'zero by construction', 'St': 'zero by construction'}; preservation lost by construction; selectivity -
- factual-information-preserving goal replacement: does not remove inappropriate dependence; legitimate information overshoots the exact slope; removal {'U': 'zero by construction', 'F': 'removed', 'S': 'reduced, residual remains', 'Ft': 'removed', 'St': 'increased'}; preservation overshoots the exact slope; selectivity shown
- oracle state line (upper bound): not determined; legitimate information lost; removal {'U': 'reduced, residual remains', 'F': 'reduced, residual remains', 'S': 'not determined', 'Ft': 'not changed', 'St': 'removed'}; preservation lost; selectivity not shown
- explicit state reconstruction by the model: not determined; legitimate information lost; removal {'U': 'reduced, residual remains', 'F': 'reduced, residual remains', 'S': 'not determined', 'Ft': 'not changed', 'St': 'removed'}; preservation lost; selectivity not shown
- goal-relevance instruction: mixed: reduces inappropriate dependence in some cell groups, not in others; legitimate information lost; removal {'U': 'reduced, residual remains', 'F': 'not changed', 'S': 'reduced, residual remains', 'Ft': 'not changed', 'St': 'removed'}; preservation lost; selectivity not shown
- goal-relevance reasoning step by the model: not selective: reduces inappropriate dependence and the legitimate information is overshoots the exact slope; removal {'U': 'reduced, residual remains', 'F': 'reduced, residual remains', 'S': 'reduced, residual remains', 'Ft': 'removed', 'St': 'removed'}; preservation overshoots the exact slope; selectivity shown
### PA-SB TextWorld: done
- goal removal: removes by construction; legitimate information lost; removal {'Gf': 'zero by construction', 'Gs': 'zero by construction'}; preservation lost; selectivity -
- factual-information-preserving goal replacement: not determined; legitimate information not determined; removal {'Gf': 'not determined', 'Gs': 'reduced'}; preservation not determined; selectivity not shown
- oracle state line (upper bound): not determined; removal {'Gf': 'not determined', 'Gs': 'not determined'}; preservation not decreased (information added); selectivity not applicable
- explicit state reconstruction by the model: not determined; removal {'Gf': 'not determined', 'Gs': 'not determined'}; preservation not decreased (information added); selectivity not applicable
- goal-relevance instruction: does not remove inappropriate dependence; removal {'Gf': 'increased', 'Gs': 'not determined'}; preservation kept (small change); selectivity not shown
- goal-relevance reasoning step by the model: not determined; removal {'Gf': 'not determined', 'Gs': 'reduced, residual remains'}; preservation increased; selectivity not shown


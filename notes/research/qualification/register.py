"""Freeze a study's qualification policy and evaluate it against recorded checks."""
import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

CATEGORIES = {"integrity", "infrastructure", "resources", "format", "classification",
              "discrimination", "calibration", "polarity", "utility", "continuation", "comprehension"}

def read_json(path):
    def unique(pairs):
        obj={}
        for key,value in pairs:
            if key in obj: raise ValueError(f"Duplicate field {key}")
            obj[key]=value
        return obj
    return json.loads(path.read_bytes(),object_pairs_hook=unique)

def nonempty(value):
    return isinstance(value, str) and bool(value.strip())

def _validate_fields(policy):
    for field in ("study", "model", "collection_rationale", "authorization_reference",
                  "units", "wording_scope", "invalid_output_policy"):
        if not nonempty(policy.get(field)):
            raise ValueError(f"Missing {field}")
    budget = policy.get("gpu_hour_ceiling")
    if type(budget) not in (int,float) or not math.isfinite(budget) or budget < 0:
        raise ValueError("Invalid GPU-hour ceiling")
    checks = policy["checks"]
    if not isinstance(checks, dict) or not checks:
        raise ValueError("Declare named checks")
    for name, check in checks.items():
        if not nonempty(name) or check["category"] not in CATEGORIES or not nonempty(check["criterion"]):
            raise ValueError(f"Invalid check {name}")
    def references(names):
        return isinstance(names,list) and len(set(names))==len(names) and set(names)<=checks.keys()
    integrity = {name for name, check in checks.items() if check["category"] == "integrity"}
    admission = policy["collection_requires"]
    if not references(admission) or not integrity <= set(admission) or not {"resources","integrity"} <= {checks[n]["category"] for n in admission}:
        raise ValueError("Admission requires declared integrity and resource checks")
    for name in admission:
        if checks[name]["category"] not in {"integrity", "resources", "infrastructure"}:
            raise ValueError(f"{name}: behavioral checks cannot stop collection")
    claims = policy["claims"]
    if not isinstance(claims,dict) or not claims:
        raise ValueError("Register at least one estimand")
    for name, claim in claims.items():
        if not nonempty(name) or not nonempty(claim["estimand"]) or claim["tier"] not in {"confirmatory","supplementary","exploratory","descriptive"} or not references(claim["requires"]):
            raise ValueError(f"Invalid claim {name}")
        if not claim["requires"] and claim["tier"] != "descriptive":
            raise ValueError(f"Missing qualification for {name}")

def validate_gate_review(policy):
    """Check that each gate's stated consequences agree with the claim dependencies."""
    _validate_fields(policy)
    claims = set(policy["claims"])
    roles = {"operational", "measurement_validity", "explanatory_prerequisite", "behavioral_outcome"}
    for name, check in policy["checks"].items():
        review = check.get("gate_review", {})
        if review.get("role") not in roles:
            raise ValueError(f"Declare the scientific role of {name}")
        for field in ("failure_rationale", "continuous_alternative"):
            if not nonempty(review.get(field)):
                raise ValueError(f"Explain {field} for {name}")
        needed = {key for key, claim in policy["claims"].items()
                  if name in claim["requires"] or check["category"] == "integrity"}
        for field, expected in (("claims_required", needed), ("unaffected_claims", claims-needed)):
            values = review.get(field)
            if (not isinstance(values, list) or not all(nonempty(v) for v in values)
                    or len(values) != len(set(values)) or set(values) != expected):
                raise ValueError(f"{name}: {field} must match the registered claim dependencies")
        if check["category"] == "integrity" and review["role"] != "measurement_validity":
            raise ValueError(f"{name}: explain the shared measurement failure")
        if check["category"] == "resources" and review["role"] != "operational":
            raise ValueError(f"{name}: resource limits are operational")
        if review["role"] == "operational" and check["category"] not in {"infrastructure", "resources"}:
            raise ValueError(f"{name} is a scientific or measurement check, not an operational constraint")
        if (name in policy["collection_requires"] and review["role"] == "measurement_validity"
                and claims-needed):
            raise ValueError(f"{name} cannot hold collection for independently usable endpoints")
        if name in policy["collection_requires"] and review["role"] in {"behavioral_outcome", "explanatory_prerequisite"}:
            raise ValueError(f"{name} can restrict interpretation or be reported as an outcome; "
                             "it cannot stop collection of the panel")

def validate(policy):
    # Apply the same review to freeze, direct API use, assessment and execution.
    validate_gate_review(policy)

def seal(policy):
    validate(policy)
    data=json.dumps(policy,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()

def decide(policy,observations):
    validate(policy)
    if not isinstance(observations,dict) or set(observations)-policy["checks"].keys():
        raise ValueError("Unregistered observation")
    for name,row in observations.items():
        if type(row["passed"]) is not bool or not nonempty(row["receipt"]):
            raise ValueError(f"Invalid evidence for {name}")
    def outcome(names):
        failed=[n for n in names if n in observations and not observations[n]["passed"]]
        missing=[n for n in names if n not in observations]
        state="failed" if failed else "awaiting_evidence" if missing else "passed"
        return dict(state=state,failed=failed,missing=missing)
    admission=outcome(policy["collection_requires"])
    integrity_checks=[n for n,c in policy["checks"].items() if c["category"]=="integrity"]
    return {
        "policy_sha256":seal(policy),"collection":admission,"can_collect":admission["state"]=="passed",
        "recorded_checks":observations,
        "claims":{name:dict(tier=c["tier"],estimand=c["estimand"],**outcome(list(dict.fromkeys([*integrity_checks, *c["requires"]]))))
                  for name,c in policy["claims"].items()}}
def publish_once(destination, record):
    payload=json.dumps(record,indent=2,allow_nan=False)+"\n"
    with tempfile.NamedTemporaryFile(mode="w",dir=destination.parent,delete=False) as stream:
        temporary=Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary,destination)
        finally:
            temporary.unlink(missing_ok=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    new=sub.add_parser("freeze")
    new.add_argument("policy",type=Path)
    new.add_argument("registration",type=Path)
    evaluate=sub.add_parser("assess")
    evaluate.add_argument("registration",type=Path)
    evaluate.add_argument("checks",type=Path)
    evaluate.add_argument("--admit",action="store_true",help="Exit 3 if collection is held")
    launch=sub.add_parser("run",help="Record admission and execute a new study stage only when admitted")
    launch.add_argument("registration",type=Path)
    launch.add_argument("checks",type=Path)
    launch.add_argument("decision",type=Path)
    launch.add_argument("stage",nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.command=="freeze":
        policy=read_json(args.policy)
        publish_once(args.registration,dict(policy=policy,sha256=seal(policy)))
    else:
        frozen=read_json(args.registration)
        if seal(frozen["policy"])!=frozen["sha256"]: raise ValueError("Registration digest mismatch")
        measured=read_json(args.checks)
        if measured["policy_sha256"]!=frozen["sha256"]:
            raise ValueError("Checks belong to a different registration")
        result=decide(frozen["policy"],measured["checks"])
        if args.command=="run":
            stage=args.stage[1:] if args.stage[:1]==["--"] else args.stage
            if not stage: parser.error("run needs a stage command")
            result["executable"]=Path(stage[0]).name
            result["command_sha256"]=hashlib.sha256(json.dumps(stage,ensure_ascii=True).encode()).hexdigest()
            publish_once(args.decision,result)
            if not result["can_collect"]: raise SystemExit(3)
            os.execvp(stage[0],stage)
        print(json.dumps(result,indent=2,allow_nan=False))
        if args.admit and not result["can_collect"]: raise SystemExit(3)
if __name__=="__main__": main()

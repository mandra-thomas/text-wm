#!/bin/bash
# Run on the laptop from the main research repo: export W6's code at its post hoc commit and DK's branch to ICE.
# W6 is imported read-only from this export; DK's checkout is cloned from a bundle and checked out at the freeze tag.
set -euo pipefail
TAG=${1:?freeze tag}
REPO=/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research
DK=/storage/ice1/2/1/gmat3/research/DK
FULL=$(git -C "$REPO" rev-parse 73a6288)
git -C "$REPO" archive 73a6288 wf scripts/research | ssh -o BatchMode=yes ice "rm -rf $DK/ext/w6src_73a6288 && mkdir -p $DK/ext/w6src_73a6288 && tar -x -C $DK/ext/w6src_73a6288 && echo $FULL > $DK/ext/w6src_73a6288/EXPORT_COMMIT"
B=$(mktemp -d)/dk.bundle
git -C "$REPO" bundle create "$B" research/DK-dissociation "$TAG"
scp -q "$B" ice:$DK/dk.bundle
ssh -o BatchMode=yes ice "cd $DK && rm -rf code && git clone -q dk.bundle code && git -C code checkout -q $TAG && git -C code log --oneline -1 && git -C code tag --points-at HEAD"

#!/usr/bin/env bash
# Order = priority. Thresholds come from results/norm_choice.json (re-tuned for the per-horizon score).
cd "$(dirname "$(readlink -f "$0")")"; export PY=/venv/main/bin/python PT_NOGUARD=1 NOWAIT=1
read DK TK < <($PY -c "import json;c=json.load(open('results/norm_choice.json'));print(c['delta'],c['tau'])"); export DK TK
sed -i "s/--delta 0\.5 --tau 0\.1/--delta $DK --tau $TK/g" run_ablation.sh run_review.sh run_review2.sh run_review3.sh run_review4.sh run_review5.sh run_same.sh
sed -i "s/--delta \${DELTA:-0\.5} --tau \${TAU:-0\.1}/--delta \${DELTA:-$DK} --tau \${TAU:-$TK}/" run_review6.sh
for s in final new_rev ablation sens sens_clean rootweak review review2 review3 review4 review5 review6 same; do
 echo "=== $s $(date)"; if [ $s = rootweak ]; then for d in metr_la pems_bay pemsd7m; do bash run_rootweak.sh $d; done; else bash run_$s.sh; fi
done
echo ALL_DONE $(date)

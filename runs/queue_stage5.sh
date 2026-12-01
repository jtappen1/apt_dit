#!/bin/bash
# Wait for the selector pipeline (targets -> train -> calibrate), then Stage 5 smoke, then the full Stage 5 run.
cd /vast/home/m/maxmerc/apt_dit
while pgrep -f "apt_dit.mixed_pixart_selector" > /dev/null; do sleep 60; done
if ! grep -q "gated_learned tau=0.30000" runs/pixart_selector.log; then echo "selector pipeline incomplete; Stage 5 not started"; exit 1; fi
srun --jobid=11363784 --overlap -c 8 bash -c 'source scripts/env.sh && M="-m apt_dit.mixed_pixart_stage3 --stage5"; .venv/bin/python $M --smoke match && .venv/bin/python $M --smoke report' > runs/pixart_stage5_smoke.log 2>&1 || { echo "smoke failed"; exit 1; }
srun --jobid=11363784 --overlap -c 8 bash -c 'source scripts/env.sh && M="-m apt_dit.mixed_pixart_stage3 --stage5"; .venv/bin/python $M match && .venv/bin/python $M report' > runs/pixart_stage5.log 2>&1
echo "stage5 exit=$?"

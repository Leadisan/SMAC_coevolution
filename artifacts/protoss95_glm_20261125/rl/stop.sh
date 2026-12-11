#!/bin/bash
# Stop workers, the trainer and any game process started by them.
for p in $(pgrep -u ubuntu -f "rl/worke[r].py|rl/trai[n].py|while true; do .*rl/worke[r]"); do kill $p 2>/dev/null; done
sleep 3
for p in $(pgrep -u ubuntu -f "[S]C2_x64"); do kill $p 2>/dev/null; done
sleep 1
echo "remaining: workers $(pgrep -u ubuntu -f 'rl/worke[r].py' | wc -l), trainer $(pgrep -u ubuntu -f 'rl/trai[n].py' | wc -l), sc2 $(pgrep -u ubuntu -f '[S]C2_x64' | wc -l)"

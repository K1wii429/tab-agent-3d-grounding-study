/root/miniconda3/bin/pip install accelerate -q 2>&1 | tail -1
/root/miniconda3/bin/python -c 'import accelerate; print("accel", accelerate.__version__)' 2>&1 | tail -1
rm -f /root/autodl-tmp/results/res_q*.json /root/autodl-tmp/results/results.jsonl
tmux kill-session -t bench 2>/dev/null
sleep 1
tmux new-session -d -s bench 'bash /root/autodl-tmp/tab_cloud/run_benchmark_launch.sh --limit 2'
echo SMOKE9

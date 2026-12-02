cd /root/autodl-tmp/mask_cache
mv mask_filter_*.json /root/autodl-tmp/poison_cache_backup/ 2>/dev/null
ls -la
rm -f /root/autodl-tmp/results/res_q*.json /root/autodl-tmp/results/results.jsonl
rm -rf /root/autodl-tmp/eval_workspace/q000 /root/autodl-tmp/eval_workspace/q001
tmux kill-session -t bench 2>/dev/null
sleep 1
tmux new-session -d -s bench 'bash /root/autodl-tmp/tab_cloud/run_benchmark_launch.sh --limit 2'
echo SMOKE15_CLEAN

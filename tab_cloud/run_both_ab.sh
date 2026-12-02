#!/bin/bash
# 顺序跑两个候选模型，各自独立的输出目录与 usage 日志
echo "###### 开始 A/B $(date) ######"
for pair in "qwen3-vl-plus:vlplus" "qwen3.5-35b-a3b:a3b"; do
  MODEL=${pair%%:*}
  TAG=${pair##*:}
  echo ""
  echo "================ $MODEL ($TAG) ================"
  MODEL=$MODEL TAG=$TAG bash /root/autodl-tmp/tab_cloud/run_api_ab.sh > /root/run_$TAG.log 2>&1
  echo "退出码 $? ; 结果："
  cat /root/autodl-tmp/results_$TAG/results.jsonl 2>/dev/null
done
echo ""
echo "###### A/B 全部结束 $(date) ######"

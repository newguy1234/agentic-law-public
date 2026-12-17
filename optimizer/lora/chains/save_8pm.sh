#!/bin/bash
# Commits the overnight-queue results and pushes them to the private remote at 20:00 (21 Nov), without the app.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
now=$(date +%s); at=$(date -d "today 20:00" +%s); [ $at -gt $now ] && sleep $((at - now))
git add results/CHANGE_LEDGER.md results/lora/prompt_ga results/lora/gcad results/lora/prompt_ga_queue_log.txt \
  results/lora/gcad_queue_log.txt 2>/dev/null
git commit -q -m "20:00 save: prompt search and GCAD queue progress

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && echo "committed $(git log --oneline -1)"
git push -q private HEAD && echo "pushed $(date +%H:%M)"

#!/bin/bash
export PYTHONPATH=/home/team-a/gorilla/berkeley-function-call-leaderboard:$PYTHONPATH

# GFS
python3 synthetic_data_gen/generate_recovery_multistep.py --backend gorilla_file_system --mode recovery --num-examples 500 --output data/train/raw/recovery_gfs.jsonl
# TradingBot
python3 synthetic_data_gen/generate_recovery_multistep.py --backend trading_bot --mode recovery --num-examples 300 --output data/train/raw/recovery_trading_bot.jsonl
python3 synthetic_data_gen/generate_recovery_multistep.py --backend trading_bot --mode abstain --num-examples 200 --output data/train/raw/abstain_trading_bot.jsonl
# MessageAPI
python3 synthetic_data_gen/generate_recovery_multistep.py --backend message_api --mode recovery --num-examples 300 --output data/train/raw/recovery_message_api.jsonl
python3 synthetic_data_gen/generate_recovery_multistep.py --backend message_api --mode abstain --num-examples 200 --output data/train/raw/abstain_message_api.jsonl
# TicketAPI
python3 synthetic_data_gen/generate_recovery_multistep.py --backend ticket_api --mode recovery --num-examples 300 --output data/train/raw/recovery_ticket_api.jsonl
python3 synthetic_data_gen/generate_recovery_multistep.py --backend ticket_api --mode abstain --num-examples 200 --output data/train/raw/abstain_ticket_api.jsonl
# PostingAPI
python3 synthetic_data_gen/generate_recovery_multistep.py --backend posting_api --mode recovery --num-examples 300 --output data/train/raw/recovery_posting_api.jsonl
python3 synthetic_data_gen/generate_recovery_multistep.py --backend posting_api --mode abstain --num-examples 200 --output data/train/raw/abstain_posting_api.jsonl

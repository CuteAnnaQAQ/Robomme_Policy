# RoboMME Evaluation

## Install
We recommend use [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) for robomme evaluation and VLM subgoal predictor training.
```
micromamba create -n robomme python=3.11 -y
micromamba activate robomme
pip install -r examples/robomme/requirements.txt 
pip install -e third_party/robomme_benchmark
pip install -e packages/openpi-client
pip install flash-attn==2.8.3 --no-build-isolation # Optional, it may take 20-30 min to build, you can always choose 'sdpa' in transformer attn_impl 
```

Test if robomme install correctly
```
micromamba activate robomme
python examples/robomme/simple_test.py
```

## LingBot-VA smoke test

Start the LingBot server from the LingBot-VA repository:

```bash
bash evaluation/robomme/launch_server.sh
```

Then run one `MoveCube` episode and execute one predicted action from this
repository's RoboMME environment:

```bash
LINGBOT_HOST=127.0.0.1 LINGBOT_PORT=29536 \
bash examples/robomme/launch_lingbot_smoke_test.sh
```

If the two repositories run on different machines, set `LINGBOT_HOST` to the
LingBot server address and allow TCP port `29536`. The script checks prompt and
image transfer, finite `(8, F, H)` action output, and acceptance by
`RoboMME.env.step()`. It does not evaluate task success.

The prompt-aware LingBot client adapter lives beside the evaluator in
`examples/robomme/lingbot_websocket_client.py`; shared RobotWin/LingBot clients
are not modified for this integration.


## Structure
```
examples/robomme
├── env_runner.py           # A wrapper of robomme simulator for eval
├── eval.py                 # The main script for eval
├── simple_test.py          # sanity check
├── subgoal_prediction
│   ├── gemini              # Prompts and API calling for Gemini-2.5-Pro
│   └── qwenvl              # scripts for calling fine-tuned Qwen3VL-4B via swift
├── subgoal_predictor.py    # A wrapper for subgoal predictor (Gemini, QwenVL, Oracle)
└── utils.py
```


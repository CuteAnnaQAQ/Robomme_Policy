# 在 RoboMME Benchmark 上测试 LingBot-VA

完整的 Phase-1 评测链路包含三个进程：

1. LingBot-VA 模型服务，默认监听 `29536` 端口；
2. 本仓库中的 `LingbotVAPolicy` 适配服务。它是 LingBot-VA 的客户端，同时也是
   RoboMME 的策略服务，默认监听 `8001` 端口；
3. `robomme_benchmark` 的 Phase-1 evaluator，它是整个链路最外层的客户端。

原有的 `examples/robomme/lingbot_eval.py` 只用于验证一小段 action 能否完成通信
和环境执行，不能用来统计 benchmark 的任务成功率。

## 1. 配置并启动 LingBot-VA

使用 `wan_va/configs/va_robomme_cfg.py`。当前 RoboMME 接口约定为：

- `frame_chunk_size = 4`
- `action_per_frame = 4`
- `obs_cam_keys = ['image', 'wrist_image']`
- `used_action_channel_ids = list(range(14, 21)) + [28]`
- `action_representation = 'absolute_joint'`

将 `va_robomme_cfg.wan22_pretrained_model_name_or_path` 设置为实际模型目录。该目录
需要包含 `transformer/`、`vae/`、`tokenizer/` 和 `text_encoder/`。如果使用 base
模型，通常填写本地的 `lingbot-va-base` 目录。

正式性能测试不要使用配置文件中的临时 action quantiles。应当从该 checkpoint
实际使用的 RoboMME 训练集计算统计量，并在启动模型服务前设置 JSON 路径：

```bash
cd /path/to/lingbot-va

python -m wan_va.utils.compute_robomme_action_stats \
  /path/to/robomme_data_lerobot \
  --output /path/to/robomme_action_stats.json

export LINGBOT_ROBOMME_ACTION_STATS=/path/to/robomme_action_stats.json
bash evaluation/robomme/launch_server.sh
```

默认情况下，LingBot WebSocket 服务地址为 `127.0.0.1:29536`。

如果 base checkpoint 没有经过 RoboMME post-training，那么这里测得的是 base
模型的 zero-shot 性能，不能作为 RoboMME 微调模型的结果。

## 2. 启动 policy-learning 适配服务

打开第二个终端：

```bash
cd /path/to/robomme_policy_learning

uv run python -m challenge_interface.scripts.deploy \
  --policy lingbot \
  --transport websocket \
  --lingbot-host 127.0.0.1 \
  --lingbot-port 29536 \
  --action-representation absolute_joint \
  --host 0.0.0.0 \
  --port 8001
```

如果 LingBot-VA 与 policy-learning 不在同一台机器上，需要将 `--lingbot-host`
替换为模型服务器可访问的 IP，并放通 TCP `29536` 端口。
`--action-representation` 必须与 LingBot 配置及 checkpoint 的动作表示保持一致。

`LingbotVAPolicy` 负责：

- 将 RoboMME 的无 prompt reset 转换为带当前任务 prompt 的 LingBot reset；
- 删除第一次预测中的条件 action frame，首次返回 12 个可执行动作；
- 后续每次返回 16 个动作；
- 将 LingBot 的 `(8, 4, 4)` action 转换成 RoboMME 的 `(N, 8)` action；
- 在执行完 action chunk 后，将实际观测和原始 action 回灌到 LingBot KV cache；
- 在带视频示范的任务中，用关节与夹爪状态近似重建示范 action 历史。

需要注意：RoboMME 首次输入会提供示范观测和状态，但 Challenge 接口没有提供
示范阶段 planner 的原始 action。因此，示范阶段的 action cache 是根据状态重建
的近似值；进入在线执行阶段后，cache 使用的是 LingBot 自己生成的精确原始
action chunk。

## 3. 运行实际 RoboMME 任务系列

打开第三个终端。建议先对全部任务各运行 1 个 episode，验证完整链路：

```bash
cd /path/to/robomme_benchmark

uv run python -m challenge_interface.scripts.phase1_eval \
  --transport websocket \
  --host 127.0.0.1 \
  --port 8001 \
  --action_space joint_angle \
  --max_steps 1500 \
  --num_episodes 1 \
  --team_id lingbot_base_pilot
```

试运行稳定后，再执行 Phase-1 规模的评测，即 16 个任务、每个任务 10 个
episode：

```bash
uv run python -m challenge_interface.scripts.phase1_eval \
  --transport websocket \
  --host 127.0.0.1 \
  --port 8001 \
  --action_space joint_angle \
  --max_steps 1500 \
  --num_episodes 10 \
  --team_id lingbot_base
```

指标、进度文件和视频保存在：

```text
robomme_benchmark/challenge_results/<team_id>/
```

Phase-1 evaluator 支持断点续跑。评测中断后，使用相同参数和 `team_id` 重新执行
即可跳过已经完成的 episode。

## 4. 运行轻量策略测试

在启动 GPU 模型和模拟器前，可以先验证 `LingbotVAPolicy` 的状态机：

```bash
cd /path/to/robomme_policy_learning
uv run python -m challenge_interface.test_lingbot_policy
```

该测试不需要 GPU、RoboMME 模拟器或真实 WebSocket 服务。它使用假的 LingBot
客户端检查首次 12 步、后续 16 步、示范历史 cache、reset、prompt 一致性和
action 转换等协议行为。

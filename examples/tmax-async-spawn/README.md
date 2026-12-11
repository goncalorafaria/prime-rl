# Async-spawn RL

Set the model in all three model fields of train.toml to the same policy checkpoint. The example defaults to Qwen3.5-9B. Point the train and eval tasksets to prepared TMax JSONL files. Set the Podman registry for both sources. Supply the TMax snapshot's packages directory on PYTHONPATH for the orchestrator and all environment workers, including its matching streaming Podman client. Use the Verifiers build from the training stack.

The sampling group contains 16 independent attempts at one problem. Each attempt starts with a single parent and can create up to 32 children. The parent and children use one episode client with affinity to a single inference replica. Configure direct engine admin URLs for your deployment. Every participant receives the same terminal score. GRPO compares that score with the mean across the 16 attempts at the same task, then assigns the resulting advantage to every participant. Training uses MC32 score centering and group-token-mean aggregation.

Use the private [GVLLM inference fork](https://github.com/goncalorafaria/gvllm/tree/13b5c0edcce60e66693d8fd6e085eeeec459638c) with group scheduling. The loader imports the native Verifiers environment for training. Launch using the PrimeRL rl entrypoint with this TOML.

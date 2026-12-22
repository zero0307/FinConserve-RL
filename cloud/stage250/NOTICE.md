# Historical verl patch

[stop-at-250.patch](stop-at-250.patch) records a local modification to [verl v0.6.1](https://github.com/verl-project/verl/blob/d62da4950573d7a4b7ef2362337952e7ab59e78d/recipe/dapo/dapo_ray_trainer.py), file `recipe/dapo/dapo_ray_trainer.py`.

Copyright 2024 Bytedance Ltd. and/or its affiliates. The upstream file is licensed under the [Apache License 2.0](Apache-2.0.txt).

The experiment changed the completion check and progress display to stop at step 250 while keeping the 350-step optimizer horizon. Only historical jobs marked `stage250_patch=True` in [launches.csv](../../records/launches.csv) used this change. The standard 350-step replay uses the original upstream checkout.

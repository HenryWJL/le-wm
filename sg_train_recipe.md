## Main Contributions

- config/train/lewm.yaml: (1) add observability loss configuration; (2) add a horizon hyperparameter denoting the rollout horizon used for computing the observability loss.

- config/train/data/pusht.yaml: convert "num_steps: ${eval:'${num_preds} + ${history_size}'}" into "num_steps: ${eval:'${horizon} + ${history_size}'}" to load longer trajectories. The first "${num_preds} + ${history_size}" elements are used for computing standard LeWM objectives, while the last ${horizon} elements are used for computing observability loss.

- train.py: 
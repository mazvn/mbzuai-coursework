# Run `source env.sh` in every new terminal, from this folder.
export PYTHONPATH="$PWD/src:$PWD"
export MLFLOW_TRACKING_URI="sqlite:///$PWD/mlflow.db"
export MLFLOW_DISABLE_AGENT_HINT=1

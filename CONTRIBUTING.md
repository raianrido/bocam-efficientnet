# Contributing

Bug reports and pull requests are welcome.

- Open an issue with the command you ran, the last lines of `log.txt`, and the output of `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
- Run `pytest -q tests/test_smoke.py` before opening a pull request.
- Keep changes that alter results (defaults, splits, training) separate from refactoring, and describe their effect.
- New model or training parameters that affect results must be added to `LOCKED_KEYS` in `run_crops.py`.

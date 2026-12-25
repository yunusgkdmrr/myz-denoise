# myz-denoise — Speech Background Noise Suppression with Deep Learning

MYZ307E (Machine Learning for EEE), İTÜ — final project based on
[MathWorks Challenge Project #193](https://github.com/mathworks/MATLAB-Simulink-Challenge-Project-Hub/tree/main/projects/Speech%20Background%20Noise%20Suppression%20with%20Deep%20Learning).

A causal, real-time DTLN noise suppressor trained in PyTorch, compared against a classical
Wiener filter, with evaluation by input-SNR bin, on unseen noise, on clean input (speech
distortion), for real-time latency, and with a blind listening test.

**Plan, requirements matrix, risks and timeline:** [docs/PLAN.md](docs/PLAN.md)

## Status

| Phase | State |
|---|---|
| 0 · Feasibility study, plan, repo skeleton | done ([results](docs/results/feasibility/)) |
| 1 · Data + full-test-set baselines | done — [VB-DEMAND](results/report/vbd_test/table.md), [unseen noise](results/report/ood/table.md) |
| 2–3 · PyTorch DTLN, ablations S3–S5 (+capped loss), ONNX streaming | done — best model S5cap |
| 4 · Statistics, error analysis, independent review | done — [error analysis](results/report/error_analysis.md), [review corrections](results/report/review_corrections.md) |
| 4b · Real-time demos | done — `scripts/live_demo.py` (microphone), [browser demo](demo/browser/) |
| 4c · Resampler sensitivity → S6 | found ([note](results/report/resampler_sensitivity.md)); S6 ready to train (`notebooks/04_s6.ipynb`) |
| 5a · Seed variance (3 seeds each of S5, S5cap) | done — [seeds](results/report/seeds.md): every S5cap seed beats the pretrained DTLN on both test sets |
| 5b · Listening test, report, slides, video | in progress |

## Layout

```
src/denoise/
  metrics.py           PESQ-WB, STOI/ESTOI, SI-SDR, SNR
  audio.py             loading/resampling to 16 kHz, mixing at a target SNR
  baselines/wiener.py  decision-directed Wiener + min-statistics noise tracking
  data.py              VB-DEMAND pairs + S4/S5 augmentations
  models/dtln.py       PyTorch DTLN, streaming steps, ONNX export
  models/dtln_onnx.py  frame-by-frame DTLN inference (delay-compensated)
scripts/
  prepare_data.py      VB-DEMAND, DNS-5 noise, unseen-noise test set -> 16 kHz .tar on Drive
  train.py             resumable DTLN training (S3/S4/S5), exports streaming ONNX
  evaluate.py          paired clean/noisy evaluation -> rows.csv, summary.md, latency.json
  fetch_pretrained_dtln.sh
notebooks/             thin Colab runners: 01 data + baselines (CPU), 02 training (L4 GPU)
results/               small result files committed from Colab
tests/                 metric, mixing and alignment sanity tests
docs/                  plan and results
```

## Quick start

```bash
pip install -r requirements.txt
bash scripts/fetch_pretrained_dtln.sh        # external reference model (optional)
pytest -q
python scripts/evaluate.py --clean <clean_dir> --noisy <noisy_dir> \
    --systems noisy wiener dtln_pretrained --clean-through --out results/<name>
```

Data, checkpoints and audio are kept on Google Drive, not in git.

## References

- Westhausen & Meyer, *Dual-Signal Transformation LSTM Network for Real-Time Noise Suppression*, INTERSPEECH 2020. Pretrained reference model: [breizhn/DTLN](https://github.com/breizhn/DTLN) (MIT).
- Reddy et al., *The INTERSPEECH 2020 Deep Noise Suppression Challenge*, 2020.
- Valentini-Botinhao et al., VoiceBank-DEMAND noisy speech database, 2017.

# Experiments in Audio AI

Some research in audio AI to see if anything transfers from text LLM research

Read about the experiments and what they found here: [claudiarichardxx.github.io/#research/audio](https://claudiarichardxx.github.io/#research/audio)

# Run down of repo

## Setup and running the notebooks

Both notebooks in [notebooks/](notebooks/) are made for Google Colab with a GPU runtime
(they were run on a T4). Open one in Colab, set **Runtime > Change runtime type > GPU**, and run the cells in order.
### Metric evaluation: [Audio_AI_experiments_metric_evaluation.ipynb](notebooks/Audio_AI_experiments_metric_evaluation.ipynb)

Tests how well speaker-consistency metrics can tell same-speaker pairs from different-speaker pairs. The metrics are ECAPA cosine similarity, glottal and voice-quality measures from Praat, and cepstral and glottal-source features.
The pairs come from the AMI Meeting Corpus, streamed from Hugging Face, so no extra setup is needed.
Run the cells in order. The last cell zips the results and downloads them.
### Drift reproduction: [Audio_AI_experiments_drift_reproduction.ipynb](notebooks/Audio_AI_experiments_drift_reproduction.ipynb)

Reproduces (in low precision) the paper's long-session drift test on PersonaPlex 7B, with its 32 main transformer layers loaded in 8-bit (see [int8/](int8/)). 

Before you start:
- PersonaPlex is a gated model: log in to Hugging Face and accept its terms on the [nvidia/personaplex-7b-v1](https://huggingface.co/nvidia/personaplex-7b-v1) page.
- Add a Hugging Face access token from that account as a Colab secret named `huggingface` (key icon in the left sidebar), and turn on notebook access for it.
- Have a Google account with Drive. The notebook mounts Drive to save the runs. We would have to run everything from scratch otherwise or download results as they appear.
- No other API key is needed: the simulated user and the quality judge use Colab's built-in Gemini (thank God).

Then:
1. **Get the code.** Clones this repo into `/content`.
2. **Install** (about 15 minutes). Creates two environments: one for the simulator and scoring, one for PersonaPlex in 8-bit. It also downloads the models and writes the settings and the paper's scenarios into `int8/configs/`.
3. **Run and score** (about 20 minutes per scenario). Runs scenarios `s1` to `s5` (edit `TODO` to change this) and scores each one with the authors' code.
   Each finished run is saved to `My Drive/drift-runs`. If Colab disconnects, run the cell again: finished runs are skipped (whew).



### Results

My results are in [results/](results/):
- `comparison of metrics.xlsx`: the metric comparison
- `PersonaPlex 8-bit drift runs results.xlsx`: scores from the drift runs


## Acknowledgements

`dmlsd-fdsm-code-main/` is a copy of [DCL Simulation](https://github.com/KIMJUNHO333/dmlsd-fdsm-code)
by Junho Kim et al., the code released with the paper
*Diagnosing and Mitigating Long-Session Degradation in Full-Duplex Speech Models*
([project page](https://kimjunho333.github.io/dmlsd-fdsm/)).
It is used under the MIT License; see [dmlsd-fdsm-code-main/LICENSE](dmlsd-fdsm-code-main/LICENSE).
The files in `int8/` build on their adapters and scoring functions.

If you use this work, please cite their paper:

```bibtex
@misc{kim2026dmlsd,
  title        = {Diagnosing and Mitigating Long-Session Degradation in Full-Duplex Speech Models},
  author       = {Kim, Junho and Lee, Che Hyun and Kang, Donghun and Cho, Youngho and Lee, Dongwook and Kim, Heeseung and Yoon, Sungroh},
  year         = {2026},
  eprint       = {2610.34991},
  archivePrefix = {arXiv},
  url          = {https://arxiv.org/abs/2610.34991},
  note         = {Code: \url{https://github.com/KIMJUNHO333/dmlsd-fdsm-code}}
}
```

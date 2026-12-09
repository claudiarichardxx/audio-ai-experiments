"""Score one conversation with the authors' functions. Usage: score.py RUN_DIR"""
import sys
from pathlib import Path
import httpx
from dcl_simulation.adapters import ECAPAConfig, ECAPAEmbedder
from dcl_simulation.evaluation import (evaluate_interaction, evaluate_judge, evaluate_speaker,
                                       evaluate_wer, load_episode, write_evaluation)
from dcl_simulation.records import ComponentInfo

REPO = Path(__file__).resolve().parents[1] / "dmlsd-fdsm-code-main"
MODEL = "google/gemini-3.8-flash"


class Judge:
    """Their judge prompt and settings, sent through the notebook's Gemini bridge."""
    def complete(self, task):
        r = httpx.post("http://127.0.0.1:8123/v1/chat/completions", timeout=400, json={
            "model": MODEL, "temperature": 0, "reasoning_effort": "low", "max_tokens": 10000,
            "response_format": {"type": "json_schema", "json_schema": {"name": "judge", "schema": task.response_schema}},
            "messages": [{"role": "system", "content": task.system_prompt}, {"role": "user", "content": task.user_prompt}]})
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        return text[text.index("{"):text.rindex("}") + 1]


run = Path(sys.argv[1])
out = run.parent / f"{run.name}_scores"
out.mkdir(exist_ok=True)
ep = load_episode(run)
ecapa = ECAPAEmbedder(ECAPAConfig.from_file(REPO / "configs/evaluation/speaker.json"))
inter, wer = evaluate_interaction(ep), evaluate_wer(ep)
spk = evaluate_speaker(ep, ecapa, evaluator=ecapa.provenance)
cq = evaluate_judge(ep, Judge(), evaluator=ComponentInfo("gemini", MODEL, {"temperature": 0.0, "thinking_level": "low"}))
for name, value in {"interaction": inter, "wer": wer, "speaker": spk, "judge": cq}.items():
    (out / f"{name}.json").unlink(missing_ok=True)
    write_evaluation(out / f"{name}.json", value)


def show(value, pattern):
    return "--" if value is None else pattern % value


metric = {(m.metric, m.bin_index): m for m in inter.metrics}
wers = {m.bin_index: m.wer for m in wer.minutes}
sims = {m.bin_index: m.similarity for m in spk.minutes}
print(f"== {run.name} | ended: {ep.summary.termination_reason} | TS:", show(ep.summary.collapse_onset_time_s, "yes, from %.0f s"),
      "| judge:", cq.status, cq.reason or "")
print("min | RT missed/turns | FTO ms (n) | CQ | WER % | Spk sim")
for m in cq.minutes:
    i = m.bin_index
    rt, fto, w = metric["no_response_rate", i], metric["fto_median_ms", i], wers.get(i)
    print(f"{i + 1:3d} | {rt.numerator:.0f}/{rt.denominator:.0f} | {show(fto.value, '%.0f')} ({fto.event_count}) | {show(m.score, '%d')} |",
          show(None if w is None else 100 * w, "%.1f"), "|", "ref" if i == 0 else show(sims.get(i), "%.3f"))
"""PersonaPlex with its 32 main transformer layers in 8-bit. Everything else is the authors' adapter."""
import os
import bitsandbytes as bnb
import torch
from bitsandbytes import functional as bnbF
from safetensors import safe_open
from torch import nn
from moshi.models import LMGen, loaders
from moshi.models.lm import LMModel
from dcl_simulation.adapters.duplex.personaplex import PersonaPlexConfig, PersonaPlexModel

DEV, DT = "cuda", torch.float16


class Q8(nn.Module):
    """An 8-bit linear layer."""
    def __init__(self, w):
        super().__init__()
        CB, SCB, _ = bnbF.int8_vectorwise_quant(w.to(DEV, torch.float16))
        self.CB = nn.Parameter(CB, requires_grad=False)
        self.SCB = nn.Parameter(SCB.float(), requires_grad=False)

    def forward(self, x):
        st = bnb.MatmulLtState()
        st.CB, st.SCB, st.has_fp16_weights = self.CB, self.SCB, False
        return bnb.matmul(x.half(), st.CB, state=st)


class Q8Gating(nn.Module):
    """The gated feed-forward block, with both of its layers in 8-bit."""
    def __init__(self, w_in, w_out, act):
        super().__init__()
        self.i, self.o, self.act = Q8(w_in), Q8(w_out), act

    def forward(self, x):
        x = self.i(x)
        x = x.view(x.shape[0], x.shape[1], 2, -1)
        return self.o(self.act(x[..., 0, :]) * x[..., 1, :])


def load_lm(path):
    """Build the model empty, then load it one tensor at a time so it fits in 12 GB of RAM."""
    kw = dict(loaders._lm_kwargs)
    kw["dep_q"] = 16
    m = LMModel(device="meta", dtype=DT, **kw)
    want, sd = m.state_dict(), {}
    big = ("in_proj_weight", "out_proj.weight", "linear_in.weight", "linear_out.weight")
    with safe_open(str(path), "pt", device="cpu") as f:
        have = set(f.keys())
        for i, layer in enumerate(m.transformer.layers):      # these go to 8-bit
            p, a = f"transformer.layers.{i}.", layer.self_attn
            a.q_in = Q8(f.get_tensor(p + "self_attn.in_proj_weight"))
            a.in_proj_weight = nn.Parameter(torch.empty(0, device=DEV, dtype=DT), requires_grad=False)
            a.out_proj = Q8(f.get_tensor(p + "self_attn.out_proj.weight"))
            layer.gating = Q8Gating(f.get_tensor(p + "gating.linear_in.weight"),
                                    f.get_tensor(p + "gating.linear_out.weight"), layer.gating.activation)
        for k, ref in want.items():                           # the rest stays in float16
            if k.startswith("transformer.layers.") and k.endswith(big):
                continue
            src = k
            for old in range(8):                              # NVIDIA's rule: codebooks 8-15 copy 0-7
                for rep in ("gating", "linears", "depformer_in", "depformer_emb"):
                    if src not in have:
                        src = src.replace(f"{rep}.{old + 8}.", f"{rep}.{old}.")
            if src != k and src in sd:
                sd[k] = sd[src]
                continue
            t = f.get_tensor(src).to(DEV, DT)
            if t.shape != ref.shape:
                t = torch.cat([t, t], 0)
            assert t.shape == ref.shape, (k, t.shape, ref.shape)
            sd[k] = t
    m.load_state_dict(sd, strict=False, assign=True)
    left = [n for n, x in [*m.named_parameters(), *m.named_buffers()] if x.is_meta]
    assert not left, left[:5]
    return m.eval()


def get_moshi_lm(filename, **_):
    with torch.inference_mode():
        return load_lm(filename)


_load_voice = LMGen.load_voice_prompt_embeddings


def load_voice(self, path):
    _load_voice(self, path)
    self.voice_prompt_embeddings = self.voice_prompt_embeddings.to(DT)


loaders.get_moshi_lm = get_moshi_lm
LMGen.load_voice_prompt_embeddings = load_voice


def create_model(config, *, config_dir):
    torch.manual_seed(int(os.environ.get("SEED", 0)))
    return PersonaPlexModel(PersonaPlexConfig.from_dict(config, base=config_dir))
import os

DEFAULT = float(os.environ.get("MC_GPU_MEM_UTIL", "0.45"))

def install():
    import vllm
    if getattr(vllm.LLM, "_mc_shim_installed", False):
        return DEFAULT
    orig = vllm.LLM.__init__

    def patched(self, *a, **kw):
        kw.setdefault("gpu_memory_utilization", DEFAULT)
        return orig(self, *a, **kw)

    vllm.LLM.__init__ = patched
    vllm.LLM._mc_shim_installed = True
    print(f"[mc_shim] vllm.LLM gpu_memory_utilization default set to {DEFAULT}",
          flush=True)
    return DEFAULT

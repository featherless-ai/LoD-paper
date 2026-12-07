"""Video LoD kernels with an optional ComfyUI entry point."""


async def comfy_entrypoint():
    from .lodx_dit.comfy_patch import comfy_entrypoint as load_extension
    return await load_extension()

__all__ = ["comfy_entrypoint"]

from .logging import get_logger

log = get_logger(__name__)

def apply_te_checkpoint_patch():
    """Apply Transformer Engine checkpoint patch for FP8 training.
    
    Standard torch.utils.checkpoint.checkpoint re-runs the forward pass which
    causes Transformer Engine (TE) layers (like te.Linear) to save an incorrect 
    number of intermediate tensors for FP8 state tracking.
    
    This function monkeypatches PyTorch and Transformers to use TE's own checkpoint.
    """
    try:
        import transformer_engine.pytorch as te
        import torch.utils.checkpoint as torch_checkpoint
        import transformers.modeling_utils as hf_modeling_utils
        
        # Prevent double patching
        if getattr(torch_checkpoint.checkpoint, "_is_te_patched", False):
            return
            
        _orig_torch_checkpoint = torch_checkpoint.checkpoint
        _orig_hf_checkpoint = hf_modeling_utils.checkpoint
        
        def te_checkpoint_wrapper(function, *args, **kwargs):
            # TE checkpoint requires use_reentrant=False explicitly passed if kwargs wants it
            if "use_reentrant" not in kwargs:
                kwargs["use_reentrant"] = False
            return te.checkpoint(function, *args, **kwargs)
            
        te_checkpoint_wrapper._is_te_patched = True
            
        torch_checkpoint.checkpoint = te_checkpoint_wrapper
        hf_modeling_utils.checkpoint = te_checkpoint_wrapper
        log.info("Monkeypatched torch.utils.checkpoint.checkpoint and transformers.modeling_utils.checkpoint with te.checkpoint")
    except ImportError:
        pass

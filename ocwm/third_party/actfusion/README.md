# ActFusion temporal encoder

`encoder.py` holds `MixedConvAttModule` and `MixedConvAttentionLayer` from `src/model/attn.py` of ActFusion
(<https://github.com/gongda0e/ActFusion>, commit `00ba6c1df0ac30cfcb90110278dd3616a589ced4`), MIT License
(`LICENSE`, Copyright (c) 2023 Dayoung Gong). The observation network uses the module with `pos='none'` for its
encoding stage and both refinement stages. With `pos='none'` the module computes exactly the encoder of DiffAct
(<https://github.com/Finspire13/DiffAct>, `model.py`, MIT License), from which ActFusion derives it. The excerpt omits
the positional-embedding branches (`pos='rel'`, `pos='abs'`) and the decoder classes; everything else, including the
parameter names, is unchanged.

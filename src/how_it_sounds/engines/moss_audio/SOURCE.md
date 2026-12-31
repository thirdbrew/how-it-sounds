# Third-party files

`configuration_moss_audio.py`, `modeling_moss_audio.py` and `processing_moss_audio.py` come from
[`laion/timestamped-audio-captioning`](https://huggingface.co/laion/timestamped-audio-captioning)
at commit `eb1584d630669a9ed1836525a8aa02293a382aa4`. The model card gives Apache 2.0; the text is
in `LICENSE` next to this file. The model is a fine-tune of MOSS-Audio-8B by the OpenMOSS team.

They are unchanged, byte for byte. `__init__.py` is not from there: it is an empty file of this
project that makes the folder a package.

The processor runs from this copy, and the network runs from its MLX port in `../mlx_net.py`, so that a later change online cannot run code on
your computer. The model is loaded with `local_files_only=True` and without `trust_remote_code`.

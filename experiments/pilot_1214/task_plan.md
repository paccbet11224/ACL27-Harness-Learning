# Pilot 1214
### Phase 1 Benchmark feasibility
**Status:** complete
### Phase 2 Model integration
**Status:** complete
### Phase 3 Run and verify 4 x 3 x 8 x 20, stability and held-out gaps
**Status:** complete
## Errors
ModelScope pattern treated as glob. Switched to glob. Main venv lacks pip, use uv.
Smoke indexed reward as dict. Use fourth field info for score.
Two unseen clean games available. Reallocated third slot to pick_two_obj before any run.
Main venv lacked httpx and agentrl, using isolated mysql client on fallback interpreter.
GPU0 cool pause at 71 C was too long, changed to 76 C.
GPU0 experienced thermal slowdown. Stopped pilot on GPU0. Qwen2.5 partial 51 ALF, 2 DB, 10 Science. Resume on GPU1 only.
Gemma ALF connection closed while reusing socket. Disable keepalive, retry interrupted transport, resume only missing rows.
No git repository at this location, verify file hashes.
Llama native smoke encountered strict single-call template and concurrent tokenizer errors. Normalize empty lists and serialize each history call, back off transient borrow errors. Smoke outside main panel.
ImageMagick unavailable. Render chart preview directly with Matplotlib lower DPI.
Concurrent native ALF tokenizer changed truncation state during encoding. Use the server default until length rejection, then apply the same truncation limit. Resume outstanding episodes.
Planning checker expected third-level headings and bold status. Formatting corrected.

"""
Tokenize the TinyStories validation text with llama2.c's 512-piece tokenizer into the stream the experiments use:
BOS + encode(story) for every story, concatenated (as in llama2.c training), plus the story start offsets.

  python -I prepare_tinystories.py ../data/tinystories/TinyStories-valid.txt \
      ../data/fpga/repo_main_642fc49/xem7310/fp4/tok512.bin ../data/tinystories
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinyllama import Tokenizer, load_stories, token_stream

text, tokp, out = sys.argv[1], sys.argv[2], sys.argv[3]
tok = Tokenizer(tokp, 512)
stories = load_stories(text)
stream, starts = token_stream(tok, stories)
np.save(os.path.join(out, "valid_tok512_stream.npy"), stream)
np.save(os.path.join(out, "valid_tok512_starts.npy"), starts)
cnt = np.bincount(stream, minlength=512)
print(f"{len(stories)} stories, {len(stream)} tokens, {int((cnt > 0).sum())} of 512 token ids occur")

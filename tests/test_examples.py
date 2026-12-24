"""The three examples run to their end. quickstart and document_library get a tiny random model with its own tokenizer; nothing is downloaded."""
import glob, os, subprocess, sys, tempfile
import torch
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
import transformers as tf


def tiny(folder):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    src = "".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(os.path.join(ROOT, "textkv", "*.py")))); texts = os.path.join(folder, "texts"); os.mkdir(texts)
    for i in range(6): open(os.path.join(texts, f"{i}.txt"), "w", encoding="utf-8").write(src[i * 4000:i * 4000 + 6000])
    t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(); t.decoder = decoders.ByteLevel(); t.train_from_iterator([src], trainers.BpeTrainer(vocab_size=500, special_tokens=["<eos>"]))
    torch.manual_seed(0); net = tf.LlamaForCausalLM(tf.LlamaConfig(vocab_size=500, hidden_size=64, intermediate_size=96, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192))
    m = os.path.join(folder, "tiny"); net.save_pretrained(m); tf.PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>").save_pretrained(m); return m, texts


def run(folder, name, *args):
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="-1")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "examples", name), *args], cwd=folder, env=env, capture_output=True, text=True, encoding="utf-8"); assert r.returncode == 0, r.stdout + r.stderr; return r.stdout


def test_minimal():
    with tempfile.TemporaryDirectory() as d: assert run(d, "minimal.py").endswith("done\n")


def test_with_a_model():
    with tempfile.TemporaryDirectory() as d:
        m, texts = tiny(d); out = run(d, "quickstart.py", m, texts, os.path.join(texts, "1.txt"), "What does it do?"); assert "loaded in" in out, out
        docs = os.path.join(d, "documents"); os.mkdir(docs)
        for i in (0, 1): open(os.path.join(docs, f"{i}.txt"), "w", encoding="utf-8").write(open(os.path.join(texts, f"{i}.txt"), encoding="utf-8").read())
        a = run(d, "document_library.py", m, "tiny.profile", docs, "What does it do?", "16"); b = run(d, "document_library.py", m, "tiny.profile", docs, "What does it do?", "16")
        assert a.count("read and stored") == 2 and b.count("loaded in") == 2, a + b
        lines = lambda s: s.splitlines()[1::2]; assert lines(a) == lines(b), a + b                # the same answers from the stored files


if __name__ == "__main__": test_minimal(); test_with_a_model(); print("examples: ok")

import glob, os, sys, tempfile
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import transformers as tf
from textkv import TextKV, cli


def test_cli(capsys=None):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    d = tempfile.mkdtemp(); txt = os.path.join(d, "texts"); os.mkdir(txt); here = os.path.dirname(os.path.abspath(cli.__file__)); src = "".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(os.path.join(here, "*.py"))))
    for i in range(6): open(os.path.join(txt, f"{i}.txt"), "w", encoding="utf-8").write(src[i * 4000:i * 4000 + 6000])
    t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(); t.train_from_iterator([src], trainers.BpeTrainer(vocab_size=500, special_tokens=["<eos>"])); tok = tf.PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>")
    torch.manual_seed(0); net = tf.LlamaForCausalLM(tf.LlamaConfig(vocab_size=500, hidden_size=64, intermediate_size=96, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)).eval(); m = os.path.join(d, "model"); net.save_pretrained(m); tok.save_pretrained(m)
    p, f = os.path.join(d, "m.profile"), os.path.join(d, "a.tkv")
    assert cli.main(["calibrate", m, "--texts", txt, "--out", p, "--count", "6", "--length", "1000", "--device", "cpu"]) == 0
    assert cli.main(["check", m, p, os.path.join(txt, "1.txt"), "--ratio", "8", "16", "--device", "cpu"]) == 0
    TextKV(net, p).save(f, torch.arange(300) % 500, 8); assert cli.main(["info", f]) == 0
    assert cli.main(["calibrate", m, "--texts", os.path.join(d, "empty"), "--out", p + "2", "--device", "cpu"]) == 1 and not [n for n in os.listdir(d) if n.startswith("m.profile2")]
    assert cli.main(["check", m, p, os.path.join(txt, "1.txt"), "--ratio", "8", "400", "--device", "cpu"]) == 0
    for bad in ("0.7", "inf", "nan", "-1"):
        try: cli.main(["calibrate", m, "--texts", txt, "--out", p + "3", "--m", bad]); raise AssertionError(bad)
        except SystemExit as e: assert e.code == 2
    assert cli.main(["info", os.path.join(m, "config.json")]) == 1 and cli.main(["info", os.path.join(d, "none")]) == 1


if __name__ == "__main__": test_cli(); print("cli: ok")

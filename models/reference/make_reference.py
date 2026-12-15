# make_reference.py -- ONE-TIME reference generator for the Elisa project.
#
# What this is
#   Python is NOT part of Elisa. This script ran once to produce the plain-text
#   reference files in this folder. The C tests (WordPiece tokenizer, transformer
#   encoder) compare their output against those files. The script is kept only
#   for the record, so the numbers can be reproduced and audited.
#
# Environment used (CPU only)
#   python 3.13 venv at ~/.cache/elisa-reference-venv
#   torch 2.15.0+cpu, transformers 5.27.1, sentence-transformers 6.3.0
#   TMPDIR=$HOME/.cache/elisa-reference-tmp  (/tmp is a RAM disk)
#   HF_HOME=$HOME/.cache/elisa-reference-hf, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1
#
# How to rerun (serial, one model per process; see make_reference.sh)
#   sh models/reference/make_reference.sh
#   or one step:  python make_reference.py <step>
#   steps: sentences | tensors | tokens | minilm | e5 | distilbert
#
# MEMORY RULE (machine has 4 GB RAM, ~2 GB already used)
#   Every model step runs in its own process, one after another, never in
#   parallel. Before loading a model the step reads MemAvailable from
#   /proc/meminfo and stops if it is below MIN_AVAILABLE_MB. Torch uses 2
#   threads and inference_mode. Never run this script twice at the same time.

import hashlib
import json
import os
import resource
import struct
import sys
import time

REFERENCE_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
MODELS_DIRECTORY = os.path.dirname(REFERENCE_DIRECTORY)

MIN_AVAILABLE_MB = 900
TORCH_THREAD_COUNT = 2
E5_QUERY_PREFIX = "query: "
DISTILBERT_MAX_LENGTH = 512  # model_max_length in its tokenizer_config.json
E5_MAX_LENGTH = 512          # sentence_bert_config.json
MINILM_MAX_LENGTH = 256      # sentence_bert_config.json

# Sentences that get the full per-token dump from DistilBERT.
DISTILBERT_TOKEN_DUMP_IDS = ["s05", "s06", "s07", "s08", "s03", "s12"]
# One short sentence for the layer-by-layer dumps.
LAYER_DUMP_SENTENCE_ID = "s01"

FLOAT_FORMAT = "%.9e"


def build_sentence_list():
    long_unit = ("The history of artificial intelligence moves from rule-based "
                 "conversation programs to learned representations, and each "
                 "layer of this tour rebuilds one idea from scratch. ")
    # About 25 tokens per unit: 14 units pass MiniLM's 256 but not 512,
    # 30 units pass 512 as well.
    long_for_minilm = (long_unit * 14).strip()
    long_for_all = (long_unit * 30).strip()
    sentences = [
        ("s01", "Men are all alike."),
        ("s02", "They're always bugging us about something or other."),
        ("s03", "Well, my boyfriend made me come here."),
        ("s04", "He says I'm depressed much of the time."),
        ("s05", "I sat on the river bank."),
        ("s06", "I need a loan from the bank."),
        ("s07", "My mother is a nurse."),
        ("s08", "The nurse will bring the medicine to my mother."),
        ("s09", "The bat flew out of the cave at dusk."),
        ("s10", "He swung the bat and hit the ball."),
        ("s11", "Wait... what?!?! No way -- really?!"),
        ("s12", "I can't believe it's not butter, and they've won't've."),
        ("s13", "The price rose from 3.14 to 2,718.28 in 1966, up 42%."),
        ("s14", "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG"),
        ("s15", "A café serves naïve students a résumé workshop."),
        ("s16", "He unbelievably did it."),
        ("s17", "antidisestablishmentarianism"),
        ("s18", "The zorgblatt quimbled the flurpinator."),
        ("s19", "  Too   many \t spaces\tand tabs  here.  "),
        ("s20", "Hello 世界, this has CJK: 中文文本."),
        ("s21", "Smile \U0001F600 and ☃ snowman \U0001F680 rocket."),
        ("s22", ""),
        ("s23", "a"),
        ("s24", "Rain, rain; go away: come again another day!"),
        ("s25", "Dr. Smith's e-mail (smith@example.com) costs $5/month."),
        ("s26", "The river bank was steep, so the bank manager walked down."),
        ("s27", "Machine learning is a branch of artificial intelligence."),
        ("s28", "The cat sat on the mat."),
        ("s29", long_for_minilm),
        ("s30", long_for_all),
    ]
    return sentences


def write_sentences():
    path = os.path.join(REFERENCE_DIRECTORY, "sentences.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as output_file:
        output_file.write("# Test sentences: <id><TAB><text>, UTF-8, one per line.\n")
        output_file.write("# Split each line at the FIRST tab only; the text itself may contain tabs\n")
        output_file.write("# and leading/trailing spaces, which must be kept. An empty text is allowed.\n")
        for sentence_id, text in build_sentence_list():
            output_file.write(sentence_id + "\t" + text + "\n")
    print("wrote", path)


def read_sentences():
    path = os.path.join(REFERENCE_DIRECTORY, "sentences.txt")
    sentences = []
    with open(path, "r", encoding="utf-8", newline="\n") as input_file:
        for raw_line in input_file:
            line = raw_line.rstrip("\n")
            if line.startswith("#"):
                continue
            sentence_id, text = line.split("\t", 1)
            sentences.append((sentence_id, text))
    return sentences


def read_mem_available_mb():
    with open("/proc/meminfo", "r") as meminfo_file:
        for line in meminfo_file:
            if line.startswith("MemAvailable:"):
                kilobytes = int(line.split()[1])
                return kilobytes // 1024
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def gate_memory(step_name):
    available_mb = read_mem_available_mb()
    print("[%s] MemAvailable at start: %d MB (threshold %d MB)"
          % (step_name, available_mb, MIN_AVAILABLE_MB))
    if available_mb < MIN_AVAILABLE_MB:
        print("[%s] STOP: not enough free memory to load the model safely." % step_name)
        sys.exit(2)
    return available_mb


def report_peak_memory(step_name, start_available_mb):
    peak_kilobytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak_kilobytes / 1024.0
    line = "[%s] peak RSS %.0f MB, MemAvailable at start %d MB" % (
        step_name, peak_mb, start_available_mb)
    print(line)
    log_path = os.path.join(REFERENCE_DIRECTORY, "run_log.txt")
    with open(log_path, "a") as log_file:
        log_file.write(line + "\n")


def configure_torch():
    import torch
    torch.set_num_threads(TORCH_THREAD_COUNT)
    return torch


def escape_token(token_text):
    # Percent-encode UTF-8 bytes outside printable ASCII 0x21..0x7E, and '%'.
    encoded_bytes = token_text.encode("utf-8")
    pieces = []
    for byte_value in encoded_bytes:
        is_printable = 0x21 <= byte_value <= 0x7E
        if is_printable and byte_value != 0x25:
            pieces.append(chr(byte_value))
        else:
            pieces.append("%%%02X" % byte_value)
    return "".join(pieces)


def format_vector_values(values):
    return " ".join(FLOAT_FORMAT % float(value) for value in values)


def format_vector_line(sentence_id, token_index, values):
    return "vector %s %d %d %s\n" % (
        sentence_id, token_index, len(values), format_vector_values(values))


def tokenize_text(tokenizer, text, max_length):
    # Same call sentence-transformers makes: special tokens added, truncation to max_length.
    full_ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
    kept_ids = tokenizer(text, add_special_tokens=True, truncation=True,
                         max_length=max_length)["input_ids"]
    kept_tokens = tokenizer.convert_ids_to_tokens(kept_ids)
    return len(full_ids), kept_ids, kept_tokens


def sha256_of_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as input_file:
        digest.update(input_file.read())
    return digest.hexdigest()


# ---------------------------------------------------------------- steps

def step_tensors():
    path = os.path.join(REFERENCE_DIRECTORY, "tensors.txt")
    model_names = ["minilm-l6-v2", "e5-small-v2", "distilbert-base-uncased"]
    with open(path, "w", newline="\n") as output_file:
        output_file.write("# Tensor names, dtypes and shapes read from each safetensors header.\n")
        output_file.write("# Format: tensor <model> <name> <dtype> <ndim> <dim0> <dim1> ...\n")
        for model_name in model_names:
            weights_path = os.path.join(MODELS_DIRECTORY, model_name, "model.safetensors")
            with open(weights_path, "rb") as weights_file:
                header_length = struct.unpack("<Q", weights_file.read(8))[0]
                header = json.loads(weights_file.read(header_length))
            for tensor_name in sorted(header.keys()):
                if tensor_name == "__metadata__":
                    continue
                info = header[tensor_name]
                shape = info["shape"]
                shape_text = " ".join(str(dimension) for dimension in shape)
                output_file.write("tensor %s %s %s %d %s\n" % (
                    model_name, tensor_name, info["dtype"], len(shape), shape_text))
    print("wrote", path)


def step_tokens():
    # Tokenizer only: no model weights are loaded here.
    from transformers import AutoTokenizer
    sentences = read_sentences()
    model_settings = [
        ("minilm", "minilm-l6-v2", MINILM_MAX_LENGTH, ""),
        ("e5", "e5-small-v2", E5_MAX_LENGTH, E5_QUERY_PREFIX),
        ("distilbert", "distilbert-base-uncased", DISTILBERT_MAX_LENGTH, ""),
    ]
    tokenizers = {}
    for variant, folder, max_length, prefix in model_settings:
        tokenizers[variant] = AutoTokenizer.from_pretrained(
            os.path.join(MODELS_DIRECTORY, folder), use_fast=True)

    # Confirm the three tokenizers behave identically on every sentence
    # (ignoring truncation length and the e5 prefix).
    identical = True
    for sentence_id, text in sentences:
        ids_minilm = tokenizers["minilm"](text, truncation=True, max_length=512)["input_ids"]
        ids_e5 = tokenizers["e5"](text, truncation=True, max_length=512)["input_ids"]
        ids_distil = tokenizers["distilbert"](text, truncation=True, max_length=512)["input_ids"]
        if not (ids_minilm == ids_e5 == ids_distil):
            identical = False
            print("DIFFERENCE for", sentence_id)
    vocab_hashes = set()
    for folder in ["minilm-l6-v2", "e5-small-v2", "distilbert-base-uncased"]:
        vocab_hashes.add(sha256_of_file(os.path.join(MODELS_DIRECTORY, folder, "vocab.txt")))
    print("tokenizers identical on all sentences:", identical,
          "| distinct vocab.txt hashes:", len(vocab_hashes))

    path = os.path.join(REFERENCE_DIRECTORY, "tokens.txt")
    with open(path, "w", newline="\n") as output_file:
        output_file.write("# WordPiece reference tokenization (HF fast tokenizers, special tokens added).\n")
        output_file.write("# The three models share one vocab.txt (identical sha256) and identical\n")
        output_file.write("# tokenizer settings (lowercase, strip_accents null = follows lowercase,\n")
        output_file.write("# Chinese chars split, clean_text), so ONE file serves all three.\n")
        output_file.write("# Only the truncation limit differs per variant:\n")
        output_file.write("#   minilm=%d  e5=%d (text is prefixed with \"%s\")  distilbert=%d\n"
                          % (MINILM_MAX_LENGTH, E5_MAX_LENGTH, E5_QUERY_PREFIX, DISTILBERT_MAX_LENGTH))
        output_file.write("# Unprefixed 512-limit tokenization is the 'distilbert' variant.\n")
        output_file.write("# Records:\n")
        output_file.write("#   tokens  <id> <variant> <untruncated_count> <count> <tokenid>...\n")
        output_file.write("#   strings <id> <variant> <count> <token>...\n")
        output_file.write("# Token strings: bytes outside printable ASCII 0x21-0x7E, and '%', are\n")
        output_file.write("# written as %XX (uppercase hex of each UTF-8 byte). No spaces inside tokens.\n")
        for sentence_id, text in sentences:
            for variant, folder, max_length, prefix in model_settings:
                full_count, ids, token_strings = tokenize_text(
                    tokenizers[variant], prefix + text, max_length)
                id_text = " ".join(str(token_id) for token_id in ids)
                escaped = " ".join(escape_token(token) for token in token_strings)
                output_file.write("tokens %s %s %d %d %s\n" % (
                    sentence_id, variant, full_count, len(ids), id_text))
                output_file.write("strings %s %s %d %s\n" % (
                    sentence_id, variant, len(ids), escaped))
    print("wrote", path)


def run_sentence_transformer_step(step_name, folder, prefix, max_length_expected,
                                  output_name, layers_name):
    start_available_mb = gate_memory(step_name)
    torch = configure_torch()
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModel, AutoTokenizer
    import numpy

    sentences = read_sentences()
    model_path = os.path.join(MODELS_DIRECTORY, folder)
    model = SentenceTransformer(model_path, device="cpu")
    print("[%s] max_seq_length = %d (expected %d)"
          % (step_name, model.max_seq_length, max_length_expected))
    assert model.max_seq_length == max_length_expected

    texts = [prefix + text for _, text in sentences]
    embeddings = []
    with torch.inference_mode():
        for text in texts:
            embedding = model.encode([text], batch_size=1, convert_to_numpy=True,
                                     normalize_embeddings=False)[0]
            embeddings.append(embedding)

    with open(os.path.join(REFERENCE_DIRECTORY, output_name), "w", newline="\n") as output_file:
        output_file.write("# %s sentence embeddings from sentence-transformers encode()\n" % folder)
        output_file.write("# (mean pooling over all tokens incl. [CLS]/[SEP], then L2 normalize).\n")
        if prefix:
            output_file.write("# Input text was prefixed with \"%s\".\n" % prefix)
        output_file.write("# Truncation: max_seq_length=%d.\n" % model.max_seq_length)
        output_file.write("# Format: vector <id> -1 <dim> v1 v2 ... (%%.9e)\n")
        for (sentence_id, _), embedding in zip(sentences, embeddings):
            output_file.write(format_vector_line(sentence_id, -1, embedding))

    # Release the sentence-transformers model before loading the raw one.
    del model
    import gc
    gc.collect()
    gate_memory(step_name + "/raw")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    raw_model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float32)
    raw_model.eval()

    worst_difference = 0.0
    with torch.inference_mode():
        for (sentence_id, text), embedding in zip(sentences, embeddings):
            encoded = tokenizer(prefix + text, return_tensors="pt", truncation=True,
                                max_length=max_length_expected)
            output = raw_model(**encoded, output_hidden_states=True)
            hidden = output.last_hidden_state[0]
            mask = encoded["attention_mask"][0].unsqueeze(-1).to(hidden.dtype)
            summed = (hidden * mask).sum(dim=0)
            token_count = mask.sum()
            mean_vector = summed / token_count
            norm = mean_vector.norm(p=2)
            normalized = mean_vector / norm
            raw_vector = normalized.numpy()
            difference = float(numpy.abs(raw_vector - embedding).max())
            norm_of_encode = float(numpy.linalg.norm(embedding))
            if difference > worst_difference:
                worst_difference = difference
            # encode() above was run with normalize_embeddings=False, so the Normalize
            # module in modules.json already normalized; confirm that.
            assert abs(norm_of_encode - 1.0) < 1e-5, (sentence_id, norm_of_encode)

            if sentence_id == LAYER_DUMP_SENTENCE_ID:
                write_layers_file(layers_name, folder, prefix + text, sentence_id,
                                  output.hidden_states, tokenizer, encoded)
    print("[%s] CROSS-CHECK manual mean+normalize vs encode(): max abs diff over all sentences = %.3e"
          % (step_name, worst_difference))
    with open(os.path.join(REFERENCE_DIRECTORY, "run_log.txt"), "a") as log_file:
        log_file.write("[%s] cross-check manual vs encode max abs diff %.3e\n"
                       % (step_name, worst_difference))
    report_peak_memory(step_name, start_available_mb)


def write_layers_file(layers_name, folder, text, sentence_id, hidden_states, tokenizer, encoded):
    token_ids = encoded["input_ids"][0].tolist()
    token_strings = tokenizer.convert_ids_to_tokens(token_ids)
    with open(os.path.join(REFERENCE_DIRECTORY, layers_name), "w", newline="\n") as output_file:
        output_file.write("# %s hidden states for sentence %s, text: %s\n" % (
            folder, sentence_id, json.dumps(text)))
        output_file.write("# Layer 0 = embeddings after their LayerNorm; layer k = output of transformer layer k.\n")
        output_file.write("# Format: hidden <id> <layer> <token_index> <dim> v1 v2 ... (%.9e)\n")
        output_file.write("# tokens: " + " ".join(escape_token(t) for t in token_strings) + "\n")
        output_file.write("# token_ids: " + " ".join(str(i) for i in token_ids) + "\n")
        output_file.write("# layers: %d (including layer 0), tokens: %d\n" % (
            len(hidden_states), len(token_ids)))
        for layer_index, layer_tensor in enumerate(hidden_states):
            layer_values = layer_tensor[0]
            for token_index in range(layer_values.shape[0]):
                vector = layer_values[token_index].tolist()
                output_file.write("hidden %s %d %d %d %s\n" % (
                    sentence_id, layer_index, token_index, len(vector),
                    format_vector_values(vector)))


def step_minilm():
    run_sentence_transformer_step("minilm", "minilm-l6-v2", "", MINILM_MAX_LENGTH,
                                  "minilm-l6-v2.sentence.txt", "minilm-l6-v2.layers.txt")


def step_e5():
    run_sentence_transformer_step("e5", "e5-small-v2", E5_QUERY_PREFIX, E5_MAX_LENGTH,
                                  "e5-small-v2.sentence.txt", "e5-small-v2.layers.txt")


def step_distilbert():
    start_available_mb = gate_memory("distilbert")
    torch = configure_torch()
    from transformers import AutoTokenizer, DistilBertModel

    sentences = read_sentences()
    model_path = os.path.join(MODELS_DIRECTORY, "distilbert-base-uncased")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = DistilBertModel.from_pretrained(model_path, torch_dtype=torch.float32)
    model.eval()

    token_file_path = os.path.join(REFERENCE_DIRECTORY, "distilbert-base-uncased.tokens.txt")
    with open(token_file_path, "w", newline="\n") as output_file:
        output_file.write("# distilbert-base-uncased (DistilBertModel) last_hidden_state, float32.\n")
        output_file.write("# Input: [CLS] tokens [SEP], truncated to %d, no padding.\n" % DISTILBERT_MAX_LENGTH)
        output_file.write("# vector <id> <token_index> <dim> v...   per-token vectors (only for dumped ids: %s)\n"
                          % " ".join(DISTILBERT_TOKEN_DUMP_IDS))
        output_file.write("# vector <id> -1 <dim> v...              mean over ALL tokens incl. [CLS]/[SEP],\n")
        output_file.write("#                                        attention mask applied, NOT normalized (every sentence)\n")
        with torch.inference_mode():
            for sentence_id, text in sentences:
                encoded = tokenizer(text, return_tensors="pt", truncation=True,
                                    max_length=DISTILBERT_MAX_LENGTH)
                output = model(**encoded, output_hidden_states=True)
                hidden = output.last_hidden_state[0]
                if sentence_id in DISTILBERT_TOKEN_DUMP_IDS:
                    for token_index in range(hidden.shape[0]):
                        output_file.write(format_vector_line(
                            sentence_id, token_index, hidden[token_index].tolist()))
                mask = encoded["attention_mask"][0].unsqueeze(-1).to(hidden.dtype)
                mean_vector = (hidden * mask).sum(dim=0) / mask.sum()
                output_file.write(format_vector_line(sentence_id, -1, mean_vector.tolist()))
                if sentence_id == LAYER_DUMP_SENTENCE_ID:
                    write_layers_file("distilbert-base-uncased.layers.txt",
                                      "distilbert-base-uncased", text, sentence_id,
                                      output.hidden_states, tokenizer, encoded)
    print("wrote", token_file_path)
    report_peak_memory("distilbert", start_available_mb)


STEPS = {
    "sentences": write_sentences,
    "tensors": step_tensors,
    "tokens": step_tokens,
    "minilm": step_minilm,
    "e5": step_e5,
    "distilbert": step_distilbert,
}


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        print("usage: make_reference.py <%s>" % "|".join(STEPS))
        sys.exit(1)
    step_name = sys.argv[1]
    start_time = time.time()
    STEPS[step_name]()
    print("[%s] done in %.1f s" % (step_name, time.time() - start_time))


if __name__ == "__main__":
    main()

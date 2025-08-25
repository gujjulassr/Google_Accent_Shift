"""
Set of symbols
"""
_punctuation = ';:,.!?¡¿—…"«»“”'


"""
Special symbols
"""
# Define special symbols and indices
special_symbols = ["<pad>", "<unk>", "<bos>", "<eos>", "<space>", "<laugh>"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


# Reads vocab from file and builds symbols list
def load_symbols_from_vocab(file_path="/raid/ai23mtech02001/Inference_vits/DTS/datasets/vctk_base/vocab.txt"):
    with open(file_path, "r", encoding="utf-8") as f:
        symbols = [line.strip().split("\t")[0] for line in f if line.strip()]
    return symbols


symbols = load_symbols_from_vocab()

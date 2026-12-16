# Elisa

A hands-on tour of AI, built in layers from its beginnings. Each technology
lives in its own folder, is built from scratch, and works on its own; a later
chat app may tie them together to demo each one.

| Folder        | What it is                                                                                                    | Language |
|---------------|---------------------------------------------------------------------------------------------------------------|----------|
| `ELIZA/`      | Weizenbaum's 1966 ELIZA with the DOCTOR script                                                                | C89      |
| `PERCEPTRON/` | Rosenblatt's 1958 perceptron: learns AND/OR/NAND, fails on XOR, tells two letters apart                       | C89      |
| `ADALINE/`    | Widrow and Hoff's 1960 ADALINE: learns from how wrong it was (delta rule), settles on XOR, cancels noise      | C89      |
| `TOKENIZER/`  | BERT's WordPiece tokenizer: splits words into subword pieces, matching Hugging Face ID for ID                 | C89      |
| `BACKPROP/`   | Rumelhart, Hinton and Williams' 1986 backpropagation: a hidden layer solves XOR, invents a code, reads digits | C89      |
| `ENCODER/`    | Transformer encoder (Vaswani et al. 2017, BERT): runs MiniLM, e5 and DistilBERT straight from safetensors     | C89      |
| `ROUTER/`     | Routes a turn to an intent by meaning (encoder + logistic head) instead of keyword; ELIZA 1966 is the baseline  | C89      |
| `PROBE/`      | The thought probe: runs each turn through ELIZA 1966, MiniLM, e5, DistilBERT and the cascade, one model at a time, with the reply, time and RAM of each | C89      |
| `GATE/`       | The learned gate (in progress): measures how much a perfect choice between the three models could gain over the cascade (headroom) before a gate is built | C89      |

See each folder's README for how to build and run it.

See `ROADMAP.md` for where the project is heading, and `docs/build-story.html`
for the story so far as a web page.

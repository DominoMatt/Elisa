# Elisa

A hands-on tour of AI, built in layers from its beginnings. Each technology
lives in its own folder and is built from scratch; the first six work entirely on
their own, and the later ones share some code (`shared/`). The last
one, `FRANKENSTEIN/`, is the chat that ties them together.

## Quick start: chat with Elisa from a terminal

The chat lives in `FRANKENSTEIN/`. It reads what you type with ELIZA (1966) and with
three small AI models, then prints what each one understood and one final
answer, on a line that starts with `ELIZA:`. It runs in a terminal window, no
browser needed.

Some words used below:

- **Terminal**: the window where you type commands.
- **Models**: the three AI files in `models/` (about 470 MB in all).
- **Cache** and **heads**: files the chat needs next to the models (`shared/cache`
  and `shared/heads`). They are not in git, so a fresh copy has to make them.
- **Lock**: a small file (`.model.lock`). It makes sure only one program uses a
  model at a time, because the computer has little memory.

Pick your case:

- Case A: this computer, where everything is already set up. Short.
- Case B: a fresh copy or another computer. Longer, but you do it once.

### Case A: this computer, already set up

**Step 1. Open a terminal and go to the FRANKENSTEIN folder.**

```
cd /path/to/Elisa/FRANKENSTEIN
```

You should see nothing printed. Check with `pwd`: it should print that same path.

**Step 2. Build the program (safe to repeat).**

```
make
```

You should see `make: Nothing to be done for 'all'.` (it was built already) or a
`gcc ...` line that ends with no error. After it, a file called `frankenstein` exists
in the folder.

**Step 3. Start the chat.**

```
flock ../.model.lock ./frankenstein chat
```

(`flock ../.model.lock` takes the lock first. Always put it in front. Plain
`./frankenstein` is the same as `./frankenstein chat`.)

You should see a `[system] Notice: ...` text. It says Elisa is a demonstration
of a 1966 computer program, that it is not a doctor or a therapist, that nothing
it says is advice, and to contact your local emergency number if you are in
danger or thinking of hurting yourself. Then you get a `> ` prompt.

**Step 4. Type a line and press Enter.**

```
> my sister borrowed my car again
```

You should see a block with five rows (ELIZA 1966, MiniLM, e5, DistilBERT, and
the cascade, which is the final answer made from the others), each with the
intent it guessed, its probability and a reply. At the end comes one line
`ELIZA: ...`, which is the answer. The last line shows how long each model took
and whether it had to `loaded` or found the turn `cached`.

The first turns are a little slower because each model loads once. The
example session in `FRANKENSTEIN/README.md` shows about 0.4 to 1 second per model on
its first turn and faster when the same turn is typed again. Those are example
numbers, not a promise. If you only want to read the conversation, start with
`--quiet` (see below): it prints just the `ELIZA:` lines.

**Step 5. Leave.**

```
> :quit
```

Typing `:quit` and pressing Enter ends the chat. (Ctrl+D works too.)

Commands you can type at the `> ` prompt (they start with a colon):

| Command  | What it does                                                                           |
|----------|----------------------------------------------------------------------------------------|
| `:help`  | shows the list of commands                                                             |
| `:reset` | starts a fresh conversation                                                            |
| `:quit`  | leaves                                                                                 |
| `:wrong` | with `--test` or `train` only: the last answer was off, pick the best one from a list  |

Elisa sometimes asks `DO YOU MEAN X, OR Y?`. Answer `1` or `2`.

**Other ways to start it** (same folder, always under `flock`):

| Command | Use it when |
|---|---|
| `flock ../.model.lock ./frankenstein chat --quiet` | you only want the conversation, not the five-row table |
| `flock ../.model.lock ./frankenstein chat --test` | you want your turns saved in `FRANKENSTEIN/logs/doctor/` for later review (and `:wrong`) |
| `flock ../.model.lock ./frankenstein chat --test --scratch` | you are only trying it out: it saves to `FRANKENSTEIN/logs/scratch/` and nothing reads that |
| `flock ../.model.lock ./frankenstein train` | you are collecting training turns on purpose, fixing wrong answers with `:wrong` (see `FRANKENSTEIN/README.md`) |

Plain `chat` saves no log of your turns. (It does add what it learns about each
new sentence to `shared/cache`, so a repeated sentence loads nothing.)

**If something goes wrong (case A)**

- *Nothing appears after step 3 and the cursor just sits there.* Another program
  has the lock, and `flock` waits in silence (it prints no "waiting" message).
  Close the other program (find it with `pgrep -a 'frankenstein|probe|router'`), or just wait; yours
  starts when it ends.
- *`refusing to load: only N MB available, need at least M MB`.* There is not
  enough free memory. The biggest model (DistilBERT, 257 MB of weights) needs
  its file size plus 200 MB free. The project notes say the machine has 4 GB
  of RAM with about 1.8 GB free, and nothing else running helps. Close other
  programs (a browser is the usual cause) and start again.
- *An error about a missing file under `heads/` or `cache/`, for example
  `no ../shared/heads/cascade.doctor.txt; run router cascadetune --script doctor first`.*
  The set-up is not complete here. Follow case B from step B4.
- *`flock: command not found`, `make: command not found` or `gcc: command not
  found`.* See the list of tools in case B.

### Case B: a fresh copy, or another computer

There are two ways. Way 1 is quick. Way 2 builds everything again.

**Tools you need** (Linux): `gcc` and `make` (to build), `flock` (from the
`util-linux` package, to take the lock), `curl` and `sha256sum` (to download
and check the models; `sh models/fetch_models.sh` uses them) and internet for
the download. Check with `which gcc make flock curl sha256sum`: each one should
print a path. On Debian or Ubuntu: `sudo apt install build-essential util-linux curl coreutils`.

**Way 1: copy the whole folder (skips every rebuild).**

Copy the whole `Elisa` folder from this computer to the other one (USB stick,
`scp -r`, or `rsync -a`). It must include these three folders, which git does
not keep, or the chat will not start:

- `models/` (about 470 MB)
- `shared/cache/` (about 54 MB)
- `shared/heads/` (about 1 MB)

You can leave out `FRANKENSTEIN/logs/` and `PROBE/logs/` (your own past chats) and
`PROBE/results/`.
Then, on the new computer:

```
cd Elisa/FRANKENSTEIN
make clean
make
```

(`make clean` removes the old build, so the program is built again for the new
computer.) Then continue at step 3 of case A, with the new path in step 1.

**Way 2: start from nothing.**

Get the repo with `git clone https://github.com/DominoMatt/Elisa.git`, or copy
the folder as in way 1 without the three big folders. Git carries the code, the training data and
`models/fetch_models.sh`, but not `models/*/` or what goes in
`shared/cache/` and `shared/heads/`.

**Step B1. Download the three models.**

```
cd Elisa
sh models/fetch_models.sh
```

You should see three blocks `== sentence-transformers/all-MiniLM-L6-v2 ...`,
`== intfloat/e5-small-v2 ...`, `== distilbert/distilbert-base-uncased ...`, with
a line `fetch <file>` per file (or `have <file>` when it is already there), and at
the end `== checking files against checksums.sha256` and `all files match`.
If it stops with an error, run it again: it keeps the files it already has.
The models are pinned to exact versions, and the check proves the files are
the right ones. This is about 470 MB, so it takes a while on a slow line.

**Step B2. Build the two programs.** ROUTER prepares the files, FRANKENSTEIN is the chat.

```
cd ROUTER
make
cd ../FRANKENSTEIN
make
cd ../ROUTER
```

**Step B3. Make the embeddings (the cache).** This reads every training and
test sentence with each model and stores the numbers in `shared/cache/`. It takes
about 16 minutes with all three models.

```
flock ../.model.lock ./router embed --model all
```

**Step B4. Train the heads and tune them.** No model is loaded. The first takes
about 50 seconds; `tune` is the slowest of the three and can take several minutes.
Run them in this order:

```
./router train --model all
./router tune --model all
./router cascadetune
```

`train` makes the three `*.doctor.head` files in `shared/heads/`. `tune` finds
the crisis floor for each head and writes it into it. `cascadetune` makes
`cascade.doctor.txt`, which says when to trust MiniLM alone. After it,
`ls ../shared/heads` should show four files: `cascade.doctor.txt`,
`distilbert.doctor.head`, `e5.doctor.head`, `minilm.doctor.head`. Optional check:
`./router eval` prints the accuracy on the test set. Then go back: `cd ../FRANKENSTEIN`.

**Step B5. Chat.** Go on with step 3 of case A.

The first chats may be slower than described there: the chat's last step looks
up word vectors and adds new ones to `shared/cache/standin_words_distilbert.store`,
loading DistilBERT for them. `embed` does not fill that file; the chat does, as
new words come up. Copying `shared/cache` from a working computer (way 1) brings
the words it already has.

More detail is in `FRANKENSTEIN/README.md` and, for the commands of steps B3 and B4, in `ROUTER/README.md`.

Files made before 2026-12-18 were in other folders: see "Files from before
2026-12-18" in `shared/README.md`.

## The layers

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
| `FRANKENSTEIN/` | The chat: one conversation with ELIZA's 1966 structure, matched by meaning; training mode and labelling of saved turns | C89      |

`shared/` is not a layer: it holds the code, the data and the trained files that
`ROUTER/`, `PROBE/`, `GATE/` and `FRANKENSTEIN/` have in common (see `shared/README.md`).

See each folder's README for how to build and run it.

See `ROADMAP.md` for where the project is heading, and `docs/build-story.html`
for the story so far as a web page.

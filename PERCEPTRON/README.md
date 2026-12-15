# Perceptron

A re-creation of Frank Rosenblatt's perceptron (1958) in plain ANSI C (C89),
standard library only. A perceptron is the simplest learning machine: it
weighs its inputs, adds them up, and answers 0 or 1. When it answers wrong,
it nudges its weights. That is all, and it was the first idea that let a
machine *learn from examples* instead of being programmed.

The engine (`src/`) is a small reusable library. It knows nothing about
logic gates or letters: training data comes from plain-text files, and
trained weights can be saved to a file for other programs to load.

References: F. Rosenblatt, "The Perceptron: A Probabilistic Model for
Information Storage and Organization in the Brain", Psychological Review
65(6), 1958. M. Minsky and S. Papert, *Perceptrons*, MIT Press, 1969.

## History

Rosenblatt, a psychologist at the Cornell Aeronautical Laboratory, proposed
the perceptron in 1957-58 as a model of how neurons might learn. The first
version ran as a simulation on an IBM 704. In 1958 he built hardware: the
**Mark I Perceptron**, with a 20 x 20 grid of 400 photocells as its
"retina", wired at random to its units. Its weights were motor-driven
potentiometers that physically turned as it learned. It learned to tell
simple shapes and letters apart.

On 8 July 1958 the New York Times reported the Navy's demonstration under a
headline about the "embryo of an electronic computer" that, the Navy
expected, would "be able to walk, talk, see, write, reproduce itself and be
conscious of its existence". The claims ran far ahead of the machine.

In 1969 Marvin Minsky and Seymour Papert published *Perceptrons*. They
proved, with care, what a single layer of perceptrons cannot do. The famous
example is **XOR**: no single straight line can separate the inputs that
give 1 from those that give 0. Their book (and its reception) is widely
credited with cooling interest and funding for neural networks through the
1970s. Multi-layer networks trained by backpropagation, the way past the
limit, came back into wide use in the 1980s. They are the next layers of
this project.

## Build and run

    make            # builds ./perceptron
    make test       # builds and runs tests/test_perceptron.c
    make check      # the same tests under AddressSanitizer + UBSan
    make clean

    ./perceptron and                 # also: or, nand, xor, letters
    ./perceptron xor --trace         # print every weight update
    ./perceptron letters --save letters.weights
    ./perceptron --data my_rows.txt  # train on any data file

Options:

    --trace        show every weight update (--trace lines start with [trace])
    --rate R       learning rate, a number above 0 (default 0.1)
    --epochs N     most epochs to train (default 100)
    --seed N       random seed (default 1958); same seed, same output
    --save FILE    save the learned weights to FILE
    --data FILE    train on this data file instead of the demo's
    --test FILE    after training, classify the images in FILE

Run it from the project root so the `data/` paths resolve. Output is the
same on every platform: the random numbers come from `src/rng.c`, a fully
specified generator, because libc `rand()` differs between systems.

## The algorithm in plain words

1. **Answer.** Multiply each input by its weight, add the bias, and add it
   all up. If the total is 0 or more the answer is 1, otherwise 0. This
   "step" is the activation. The bias is a weight whose input is always 1;
   it moves the threshold.
2. **Learn.** Compare the answer with the target. If they match, change
   nothing. If not, for every weight:

        weight = weight + rate * (target - output) * input
        bias   = bias   + rate * (target - output)

   `target - output` is +1 (answered 0, should be 1: push the total up) or
   -1 (answered 1, should be 0: push it down). An input of 0 changes
   nothing, so only the inputs that were "on" take the blame.
3. **Repeat.** One pass over all examples is an *epoch*. The examples are
   shuffled every epoch. Training stops after an epoch with no mistakes
   (*converged*) or at the epoch limit.

The perceptron convergence theorem says that if a separating line exists,
this rule finds one in a finite number of steps. If none exists, it never
stops making mistakes.

## What to look for

**`./perceptron and`, `or`, `nand`**: the mistakes per epoch fall to 0 and
training stops. Then you see the truth table, all "right", and an ASCII
plot of the input space: `0` and `1` are the examples, `*` is the learned
decision line, and `.` shades the side where the answer is 1. The line
separates the 1s from the 0s.

**`./perceptron xor`**: it never converges. It runs to the epoch limit and
says so, with a note on Minsky and Papert. In the plot, one example is
marked `X` (always some wrong answer): no line can put (0,1) and (1,0) on
one side and (0,0) and (1,1) on the other. Try `--seed` and `--epochs`:
nothing helps. Use `--trace` to watch the weights wander forever.

**`./perceptron letters`**: a nod to the Mark I's photocell retina. Each
image is a 5 x 7 grid, so the perceptron has 35 inputs, one per "photocell".
It learns to tell **T** from **L** from a few slightly different drawings
of each, then classifies test images it has never seen, including noisy
ones with flipped pixels. Finally the learned weights are drawn as a
picture with the same shape as the image: strong positive weights (`#`)
sit where a T has ink and an L does not (the top bar), strong negative
weights (`=`) where an L has ink and a T does not (the foot). Weights for
pixels that no training image ever distinguished stay near their small
random start values.

The starting weights are random but small (between -0.05 and 0.05).

## Data file formats

A `;` starts a comment that runs to the end of the line. Empty lines are
ignored. The first meaningful line decides the format.

**Numeric rows**: the inputs, then the target (0 or 1), separated by white
space. Every row has the same number of values.

    ; AND
    0 0 0
    0 1 0
    1 0 0
    1 1 1

**ASCII-grid images**: the first line is `image WIDTH HEIGHT` (each 1 to
64). Each example is `example NAME TARGET` followed by HEIGHT rows of
exactly WIDTH characters, `#` for ink (input 1) and `.` for blank
(input 0). Pixels become inputs row by row, left to right.

    image 3 3
    example L 0
    #..
    #..
    ###

Errors are reported as `file:line: expected ...` and the program exits
with status 1.

## Weights file format

Written by `--save`, readable by any program that links `src/perceptron.c`
(`perceptron_load_weights`). Numbers have 17 significant digits, so a save
and a load give back exactly the same values.

    ; Perceptron weights. See README.md for the format.
    perceptron-weights 1
    inputs 2
    bias -0.28135760149452838
    weight 0.16188390469178557
    weight 0.2144926387583837

## Using the engine in your own program

    #include "perceptron.h"

    Perceptron *p = perceptron_load_weights("letters.weights", error, sizeof(error));
    int answer = perceptron_predict(p, pixels, 35);    /* 0, 1, or -1 on a size mismatch */
    perceptron_free(p);

Training from code: `perceptron_create`, `perceptron_randomize`, then
`perceptron_train` (many examples) or `perceptron_train_example` (one),
and `perceptron_set_trace` to see each update. See `src/perceptron.h`.

## Layout

    src/perceptron.h       public API
    src/perceptron.c       predict, train, trace, save/load weights
    src/dataset.[ch]       data file loading (numeric rows and images)
    src/rng.[ch]           portable pseudo-random generator (xorshift32)
    src/file_util.[ch]     file reading, number parsing, error messages
    src/main.c             command line demos
    data/                  and, or, nand, xor, letters_train, letters_test
    tests/test_perceptron.c  tests

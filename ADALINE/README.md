# ADALINE

A re-creation of Bernard Widrow and Marcian "Ted" Hoff's ADALINE (1960) in
plain ANSI C (C89), standard library only (plus the math library for the
sine in the filter demo). ADALINE is still a single neuron, like the
perceptron before it. The difference is in how it learns: the perceptron
asks "was I wrong?", ADALINE asks "**how** wrong was I?", and it corrects
itself in proportion. That rule, the Widrow-Hoff rule (also called LMS, or
the delta rule), is the direct ancestor of backpropagation.

The engine (`src/`) is a small reusable library. It knows nothing about
logic gates, letters or filters: training data comes from plain-text files
(the same files the perceptron reads), and trained weights can be saved to
a file for other programs to load.

References: B. Widrow and M. E. Hoff, "Adaptive Switching Circuits", 1960
IRE WESCON Convention Record, part 4, pp. 96-104. B. Widrow and S. D.
Stearns, *Adaptive Signal Processing*, Prentice-Hall, 1985.

## History

Widrow, a professor at Stanford, and Hoff, his graduate student, worked out
the rule in 1959 (the story goes: in a single afternoon) and built a
working machine soon after. The physical **ADALINE** had a bank of toggle
switches for the input pattern, and its weights were stored in
**memistors**, three-terminal electrochemical devices Widrow invented: a
pencil lead dipped in a copper-plating bath, whose resistance changed
as current flowed through it. Training meant watching a meter and
nudging the weights; the machine did the arithmetic of the delta rule in
analog form. Widrow and Hoff's 1960 paper "Adaptive Switching Circuits"
described both the rule and the machine.

**MADALINE** (Many ADALINEs) came next: several ADALINEs wired into a
network with fixed combining logic. Training it was hard, because there
was no good way to say which unit was to blame for an error. That
credit-assignment problem is what backpropagation solved twenty-five
years later. And backpropagation is, at heart, the delta rule applied
layer by layer.

The idea that really paid off was not pattern recognition but **adaptive
filtering**. In the early 1960s Widrow's group turned ADALINE into the
adaptive filter: a unit that learns, sample by sample, to predict and
cancel an interfering signal. Adaptive echo cancellers on long-distance
phone lines, adaptive equalizers in modems and noise cancelling are all
this idea, and the LMS rule is still running in modems, phones, hearing
aids and headphones. It is probably the most widely deployed learning
algorithm ever made. The `filter` demo below builds a small one.

## Build and run

    make            # builds ./adaline
    make test       # builds and runs tests/test_adaline.c
    make check      # the same tests under AddressSanitizer + UBSan
    make clean

    ./adaline and                    # also: or, nand, xor, letters, filter
    ./adaline xor --trace            # print every weight update
    ./adaline and --rate 1.5         # too high: watch it diverge
    ./adaline letters --test data/letters_test_heavy.txt
    ./adaline filter                 # adaptive noise cancellation
    ./adaline --data my_rows.txt     # train on any data file

Options:

    --trace              show every weight update (trace lines start with [trace])
    --rate R             learning rate, a number above 0
                         (default 0.05; letters 0.02; filter 0.005)
    --epochs N           most epochs to train (default 500)
    --tolerance X        stop when the MSE is at or below X (default 0.001)
    --min-improvement X  an epoch only counts as an improvement if the MSE
                         beats its best so far by X (default 0.00001)
    --seed N             random seed (default 1958); same seed, same output
    --save FILE          save the learned weights to FILE
    --data FILE          train on this data file instead of the demo's
    --test FILE          after training, classify the images in FILE

Run it from the project root so the `data/` paths resolve. Output is the
same on every platform: the random numbers come from `src/rng.c`, a fully
specified generator (the same one as in the perceptron), because libc
`rand()` differs between systems. The `filter` demo only uses `--rate`,
`--seed`, `--save` and `--trace`.

## The algorithm in plain words

1. **Output.** Multiply each input by its weight, add the bias, and add it
   all up. This number is called `net`. It is the neuron's output, as is:
   there is no step. To classify, look at the sign: `net >= 0` means class
   +1, otherwise class -1.
2. **Learn from the error, every time.** Compare `net` with the target:

        error  = target - net
        weight = weight + rate * error * input
        bias   = bias   + rate * error

   This runs on **every** example, right or wrong. If the target is +1 and
   `net` is already +0.9, the answer is right, but the error is 0.1, so the
   weights still move a little to push `net` closer to +1. A big miss gives
   a big correction, a small miss a small one. An input of 0 changes
   nothing, so only the inputs that were "on" take the blame.
3. **Measure.** After each epoch (one pass over all examples) compute the
   **mean squared error**: the average of `(target - net)` squared over all
   examples. This is the number ADALINE is really trying to make small.
4. **Stop** when one of these happens:
   - the MSE is at or below the **tolerance** (0.001);
   - the MSE has not beaten its best value by at least the **minimum
     improvement** (0.00001) for **10 epochs** in a row: it has settled;
   - the **epoch limit** is reached (500);
   - the learning rate is too high and training **diverges**: the MSE grew
     by more than 2 percent for 5 epochs in a row, or ended far above where
     it started, or a weight became huge (over 1,000,000) or not a finite
     number. Training stops and the weights go back to the best epoch seen.

   Single-example updates with a fixed rate make the MSE jitter a little
   around the minimum (the examples are also shuffled every epoch), which
   is why the "settled" rule waits 10 epochs instead of looking at one.

### Bipolar targets

The original ADALINE used targets of -1 and +1, not 0 and 1, and so does
this program. The data files are the same as the perceptron's, with labels
0 and 1; the loader maps them (`adaline_labels_to_targets`): label 0
becomes -1 and label 1 becomes +1. The printouts show the bipolar values
(`expected -1`, `net -0.502`). The inputs are not changed: they stay 0 and
1 (ink and blank, or the 0/1 columns of the gate files). In the weights
picture and the input-space plot, "label 0" and "label 1" still refer to
the data file.

## Perceptron and ADALINE

| | Perceptron (1958) | ADALINE (1960) |
|---|---|---|
| Output used for learning | the 0/1 answer after the step | `net`, the raw weighted sum |
| Learns when | it is **wrong** | on **every** example |
| Size of a correction | always the same (-1, +1) | proportional to **how wrong** |
| Aims at | getting every answer right | making the squared error small |
| Stops when | an epoch has no mistakes | the error stops improving |
| If the data is not separable | never stops (keeps flipping) | settles at the minimum error |

**Margin.** The perceptron stops at the first line that gets everything
right, even if that line passes right next to an example; a slightly noisy
new example can then land on the wrong side. ADALINE keeps pushing `net`
toward exactly -1 or +1 for every training example, so the line it settles
on is the **least-squares line**: balanced between the classes. For AND,
the target is -1, -1, -1, +1 and the least-squares answer is exactly
`net = x1 + x2 - 1.5`. The demo measures it: with seed 1958 the closest
example of each label is 0.357 and 0.349 away from ADALINE's line (the
perfectly balanced line gives 0.354 for both). The perceptron's line, with
the same seed, has them at 0.249 and 0.353.

**Gradient descent.** The mean squared error, plotted against the weights,
is a smooth bowl with a single lowest point (for one linear neuron). The
delta rule is a step downhill: `rate * error * input` is (minus) the slope
of the squared error for one example. Too small a rate and the walk to the
bottom is slow; too large a rate and each step jumps over the bottom and
lands higher up on the other side. This is **gradient descent** in the
smallest possible setting: one neuron. Backpropagation is the same idea for
a chain of neurons: it only needs the slope for every weight in every
layer, and the chain rule passes the error backward to compute it.

## What to look for

**`./adaline and`, `or`, `nand`**: the MSE falls in a smooth curve, drawn
as an ASCII chart, and levels off near **0.25**. That is the lowest the MSE
can go for these gates with a straight line: it cannot reach 0, because
ADALINE tries to make `net` exactly -1 or +1, and a plane that passes
through -1, -1, -1 and +1 at the four corners does not exist. But the sign
of `net` is right for all four examples, and the plot of the input space
shows the line (`*`) in the middle of the gap, with a note on how far the
closest example of each label is from it.

**`./adaline xor`**: ADALINE cannot learn XOR either, because it is still
one straight line. It fails differently. The perceptron never stops; its
weights keep flipping because it is always wrong about something. ADALINE's
MSE settles at about **1.0** within a few epochs (the error of a neuron that
says "I don't know" for everything) and the training stops by the
"no improvement" rule, with weights near zero. The best a straight line can
do for XOR is useless, and the weights say so. Excerpt:

        epoch   10: MSE 1.001632
        epoch   12: MSE 1.000716
    Stopped after 12 epochs: the MSE (1.000716) did not improve by 1e-05 for 10 epochs. ...
      w1 = -0.0394637    w2 = -0.00936034    bias = 0.00694503
    Training accuracy: 1 of 4 correct

The weights start tiny and stay tiny, so the chart is nearly flat: ADALINE
begins close to the best a line can do and has nowhere better to go. Try
`--rate 0.3` to see the MSE jitter above 1 and still settle.

Minsky and Papert's argument applies to any single neuron with a straight
decision line, whatever its learning rule. The way out is more layers, and
to train those the delta rule has to be passed backward through them:
backpropagation, the subject of the later layers of this project.

**Too high a learning rate**, for example `./adaline and --rate 1.5`:

    epoch    0: MSE 1.019105 (before any learning)
    epoch    1: MSE 10.907531
    epoch    2: MSE 561.841241
    epoch    3: MSE 3150.124086
    epoch    4: MSE 5626.589041
    epoch    5: MSE 38113.766271
    Training DIVERGED after 5 epochs: the learning rate 1.5 is too high.

Each step now overshoots the bottom of the bowl by more than it gained, so
the error is bigger the next time, and the correction bigger still. The
program notices (the MSE grew by more than 2 percent for 5 epochs in a
row), stops, and puts the weights back to the best epoch it saw, so it never
prints `nan` or `inf` as weights. The chart switches to a log scale when the
MSE spans more than a factor of 1000. For the gates, rates up to about 0.3 behave well, around 0.5 to 0.7 the MSE
jitters and settles above 0.25 (try `--rate 0.5`), and around 1 and above it
diverges.

**`./adaline letters`**: the same 5 x 7 "photocell" images, T and L, and the
same files as the perceptron (`letters_train.txt`, `letters_test.txt`). The
neuron has 35 inputs and learns until the MSE is under 0.001; the weights
are drawn as a picture, as in the perceptron, with strong positive weights
(`#`) in the top bar and strong negative ones (`=`) in the foot.

*Perceptron against ADALINE on heavier noise.* `data/letters_test_heavy.txt`
has 12 images, each a clean T or L with 4 to 8 of its 35 pixels flipped
(`letters_test.txt` flips 2 to 3). Both programs train on the same 6
training images with the same seed (with `--data`, ADALINE uses its general default
rate 0.05; `./adaline letters --test ...` uses 0.02 and gives the same 11 of 12):

    ./adaline                --data data/letters_train.txt --test data/letters_test_heavy.txt
    ../PERCEPTRON/perceptron --data data/letters_train.txt --test data/letters_test_heavy.txt

At the default seed 1958, the result is a **tie: 11 of 12 correct for both**,
and both get the same T wrong (a T whose stem was knocked out). Over a
sweep of seeds, though, there is a difference:

| seeds | ADALINE | perceptron |
|---|---|---|
| 1958, then 1 to 20 (21 runs) | 11 of 12 every time (231 in all) | between 7 and 12 of 12, 213 in all (about 10.1 per run) |

So, on this small set, ADALINE is not more accurate than the best perceptron
run, but it is much steadier. The reason is the margin. The perceptron stops
the moment the 6 training images are separated, so what its 35 weights look
like depends on the random start and the shuffle order: weights on pixels
that the training letters never differ on stay at random values, and heavy
noise on those pixels can push a decision either way. ADALINE goes on until
`net` is close to +1 or -1 for every training image, which spreads the weight
over all the pixels that distinguish the letters and leaves a wide margin
around the decision, whatever the seed.

**`./adaline filter`**: adaptive noise cancellation, ADALINE's real-world
job. The setup (all generated in code from the portable generator, so it is
the same on every run):

- A **wanted signal**: a slow sine wave.
- A **reference** noise source: white noise we can measure (think of a second
  microphone next to the noise).
- **Interference**: the reference noise after an unknown path, here
  `0.9*x(t) - 0.6*x(t-1) + 0.4*x(t-2) + 0.2*x(t-3)`. This plus the sine plus
  a little sensor noise is the **corrupted** signal: all we can hear.

ADALINE sees a *tapped delay line* of the reference: its 6 inputs are the
reference now, 1 sample ago, and so on to 5 samples ago. Its **target is the
corrupted signal**. It learns, sample by sample, to predict the part of the
corrupted signal that the reference explains: the interference. It cannot
predict the sine, which has nothing to do with the reference. So what is
left over, its **error** (target - net), is the **cleaned signal**. The
cleverness is that ADALINE never sees the wanted signal.

The report shows ASCII plots of the wanted signal, the corrupted signal,
the cleaned signal at the start of learning (the weights start at zero, so
it looks like the corrupted one) and after learning (a clean sine again), a
table of the RMS error against the true wanted signal per block of 300
samples, and the learned taps next to the true path. Output at the default
settings:

    Error against the true wanted signal, root mean square per block of 300 samples:
      samples          corrupted    cleaned
         0 to 299      0.7137       0.5553
       300 to 599      0.6802       0.3165
       ...
      2400 to 2699     0.6714       0.0385
      2700 to 2999     0.6822       0.0388

    Learned taps against the true interference path:
      tap    true         learned
      0      0.9000       0.9005
      1      -0.6000      -0.5930
      2      0.4000       0.4003
      3      0.2000       0.2034
      4      0.0000       0.0043
      5      0.0000       0.0046

    In the last 500 samples the interference is cut by a factor of 17.8 (error 0.6773 -> 0.0380).

The learned taps match the unknown path, and the two extra taps go to zero.
What is left is mostly the sensor noise, which no filter of the reference
can remove. The filter learns slowly on purpose (rate 0.005): with a higher
rate the sine itself, which acts as noise in the target, makes the taps
wander and the cancellation worse, and with `--rate 3` the filter diverges
and the demo says so. `--trace` shows the first 3 samples being learned.

## Data file formats

The same as the perceptron's, so the same files work in both programs. A `;`
starts a comment that runs to the end of the line. Empty lines are ignored.
The first meaningful line decides the format. Labels in the files are 0 and
1 (see "Bipolar targets" above).

**Numeric rows**: the inputs, then the label (0 or 1), separated by white
space. Every row has the same number of values.

    ; AND
    0 0 0
    0 1 0
    1 0 0
    1 1 1

**ASCII-grid images**: the first line is `image WIDTH HEIGHT` (each 1 to
64). Each example is `example NAME LABEL` followed by HEIGHT rows of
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

Written by `--save`, readable by any program that links `src/adaline.c`
(`adaline_load_weights`). Numbers have 17 significant digits, so a save
and a load give back exactly the same values. For the filter demo the
weights are the tap weights, in order. The magic word is `adaline-weights`,
so a perceptron weights file is refused with a clear error, and the other
way round.

    ; ADALINE weights. See README.md for the format.
    adaline-weights 1
    inputs 2
    bias -1.4684951232257037
    weight 1.0240073681991679
    weight 1.0268802977881766

## Using the engine in your own program

    #include "adaline.h"

    Adaline *neuron = adaline_load_weights("letters.weights", error, sizeof(error));
    int answer = adaline_classify(neuron, pixels, 35);   /* +1, -1, or 0 on a size mismatch */
    adaline_free(neuron);

Training from code: `adaline_create`, `adaline_randomize`, then
`adaline_train` (many examples, with the stopping rules; see
`adaline_default_train_settings`) or `adaline_train_example` (one update).
`adaline_mean_squared_error` computes the MSE, `adaline_labels_to_targets`
maps labels 0/1 to -1/+1, and `adaline_set_trace` shows each update. The
epoch callback in the train settings receives the MSE after each epoch. See
`src/adaline.h`.

## Layout

    src/adaline.h          public API
    src/adaline.c          net, classify, delta rule, MSE, stopping rules, trace, save/load
    src/filter_demo.[ch]   signal generation and the adaptive filter demo
    src/dataset.[ch]       data file loading (copy of the perceptron's)
    src/rng.[ch]           portable pseudo-random generator, xorshift32 (copy)
    src/file_util.[ch]     file reading, number parsing, error messages (copy)
    src/main.c             command line demos
    data/                  and, or, nand, xor, letters_train, letters_test, letters_test_heavy
    tests/test_adaline.c   tests

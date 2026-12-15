# Backpropagation

A re-creation of the multi-layer neural network trained by backpropagation,
as presented by David Rumelhart, Geoffrey Hinton and Ronald Williams in 1986,
in plain ANSI C (C89), standard library only (plus the math library for
`exp` and `tanh`). The perceptron and ADALINE were a single neuron. This is a
**stack** of them, with layers of "hidden" units between the input and the
answer, and a way to train every layer: the error at the output is passed
backward, layer by layer, to say how much each unit was to blame.

The engine (`src/network.[ch]`) is a small reusable library. It knows nothing
about XOR, digits or files of examples: training data comes from plain-text
files, and a trained network can be saved to a file for other programs to
load. It is written to be read: the forward pass, the backward pass and the
update are each one short function. Later layers of this project (a
tokenizer, a transformer encoder) build on the ideas here.

References: D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning
representations by back-propagating errors", *Nature* 323, 533-536, 1986;
and the longer chapter "Learning internal representations by error
propagation" in D. E. Rumelhart and J. L. McClelland (eds.), *Parallel
Distributed Processing*, vol. 1, MIT Press, 1986. M. Minsky and S. Papert,
*Perceptrons*, MIT Press, 1969.

## History

The perceptron (1958) and ADALINE (1960) could learn, but only one layer of
weights. In 1969 Minsky and Papert's book *Perceptrons* analysed what such
machines cannot do, with XOR as the standing example (see the perceptron and
ADALINE folders). It was widely read as bad news for neural networks, and
interest and funding fell away for some years, though the book itself
mentioned that machines with more layers were not covered by its proofs. A
network with a hidden layer *can* represent XOR; what was missing was a
practical way to **train** the hidden units. Nobody told them what to
compute, so how could the error say which of them to change?

The answer is the chain rule of calculus applied layer by layer, and it was
found more than once. Paul Werbos described it in his 1974 Harvard PhD
thesis, in the language of economic and control models, and it was largely
overlooked in the neural-network world at the time. Others, among them
David Parker and Yann LeCun in the mid-1980s, arrived at it independently.
The paper that made it famous was the 1986 *Nature* paper by Rumelhart,
Hinton and Williams, together with the *Parallel Distributed Processing*
books by the PDP research group, which showed it working on a long list of
problems. What mattered most was less the algorithm than the demonstration:
the hidden units learned **useful internal representations** that nobody
had designed. The encoder demo below is one of the small problems from that
paper.

That answered the credit-assignment problem that MADALINE (see ADALINE's
README) had met, and answered Minsky and Papert in the sense that matters
here: a hidden layer plus backpropagation learns XOR, which no single
neuron can. It did not make everything easy. Training can get stuck (see
"Local minima"), and the networks of the time were small. The same
algorithm, with much more data, much more computing and many refinements,
is what trains today's large networks.

## Build and run

    make            # builds ./backprop
    make test       # builds and runs tests/test_backprop.c
    make check      # the same tests under AddressSanitizer + UBSan
    make clean

    ./backprop xor                   # also: and, encoder, digits
    ./backprop xor --trace           # forward pass, deltas and weight changes of epoch 1
    ./backprop xor --sweep 500       # how many of 500 random starts solve it
    ./backprop xor --layers 2,3,1    # 3 hidden units
    ./backprop xor --activation tanh --rate 0.05 --init-range 1
    ./backprop digits --layers 35,16,10
    ./backprop digits --output softmax
    ./backprop --data my_rows.txt    # train on any data file

Options:

    --layers A,B,C       units per layer: inputs, hidden..., outputs (2 to 16
                         layers, each 1 to 4096 units). The first number must
                         match the data's inputs and the last its outputs.
                         Defaults: xor 2,2,1; and 2,1; encoder 8,3,8;
                         digits 35,8,10; with --data alone: in,4,out.
    --activation NAME    sigmoid (default, as in 1986) or tanh
    --output NAME        squared-error (default, as in 1986) or softmax
    --rate R             learning rate (default 0.5; digits 0.1; 0.05 with softmax)
    --momentum M         momentum, 0 up to below 1 (default 0.9)
    --epochs N           most epochs to train (default 5000)
    --tolerance X        stop when the MSE is at or below X (default 0.001;
                         digits 0.0005)
    --min-improvement X  an epoch only counts as an improvement if the MSE
                         beats its best so far by X (default 0.000001)
    --init-range X       initial weights are random in [-X, X)
                         (default 0.5; digits 0.1)
    --seed N             random seed (default 1986); same seed, same output
    --sweep N            also train from N consecutive seeds and count how many
                         solve the problem (xor does 100 by default; 0 turns off)
    --trace              show every example of the first epoch, in detail
                         (networks of up to 100 weights and biases)
    --save FILE          save the trained network to FILE
    --data FILE          train on this data file instead of the demo's
    --test FILE          check the trained network on the examples in FILE

Run it from the project root so the `data/` paths resolve. Output is the same
on every platform: the random numbers come from `src/rng.c`, a fully
specified generator (the same one as in the perceptron and ADALINE), because
libc `rand()` differs between systems. One detail: that generator gives
nearly the same first numbers for seeds that are close together, so
`network_seed_rng` throws away the first 20 numbers; without this, seeds 1986
and 1987 would start from almost the same weights.

## The algorithm in plain words

A network is a list of layer sizes, for example `2,2,1`: 2 inputs, a hidden
layer of 2 units, 1 output unit. Every unit has one weight for each unit of
the layer before it, plus a bias (a weight whose input is always 1).

1. **Forward pass.** Starting at the first layer after the inputs, every unit
   computes `net = bias + sum(weight * input)` from the layer before, and
   then squashes it: `output = f(net)`. With the 1986 sigmoid,
   `f(net) = 1 / (1 + e^-net)`, a smooth step from 0 to 1. (The perceptron's
   hard step could not be used: backpropagation needs a slope, and a hard
   step has none.) Layer by layer, this gives the network's outputs.
2. **Error.** For one example, the error is `1/2 * sum (target - output)^2`
   over the output units. Over all examples the program reports the **mean
   squared error** (MSE), as ADALINE did, here averaged over every output
   too.
3. **Backward pass.** Every unit gets a **delta**: how much its net input
   should change to cut the error. This is the delta rule of ADALINE,
   `error * input`, with one more factor, the slope of the squashing
   function.

   - An output unit knows its error directly:
     `delta = (target - output) * f'(net)`. For the sigmoid the slope is
     `output * (1 - output)`.
   - A hidden unit has no target. It is blamed in proportion to how much it
     helped the units it feeds: it takes their deltas, sends each back along
     the weight that connected them, adds them up, and multiplies by its own
     slope: `delta = f'(net) * sum(next delta * weight to it)`. That is the
     **chain rule** of calculus, one layer at a time, from the output
     backward.

4. **Update.** Every weight moves a little downhill:

        change = rate * delta * input  +  momentum * previous change
        weight = weight + change

   An input of 0 changes nothing, as in ADALINE: only the inputs that were
   "on" take the blame. This is **online** learning: the weights change
   after every single example (the examples are shuffled each epoch), as in
   the 1986 paper, not once per pass.

   With no hidden layer this is exactly ADALINE's delta rule, with the
   output squashed. Backpropagation is the delta rule passed backward
   through a stack of units.

5. **Stop** when one of these happens, as in ADALINE:
   - the MSE is at or below the **tolerance**;
   - the MSE has not beaten its best by at least the **minimum improvement**
     for **200 epochs** in a row (much more patient than ADALINE's 10:
     backpropagation often crawls along a flat stretch before it starts to
     learn);
   - the **epoch limit** is reached (5000);
   - training **diverges**: the MSE grew by more than 2 percent for 5 epochs
     in a row, or ended far above where it started, or a weight became huge
     (over 1,000,000) or not a finite number. Training stops and the weights
     go back to the best epoch seen, so output is never `nan`.

### Momentum

Plain gradient descent zig-zags across a narrow valley and crawls along its
floor. **Momentum** keeps a memory of the last change and adds a fraction of
it to the next one (`momentum * previous change`): steps in a consistent
direction add up, steps that flip back and forth cancel. The 1986 paper used
it, with a fraction of 0.9 for most problems, and so does this program
(`--momentum`, default 0.9). On XOR, `--momentum 0` needs about nine times
as many epochs, and 55 of 100 seeds solve it instead of 81. Momentum is
also why a too-high rate blows up faster: the push keeps going in the
direction it was going.

### Local minima

Gradient descent only ever feels the slope under its feet. The error of a
network, plotted against all its weights, is not a single bowl as ADALINE's
was; it is a landscape with flat plateaus, valleys, and dips that are lower
than their surroundings but not the lowest. A network that starts in the
wrong place can settle in one of those dips, or crawl along a plateau, and
never reach a solution that exists elsewhere. **Some random starts get
stuck**, even on XOR. The xor demo says so, trains from 100 seeds, and
counts (see below). More hidden units help a great deal: 98 of 100 seeds
solve XOR with 3 hidden units.

### Softmax and cross-entropy (a later refinement)

Everything above is the 1986 method: sigmoid units and squared error. For
classification, a refinement that came later (late 1980s and the 1990s, so
not part of the 1986 paper) is common today: make the output layer a
**softmax**, `output_k = e^(net_k) / sum(e^(net_j))`, so that the outputs
are positive and add up to 1, like probabilities, and use the
**cross-entropy** loss, `-sum(target * log(output))`. The delta of an output
unit then turns out to be simply `target - output` (the slope cancels), which
does not shrink when the unit is confidently wrong, the way the squared
error's does. `--output softmax` switches it on, for any data with 2 or more
outputs; hidden layers are unchanged. The softmax is computed in the
numerically stable way (the largest net input is subtracted first). With no
hidden layer (`--layers 384,10`), a softmax network is plain **multinomial
logistic regression**. The network file records the output type. Targets
must add up to 1, which one-hot class rows do.

The program still reports the MSE and uses it for the stopping rules in
this mode, so the numbers stay comparable; the loss being minimized is the
cross-entropy.

### tanh

`--activation tanh` uses `f(net) = tanh(net)`, which runs from -1 to +1. The
data files still say 0 and 1; for tanh the targets are mapped to -1 and +1
(like ADALINE's bipolar targets), and the MSE is therefore on that scale.
XOR with tanh and the default settings often saturates or sits on the flat
spot at the origin; `--rate 0.05 --init-range 1` solves it from about 77 of
100 seeds.

## What to look for

### `./backprop xor`

The headline: a 2-2-1 network solves XOR, which no single neuron can. The
output (trimmed):

    Starting weights (random):
      hidden 1 unit 1  bias  +0.0263   weights  -0.1420  -0.4110
      ...
      epoch    0: MSE 0.250874 (before any learning)
      epoch  100: MSE 0.195877
      epoch  200: MSE 0.007581
      epoch  448: MSE 0.000997

    Mean squared error per epoch (linear scale):
         0.278 |
               |***********
               |           **
               ...
             0 |                         ***********************************
               +------------------------------------------------------------
                epoch 0                                                    448

    Answers on the training data:
      [0 0]  expected 0, output [0.028], answer 0: right
      [0 1]  expected 1, output [0.970], answer 1: right
      [1 0]  expected 1, output [0.970], answer 1: right
      [1 1]  expected 0, output [0.038], answer 0: right

The error chart has a typical backpropagation shape: a long flat stretch
at the start (the weights are tiny, so the hidden units are nearly alike
and the slopes are small), then a fall as the hidden units pull apart, then
a slow approach to the tolerance.

**The input-space plot** is the picture the perceptron and ADALINE had, now
with two lines (the lines `a` and `b` are where each hidden unit's net input
is 0), and the shading is where the network answers 1, a **band** between
them:

           |.........bbb
           |...........bbb
      x2=1 |..........1........bbb        0
           |aa...................bbb
           |  aaa...................bbb
      ...

**What each hidden unit learned.** The demo reads each hidden unit at the
four corners and names the logic function it computes, and what the output
unit does with the two:

      hidden unit 1 (line a): net = -6.26*x1 -6.26*x2 +2.47
          outputs at (0,0) (0,1) (1,0) (1,1): 0.92 0.02 0.02 0.00
          acts like: x1 NOR x2
      hidden unit 2 (line b): net = -4.36*x1 -4.36*x2 +6.46
          outputs at (0,0) (0,1) (1,0) (1,1): 1.00 0.89 0.89 0.09
          acts like: x1 NAND x2
      output unit: net = -8.86*a +8.68*b -4.05
          acts like: NOT a AND b
      Put together, the network computes:  NOT (x1 NOR x2) AND (x1 NAND x2)

That is the textbook decomposition of XOR: "at least one is on" (that is
`NOT (x1 NOR x2)`, which is OR) and "not both are on" (NAND), and the output
unit ANDs them. Nobody said so, and not every seed finds this pair: over
the seeds 1986 to 1998 most gave NOR and NAND (the same decomposition, with
the output reading `NOT a AND b`), some the same two units in the other
order, and one gave `x1 AND NOT x2` and `NOT x1 AND x2` with an OR on top.
(The demo prints the names for the seed you run.) The function names come from reading the units at the four corners, so they are
only as good as that: a unit that is not cleanly on or off there is rounded.

**Local minima: the sweep.** The demo ends with a sweep over 100 seeds
(1986 to 2085), same settings:

    Seed sweep: the same network and settings trained from 100 different random starts
    (seeds 1986 to 2085). A run counts as solved when all 4 training answers are right.
      solved: 81 of 100 runs (on average 480 epochs to get there)
      stuck:  19 of 100 runs (final MSE between 0.1251 and 0.1695)
      stuck seeds: 1990 1992 2001 2002 2006 2009 2010 2015 2016 2017 2028 2029 ... (7 more)

So 81 of 100 starts solve XOR, and 19 do not. Try `./backprop xor --seed 1990`
to see one of the stuck runs: it ends with 3 of 4 right, the MSE stuck at
about 0.125, one of the hidden lines in a useless place, and a note that says
so. `--sweep 500` gives a bigger sample; `--layers 2,3,1` gets 98 of 100.
(`make test` runs the same sweep and requires at least 70 of 100.)

This is why hidden layers plus backpropagation answered Minsky and Papert,
with a footnote: the single neuron *could not* represent XOR at any setting,
whatever its learning rule. The two-layer network *can*, and backpropagation
usually *finds* it, though not from every start.

### `./backprop and`

The sanity case, for comparison with the earlier layers: AND is linearly
separable, so a 2-1 network (no hidden layer, just a sigmoid unit) learns it
by the delta rule times the sigmoid's slope. The plot shows one line, as in
the perceptron and ADALINE. `./backprop and --layers 2,2,1` works too, with
more weights than it needs.

### `./backprop encoder`

The **8-3-8 encoder** from the 1986 paper. Eight input units; exactly one is
on in each pattern; the output must turn on the same unit. The only path is
through 3 hidden units, so the network must squeeze 8 patterns into 3
numbers and read them back. Nobody picks the code, and the demo prints the
one it found (this is the default seed):

      input pattern    hidden unit outputs      code   answer
      input  1 on      0.74  0.00  0.80   101   output  1 on, right
      input  2 on      0.05  1.00  0.94   011   output  2 on, right
      input  3 on      0.07  0.04  0.01   000   output  3 on, right
      input  4 on      0.99  0.82  0.99   111   output  4 on, right
      ...
      All 8 codes are different, so the output layer can tell the patterns apart.
    Patterns reproduced: 8 of 8 correct

The hidden activations sit near 0 or 1, and the 8 patterns land on 8
different corners of the cube of three hidden outputs: a 3-bit binary code
that the network invented, which is the point of the paper. It is the
ancestor of the "encoders" of the later layers: a hidden layer that learns a
compact representation of its input, one the next layer can use. Some seeds
may give a code where two patterns share a corner; the demo says so.

### `./backprop digits`

Ten digits drawn on a 5 x 7 grid of `#` and `.`, as in the letters of the
earlier layers. `data/digits_train.txt` has 40 drawings, 4 per digit (the
clean glyph and 3 variants with one pixel flipped); `data/digits_test.txt`
has 30 drawings it never sees, 3 per digit, each a clean digit with 4 to 6
of its 35 pixels flipped (the files were made by a small seeded script, so
they are reproducible). The network is 35-8-10: one input per pixel, 8
hidden units, one output per digit (one-hot). The answer is the largest
output.

    Training accuracy: 40 of 40 correct
    Test accuracy: 29 of 30 correct

    Confusion table on the test drawings:
          answer:   0   1   2   3   4   5   6   7   8   9
      true class
              0 :   2   .   .   .   .   .   .   .   1   .
              1 :   .   3   .   .   .   .   .   .   .   .
              ...

At the default seed, 29 of 30 unseen drawings are right (the one miss is a 0
with its edges eaten, read as an 8). That is a good number but a *small*
test set: over twenty seeds (1986 to 2005) the test accuracy was between
25 and 30 of 30, mostly 29. With 4 hidden units it falls to 27 of 30 at the
default seed, and with 16 it is 29. These are rough numbers, and the
drawings are far from the messy handwriting that real digit recognition has
to face. The demo prints the test drawings it got wrong, and the hidden
units' weights as pictures, in the same style as the perceptron's:

      hidden 1   hidden 2   hidden 3   hidden 4
      .....   .....   .-..+   .++.+
      ...-#   +++.-   =+#+.   ++..-
      ...

`#` is a strong positive weight (ink there turns the unit on), `=` a strong
negative one, and `up D down E` says which digit's output the unit pushes
up most and down most. The pictures are not neat stroke detectors. With 40
examples and 8 units the representation is **distributed**: each unit takes
part in many digits, and the meaning is in the combination.

*Softmax.* `./backprop digits --output softmax` uses the cross-entropy
refinement (rate 0.05) and gets the same 29 of 30 at the default seed. I
kept squared error as the default for digits to stay with the 1986 method;
the softmax version needs far fewer epochs here (24 against 139), which is
the practical reason people prefer it.

### `--trace`

For small networks, `--trace` prints for each example of the first epoch the
forward pass (each unit's net input and output), then the backward pass
(each unit's delta), then every weight change (with the old and new value):

    [trace] example: inputs [0 1]
    [trace]          target [1]
    [trace] forward pass (net = bias + sum of weight * input; output = squashed net):
    [trace]   hidden 1 unit 1: net -0.3847, output 0.4050
    [trace]   hidden 1 unit 2: net +0.5694, output 0.6386
    [trace]   output unit 1: net -0.1156, output 0.4711
    [trace] backward pass (delta = how much to change the unit's net input; blame flows backward):
    [trace]   output unit 1: delta +0.131774
    [trace]   hidden 1 unit 1: delta -0.002878
    [trace]   hidden 1 unit 2: delta -0.001560
    [trace] weight changes (rate * delta * input + momentum * previous change):
    [trace]   hidden 1 unit 1, bias: change -0.001439 (0.026319 -> 0.024879)
    ...

Then tracing switches itself off (a whole run would be thousands of lines).
It is refused for networks of more than 100 weights and biases (digits).
Check the first update by hand: the output delta is
`(1 - 0.4711) * 0.4711 * (1 - 0.4711) = 0.1318`, and the hidden units' deltas
are that, times the weight to the output, times their own slope.

### Too high a rate

`./backprop xor --rate 500` or `--rate 1e300` diverges; the program notices,
stops, restores the best weights, and never prints `nan`.

## Data file formats

The same as the perceptron's and ADALINE's, so those files still load
unchanged, extended to several outputs. A `;` starts a comment that runs to
the end of the line. Empty lines are ignored. The first meaningful line
decides the format.

**Numeric rows**: the inputs, then the target (0 or 1), separated by white
space. Every row has the same number of values. One output.

    ; AND
    0 0 0
    0 1 0
    1 0 0
    1 1 1

**Several outputs**: put `outputs N` before the first row. Every row is then
the inputs followed by N output values, each a number from 0 to 1. The
number of inputs is the row length minus N. (`data/encoder.txt`, 8 inputs and
8 outputs.)

    outputs 2
    0 0  1 0
    1 1  0 1

**ASCII-grid images**: the first line is `image WIDTH HEIGHT` (each 1 to 64).
Each example is `example NAME LABEL` followed by HEIGHT rows of exactly WIDTH
characters, `#` for ink (input 1) and `.` for blank (input 0). Pixels become
inputs row by row, left to right. With one output the LABEL is 0 or 1.

    image 3 3
    example L 0
    #..
    #..
    ###

**Images with classes**: put `outputs N` on the line after `image`. The LABEL
is then a class number from 0 to N-1, and the example's outputs are
one-hot (1 for that class, 0 for the others). (`data/digits_train.txt`.)

    image 5 7
    outputs 10
    example 3 3
    ####.
    ...

For a file with several outputs the `class` of an example (used for
accuracy) is the index of its largest output. Errors are reported as
`file:line: expected ...` and the program exits with status 1.

## Network file format

Written by `--save`, readable by any program that links `src/network.c`
(`network_load`), for example a chat app that loads a trained network.
Numbers have 17 significant digits, so a save and a load give back exactly
the same values. The activation and output type are recorded. Units come in
order, layer by layer, each with its bias and then one weight per unit of
the layer before. The magic word is `backprop-network`, so a perceptron or
ADALINE weights file is refused with a clear error.

    ; Backprop network. See README.md for the format.
    backprop-network 1
    activation sigmoid
    output squared-error
    layers 2 2 1
    unit 1 1
    bias 2.4741008748119571
    weight -6.2572539009650257
    weight -6.2617322450432118
    unit 1 2
    ...
    unit 2 1
    bias -4.0531...
    weight ...

`activation` is `sigmoid` or `tanh`; `output` is `squared-error` or
`softmax`.

## Using the engine in your own program

    #include "network.h"

    Network *network = network_load("xor.net", error, sizeof(error));
    double inputs[2] = { 1.0, 0.0 };
    double outputs[1];
    network_forward(network, inputs, 2, outputs, 1);
    network_free(network);

Training from code: `network_create`, `network_seed_rng`,
`network_randomize`, then `network_train` (many examples, with the stopping
rules; see `network_default_train_settings`) or `network_train_example` (one
update). `network_mean_squared_error` computes the MSE,
`network_scale_targets` maps data-file targets to the range of the output
units, `network_classify` gives the answer, `network_set_trace` shows each
update, and `network_compute_gradients` with `network_weight_gradient` gives
the backpropagation gradient (the tests compare it with finite differences).
The epoch callback in the train settings receives the MSE after each epoch.
See `src/network.h`.

## Tests

`make test` runs about 220 checks. The most important is the **gradient
check**: for small random networks (one or two hidden layers; sigmoid, tanh,
and the softmax output) the gradient that backpropagation computes for every
weight and bias is compared with a finite difference of the loss; they agree
to better than one part in a million. The other tests cover a forward pass and a
momentum update against numbers worked out by hand, XOR at the default seed
and a stuck seed (which must stop without hanging), the 100-seed sweep, the
8-3-8 encoder, digits accuracy (at least 24 of 30, 80 percent, against 29 at
the default seed and 25 to 30 over twenty seeds), softmax and logistic
regression, divergence at absurd rates (no `nan`), the data formats, the old
single-target files, save and load round trips, malformed files, and the RNG
known values.

## Layout

    src/network.h          public API
    src/network.c          forward, backward, update, momentum, MSE, stopping rules, trace, save/load
    src/report.[ch]        charts, plots, pictures and tables for the demos
    src/dataset.[ch]       data file loading (the single-neuron layers' loader, extended to several outputs)
    src/rng.[ch]           portable pseudo-random generator, xorshift32 (copy)
    src/file_util.[ch]     file reading, number parsing, error messages (copy)
    src/main.c             command line demos
    data/                  and, xor, encoder, digits_train, digits_test
    tests/test_backprop.c  tests

# Model card: MNIST digit network

## Overview

- **Model:** fully connected network with 784 inputs, 256 ReLU units and 10 softmax
  outputs, 203,530 parameters
- **Implementation:** NumPy only, `src/mlscratch/neural_networks/`
- **Training:** Adam with a cosine learning-rate schedule starting at 0.003, 15 epochs,
  batches of 128 images. All settings are in `configs/mnist.toml`.
- **Weights:** not published. `make train` creates them in `data/mnist_network.npz`.
- **License:** MIT for the code. The training data has its own terms, listed in
  `DATA_LICENSES.md`.

## Intended use

Learning and teaching: showing that backpropagation and the optimisers in this repository
work, and comparing them with a linear model.

## Out-of-scope use

- Reading digits in real documents, such as forms, cheques, exams or medical records
- Any decision about a person
- Images that are not centred, 28×28 pixel, light-on-dark single digits

## Data

[MNIST](data_card.md#mnist): 60,000 training and 10,000 test images. The settings were
chosen on 10,000 held-out training images.

## Results

Test accuracy, as the average of three networks with different seeds:

| Model | Mean | Lowest and highest |
|---|---|---|
| Most common class | 11.35% | |
| Softmax regression | 92.80% | 92.77% to 92.83% |
| This network | 98.37% | 98.31% to 98.50% |

With 10,000 test images, the approximate 95% interval for the mean is 98.13% to 98.62%.
Recall is between 97.9% (digit 8) and 99.3% (digit 0). This and the values below are for the
network with seed 1. The full analysis is in `notebooks/03_neural_network_mnist.ipynb`.

## Known limitations

| Problem | Evidence |
|---|---|
| Depends on centred digits | Accuracy falls from 98.5% to 85.6% when images move by 2 pixels, and to 58.3% for 3 pixels |
| Sensitive to noise | 90.1% with noise of 20% of the pixel range, 70.6% with 30% |
| Overconfident | Predictions with 90% to 99% confidence are right 86.6% of the time |
| Always gives a digit | There is no "not a digit" answer |

**Possible bias.** The writers were employees of the US Census Bureau and high-school
students in the US. Four of the 12 most confident mistakes are sevens with a crossbar, a
form that is common in Europe. People who write digits differently from these writers may
get more errors. MNIST has no information about the writers, so this cannot be measured
here.

## Risk category under the EU AI Act

Likely **minimal risk**: it is a teaching example that recognises single digits and makes no
decisions about people. Using it inside a system that does, for example to grade exams,
would need a new assessment. This is the author's own reading and not legal advice.

## Privacy

The images contain handwriting but no names or other details about the writers. The project
collects no personal data.

## Training cost

The complete experiment (9 search runs and 6 final runs) took about 4 minutes on a laptop
CPU (Intel i5-10210U). At the rated 15 W of this processor, that is roughly 1 Wh. This is an
estimate and not a measurement.

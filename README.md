# Self-Attention · Following a Name

## Which colour belongs to Cleo when the names keep moving?

A question at the end refers to one of four earlier name–colour pairs. A fixed slot is unreliable because each example changes the order.

Read the example, locate the requested name and compare its position with the darkest square in that row.

## What data is available?

800 generated training examples and 200 independently sampled evaluation examples. Each has four distinct names, four colours selected from six and a final question. Combinations can repeat.

[Source or background reading — Attention Is All You Need](https://arxiv.org/abs/1706.03762)

## How the experiment works

1. Encode the name, colour and query in fourteen input coordinates. Learn separate query, key and value matrices.
2. Divide query–key dot products by √8 and normalise each row with softmax. Use these weights to mix the values.
3. Read the final token’s six class scores. Differentiate the value mixture, row softmax and both dot-product inputs explicitly in NumPy.

Each query and key has eight components. A high dot product means the query and key align. The scale factor keeps unusually large scores from flattening the learning signal.

For an attention row a and incoming gradient g, the score gradient is a × (g − sum(a × g)). This couples the slots. A finite-difference test checks all three learned projections.

## Run the code

Start with [analyse.py](analyse.py). The entry point builds the experiment, scores each setting and sends the measurements to [report.py](report.py). [Tests](test_analysis.py) check the method and the saved evidence offline.

The experiment runs offline after dependency installation. The recorded run used Python 3.14. Hardware and numerical libraries can change training results slightly.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyse.py
python -m unittest -v
```

## How to read the results

- **Correct** — Correct colours in 200 queries.
- **Accuracy (%)** — Fraction correct, expressed as a percentage.
- **Test loss** — Cross-entropy of the requested colour, in nats.

| Updates | Correct | Accuracy (%) | Test loss |
| --- | --- | --- | --- |
| 1 | 33 | 16.5 | 1.794 |
| 60 | 200 | 100.0 | 0.1903 |
| 240 | 200 | 100.0 | 0.0132 |

**Retrieval rose from 33 to 200 correct answers out of 200.** The first six query rows show where the final token looks. Open each example to compare the name order with the weights.

![Where does the query look?](results/view-2.png)

Each row corresponds to one example. The question token attends to four name–colour pairs and itself. Each row sums to one.

Compare figures — [1](results/view-0.png) · [60](results/view-1.png) · [240](results/view-2.png)

### Two examples at updates 240

**Bo’s colour?**  
Bo = gold · Cleo = pink · Dev = green · Ada = blue  
Predicted gold · expected gold

**Ada’s colour?**  
Cleo = teal · Dev = pink · Bo = green · Ada = gold  
Predicted gold · expected gold

[Full measurements](results/comparison.csv) · [Summary](results/summary.json) · [Examples, chart data and available training traces](results/evidence.json)

## Limits

The inputs already separate names and colours. This controlled lookup task does not establish general reading ability. Independent random samples may contain repeats.

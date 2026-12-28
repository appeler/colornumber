# Color Number

People with the same surname can identify with different racial and ethnic groups. If nine of ten people with a surname identify with one group and one identifies with another, the most common group tells us little about that tenth of the distribution. Can we predict the shares for a surname we have never seen?

Using the 2022 Florida voter registration file, we compare models that learn all five shares with a classifier that learns which group is most common. We evaluate each on the same [held-out surnames](results/README.md). Learning the shares reduces large errors in the MLP comparison. Learning the most common group yields a smaller average absolute error but understates the mean share of people in the Other category.

## What we measure

We trim and lowercase surnames, exclude names shorter than two characters and omit unknown responses. We combine Native American and multiracial responses with Other. For each surname with at least five known responses, we divide each of the five group counts by the total number of known responses. A group represented by one person still counts. Each surname gets the same weight. The observed shares can be noisy, especially for rare names. They describe registered voters who reported a category in Florida in 2022. These results do not establish anyone's identity or the shares in another population.

We sort the 218,905 surname rows, then randomly split them once into 80% training and 20% test data (seed 21). We learn the vocabulary and constant benchmark from the training rows alone. Each model trains for ten epochs with Adam, seed 42 and mean squared loss. A softmax converts the five outputs into nonnegative shares that sum to one.

* The [MLP](notebooks/multioutput_regressor_lastname_mlp.ipynb) uses character and character-pair counts. The two runs differ only in their targets. The classifier puts one on the most common group, splitting that weight equally in a tie. We score its probability outputs against the observed shares.
* The [LSTM](notebooks/multioutput_regressor_lastname_lstm.ipynb) and [Transformer](notebooks/multioutput_regressor_lastname_transformer.ipynb) read ordered character pairs. Unseen pairs and padding have different codes.

We report mean absolute error in percentage points and mean squared error in proportions. We also report how often each model picks the most common group among names with a unique largest group. This last measure gives equal credit to forecasts of 51% and 99% when both pick the right group.

## Reproduce the comparison

Obtain authorized access to the [Florida data](https://doi.org/10.7910/DVN/UBIG3F) and prepare the [2022 extract](https://github.com/appeler/ethnicolr/tree/master/scripts/data-acquisition/fl_voter_reg). The [manifest](data/manifest.yaml) identifies the exact input. The required fields are `name_last` and `race`. With Python 3.13 or 3.14 in a virtual environment, run from this directory.

```sh
python3 -m pip install -r requirements.txt
make analysis INPUT=/path/to/fl_reg_name_race_2022.csv.gz
make ci-docker
```

The three notebooks run the same implementation. Set `FLORIDA_CSV` to the path of the extract or place it in `data/`. Only [aggregate results](results/) belong in Git. Predictions keyed by surname, observed shares, model weights and vocabulary stay under `data/`. The tests use synthetic rows and require no voter data.

### Authors

Gaurav Sood

<!-- adjacent:start -->

## 🔗 Adjacent Repositories

- [appeler/dime_race](https://github.com/appeler/dime_race) — Using ethnicolr to predict DIME
- [appeler/ethnicolor](https://github.com/appeler/ethnicolor) — Race and Ethnicity based on name using data from census, voter reg. files, etc.
- [appeler/ethnicolr2](https://github.com/appeler/ethnicolr2) — Maintenance-only preservation of legacy name-based race and ethnicity models. Use appeler/ethnicolr for new projects.
- [appeler/ethnicolr](https://github.com/appeler/ethnicolr) — Estimate race and ethnicity patterns associated with names in Python, using Census, voter-file and Wikipedia models
- [appeler/ethnicolr_v2](https://github.com/appeler/ethnicolr_v2) — Replication materials + ms for name to race models

_Powered by [Adjacent](https://github.com/gojiplus/adjacent)_

<!-- adjacent:end -->
